"""The world: grass, rabbits, foxes, and one simulation tick."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import sensors
from .brain import BrainLayout, forward, mutate
from .config import Config, SpeciesConfig
from .geometry import wrap_positions
from .population import Population


@dataclass
class TickEvents:
    """What happened during one tick (summed into the stats log)."""

    prey_births: int = 0
    predator_births: int = 0
    prey_starved: int = 0
    prey_old_age: int = 0
    prey_eaten: int = 0
    predator_starved: int = 0
    predator_old_age: int = 0
    prey_immigrants: int = 0
    predator_immigrants: int = 0
    grass_eaten: float = 0.0
    extra: dict = field(default_factory=dict)


def make_fertility(width: int, height: int, rock_fraction: float, smoothing: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth random fertility map in ``[0, 1]``; the least fertile cells are rock (0)."""
    noise = rng.random((height, width))
    k = max(1, smoothing)
    for _ in range(3):  # three box blurs ~ a gaussian blur, wrapping at the edges
        acc = np.zeros_like(noise)
        for s in range(-k, k + 1):
            acc += np.roll(noise, s, axis=0)
        noise = acc / (2 * k + 1)
        acc = np.zeros_like(noise)
        for s in range(-k, k + 1):
            acc += np.roll(noise, s, axis=1)
        noise = acc / (2 * k + 1)
    ranks = noise.ravel().argsort().argsort().reshape(noise.shape) / noise.size
    fertility = np.where(ranks < rock_fraction, 0.0, 0.35 + 0.65 * (ranks - rock_fraction) / (1 - rock_fraction))
    return fertility


class World:
    def __init__(self, config: Config, rng: np.random.Generator | None = None):
        self.config = config
        self.rng = rng if rng is not None else np.random.default_rng(config.seed)
        wc = config.world
        self.size = np.array([float(wc.width), float(wc.height)])
        self.torus = wc.torus
        self.tick = 0

        self.fertility = make_fertility(
            wc.width, wc.height, wc.grass.rock_fraction, wc.grass.fertility_smoothing, self.rng
        )
        self.rock = self.fertility == 0
        self.grass = np.where(self.rock, 0.0, wc.grass.initial * self.rng.random(self.fertility.shape) ** 0.5)

        hidden = config.brain.hidden
        n_out = len(sensors.OUTPUTS)
        self.prey = Population("prey", BrainLayout(len(sensors.PREY_INPUTS), hidden, n_out))
        self.predators = Population("predators", BrainLayout(len(sensors.PREDATOR_INPUTS), hidden, n_out))
        # Gene pools used to re-seed a species that falls below its minimum population.
        self._archive: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        self._spawn_random(self.prey, config.prey, config.prey.initial)
        self._spawn_random(self.predators, config.predator, config.predator.initial)

    # ------------------------------------------------------------------ spawning
    def _random_positions(self, n: int) -> np.ndarray:
        return self.rng.random((n, 2)) * self.size

    def _spawn_random(self, pop: Population, sc: SpeciesConfig, n: int) -> None:
        genome = pop.layout.random(n, self.rng, self.config.brain.init_std)
        pop.add(
            pos=self._random_positions(n),
            heading=self.rng.uniform(-np.pi, np.pi, n),
            energy=np.full(n, sc.initial_energy),
            genome=genome,
            generation=np.zeros(n, dtype=np.int64),
            parent=np.full(n, -1),
        )

    def _immigrate(self, pop: Population, sc: SpeciesConfig) -> int:
        """Keep at least ``min_population`` individuals, cloning (mutated) genomes from the gene pool."""
        missing = sc.min_population - len(pop)
        if missing <= 0:
            return 0
        if len(pop) > 0:
            pool_genome, pool_gen = pop.genome, pop.generation
        elif pop.name in self._archive:
            pool_genome, pool_gen = self._archive[pop.name]
        else:
            self._spawn_random(pop, sc, missing)
            return missing
        idx = self.rng.integers(0, len(pool_genome), missing)
        bc = self.config.brain
        pop.add(
            pos=self._random_positions(missing),
            heading=self.rng.uniform(-np.pi, np.pi, missing),
            energy=np.full(missing, sc.initial_energy),
            genome=mutate(pool_genome[idx], self.rng, bc.mutation_rate, bc.mutation_std),
            generation=pool_gen[idx],
            parent=np.full(missing, -1),
        )
        return missing

    def _archive_gene_pool(self) -> None:
        for pop in (self.prey, self.predators):
            if len(pop) >= 2:
                self._archive[pop.name] = (pop.genome.copy(), pop.generation.copy())

    # ------------------------------------------------------------------ senses
    def sense(self) -> None:
        cfg = self.config
        prey, pred = self.prey, self.predators
        size, torus = self.size, self.torus

        prey_prey = sensors.Neighbours(prey.pos, prey.pos, size, torus, same=True)
        prey_pred = sensors.Neighbours(prey.pos, pred.pos, size, torus, same=False)
        pred_prey = sensors.Neighbours(pred.pos, prey.pos, size, torus, same=False)
        pred_pred = sensors.Neighbours(pred.pos, pred.pos, size, torus, same=True)

        n = len(prey)
        x = np.empty((n, prey.layout.n_in))
        x[:, 0:4] = sensors.grass_probes(self.grass, prey.pos, prey.heading, cfg.prey.probe_distance, torus)
        x[:, 4:7] = sensors.nearest_features(prey_pred, prey.heading, cfg.prey.vision)
        x[:, 7:10] = sensors.group_features(prey_prey, prey.heading, cfg.prey.vision)
        x[:, 10] = prey.energy / cfg.prey.max_energy
        x[:, 11] = 1.0
        prey.inputs = x

        m = len(pred)
        y = np.empty((m, pred.layout.n_in))
        y[:, 0:3] = sensors.nearest_features(pred_prey, pred.heading, cfg.predator.vision)
        y[:, 3:6] = sensors.group_features(pred_prey, pred.heading, cfg.predator.vision)
        y[:, 6:9] = sensors.nearest_features(pred_pred, pred.heading, cfg.predator.vision)
        y[:, 9] = pred.energy / cfg.predator.max_energy
        y[:, 10] = 1.0
        pred.inputs = y

    # ------------------------------------------------------------------ think + act
    def _think_and_move(self, pop: Population, sc: SpeciesConfig) -> None:
        out, hidden = forward(pop.layout, pop.genome, pop.inputs)
        pop.outputs, pop.hidden = out, hidden
        if len(pop) == 0:
            return
        pop.heading = pop.heading + out[:, 0] * sc.max_turn
        u = (out[:, 1] + 1.0) * 0.5  # throttle in [0, 1]
        pop.speed = u * sc.max_speed
        pop.pos = pop.pos + pop.speed[:, None] * np.stack([np.cos(pop.heading), np.sin(pop.heading)], axis=1)
        wrap_positions(pop.pos, pop.heading, self.size, self.torus)
        pop.energy = pop.energy - (sc.base_cost + sc.move_cost * u * u)
        pop.age = pop.age + 1

    # ------------------------------------------------------------------ eating
    def _graze(self, ev: TickEvents) -> None:
        prey, sc = self.prey, self.config.prey
        if len(prey) == 0:
            return
        h, w = self.grass.shape
        ix = np.clip(np.floor(prey.pos[:, 0]).astype(np.int64), 0, w - 1)
        iy = np.clip(np.floor(prey.pos[:, 1]).astype(np.int64), 0, h - 1)
        cell = iy * w + ix
        flat = self.grass.ravel()
        demand = np.bincount(cell, minlength=flat.size).astype(np.float64) * sc.bite
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(demand > 0, np.minimum(1.0, flat / demand), 0.0)
        eaten = sc.bite * share[cell]
        np.subtract.at(flat, cell, eaten)
        np.maximum(flat, 0.0, out=flat)
        prey.energy = np.minimum(prey.energy + eaten * sc.grass_energy, sc.max_energy)
        ev.grass_eaten += float(eaten.sum())

    def _hunt(self, ev: TickEvents) -> np.ndarray:
        """Predators catch the nearest prey in reach. Returns a mask of prey that survive."""
        prey, pred, sc = self.prey, self.predators, self.config.predator
        alive = np.ones(len(prey), dtype=bool)
        pred.digest = np.maximum(pred.digest - 1, 0)
        if len(prey) == 0 or len(pred) == 0:
            return alive
        nb = sensors.Neighbours(pred.pos, prey.pos, self.size, self.torus, same=False)
        target, dist = nb.nearest()
        hunters = np.nonzero((dist < sc.catch_radius) & (pred.digest == 0))[0]
        if hunters.size == 0:
            return alive
        # Random order so that ties between predators are not biased by index.
        hunters = hunters[self.rng.permutation(hunters.size)]
        _, first = np.unique(target[hunters], return_index=True)
        winners = hunters[first]
        victims = target[winners]
        gain = sc.catch_energy + sc.catch_energy_fraction * np.maximum(prey.energy[victims], 0.0)
        pred.energy[winners] = np.minimum(pred.energy[winners] + gain, sc.max_energy)
        pred.digest[winners] = sc.digest_ticks
        pred.catches[winners] += 1
        alive[victims] = False
        ev.prey_eaten += int(victims.size)
        return alive

    # ------------------------------------------------------------------ life cycle
    def _cull(self, pop: Population, sc: SpeciesConfig, alive: np.ndarray) -> tuple[int, int]:
        starved = pop.energy <= 0
        old = (pop.age >= sc.max_age) & ~starved
        keep = alive & ~starved & ~old
        n_starved = int((starved & alive).sum())
        n_old = int((old & alive).sum())
        pop.keep(keep)
        return n_starved, n_old

    def _reproduce(self, pop: Population, sc: SpeciesConfig) -> int:
        ready = np.nonzero((pop.energy >= sc.reproduce_threshold) & (pop.age >= sc.reproduce_min_age))[0]
        room = sc.max_population - len(pop)
        if ready.size == 0 or room <= 0:
            return 0
        if ready.size > room:
            ready = self.rng.choice(ready, room, replace=False)
        n = ready.size
        bc = self.config.brain
        child_energy = pop.energy[ready] * sc.birth_fraction
        pop.energy[ready] *= sc.parent_fraction
        pop.children[ready] += 1
        angle = self.rng.uniform(-np.pi, np.pi, n)
        offset = 1.5 * np.stack([np.cos(angle), np.sin(angle)], axis=1)
        pos = pop.pos[ready] + offset
        heading = self.rng.uniform(-np.pi, np.pi, n)
        wrap_positions(pos, heading, self.size, self.torus)
        pop.add(
            pos=pos,
            heading=heading,
            energy=child_energy,
            genome=mutate(pop.genome[ready], self.rng, bc.mutation_rate, bc.mutation_std),
            generation=pop.generation[ready] + 1,
            parent=pop.uid[ready],
        )
        return n

    def _regrow(self) -> None:
        gc = self.config.world.grass
        g = self.grass
        g += self.fertility * (gc.regrow_rate * g * (1.0 - g) + gc.seed_rate)
        np.clip(g, 0.0, 1.0, out=g)
        g[self.rock] = 0.0

    # ------------------------------------------------------------------ main loop
    def step(self) -> TickEvents:
        cfg = self.config
        ev = TickEvents()
        self.sense()
        self._think_and_move(self.prey, cfg.prey)
        self._think_and_move(self.predators, cfg.predator)
        self._graze(ev)
        prey_alive = self._hunt(ev)
        ev.prey_starved, ev.prey_old_age = self._cull(self.prey, cfg.prey, prey_alive)
        ev.predator_starved, ev.predator_old_age = self._cull(
            self.predators, cfg.predator, np.ones(len(self.predators), dtype=bool)
        )
        ev.prey_births = self._reproduce(self.prey, cfg.prey)
        ev.predator_births = self._reproduce(self.predators, cfg.predator)
        ev.prey_immigrants = self._immigrate(self.prey, cfg.prey)
        ev.predator_immigrants = self._immigrate(self.predators, cfg.predator)
        self._regrow()
        self.tick += 1
        if self.tick % 250 == 0:
            self._archive_gene_pool()
        return ev

    # ------------------------------------------------------------------ persistence
    def state_dict(self) -> dict[str, np.ndarray]:
        data: dict[str, np.ndarray] = {
            "tick": np.array(self.tick),
            "grass": self.grass,
            "fertility": self.fertility,
            "rng_state": np.array(repr(self.rng.bit_generator.state)),
        }
        for pop in (self.prey, self.predators):
            for key, value in pop.state_dict().items():
                data[f"{pop.name}.{key}"] = value
        return data

    def load_state_dict(self, data) -> None:
        import ast

        self.tick = int(data["tick"])
        self.grass = np.array(data["grass"])
        self.fertility = np.array(data["fertility"])
        self.rock = self.fertility == 0
        self.rng.bit_generator.state = ast.literal_eval(str(data["rng_state"]))
        for pop in (self.prey, self.predators):
            prefix = f"{pop.name}."
            pop.load_state_dict({k[len(prefix) :]: data[k] for k in data if k.startswith(prefix)})
