"""The world: a plant resource, any number of animal species, and one simulation tick."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import sensors
from .brain import BrainLayout, forward, mutate
from .config import Config, SpeciesConfig
from .geometry import wrap_positions
from .population import Population

EVENT_KINDS = ("births", "starved", "old_age", "eaten", "immigrants", "catches")


@dataclass
class TickEvents:
    """What happened during one tick, per species (summed into the stats log)."""

    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    grass_eaten: float = 0.0

    def add(self, species: str, kind: str, n: int) -> None:
        self.counts.setdefault(species, dict.fromkeys(EVENT_KINDS, 0))[kind] += int(n)

    def get(self, species: str, kind: str) -> int:
        return self.counts.get(species, {}).get(kind, 0)


def make_fertility(width: int, height: int, rock_fraction: float, smoothing: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth random fertility map in ``[0, 1]``; the least fertile cells are barren (0)."""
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
        config.validate()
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

        names = [s.name for s in config.species]
        self.layouts = [sensors.input_layout(config, i) for i in range(len(config.species))]
        self.populations: list[Population] = []
        for (blocks, labels), sc in zip(self.layouts, config.species):
            layout = BrainLayout(len(labels), config.brain.hidden, len(sensors.OUTPUTS))
            self.populations.append(Population(sc.name, layout))
        # food[i] = indices of the animal species that species i hunts
        self.food = [[names.index(f) for f in sc.animal_food] for sc in config.species]
        # Gene pools used to re-seed a species that falls below its minimum population.
        self._archive: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._last_immigration: dict[str, int] = {}

        for pop, sc in zip(self.populations, config.species):
            self._spawn_random(pop, sc, sc.initial)

    # ------------------------------------------------------------------ access
    def __getitem__(self, name: str) -> Population:
        for pop in self.populations:
            if pop.name == name:
                return pop
        raise KeyError(name)

    @property
    def species(self) -> list[tuple[Population, SpeciesConfig]]:
        return list(zip(self.populations, self.config.species))

    def input_labels(self, i: int) -> list[str]:
        return self.layouts[i][1]

    # ------------------------------------------------------------------ spawning
    def _random_positions(self, n: int, avoid_barren: bool = False) -> np.ndarray:
        pos = self.rng.random((n, 2)) * self.size
        if avoid_barren:
            bad = self.on_barren(pos)
            while bad.any():  # rejection sampling: barren cells are a minority
                pos[bad] = self.rng.random((int(bad.sum()), 2)) * self.size
                bad = self.on_barren(pos)
        return pos

    def on_barren(self, pos: np.ndarray) -> np.ndarray:
        h, w = self.rock.shape
        ix = np.clip(pos[:, 0].astype(np.int64), 0, w - 1)
        iy = np.clip(pos[:, 1].astype(np.int64), 0, h - 1)
        return self.rock[iy, ix]

    def _spawn_random(self, pop: Population, sc: SpeciesConfig, n: int) -> None:
        genome = pop.layout.random(n, self.rng, self.config.brain.init_std)
        pop.add(
            pos=self._random_positions(n, sc.avoids_barren),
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
        if sc.immigration_cooldown:
            last = self._last_immigration.get(pop.name, -(10**9))
            if self.tick - last < sc.immigration_cooldown:
                return 0
            self._last_immigration[pop.name] = self.tick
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
            pos=self._random_positions(missing, sc.avoids_barren),
            heading=self.rng.uniform(-np.pi, np.pi, missing),
            energy=np.full(missing, sc.initial_energy),
            genome=mutate(pool_genome[idx], self.rng, bc.mutation_rate, bc.mutation_std),
            generation=pool_gen[idx],
            parent=np.full(missing, -1),
        )
        return missing

    def _archive_gene_pool(self) -> None:
        for pop in self.populations:
            if len(pop) >= 2:
                self._archive[pop.name] = (pop.genome.copy(), pop.generation.copy())

    # ------------------------------------------------------------------ senses
    def sense(self) -> None:
        pops = self.populations
        cache: dict[tuple[int, int], sensors.Neighbours] = {}

        def nb(i: int, j: int) -> sensors.Neighbours:
            if (i, j) not in cache:
                cache[(i, j)] = sensors.Neighbours(pops[i].pos, pops[j].pos, self.size, self.torus, same=i == j)
            return cache[(i, j)]

        for i, (pop, sc) in enumerate(self.species):
            blocks, labels = self.layouts[i]
            x = np.empty((len(pop), len(labels)))
            for b in blocks:
                cols = slice(b.start, b.start + b.width)
                if b.kind == "grass":
                    x[:, cols] = sensors.grass_probes(self.grass, pop.pos, pop.heading, sc.probe_distance, self.torus)
                elif b.kind in ("food_nearest", "threat", "self_nearest"):
                    x[:, cols] = sensors.nearest_features(nb(i, b.target), pop.heading, sc.vision)
                elif b.kind in ("food_group", "self_group"):
                    x[:, cols] = sensors.group_features(nb(i, b.target), pop.heading, sc.vision)
                elif b.kind == "energy":
                    x[:, b.start] = pop.energy / sc.max_energy
                elif b.kind == "bias":
                    x[:, b.start] = 1.0
            pop.inputs = x

    # ------------------------------------------------------------------ think + act
    def _think_and_move(self, pop: Population, sc: SpeciesConfig) -> None:
        out, hidden = forward(pop.layout, pop.genome, pop.inputs)
        pop.outputs, pop.hidden = out, hidden
        if len(pop) == 0:
            return
        pop.heading = pop.heading + out[:, 0] * sc.max_turn
        u = (out[:, 1] + 1.0) * 0.5  # throttle in [0, 1]
        pop.speed = u * sc.max_speed
        previous = pop.pos
        pop.pos = pop.pos + pop.speed[:, None] * np.stack([np.cos(pop.heading), np.sin(pop.heading)], axis=1)
        wrap_positions(pop.pos, pop.heading, self.size, self.torus)
        if sc.avoids_barren:
            blocked = self.on_barren(pop.pos) & ~self.on_barren(previous)
            if blocked.any():  # bump into the bank: stay put and turn around
                pop.pos[blocked] = previous[blocked]
                pop.heading[blocked] += np.pi
                pop.speed[blocked] = 0.0
        pop.energy = pop.energy - (sc.base_cost + sc.move_cost * u * u)
        pop.age = pop.age + 1

    # ------------------------------------------------------------------ eating
    def _graze(self, pop: Population, sc: SpeciesConfig, ev: TickEvents) -> None:
        if len(pop) == 0:
            return
        h, w = self.grass.shape
        ix = np.clip(np.floor(pop.pos[:, 0]).astype(np.int64), 0, w - 1)
        iy = np.clip(np.floor(pop.pos[:, 1]).astype(np.int64), 0, h - 1)
        cell = iy * w + ix
        flat = self.grass.ravel()
        demand = np.bincount(cell, minlength=flat.size).astype(np.float64) * sc.bite
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(demand > 0, np.minimum(1.0, flat / demand), 0.0)
        eaten = sc.bite * share[cell]
        np.subtract.at(flat, cell, eaten)
        np.maximum(flat, 0.0, out=flat)
        pop.energy = np.minimum(pop.energy + eaten * sc.grass_energy, sc.max_energy)
        ev.grass_eaten += float(eaten.sum())

    def _hunt(self, i: int, alive: list[np.ndarray], ev: TickEvents) -> None:
        """Hunters of species ``i`` catch the nearest edible animal in reach (updates ``alive``)."""
        pred, sc = self.populations[i], self.config.species[i]
        pred.digest = np.maximum(pred.digest - 1, 0)
        foods = [j for j in self.food[i] if len(self.populations[j])]
        if len(pred) == 0 or not foods:
            return
        # nearest still-alive target over every food species
        best_d = np.full(len(pred), np.inf)
        best_sp = np.full(len(pred), -1)
        best_ix = np.full(len(pred), -1)
        for j in foods:
            nb = sensors.Neighbours(pred.pos, self.populations[j].pos, self.size, self.torus, same=False)
            nb.d2[:, ~alive[j]] = np.inf
            target, dist = nb.nearest()
            closer = dist < best_d
            best_d[closer], best_sp[closer], best_ix[closer] = dist[closer], j, target[closer]
        hunters = np.nonzero((best_d < sc.catch_radius) & (pred.digest == 0))[0]
        if hunters.size == 0:
            return
        # Random order so that ties between hunters are not biased by index.
        hunters = hunters[self.rng.permutation(hunters.size)]
        key = best_sp[hunters] * (1 << 40) + best_ix[hunters]
        _, first = np.unique(key, return_index=True)
        winners = hunters[first]
        for j in np.unique(best_sp[winners]):
            w = winners[best_sp[winners] == j]
            victims = best_ix[w]
            prey = self.populations[j]
            gain = sc.catch_energy + sc.catch_energy_fraction * np.maximum(prey.energy[victims], 0.0)
            pred.energy[w] = np.minimum(pred.energy[w] + gain, sc.max_energy)
            pred.digest[w] = sc.digest_ticks
            pred.catches[w] += 1
            alive[j][victims] = False
            ev.add(prey.name, "eaten", victims.size)
            ev.add(pred.name, "catches", victims.size)

    # ------------------------------------------------------------------ life cycle
    def _cull(self, pop: Population, sc: SpeciesConfig, alive: np.ndarray, ev: TickEvents) -> None:
        starved = pop.energy <= 0
        old = (pop.age >= sc.max_age) & ~starved
        keep = alive & ~starved & ~old
        ev.add(pop.name, "starved", int((starved & alive).sum()))
        ev.add(pop.name, "old_age", int((old & alive).sum()))
        pop.keep(keep)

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
        if sc.avoids_barren:  # never born on a sand bank
            bad = self.on_barren(pos)
            pos[bad] = pop.pos[ready][bad]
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
        ev = TickEvents()
        for pop in self.populations:
            ev.counts[pop.name] = dict.fromkeys(EVENT_KINDS, 0)
        species = self.species
        self.sense()
        for pop, sc in species:
            self._think_and_move(pop, sc)
        for pop, sc in species:
            if sc.grazes:
                self._graze(pop, sc, ev)
        alive = [np.ones(len(pop), dtype=bool) for pop in self.populations]
        for i in range(len(species)):
            if self.food[i]:
                self._hunt(i, alive, ev)
        for (pop, sc), mask in zip(species, alive):
            self._cull(pop, sc, mask, ev)
        for pop, sc in species:
            ev.add(pop.name, "births", self._reproduce(pop, sc))
        for pop, sc in species:
            ev.add(pop.name, "immigrants", self._immigrate(pop, sc))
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
        for pop in self.populations:
            for key, value in pop.state_dict().items():
                data[f"{pop.name}.{key}"] = value
        # state that steers immigration: without it a resumed run drifts from the original
        for name, (genome, generation) in self._archive.items():
            data[f"archive.{name}.genome"] = genome
            data[f"archive.{name}.generation"] = generation
        for name, tick in self._last_immigration.items():
            data[f"last_immigration.{name}"] = np.array(tick)
        return data

    def load_state_dict(self, data) -> None:
        import ast

        self.tick = int(data["tick"])
        self.grass = np.array(data["grass"])
        self.fertility = np.array(data["fertility"])
        self.rock = self.fertility == 0
        self.rng.bit_generator.state = ast.literal_eval(str(data["rng_state"]))
        for pop in self.populations:
            prefix = f"{pop.name}."
            pop.load_state_dict({k[len(prefix) :]: data[k] for k in data if k.startswith(prefix)})
            if f"archive.{pop.name}.genome" in data:
                self._archive[pop.name] = (np.array(data[f"archive.{pop.name}.genome"]), np.array(data[f"archive.{pop.name}.generation"]))
            if f"last_immigration.{pop.name}" in data:
                self._last_immigration[pop.name] = int(data[f"last_immigration.{pop.name}"])
