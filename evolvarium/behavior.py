"""Measure emergent behaviours with numbers instead of adjectives.

All indices are computed from what each animal *perceived* (its sensor inputs)
and what it *did* (its brain outputs) on the same tick, so they describe the
policy itself and not side effects of the map.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

from .config import Config
from .geometry import pairwise_delta
from .population import Population
from .world import World


@dataclass
class BehaviourReport:
    ticks: int
    prey_eaten_fraction: float  # share of the starting rabbits eaten by foxes
    catches_per_fox_per_1000: float
    flee_alignment: float  # mean cos(heading after turn, away from nearest fox); random ~ 0
    prey_speed_threat: float  # throttle in [0,1] when a fox is visible
    prey_speed_calm: float  # throttle in [0,1] otherwise
    chase_alignment: float  # mean cos(heading after turn, toward nearest rabbit); random ~ 0
    fox_speed_hunting: float
    fox_speed_idle: float
    clark_evans_prey: float  # nearest-neighbour index: 1 = random, < 1 = clustered
    surround_index: float  # 1 - |mean direction of foxes around a rabbit|; higher = more encircled
    grass_alignment: float  # rabbits: share of turns toward the greener side

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def _turn_alignment(pop: Population, offset: int, sign: float, max_turn: float) -> tuple[np.ndarray, np.ndarray]:
    """cos of the angle between the new heading and a target, for animals that see the target."""
    prox = pop.inputs[:, offset]
    seen = prox > 0
    bearing = np.arctan2(pop.inputs[seen, offset + 1], pop.inputs[seen, offset + 2])
    turn = pop.outputs[seen, 0] * max_turn
    return sign * np.cos(bearing - turn), seen


def _clark_evans(pos: np.ndarray, size: np.ndarray, torus: bool) -> float:
    n = len(pos)
    if n < 3:
        return float("nan")
    dx, dy = pairwise_delta(pos, pos, size, torus)
    d2 = dx * dx + dy * dy
    np.fill_diagonal(d2, np.inf)
    observed = np.sqrt(d2.min(axis=1)).mean()
    expected = 0.5 / np.sqrt(n / (size[0] * size[1]))
    return float(observed / expected)


def _surround(world: World, radius: float = 8.0) -> list[float]:
    prey, pred = world.prey, world.predators
    if len(prey) == 0 or len(pred) < 2:
        return []
    dx, dy = pairwise_delta(prey.pos, pred.pos, world.size, world.torus)
    near = dx * dx + dy * dy < radius * radius
    rows = np.nonzero(near.sum(axis=1) >= 2)[0]
    out = []
    for i in rows:
        ang = np.arctan2(dy[i, near[i]], dx[i, near[i]])
        out.append(1.0 - float(np.hypot(np.cos(ang).mean(), np.sin(ang).mean())))
    return out


def measure(world: World, ticks: int) -> BehaviourReport:
    """Run ``world`` for ``ticks`` ticks and measure behaviour along the way."""
    cfg = world.config
    flee, chase, grass_turn = [], [], []
    speed_threat, speed_calm, speed_hunt, speed_idle = [], [], [], []
    ce, surround = [], []
    catches = 0
    fox_ticks = 0
    n0 = len(world.prey)
    for t in range(ticks):
        ev = world.step()  # inputs/outputs now hold what was sensed and decided this tick
        catches += ev.prey_eaten
        fox_ticks += len(world.predators)
        prey, pred = world.prey, world.predators
        # Rows of inputs/outputs were compacted together with the population, so they line up.
        if len(prey):
            a, seen = _turn_alignment(prey, 4, -1.0, cfg.prey.max_turn)
            flee.append(a)
            throttle = (prey.outputs[:, 1] + 1) / 2
            speed_threat.append(throttle[seen])
            speed_calm.append(throttle[~seen])
            left, right = prey.inputs[:, 1], prey.inputs[:, 3]
            differs = np.abs(left - right) > 0.05
            turned = prey.outputs[differs, 0]  # >0 turns toward +angle = "right" probe side
            greener_right = right[differs] > left[differs]
            grass_turn.append(np.where(greener_right, turned > 0, turned < 0).astype(float))
        if len(pred):
            a, seen = _turn_alignment(pred, 0, 1.0, cfg.predator.max_turn)
            chase.append(a)
            throttle = (pred.outputs[:, 1] + 1) / 2
            speed_hunt.append(throttle[seen])
            speed_idle.append(throttle[~seen])
        if t % 10 == 0:
            ce.append(_clark_evans(prey.pos, world.size, world.torus))
            surround.extend(_surround(world))

    def cat(xs):
        xs = [x for x in xs if np.size(x)]
        return float(np.concatenate(xs).mean()) if xs else float("nan")

    return BehaviourReport(
        ticks=ticks,
        prey_eaten_fraction=catches / max(n0, 1),
        catches_per_fox_per_1000=1000.0 * catches / max(fox_ticks, 1),
        flee_alignment=cat(flee),
        prey_speed_threat=cat(speed_threat),
        prey_speed_calm=cat(speed_calm),
        chase_alignment=cat(chase),
        fox_speed_hunting=cat(speed_hunt),
        fox_speed_idle=cat(speed_idle),
        clark_evans_prey=float(np.nanmean(ce)) if ce else float("nan"),
        surround_index=float(np.mean(surround)) if surround else float("nan"),
        grass_alignment=cat(grass_turn),
    )


def arena(
    config: Config,
    prey_pool: np.ndarray | None,
    predator_pool: np.ndarray | None,
    seed: int,
    ticks: int = 600,
    n_prey: int = 300,
    n_pred: int = 30,
) -> BehaviourReport:
    """A fresh world (same map for a given seed) populated from gene pools.

    ``None`` means random brains (what generation 1 looks like). Reproduction and
    immigration are switched off so the measurement only reflects the policies.
    Keep ``ticks`` below the rabbits' ``max_age`` so nobody dies of old age.
    """
    cfg = replace(
        config,
        seed=seed,
        prey=replace(config.prey, initial=n_prey, min_population=0, reproduce_threshold=float("inf")),
        predator=replace(config.predator, initial=n_pred, min_population=0, reproduce_threshold=float("inf")),
    )
    world = World(cfg)
    rng = np.random.default_rng(seed + 1)
    for pop, pool in ((world.prey, prey_pool), (world.predators, predator_pool)):
        if pool is not None and len(pool):
            pop.genome = pool[rng.integers(0, len(pool), len(pop))].copy()
    return measure(world, ticks)
