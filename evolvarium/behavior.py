"""Measure emergent behaviours with numbers instead of adjectives.

All indices are computed from what each animal *perceived* (its sensor inputs)
and what it *did* (its brain outputs) on the same tick, so they describe the
policy itself and not side effects of the map. Works for any food web.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .config import Config
from .geometry import pairwise_delta
from .population import Population
from .world import World

# Per-species metrics (NaN when they do not apply to that species):
METRICS = (
    "eaten_fraction",  # share of the starting individuals eaten
    "catches_per_1000",  # catches per hunter per 1000 ticks
    "flee_alignment",  # mean cos(new heading, away from the nearest visible hunter); random ~ 0
    "chase_alignment",  # mean cos(new heading, toward the nearest visible prey); random ~ 0
    "speed_threat",  # throttle in [0, 1] when a hunter is visible
    "speed_calm",  # throttle when no hunter is visible
    "speed_hunting",  # throttle when a prey is visible
    "speed_idle",  # throttle when no prey is visible
    "grass_alignment",  # grazers: share of turns toward the greener side
    "clark_evans",  # nearest-neighbour index: 1 = random, < 1 = clustered
    "refuge_threat",  # share standing on barren cells (a refuge if hunters cannot enter) when a hunter is visible
    "refuge_calm",  # same share when no hunter is visible
)


def _block(world: World, i: int, kind: str):
    for b in world.layouts[i][0]:
        if b.kind == kind:
            return b
    return None


def _turn_alignment(pop: Population, start: int, sign: float, max_turn: float) -> tuple[np.ndarray, np.ndarray]:
    """cos of the angle between the new heading and a target, for animals that see the target."""
    seen = pop.inputs[:, start] > 0
    bearing = np.arctan2(pop.inputs[seen, start + 1], pop.inputs[seen, start + 2])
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


def measure(world: World, ticks: int) -> dict[str, dict[str, float]]:
    """Run ``world`` for ``ticks`` ticks and measure every species' behaviour."""
    names = [p.name for p in world.populations]
    samples = {s: {m: [] for m in METRICS} for s in names}
    n0 = {p.name: max(len(p), 1) for p in world.populations}
    eaten = dict.fromkeys(names, 0)
    catches = dict.fromkeys(names, 0)
    hunter_ticks = dict.fromkeys(names, 0)
    for t in range(ticks):
        ev = world.step()  # inputs/outputs now hold what was sensed and decided this tick
        for i, (pop, sc) in enumerate(world.species):
            s = pop.name
            eaten[s] += ev.get(s, "eaten")
            catches[s] += ev.get(s, "catches")
            hunter_ticks[s] += len(pop)
            if len(pop) == 0:
                continue
            out = samples[s]
            throttle = (pop.outputs[:, 1] + 1) / 2
            threat = _block(world, i, "threat")
            if threat is not None:
                a, seen = _turn_alignment(pop, threat.start, -1.0, sc.max_turn)
                out["flee_alignment"].append(a)
                out["speed_threat"].append(throttle[seen])
                out["speed_calm"].append(throttle[~seen])
                on_barren = world.on_barren(pop.pos).astype(float)
                out["refuge_threat"].append(on_barren[seen])
                out["refuge_calm"].append(on_barren[~seen])
            food = _block(world, i, "food_nearest")
            if food is not None:
                a, seen = _turn_alignment(pop, food.start, 1.0, sc.max_turn)
                out["chase_alignment"].append(a)
                out["speed_hunting"].append(throttle[seen])
                out["speed_idle"].append(throttle[~seen])
            grass = _block(world, i, "grass")
            if grass is not None:
                left, right = pop.inputs[:, grass.start + 1], pop.inputs[:, grass.start + 3]
                differs = np.abs(left - right) > 0.05
                turned = pop.outputs[differs, 0]  # > 0 turns toward the "right" probe
                greener_right = right[differs] > left[differs]
                out["grass_alignment"].append(np.where(greener_right, turned > 0, turned < 0).astype(float))
            if t % 10 == 0:
                out["clark_evans"].append(np.array([_clark_evans(pop.pos, world.size, world.torus)]))

    report: dict[str, dict[str, float]] = {}
    for pop, sc in world.species:
        s = pop.name
        r = {}
        for m in METRICS:
            xs = [x for x in samples[s][m] if np.size(x)]
            vals = np.concatenate(xs) if xs else np.array([])
            vals = vals[np.isfinite(vals)]
            r[m] = float(vals.mean()) if vals.size else float("nan")
        hunted = any(s in other.animal_food for other in world.config.species)
        r["eaten_fraction"] = eaten[s] / n0[s] if hunted else float("nan")
        r["catches_per_1000"] = 1000.0 * catches[s] / max(hunter_ticks[s], 1) if sc.animal_food else float("nan")
        report[s] = r
    return report


def arena(
    config: Config,
    pools: dict[str, np.ndarray | None],
    seed: int,
    ticks: int = 600,
    sizes: dict[str, int] | None = None,
) -> dict[str, dict[str, float]]:
    """A fresh world (same map for a given seed) populated from gene pools.

    ``pools[name] = None`` (or a missing name) means random brains, i.e. what
    generation 1 looks like. Reproduction and immigration are switched off so
    the measurement only reflects the policies. Keep ``ticks`` below every
    species' ``max_age`` so nobody dies of old age.
    """
    sizes = sizes or {}
    species = [
        replace(sc, initial=sizes.get(sc.name, sc.initial), min_population=0, reproduce_threshold=float("inf"))
        for sc in config.species
    ]
    world = World(replace(config, seed=seed, species=species))
    rng = np.random.default_rng(seed + 1)
    for pop in world.populations:
        pool = pools.get(pop.name)
        if pool is not None and len(pool):
            pop.genome = pool[rng.integers(0, len(pool), len(pop))].copy()
    return measure(world, ticks)
