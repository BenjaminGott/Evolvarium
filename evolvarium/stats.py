"""Time series of the simulation, aggregated every ``log_every`` ticks."""

from __future__ import annotations

import csv
from dataclasses import fields
from pathlib import Path

import numpy as np

from .world import TickEvents, World

EVENT_KEYS = [f.name for f in fields(TickEvents) if f.name != "extra"]

COLUMNS = [
    "tick",
    "prey",
    "predators",
    "grass",
    "prey_gen_mean",
    "prey_gen_max",
    "predator_gen_mean",
    "predator_gen_max",
    "prey_energy_mean",
    "predator_energy_mean",
    "prey_speed_mean",
    "predator_speed_mean",
    *EVENT_KEYS,
]


def _mean(a: np.ndarray) -> float:
    return float(a.mean()) if a.size else 0.0


def _max(a: np.ndarray) -> float:
    return float(a.max()) if a.size else 0.0


class StatsLogger:
    def __init__(self) -> None:
        self.rows: list[dict[str, float]] = []
        self._acc = {k: 0.0 for k in EVENT_KEYS}

    def accumulate(self, ev: TickEvents) -> None:
        for k in EVENT_KEYS:
            self._acc[k] += getattr(ev, k)

    def snapshot(self, world: World) -> dict[str, float]:
        prey, pred = world.prey, world.predators
        row = {
            "tick": world.tick,
            "prey": len(prey),
            "predators": len(pred),
            "grass": float(world.grass[~world.rock].mean()),
            "prey_gen_mean": _mean(prey.generation),
            "prey_gen_max": _max(prey.generation),
            "predator_gen_mean": _mean(pred.generation),
            "predator_gen_max": _max(pred.generation),
            "prey_energy_mean": _mean(prey.energy),
            "predator_energy_mean": _mean(pred.energy),
            "prey_speed_mean": _mean(prey.speed),
            "predator_speed_mean": _mean(pred.speed),
            **self._acc,
        }
        self.rows.append(row)
        self._acc = {k: 0.0 for k in EVENT_KEYS}
        return row

    def as_arrays(self) -> dict[str, np.ndarray]:
        return {c: np.array([r[c] for r in self.rows]) for c in COLUMNS}

    def save_csv(self, path: str | Path) -> None:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=COLUMNS)
            writer.writeheader()
            for row in self.rows:
                writer.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()})


def load_csv(path: str | Path) -> dict[str, np.ndarray]:
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {c: np.array([float(r[c]) for r in rows]) for c in rows[0].keys()}
