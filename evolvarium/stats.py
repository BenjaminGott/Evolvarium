"""Time series of the simulation, aggregated every ``log_every`` ticks.

Columns are ``tick``, ``grass`` and, for every species ``s``: ``s`` (head
count), ``s_gen_mean``, ``s_gen_max``, ``s_energy_mean``, ``s_speed_mean`` and
the event counts ``s_births``, ``s_starved``, ``s_old_age``, ``s_eaten``,
``s_immigrants``, ``s_catches`` summed since the previous row.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .world import EVENT_KINDS, TickEvents, World


def _mean(a: np.ndarray) -> float:
    return float(a.mean()) if a.size else 0.0


def _max(a: np.ndarray) -> float:
    return float(a.max()) if a.size else 0.0


def columns(names: list[str]) -> list[str]:
    cols = ["tick", "grass"]
    for s in names:
        cols += [s, f"{s}_gen_mean", f"{s}_gen_max", f"{s}_energy_mean", f"{s}_speed_mean"]
        cols += [f"{s}_{k}" for k in EVENT_KINDS]
    return cols


class StatsLogger:
    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.columns = columns(names)
        self.rows: list[dict[str, float]] = []
        self._acc = self._zero()

    def _zero(self) -> dict[str, float]:
        return {f"{s}_{k}": 0.0 for s in self.names for k in EVENT_KINDS}

    def accumulate(self, ev: TickEvents) -> None:
        for s in self.names:
            for k in EVENT_KINDS:
                self._acc[f"{s}_{k}"] += ev.get(s, k)

    def snapshot(self, world: World) -> dict[str, float]:
        row: dict[str, float] = {"tick": world.tick, "grass": float(world.grass[~world.rock].mean())}
        for pop in world.populations:
            s = pop.name
            row[s] = len(pop)
            row[f"{s}_gen_mean"] = _mean(pop.generation)
            row[f"{s}_gen_max"] = _max(pop.generation)
            row[f"{s}_energy_mean"] = _mean(pop.energy)
            row[f"{s}_speed_mean"] = _mean(pop.speed)
        row.update(self._acc)
        self.rows.append(row)
        self._acc = self._zero()
        return row

    def save_csv(self, path: str | Path) -> None:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=self.columns)
            writer.writeheader()
            for row in self.rows:
                writer.writerow({k: (round(row[k], 5) if isinstance(row[k], float) else row[k]) for k in self.columns})


def load_csv(path: str | Path) -> dict[str, np.ndarray]:
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {c: np.array([float(r[c]) for r in rows]) for c in rows[0].keys()}
