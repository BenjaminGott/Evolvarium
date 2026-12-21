"""Headless runs, checkpoints and reloading."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import yaml

from .config import Config, from_dict
from .sensors import RESOURCE_NAMES
from .stats import StatsLogger, load_csv
from .world import World


def save_checkpoint(world: World, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **world.state_dict())


def load_world(checkpoint: str | Path, config: Config) -> World:
    world = World(config)
    with np.load(checkpoint, allow_pickle=False) as data:
        world.load_state_dict({k: data[k] for k in data.files})
    return world


def list_checkpoints(run_dir: str | Path) -> list[Path]:
    return sorted(Path(run_dir, "checkpoints").glob("tick_*.npz"))


def load_run_config(run_dir: str | Path) -> Config:
    with open(Path(run_dir, "config.yaml"), encoding="utf-8") as fh:
        return from_dict(yaml.safe_load(fh))


def run_headless(
    config: Config,
    out_dir: str | Path,
    ticks: int | None = None,
    progress_every: int = 5_000,
    resume: bool = False,
) -> StatsLogger:
    """Run without graphics; write ``config.yaml``, ``stats.csv`` and checkpoints to ``out_dir``.

    With ``resume=True`` the run continues from the last checkpoint in ``out_dir``
    for ``ticks`` more ticks.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(config.to_dict(), fh, sort_keys=False, allow_unicode=True)

    ticks = config.run.ticks if ticks is None else ticks
    log = StatsLogger([sc.name for sc in config.species])
    checkpoints = list_checkpoints(out) if resume else []
    if checkpoints:
        world = load_world(checkpoints[-1], config)
        previous = load_csv(out / "stats.csv")
        keep = previous["tick"] <= world.tick
        log.rows = [{k: v[i].item() for k, v in previous.items()} for i in np.nonzero(keep)[0]]
        print(f"Reprise depuis {checkpoints[-1].name}", flush=True)
    else:
        world = World(config)
        log.snapshot(world)
        save_checkpoint(world, out / "checkpoints" / "tick_0000000.npz")
    start = time.time()
    first_tick = world.tick
    for _ in range(ticks):
        log.accumulate(world.step())
        t = world.tick
        if t % config.run.log_every == 0:
            row = log.snapshot(world)
            if progress_every and t % progress_every == 0:
                elapsed = time.time() - start
                parts = " | ".join(
                    f"{sc.label} {int(row[sc.name]):>4d} (gén. {row[sc.name + '_gen_mean']:6.1f})"
                    for sc in config.species
                )
                speed = (t - first_tick) / max(elapsed, 1e-9)
                resource = RESOURCE_NAMES.get(config.world.palette, "herbe")
                print(f"tick {t:>7d} | {parts} | {resource} {row['grass']:.2f} | {speed:6.0f} ticks/s", flush=True)
        if t % config.run.checkpoint_every == 0:
            save_checkpoint(world, out / "checkpoints" / f"tick_{t:07d}.npz")
            log.save_csv(out / "stats.csv")
    log.save_csv(out / "stats.csv")
    if world.tick % config.run.checkpoint_every:
        save_checkpoint(world, out / "checkpoints" / f"tick_{world.tick:07d}.npz")
    return log
