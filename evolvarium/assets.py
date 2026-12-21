"""Build every README asset from a finished run: figures, GIFs, video, numbers."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import plots
from .behavior import BehaviourReport, arena
from .config import Config
from .export import frames, side_by_side, write_gif, write_video
from .render import Renderer
from .run import list_checkpoints, load_run_config, load_world
from .sensors import PREDATOR_INPUTS, PREY_INPUTS
from .stats import load_csv
from .world import World


def pick_checkpoint(run_dir: Path, target_generation: float) -> tuple[Path, float]:
    """First checkpoint whose mean rabbit generation reaches the target (else the last one)."""
    best = None
    for path in list_checkpoints(run_dir):
        with np.load(path) as data:
            gen = float(data["prey.generation"].mean()) if data["prey.generation"].size else 0.0
        best = (path, gen)
        if gen >= target_generation:
            break
    if best is None:
        raise FileNotFoundError(f"no checkpoint in {run_dir}")
    return best


# ---------------------------------------------------------------------- numbers
def oscillations(stats: dict[str, np.ndarray], burn_in: float = 0.15) -> dict[str, float]:
    """Dominant period of the rabbit population and how far the foxes lag behind it."""
    t = stats["tick"]
    sel = t >= t[-1] * burn_in
    dt = float(np.median(np.diff(t)))
    prey = stats["prey"][sel].astype(float)
    pred = stats["predators"][sel].astype(float)
    p = prey - prey.mean()
    q = pred - pred.mean()
    n = len(p)
    ac = np.correlate(p, p, mode="full")[n - 1 :] / (p.var() * n)
    # first local maximum after the autocorrelation first goes negative
    neg = np.nonzero(ac < 0)[0]
    period = float("nan")
    if neg.size:
        start = neg[0]
        peak = start + int(np.argmax(ac[start : start + n // 3]))
        period = peak * dt
    max_lag = int(period / dt) if np.isfinite(period) else n // 10
    lags = np.arange(0, max(max_lag, 2))
    cc = np.array([np.dot(p[: n - k], q[k:]) / (n - k) for k in lags]) / (p.std() * q.std())
    lag = float(lags[int(np.argmax(cc))] * dt)
    return {
        "period_ticks": period,
        "period_autocorrelation": float(ac[int(period / dt)]) if np.isfinite(period) else float("nan"),
        "fox_lag_ticks": lag,
        "fox_lag_correlation": float(cc.max()),
        "prey_min": float(prey.min()),
        "prey_max": float(prey.max()),
        "prey_mean": float(prey.mean()),
        "predator_min": float(pred.min()),
        "predator_max": float(pred.max()),
        "predator_mean": float(pred.mean()),
    }


def _mean_reports(reports: list[BehaviourReport]) -> dict[str, float]:
    keys = reports[0].as_dict().keys()
    out = {}
    for k in keys:
        values = np.array([r.as_dict()[k] for r in reports], dtype=float)
        out[k] = float(values[np.isfinite(values)].mean()) if np.isfinite(values).any() else float("nan")
    return out


def evaluate(config: Config, prey_pool: np.ndarray, fox_pool: np.ndarray, seeds, ticks: int) -> dict[str, dict]:
    """Four match-ups on identical maps: random/evolved rabbits x random/evolved foxes."""
    out = {}
    for name, p, f in (
        ("gen1", None, None),
        ("evolved", prey_pool, fox_pool),
        ("evolved_prey_vs_gen1_foxes", prey_pool, None),
        ("gen1_prey_vs_evolved_foxes", None, fox_pool),
    ):
        out[name] = _mean_reports([arena(config, p, f, seed=s, ticks=ticks) for s in seeds])
        print(f"  arène {name}: {', '.join(f'{k}={v:.3g}' for k, v in out[name].items())}", flush=True)
    return out


# ---------------------------------------------------------------------- visuals
def _populated_world(config: Config, seed: int, prey_pool, fox_pool, prey_gen=None, fox_gen=None) -> World:
    world = World(replace(config, seed=seed))
    rng = np.random.default_rng(seed + 1)
    for pop, pool, gens in ((world.prey, prey_pool, prey_gen), (world.predators, fox_pool, fox_gen)):
        if pool is not None:
            idx = rng.integers(0, len(pool), len(pop))
            pop.genome = pool[idx].copy()
            if gens is not None:
                pop.generation = gens[idx].copy()
    return world


def hero_gif(world: World, path: Path, scale: int, n_frames: int = 120, steps: int = 3, fps: int = 15) -> None:
    renderer = Renderer(world, scale, panel=False)
    write_gif(frames(renderer, n_frames, steps), path, fps=fps)


def before_after_gif(
    config: Config,
    prey_pool,
    fox_pool,
    prey_gen,
    fox_gen,
    gen_label: str,
    path: Path,
    scale: int = 5,
    n_frames: int = 120,
    crop: tuple[int, int, int, int] = (0, 0, 88, 56),
) -> None:
    """Same map, same starting positions: random brains (left) vs evolved brains (right)."""
    seed = 2024
    left = _populated_world(config, seed, None, None)
    right = _populated_world(config, seed, prey_pool, fox_pool, prey_gen, fox_gen)
    rl, rr = Renderer(left, scale, panel=False), Renderer(right, scale, panel=False)
    rl.title, rr.title = "Génération 1", gen_label
    rl.compact = rr.compact = True

    def gen():
        for _ in range(n_frames):
            for _ in range(3):
                left.step()
                right.step()
            yield side_by_side(rl.frame(crop), rr.frame(crop))

    write_gif(gen(), path, fps=15)


def film(config: Config, checkpoint: Path, stats: dict[str, np.ndarray], gen_label: str, path: Path, fps: int = 30) -> None:
    """Part 1: generation 1 (random brains). Part 2: the evolved ecosystem with live population panel."""
    scale = config.render.scale

    def part1():
        world = World(config)
        r = Renderer(world, scale)
        r.window = 2_000
        r.caption = "Génération 1 · cerveaux aléatoires"
        r.record()
        yield from frames(r, 12 * fps, 2, record_every=2)

    def part2():
        world = load_world(checkpoint, config)
        r = Renderer(world, scale)
        r.caption = f"{gen_label} · après {world.tick:,} ticks d'évolution".replace(",", " ")
        sel = (stats["tick"] > world.tick - r.window) & (stats["tick"] <= world.tick)
        for t, a, b in zip(stats["tick"][sel], stats["prey"][sel], stats["predators"][sel]):
            r.record(int(t), int(a), int(b))
        # Show more time at the end so a full boom-and-bust cycle fits.
        yield from frames(r, 20 * fps, 3, record_every=3)
        yield from frames(r, 16 * fps, 12, record_every=6)

    def all_frames():
        yield from part1()
        yield from part2()

    write_video(all_frames(), path, fps=fps)


# ---------------------------------------------------------------------- pipeline
def build_assets(
    run_dir: str | Path,
    out_dir: str | Path = "assets",
    target_generation: float = 500,
    eval_seeds=(1, 2, 3),
    eval_ticks: int = 1500,
    gifs: bool = True,
    video: bool = True,
) -> dict:
    run_dir, out = Path(run_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = load_run_config(run_dir)
    stats = load_csv(run_dir / "stats.csv")
    ckpt, gen = pick_checkpoint(run_dir, target_generation)
    gen_label = f"Génération {gen:.0f}"
    print(f"checkpoint retenu: {ckpt.name} (génération moyenne des lapins {gen:.1f})", flush=True)

    with np.load(ckpt) as data:
        state = {k: data[k] for k in data.files}
    prey_pool, fox_pool = state["prey.genome"], state["predators.genome"]
    prey_gen, fox_gen = state["prey.generation"], state["predators.generation"]

    print("figures...", flush=True)
    t_end = stats["tick"][-1]
    plots.populations(stats, out / "populations.png")
    window = min(30_000, int(t_end * 0.4))
    plots.cycles(stats, out / "cycles.png", start=int(t_end - window), length=window)
    plots.phase(stats, out / "phase.png", start=int(t_end * 0.15))
    plots.generations(stats, out / "generations.png")

    world = load_world(ckpt, config)
    fox_champ = int(np.lexsort((world.predators.children, world.predators.catches))[-1])
    prey_champ = int(np.lexsort((world.prey.age, world.prey.children))[-1])
    champions = {
        "fox": {
            "uid": int(world.predators.uid[fox_champ]),
            "generation": int(world.predators.generation[fox_champ]),
            "catches": int(world.predators.catches[fox_champ]),
            "children": int(world.predators.children[fox_champ]),
        },
        "rabbit": {
            "uid": int(world.prey.uid[prey_champ]),
            "generation": int(world.prey.generation[prey_champ]),
            "children": int(world.prey.children[prey_champ]),
            "age": int(world.prey.age[prey_champ]),
        },
    }
    plots.brains(
        [
            (
                world.prey.layout,
                world.prey.genome[prey_champ],
                PREY_INPUTS,
                f"Lapin champion · gén. {champions['rabbit']['generation']} · {champions['rabbit']['children']} petits",
            ),
            (
                world.predators.layout,
                world.predators.genome[fox_champ],
                PREDATOR_INPUTS,
                f"Renard champion · gén. {champions['fox']['generation']} · {champions['fox']['catches']} proies",
            ),
        ],
        out / "brains.png",
    )

    print("mesures de comportement...", flush=True)
    osc = oscillations(stats)
    arenas = evaluate(config, prey_pool, fox_pool, eval_seeds, eval_ticks)
    g1, ev = arenas["gen1"], arenas["evolved"]
    plots.before_after(
        [
            ("survie des lapins\n(1 500 ticks)", g1["prey_survivors"], ev["prey_survivors"], "{:.0%}"),
            ("fuite: cos(cap, opposé au renard)", g1["flee_alignment"], ev["flee_alignment"], "{:+.2f}"),
            ("vitesse lapin si renard en vue", g1["prey_speed_threat"], ev["prey_speed_threat"], "{:.0%}"),
            ("lapins vers l'herbe la plus verte", g1["grass_alignment"], ev["grass_alignment"], "{:.0%}"),
            ("chasse: cos(cap, vers le lapin)", g1["chase_alignment"], ev["chase_alignment"], "{:+.2f}"),
            (
                "proies par renard / 1000 ticks\n(face à des lapins gén. 1)",
                g1["catches_per_fox_per_1000"],
                arenas["gen1_prey_vs_evolved_foxes"]["catches_per_fox_per_1000"],
                "{:.1f}",
            ),
            ("agrégation (Clark-Evans, <1 = groupé)", g1["clark_evans_prey"], ev["clark_evans_prey"], "{:.2f}"),
        ],
        out / "before_after.png",
    )

    totals = {
        k: float(stats[k].sum())
        for k in (
            "prey_births",
            "predator_births",
            "prey_eaten",
            "prey_starved",
            "prey_old_age",
            "predator_starved",
            "predator_old_age",
            "prey_immigrants",
            "predator_immigrants",
        )
    }
    metrics = {
        "run": {
            "ticks": int(t_end),
            "seed": config.seed,
            "checkpoint": ckpt.name,
            "prey_generation_mean": gen,
            "predator_generation_mean": float(fox_gen.mean()) if fox_gen.size else 0.0,
            "prey_generation_max_final": float(stats["prey_gen_max"][-1]),
            "predator_generation_max_final": float(stats["predator_gen_max"][-1]),
        },
        "totals": totals,
        "oscillations": osc,
        "arenas": arenas,
        "champions": champions,
    }
    with open(out / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)

    if gifs:
        print("GIFs...", flush=True)
        hero_gif(load_world(ckpt, config), out / "hero.gif", config.render.gif_scale)
        before_after_gif(config, prey_pool, fox_pool, prey_gen, fox_gen, gen_label, out / "avant_apres.gif")
    if video:
        print("vidéo...", flush=True)
        film(config, ckpt, stats, gen_label, out / "evolvarium.mp4", fps=config.render.fps)
    print(f"terminé -> {out}", flush=True)
    return metrics
