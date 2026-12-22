"""Build every README asset from a finished run: figures, GIFs, video, numbers.

Works for any food web: the first species is the reference for "generation N",
the last one is the apex predator used to pick the liveliest moments.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import plots
from .behavior import arena
from .config import Config
from .export import frames, side_by_side, write_gif, write_video
from .render import Renderer
from .run import list_checkpoints, load_run_config, load_world
from .stats import load_csv
from .world import World


def _gen_mean(data, name: str) -> float:
    g = data[f"{name}.generation"]
    return float(g.mean()) if g.size else 0.0


def liveliest_checkpoint(run_dir: Path, config: Config, min_generation: float) -> Path | None:
    """Among checkpoints past ``min_generation``, the one with the most apex predators (best hero shot)."""
    ref, apex = config.species[0].name, config.species[-1].name
    best, best_n = None, -1
    for path in list_checkpoints(run_dir):
        with np.load(path) as data:
            gen = _gen_mean(data, ref)
            n = int(data[f"{apex}.generation"].size)
        if gen >= min_generation and n > best_n:
            best, best_n = path, n
    return best


def liveliest_start(
    run_dir: Path, config: Config, stats: dict[str, np.ndarray], min_generation: float, window: int = 300, worst: bool = True
) -> tuple[Path, int] | None:
    """Best moment to film: the window of ``window`` ticks, past ``min_generation``, where every
    species stays most present. Score = sum over species of log(1 + count), taken at the window's
    lowest point (``worst``, for a short GIF) or averaged over it (for a long film).
    Returns the checkpoint just before it and the tick to fast-forward to."""
    t = stats["tick"]
    if len(t) < 2:
        return None
    w = max(1, int(window / (t[1] - t[0])))
    if len(t) <= w:
        return None
    views = [np.lib.stride_tricks.sliding_window_view(np.log1p(stats[sc.name]), w) for sc in config.species]
    score = sum(v.min(axis=1) if worst else v.mean(axis=1) for v in views)
    score = np.where(stats[f"{config.species[0].name}_gen_mean"][: len(score)] >= min_generation, score, -np.inf)
    if not np.isfinite(score.max()):
        return None
    start = int(t[int(score.argmax())])
    before = [p for p in list_checkpoints(run_dir) if int(p.stem.split("_")[1]) <= start]
    return (before[-1], start) if before else None


def pick_checkpoint(run_dir: Path, config: Config, target_generation: float) -> tuple[Path, float]:
    """First checkpoint whose mean generation of the first species reaches the target (else the last one)."""
    ref = config.species[0].name
    best = None
    for path in list_checkpoints(run_dir):
        with np.load(path) as data:
            gen = _gen_mean(data, ref)
        best = (path, gen)
        if gen >= target_generation:
            break
    if best is None:
        raise FileNotFoundError(f"no checkpoint in {run_dir}")
    return best


# ---------------------------------------------------------------------- numbers
def _high_pass(x: np.ndarray, window: int) -> np.ndarray:
    """Remove slow trends (moving average over ``window`` samples)."""
    if window <= 1 or len(x) <= window:
        return x - x.mean()
    k = np.ones(window) / window
    trend = np.convolve(np.pad(x, (window // 2, window - 1 - window // 2), mode="edge"), k, mode="valid")
    return x - trend


def oscillations(
    stats: dict[str, np.ndarray],
    prey: str = "rabbit",
    hunter: str = "fox",
    burn_in: float = 0.15,
    trend_ticks: int = 3000,
) -> dict[str, float]:
    """Dominant period of the ``prey`` population and how far the ``hunter`` lags behind it.

    Both series are high-passed (``trend_ticks`` moving average removed) so slow
    waves do not hide the fast predator / prey coupling.
    """
    t = stats["tick"]
    sel = t >= t[-1] * burn_in
    dt = float(np.median(np.diff(t)))
    a = stats[prey][sel].astype(float)
    b = stats[hunter][sel].astype(float)
    w = max(1, int(trend_ticks / dt))
    p = _high_pass(a, w)
    q = _high_pass(b, w)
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
    cc = np.array([np.corrcoef(p[: n - k], q[k:])[0, 1] for k in lags])
    lag = float(lags[int(np.nanargmax(cc))] * dt)
    return {
        "period_ticks": period,
        "period_autocorrelation": float(ac[int(period / dt)]) if np.isfinite(period) else float("nan"),
        "lag_ticks": lag,
        "lag_correlation": float(np.nanmax(cc)),
    }


def ranges(stats: dict[str, np.ndarray], config: Config, burn_in: float = 0.15) -> dict[str, dict[str, float]]:
    t = stats["tick"]
    sel = t >= t[-1] * burn_in
    out = {}
    for sc in config.species:
        x = stats[sc.name][sel]
        floor = sc.min_population
        out[sc.name] = {
            "min": float(x.min()),
            "mean": float(x.mean()),
            "max": float(x.max()),
            "near_floor_share": float((x <= floor + 2).mean()) if floor else 0.0,
        }
    return out


def busiest_window(stats: dict[str, np.ndarray], key: str, length: int, burn_in: float = 0.15) -> int:
    """Start tick of the ``length``-tick window (after burn-in) where ``key`` is highest on average."""
    t = stats["tick"]
    dt = float(np.median(np.diff(t)))
    series = stats[key].astype(float)
    w = max(1, min(int(length / dt), len(series) // 2))
    csum = np.concatenate([[0.0], np.cumsum(series)])
    means = (csum[w:] - csum[:-w]) / w
    first = min(int(np.searchsorted(t, t[-1] * burn_in)), len(means) - 1)
    i = first + int(np.argmax(means[first:]))
    return int(t[i])


def _mean_reports(reports: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for s in reports[0]:
        out[s] = {}
        for m in reports[0][s]:
            v = np.array([r[s][m] for r in reports], dtype=float)
            out[s][m] = float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else float("nan")
    return out


def arena_sizes(config: Config) -> dict[str, int]:
    return {sc.name: sc.arena_size or sc.initial for sc in config.species}


def evaluate(config: Config, pools: dict[str, np.ndarray], seeds, ticks: int) -> dict[str, dict]:
    """Match-ups on identical maps: everyone random (gen1), everyone evolved, and each species evolved alone."""
    sizes = arena_sizes(config)
    setups = {"gen1": {}, "evolved": dict(pools)}
    for sc in config.species:
        setups[f"only_{sc.name}"] = {sc.name: pools[sc.name]}
    out = {}
    for name, p in setups.items():
        out[name] = _mean_reports([arena(config, p, seed=s, ticks=ticks, sizes=sizes) for s in seeds])
        print(f"  arène {name}: " + "; ".join(f"{s}: eaten={v['eaten_fraction']:.2f} catch={v['catches_per_1000']:.1f}" for s, v in out[name].items()), flush=True)
    return out


def before_after_rows(config: Config, arenas: dict, ticks: int) -> list[tuple[str, float, float, str]]:
    """Rows for the dot plot: (label, generation 1, evolved, format)."""
    g1, ev = arenas["gen1"], arenas["evolved"]
    rows = []
    for sc in config.species:
        s, lab = sc.name, sc.label
        alone = arenas[f"only_{s}"][s]
        e = "e" if sc.feminine else ""
        hunters = [o.label for o in config.species if s in o.animal_food]
        if hunters:
            rows.append(
                (f"{lab} mangé{e}s en {ticks} ticks\n(face à des {' et '.join(hunters)} gén. 1)", g1[s]["eaten_fraction"], alone["eaten_fraction"], "{:.0%}")
            )
            rows.append((f"{lab}: fuite, cos(cap, opposé)", g1[s]["flee_alignment"], ev[s]["flee_alignment"], "{:+.2f}"))
            if not sc.avoids_barren and any(o.avoids_barren for o in config.species if s in o.animal_food):
                rows.append(
                    (f"{lab} réfugié{e}s sur un banc\nquand un prédateur est en vue", g1[s]["refuge_threat"], ev[s]["refuge_threat"], "{:.0%}")
                )
        if sc.grazes:
            rows.append((f"{lab} vers la nourriture la plus dense", g1[s]["grass_alignment"], ev[s]["grass_alignment"], "{:.0%}"))
        if sc.animal_food:
            foods = " et ".join(config.species_by_name(f).label for f in sc.animal_food)
            rows.append((f"{lab}: chasse, cos(cap, vers la proie)", g1[s]["chase_alignment"], ev[s]["chase_alignment"], "{:+.2f}"))
            rows.append(
                (f"proies par {lab[:-1] if lab.endswith('s') else lab} / 1000 ticks\n(face à des {foods} gén. 1)", g1[s]["catches_per_1000"], alone["catches_per_1000"], "{:.1f}")
            )
            rows.append((f"vitesse des {lab} sans proie en vue", g1[s]["speed_idle"], ev[s]["speed_idle"], "{:.0%}"))
    return [r for r in rows if np.isfinite(r[1]) and np.isfinite(r[2])]


# ---------------------------------------------------------------------- visuals
def _populated_world(config: Config, seed: int, pools: dict, gens: dict | None = None) -> World:
    world = World(replace(config, seed=seed))
    rng = np.random.default_rng(seed + 1)
    for pop in world.populations:
        pool = pools.get(pop.name)
        if pool is not None and len(pool):
            idx = rng.integers(0, len(pool), len(pop))
            pop.genome = pool[idx].copy()
            if gens is not None:
                pop.generation = gens[pop.name][idx].copy()
    return world


def hero_gif(world: World, path: Path, scale: int, n_frames: int = 100, steps: int = 3, fps: int = 15) -> None:
    renderer = Renderer(world, scale, panel=False)
    write_gif(frames(renderer, n_frames, steps), path, fps=fps)


def before_after_gif(
    config: Config,
    pools: dict,
    gens: dict,
    gen_label: str,
    path: Path,
    scale: int = 5,
    n_frames: int = 90,
    crop: tuple[int, int, int, int] = (0, 0, 88, 56),
) -> None:
    """Same map, same starting positions: random brains (left) vs evolved brains (right)."""
    seed = 2024
    left = _populated_world(config, seed, {})
    right = _populated_world(config, seed, pools, gens)
    rl, rr = Renderer(left, scale, panel=False), Renderer(right, scale, panel=False)
    # the side-by-side panels are narrow: keep the title short so every count fits beside it
    rl.title, rr.title = "Génération 1", "Évolués" if gen_label == "Cerveaux évolués" else gen_label
    rl.compact = rr.compact = True

    def gen():
        for _ in range(n_frames):
            for _ in range(3):
                left.step()
                right.step()
            yield side_by_side(rl.frame(crop), rr.frame(crop))

    write_gif(gen(), path, fps=15)


FILM_TICKS = (20 * 3 + 16 * 12) * 30  # ticks covered by part 2 of the film at 30 fps


def fast_forward(checkpoint: Path, config: Config, tick: int | None = None) -> World:
    """Load a checkpoint and step it to ``tick`` (checkpoints hold the full state, so this
    replays the original run exactly)."""
    world = load_world(checkpoint, config)
    while tick is not None and world.tick < tick:
        world.step()
    return world


def film(config: Config, start: World, stats: dict[str, np.ndarray], gen_label: str, path: Path, fps: int = 30) -> None:
    """Part 1: generation 1 (random brains). Part 2: the evolved ecosystem with live population panel."""
    scale = config.render.scale
    names = [sc.name for sc in config.species]

    def part1():
        world = World(config)
        r = Renderer(world, scale)
        r.window = 2_000
        r.caption = "Génération 1 · cerveaux aléatoires"
        r.record()
        yield from frames(r, 12 * fps, 2, record_every=2)

    def part2():
        world = start
        r = Renderer(world, scale)
        r.caption = f"{gen_label} · après {world.tick:,} ticks d'évolution".replace(",", " ")
        sel = np.nonzero((stats["tick"] > world.tick - r.window) & (stats["tick"] <= world.tick))[0]
        for i in sel:
            r.record(int(stats["tick"][i]), tuple(int(stats[n][i]) for n in names))
        # Show more time at the end so a full boom-and-bust cycle fits.
        yield from frames(r, 20 * fps, 3, record_every=3)
        yield from frames(r, 16 * fps, 12, record_every=6)

    def all_frames():
        yield from part1()
        yield from part2()

    write_video(all_frames(), path, fps=fps)


def find_champions(run_dir: Path, config: Config, first: Path) -> tuple[dict, list]:
    """Best individual of each species over the checkpoints from ``first`` on.

    Hunters are ranked by lifetime catches then children; grazers by children then age.
    Returns the champions' stats and the entries for :func:`plots.brains`.
    """
    best: dict[str, tuple] = {}
    for path in [p for p in list_checkpoints(run_dir) if p.name >= first.name]:
        world = load_world(path, config)
        for i, (pop, sc) in enumerate(world.species):
            if len(pop) == 0:
                continue
            if sc.animal_food:
                k = int(np.lexsort((pop.children, pop.catches))[-1])
                score = (int(pop.catches[k]), int(pop.children[k]))
            else:
                k = int(np.lexsort((pop.age, pop.children))[-1])
                score = (int(pop.children[k]), int(pop.age[k]))
            if sc.name not in best or score > best[sc.name][0]:
                best[sc.name] = (score, i, world.tick, pop.layout, pop.genome[k].copy(), world.input_labels(i), {
                    "uid": int(pop.uid[k]),
                    "tick": int(world.tick),
                    "generation": int(pop.generation[k]),
                    "catches": int(pop.catches[k]),
                    "children": int(pop.children[k]),
                    "age": int(pop.age[k]),
                })
    champions, entries = {}, []
    for sc in config.species:
        if sc.name not in best:
            continue
        _, i, tick, layout, genome, labels, info = best[sc.name]
        champions[sc.name] = info
        single = sc.label[:-1] if sc.label.endswith("s") else sc.label
        note = f"{info['catches']} proies" if sc.animal_food else f"{info['children']} petits"
        entries.append((layout, genome, labels, f"{single.capitalize()} champion · gén. {info['generation']} · {note}"))
    return champions, entries


# ---------------------------------------------------------------------- pipeline
def generation_labels(config: Config, gen: float, gen_means: dict[str, float]) -> tuple[str, str]:
    """(short label for GIF/video captions, title of the before/after chart).

    With two species one generation number reads fine. With three the species evolve
    at very different speeds, so the chart title lists each one."""
    if len(config.species) <= 2:
        label = f"Génération {gen:.0f}"
        return label, f"Génération 1 (gris) → {label.lower()} (vert)"
    per = ", ".join(f"{sc.label} {gen_means[sc.name]:.0f}" for sc in config.species)
    return "Cerveaux évolués", f"Génération 1 (gris) → cerveaux évolués (vert)\ngénérations moyennes: {per}"


def build_assets(
    run_dir: str | Path,
    out_dir: str | Path = "assets",
    target_generation: float = 500,
    eval_seeds=(1, 2, 3),
    eval_ticks: int = 600,
    gifs: bool = True,
    video: bool = True,
) -> dict:
    run_dir, out = Path(run_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = load_run_config(run_dir)
    species = config.species
    names = [sc.name for sc in species]
    stats = load_csv(run_dir / "stats.csv")
    ckpt, gen = pick_checkpoint(run_dir, config, target_generation)
    with np.load(ckpt) as data:
        gen_means = {sc.name: float(data[f"{sc.name}.generation"].mean()) for sc in species}
    gen_label, ba_title = generation_labels(config, gen, gen_means)
    print(f"checkpoint retenu: {ckpt.name} (génération moyenne des {species[0].label} {gen:.1f})", flush=True)

    with np.load(ckpt) as data:
        pools = {n: data[f"{n}.genome"] for n in names}
        gens = {n: data[f"{n}.generation"] for n in names}

    print("figures...", flush=True)
    t_end = stats["tick"][-1]
    plots.populations(stats, species, out / "populations.png")
    window = min(30_000, int(t_end * 0.4))
    plots.cycles(stats, species, out / "cycles.png", start=int(t_end - window), length=window)
    pairs = [(config.species_by_name(f), sc) for sc in species for f in sc.animal_food]
    phase_start = busiest_window(stats, species[-1].name, 8_000)
    plots.phase(stats, pairs, out / "phase.png", start=phase_start, length=8_000)
    plots.generations(stats, species, out / "generations.png")

    champions, entries = find_champions(run_dir, config, ckpt)
    plots.brains(entries, out / "brains.png")

    print("mesures de comportement...", flush=True)
    osc = {f"{p.name}->{h.name}": oscillations(stats, p.name, h.name) for p, h in pairs}
    arenas = evaluate(config, pools, eval_seeds, eval_ticks)
    plots.before_after(before_after_rows(config, arenas, eval_ticks), out / "before_after.png", title=ba_title)

    totals = {f"{n}_{k}": float(stats[f"{n}_{k}"].sum()) for n in names for k in ("births", "starved", "old_age", "eaten", "immigrants", "catches")}
    metrics = {
        "run": {
            "ticks": int(t_end),
            "seed": config.seed,
            "checkpoint": ckpt.name,
            "generation_mean_at_checkpoint": {n: float(gens[n].mean()) if gens[n].size else 0.0 for n in names},
            "generation_max_final": {n: float(stats[f"{n}_gen_max"][-1]) for n in names},
        },
        "totals": totals,
        "populations": ranges(stats, config),
        "oscillations": osc,
        "arenas": arenas,
        "champions": champions,
    }
    with open(out / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)

    if gifs:
        print("GIFs...", flush=True)
        hero = liveliest_start(run_dir, config, stats, target_generation)
        world = fast_forward(hero[0], config, hero[1]) if hero else load_world(liveliest_checkpoint(run_dir, config, target_generation) or ckpt, config)
        hero_gif(world, out / "hero.gif", config.render.gif_scale)
        before_after_gif(config, pools, gens, gen_label, out / "avant_apres.gif")
    if video:
        print("vidéo...", flush=True)
        span = min(FILM_TICKS * config.render.fps // 30, int(stats["tick"][-1]) // 2)
        start = liveliest_start(run_dir, config, stats, target_generation, window=span, worst=False)
        world = fast_forward(start[0], config, start[1]) if start else load_world(ckpt, config)
        film(config, world, stats, gen_label, out / "evolvarium.mp4", fps=config.render.fps)
    print(f"terminé -> {out}", flush=True)
    return metrics
