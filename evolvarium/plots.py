"""Static figures for the README (matplotlib)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from .brain import BrainLayout  # noqa: E402
from .sensors import OUTPUTS  # noqa: E402

SURFACE = "#F7F3EA"
INK = "#282A26"
MUTED = "#6F6A5E"
GRID = "#E2DACA"
PREY = "#14805C"
PRED = "#D4823A"
POS = "#14805C"
NEG = "#C2410C"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "font.size": 11,
            "lines.linewidth": 2.0,
            "legend.frameon": False,
        }
    )


def _thousands(x, _pos=None) -> str:
    return f"{x/1000:.0f}k" if abs(x) >= 1000 else f"{x:.0f}"


def _smooth(y: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(y) < k:
        return y
    kernel = np.ones(k) / k
    pad = np.pad(y, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, kernel, mode="valid")


def populations(stats: dict[str, np.ndarray], path: str | Path) -> None:
    """Rabbits and foxes over the whole run, one panel each (shared time axis)."""
    _style()
    t = stats["tick"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, gridspec_kw={"hspace": 0.18})
    for ax, key, colour, name in ((axes[0], "prey", PREY, "lapins"), (axes[1], "predators", PRED, "renards")):
        ax.plot(t, stats[key], color=colour, linewidth=1.2)
        ax.set_ylim(0, None)
        ax.set_ylabel(name)
        ax.yaxis.set_major_formatter(_thousands)
    axes[0].set_title("Populations au fil du temps")
    axes[1].set_xlabel("tick")
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(_thousands))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def cycles(stats: dict[str, np.ndarray], path: str | Path, start: int, length: int) -> None:
    """Zoom on a window, both species indexed to their own mean (100 = mean) to show the phase lag."""
    _style()
    t = stats["tick"]
    sel = (t >= start) & (t < start + length)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for key, colour, name in (("prey", PREY, "lapins"), ("predators", PRED, "renards")):
        y = stats[key][sel].astype(float)
        idx = 100 * _smooth(y, 5) / y.mean()
        ax.plot(t[sel], idx, color=colour)
        ax.annotate(
            name, (t[sel][-1], idx[-1]), xytext=(6, 0), textcoords="offset points", color=INK, va="center", fontsize=11
        )
    ax.axhline(100, color=MUTED, linewidth=0.8, linestyle="--")
    ax.set_ylabel("population (100 = moyenne)")
    ax.set_xlabel("tick")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(_thousands))
    ax.set_title("Cycles proies / prédateurs (zoom)")
    ax.margins(x=0.01)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def phase(stats: dict[str, np.ndarray], path: str | Path, start: int = 0, length: int | None = None) -> None:
    """Phase portrait over a window: foxes vs rabbits, darker = later."""
    _style()
    t = stats["tick"]
    sel = (t >= start) & (t < start + length if length else True)
    x = _smooth(stats["prey"][sel].astype(float), 9)
    y = _smooth(stats["predators"][sel].astype(float), 9)
    pts = np.stack([x, y], axis=1)
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("t", ["#C9DCCF", "#0B4F38"])
    lc = LineCollection(segs, cmap=cmap, linewidths=1.0, alpha=0.9)
    lc.set_array(np.linspace(0, 1, len(segs)))
    ax.add_collection(lc)
    ax.set_xlim(0, x.max() * 1.05)
    ax.set_ylim(0, y.max() * 1.08)
    ax.set_xlabel("lapins")
    ax.set_ylabel("renards")
    ax.set_title(f"Portrait de phase (ticks {t[sel][0]/1000:.0f}k à {t[sel][-1]/1000:.0f}k)")
    ax.text(0.98, 0.97, "plus foncé = plus tard", transform=ax.transAxes, ha="right", va="top", color=MUTED, fontsize=9)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generations(stats: dict[str, np.ndarray], path: str | Path) -> None:
    _style()
    t = stats["tick"]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for key, colour, name in (("prey_gen_mean", PREY, "lapins"), ("predator_gen_mean", PRED, "renards")):
        ax.plot(t, stats[key], color=colour)
        ax.annotate(
            f"{name} ({stats[key][-1]:.0f})",
            (t[-1], stats[key][-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=INK,
        )
    ax.set_ylabel("génération moyenne")
    ax.set_xlabel("tick")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(_thousands))
    ax.set_title("Générations écoulées")
    ax.set_ylim(0, None)
    ax.margins(x=0.01)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _draw_brain(ax, layout: BrainLayout, genome: np.ndarray, inputs: list[str], title: str) -> None:
    w1, b1, w2, b2 = (a[0] for a in layout.unpack(genome[None, :]))
    xs = (0.0, 1.0, 2.0)
    ys_in = np.linspace(1, 0, layout.n_in)
    ys_h = np.linspace(0.85, 0.15, layout.hidden)
    ys_out = np.linspace(0.62, 0.38, layout.n_out)
    wmax = max(np.abs(w1).max(), np.abs(w2).max())

    def edges(y_from, y_to, x_from, x_to, w):
        for i, ya in enumerate(y_from):
            for j, yb in enumerate(y_to):
                v = w[i, j]
                strength = abs(v) / wmax
                if strength < 0.15:
                    continue
                ax.plot(
                    [x_from, x_to],
                    [ya, yb],
                    color=POS if v > 0 else NEG,
                    linewidth=0.4 + 3.2 * strength,
                    alpha=0.25 + 0.6 * strength,
                    solid_capstyle="round",
                    zorder=1,
                )

    edges(ys_in, ys_h, xs[0], xs[1], w1)
    edges(ys_h, ys_out, xs[1], xs[2], w2)
    for y, label in zip(ys_in, inputs):
        ax.scatter([xs[0]], [y], s=60, color=SURFACE, edgecolor=INK, linewidth=1.2, zorder=3)
        ax.text(xs[0] - 0.06, y, label, ha="right", va="center", fontsize=9, color=INK)
    for y, b in zip(ys_h, b1):
        ax.scatter([xs[1]], [y], s=90, color=SURFACE, edgecolor=INK, linewidth=1.2, zorder=3)
    for y, label in zip(ys_out, OUTPUTS):
        ax.scatter([xs[2]], [y], s=110, color=INK, zorder=3)
        ax.text(xs[2] + 0.07, y, label, ha="left", va="center", fontsize=10, color=INK)
    ax.set_xlim(-1.05, 2.45)
    ax.set_ylim(-0.06, 1.06)
    ax.axis("off")
    ax.set_title(title, loc="left")


def brains(
    entries: list[tuple[BrainLayout, np.ndarray, list[str], str]],
    path: str | Path,
) -> None:
    """Draw one network per entry: (layout, genome, input labels, title)."""
    _style()
    fig, axes = plt.subplots(1, len(entries), figsize=(7.2 * len(entries), 5.6))
    axes = np.atleast_1d(axes)
    for ax, (layout, genome, labels, title) in zip(axes, entries):
        _draw_brain(ax, layout, genome, labels, title)
    handles = [
        plt.Line2D([], [], color=POS, linewidth=2.5, label="poids positif"),
        plt.Line2D([], [], color=NEG, linewidth=2.5, label="poids négatif"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.04), ncol=2, fontsize=10)
    fig.text(0.5, -0.05, "épaisseur = |poids| · les liaisons faibles sont masquées", ha="center", color=MUTED, fontsize=9)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def before_after(
    rows: list[tuple[str, float, float, str]], path: str | Path, title: str = "Génération 1 (gris) → génération évoluée (vert)"
) -> None:
    """Dot plot: one row per metric, generation 1 vs evolved. rows = (label, before, after, fmt)."""
    _style()
    fig, axes = plt.subplots(len(rows), 1, figsize=(9, 0.95 * len(rows) + 0.6))
    for ax, (label, before, after, fmt) in zip(np.atleast_1d(axes), rows):
        lo, hi = min(before, after, 0), max(before, after)
        span = (hi - lo) or 1
        ax.plot([before, after], [0, 0], color=GRID, linewidth=3, zorder=1)
        ax.scatter([before], [0], s=90, color=MUTED, zorder=2)
        ax.scatter([after], [0], s=90, color=PREY, zorder=3)
        ax.annotate(fmt.format(before), (before, 0), xytext=(0, 9), textcoords="offset points", ha="center", color=MUTED, fontsize=9)
        ax.annotate(fmt.format(after), (after, 0), xytext=(0, 9), textcoords="offset points", ha="center", color=INK, fontsize=9, weight="bold")
        ax.set_xlim(lo - 0.12 * span, hi + 0.12 * span)
        ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=10)
        ax.grid(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_xticks([])
    fig.suptitle(title, x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
