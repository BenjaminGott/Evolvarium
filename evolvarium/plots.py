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
    return f"{x/1000:g}k" if abs(x) >= 1000 else f"{x:.0f}"


def _smooth(y: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(y) < k:
        return y
    kernel = np.ones(k) / k
    pad = np.pad(y, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, kernel, mode="valid")


def populations(stats: dict[str, np.ndarray], species, path: str | Path) -> None:
    """Every species over the whole run, one panel each (shared time axis, no dual axis)."""
    _style()
    t = stats["tick"]
    n = len(species)
    fig, axes = plt.subplots(n, 1, figsize=(11, 2.8 * n), sharex=True, gridspec_kw={"hspace": 0.18})
    for ax, sc in zip(np.atleast_1d(axes), species):
        ax.plot(t, stats[sc.name], color=sc.colour, linewidth=1.2)
        ax.set_ylim(0, None)
        ax.set_ylabel(sc.label)
        ax.yaxis.set_major_formatter(_thousands)
    axes = np.atleast_1d(axes)
    axes[0].set_title("Populations au fil du temps")
    axes[-1].set_xlabel("tick")
    axes[-1].xaxis.set_major_formatter(plt.FuncFormatter(_thousands))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def cycles(stats: dict[str, np.ndarray], species, path: str | Path, start: int, length: int) -> None:
    """Zoom on a window, every species indexed to its own mean (100 = mean) to show the phase lags."""
    _style()
    t = stats["tick"]
    sel = (t >= start) & (t < start + length)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ends = []
    for sc in species:
        y = stats[sc.name][sel].astype(float)
        idx = 100 * _smooth(y, 5) / max(y.mean(), 1e-9)
        ax.plot(t[sel], idx, color=sc.colour)
        ends.append([idx[-1], sc.label])
    # direct labels at the right edge, nudged apart so they never collide
    ends.sort(key=lambda e: e[0])
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.07 * span)
    for y_end, label in ends:
        ax.annotate(label, (t[sel][-1], y_end), xytext=(6, 0), textcoords="offset points", color=INK, va="center")
    ax.axhline(100, color=MUTED, linewidth=0.8, linestyle="--")
    ax.set_ylabel("population (100 = moyenne)")
    ax.set_xlabel("tick")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(_thousands))
    ax.set_title("Cycles proies / prédateurs (zoom)")
    ax.margins(x=0.01)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def phase(stats: dict[str, np.ndarray], pairs, path: str | Path, start: int = 0, length: int | None = None) -> None:
    """Phase portraits (predator vs prey) over a window, one panel per pair; darker = later."""
    _style()
    t = stats["tick"]
    sel = (t >= start) & (t < start + length if length else True)
    fig, axes = plt.subplots(1, len(pairs), figsize=(6.2 * len(pairs), 5.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("t", ["#C9DCCF", "#0B4F38"])
    for ax, (prey, hunter) in zip(np.atleast_1d(axes), pairs):
        x = _smooth(stats[prey.name][sel].astype(float), 9)
        y = _smooth(stats[hunter.name][sel].astype(float), 9)
        pts = np.stack([x, y], axis=1)
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap=cmap, linewidths=1.0, alpha=0.9)
        lc.set_array(np.linspace(0, 1, len(segs)))
        ax.add_collection(lc)
        ax.set_xlim(0, max(x.max(), 1) * 1.05)
        ax.set_ylim(0, max(y.max(), 1) * 1.08)
        ax.set_xlabel(prey.label)
        ax.set_ylabel(hunter.label)
        ax.set_title(f"{hunter.label.capitalize()} vs {prey.label}")
        ax.text(0.98, 0.97, "plus foncé = plus tard", transform=ax.transAxes, ha="right", va="top", color=MUTED, fontsize=9)
    fig.suptitle(
        f"Portrait de phase (ticks {t[sel][0]/1000:.0f}k à {t[sel][-1]/1000:.0f}k)",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generations(stats: dict[str, np.ndarray], species, path: str | Path) -> None:
    _style()
    t = stats["tick"]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for sc in species:
        # an extinct tick has no mean generation: leave a gap instead of a drop to 0
        y = np.where(stats[sc.name] > 0, stats[f"{sc.name}_gen_mean"], np.nan)
        last = y[np.isfinite(y)][-1]
        ax.plot(t, y, color=sc.colour)
        ax.annotate(
            f"{sc.label} ({last:.0f})",
            (t[-1], last),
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
    fig, axes = plt.subplots(1, len(entries), figsize=(7.2 * len(entries), 6.2))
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
        ax.scatter([after], [0], s=90, color=POS, zorder=3)
        # close values: push the two labels apart so they do not collide
        close = abs(after - before) < 0.12 * span
        left_first = before <= after
        b_off, b_ha = ((-6, "right") if left_first else (6, "left")) if close else (0, "center")
        a_off, a_ha = ((6, "left") if left_first else (-6, "right")) if close else (0, "center")
        ax.annotate(fmt.format(before), (before, 0), xytext=(b_off, 9), textcoords="offset points", ha=b_ha, color=MUTED, fontsize=9)
        ax.annotate(fmt.format(after), (after, 0), xytext=(a_off, 9), textcoords="offset points", ha=a_ha, color=INK, fontsize=9, weight="bold")
        ax.set_xlim(lo - 0.12 * span, hi + 0.12 * span)
        ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=10)
        ax.grid(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_xticks([])
    height = fig.get_figheight()
    lines = title.count("\n") + 1
    fig.subplots_adjust(top=1 - (0.35 + 0.25 * lines) / height)
    fig.suptitle(title, x=0.02, y=1 - 0.12 / height, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
