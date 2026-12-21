"""Pygame renderer, shared by the live window and the GIF / video exporters.

The renderer only draws onto ``pygame.Surface`` objects, so it also works
headless (``SDL_VIDEODRIVER=dummy``) for exports. It handles any number of
species and two map palettes (meadow, ocean).
"""

from __future__ import annotations

import os
from collections import deque

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402
import pygame.gfxdraw  # noqa: E402

from . import sprites  # noqa: E402
from .sensors import singular  # noqa: E402
from .world import World  # noqa: E402

# Meadow palette: fir green, olive, beige, stone grey.
SAPIN = (36, 74, 50)
OLIVE = (118, 124, 60)
BEIGE = (216, 201, 163)
PIERRE = (139, 138, 131)
# Ocean palette: abyss, deep blue, plankton teal, sand banks.
ABYSSE = (14, 36, 60)
BLEU = (24, 78, 108)
PLANCTON = (58, 136, 118)
SABLE = (196, 180, 136)

PALETTES = {
    "meadow": {"ramp": (BEIGE, OLIVE, SAPIN), "rock": PIERRE, "rock_label": "roche"},
    "ocean": {"ramp": (ABYSSE, BLEU, PLANCTON), "rock": SABLE, "rock_label": "banc de sable"},
}

# UI.
INK = (40, 42, 38)
MUTED = (120, 116, 104)
PANEL_BG = (247, 243, 234)
HUD_BG = (28, 36, 30)
HUD_TEXT = (232, 224, 204)
GRID = (222, 214, 196)

HUD_HEIGHT = 40
PANEL_WIDTH = 320


def hex_rgb(colour: str) -> tuple[int, int, int]:
    colour = colour.lstrip("#")
    return tuple(int(colour[i : i + 2], 16) for i in (0, 2, 4))


def _ramp_lut(ramp: tuple) -> np.ndarray:
    """256-entry colour ramp: empty -> mid -> dense."""
    t = np.linspace(0.0, 1.0, 256)[:, None]
    lo, mid_c, hi = (np.array(c, dtype=np.float64) for c in ramp)
    mid = 0.45
    low = lo + (mid_c - lo) * np.clip(t / mid, 0, 1)
    high = mid_c + (hi - mid_c) * np.clip((t - mid) / (1 - mid), 0, 1)
    return np.where(t < mid, low, high).astype(np.uint8)


class Renderer:
    def __init__(
        self,
        world: World,
        scale: int,
        panel: bool = True,
        hud: bool = True,
        window: int = 12_000,
        skin: str | None = None,
    ):
        pygame.font.init()
        self.world = world
        self.scale = scale
        self.panel = panel
        self.hud = hud
        w, h = int(world.size[0]), int(world.size[1])
        self.map_size = (w * scale, h * scale)
        self.map_top = HUD_HEIGHT if hud else 0
        self.size = (self.map_size[0] + (PANEL_WIDTH if panel else 0), self.map_size[1] + self.map_top)
        self.palette = PALETTES.get(world.config.world.palette, PALETTES["meadow"])
        self.lut = _ramp_lut(self.palette["ramp"])
        self.font = pygame.font.Font(None, 22)
        self.font_small = pygame.font.Font(None, 18)
        self.font_big = pygame.font.Font(None, 30)
        self.window = window  # ticks shown in the population panel
        self.history: deque[tuple[int, ...]] = deque()
        self.title = world.config.title
        self.caption: str | None = None
        self.compact = False  # short HUD (for small side-by-side exports)
        self.selected: tuple[str, int] | None = None  # (species name, uid)
        self._rock_rgb = self._make_rock_texture()
        # "sprites" = drawn animals, "simple" = dots (grazers) and triangles (hunters)
        self.skin = skin or world.config.render.skin
        self._sheets = None
        if self.skin == "sprites":
            self._sheets = [sprites.sheet(sc.sprite, scale, sc.radius) for sc in world.config.species]

    # ------------------------------------------------------------------ layers
    def _make_rock_texture(self) -> np.ndarray:
        rng = np.random.default_rng(7)
        h, w = self.world.grass.shape
        jitter = rng.normal(0, 7, size=(h, w, 1))
        base = np.array(self.palette["rock"], dtype=np.float64)[None, None, :]
        return np.clip(base + jitter, 0, 255).astype(np.uint8)

    def _map_surface(self) -> pygame.Surface:
        world = self.world
        idx = np.clip(world.grass * 255, 0, 255).astype(np.uint8)
        rgb = self.lut[idx]
        rgb[world.rock] = self._rock_rgb[world.rock]
        surf = pygame.surfarray.make_surface(np.ascontiguousarray(rgb.swapaxes(0, 1)))
        return pygame.transform.smoothscale(surf, self.map_size)

    def _to_screen(self, pos: np.ndarray) -> np.ndarray:
        out = pos * self.scale
        out[:, 1] += self.map_top
        return out.astype(np.int32)

    def _draw_animals(self, surf: pygame.Surface) -> None:
        world, s = self.world, self.scale
        for i, (pop, sc) in enumerate(world.species):
            pts = self._to_screen(pop.pos.copy())
            if self._sheets is not None:
                self._sheets[i].blit_many(surf, pts, pop.heading)
                continue
            _, _, _, fill, edge = sprites.SPRITES[sc.sprite]
            r = max(2, int(round(sc.radius * s * 1.1)))
            if not sc.animal_food:
                for x, y in pts:
                    pygame.gfxdraw.filled_circle(surf, x, y, r, fill)
                    pygame.gfxdraw.aacircle(surf, x, y, r, edge)
                continue
            for (x, y), a in zip(pts, pop.heading):
                tip = (x + np.cos(a) * r * 1.9, y + np.sin(a) * r * 1.9)
                left = (x + np.cos(a + 2.5) * r, y + np.sin(a + 2.5) * r)
                right = (x + np.cos(a - 2.5) * r, y + np.sin(a - 2.5) * r)
                pygame.gfxdraw.filled_polygon(surf, [tip, left, right], fill)
                pygame.gfxdraw.aapolygon(surf, [tip, left, right], edge)
        self._draw_selection(surf)

    def _draw_selection(self, surf: pygame.Surface) -> None:
        if self.selected is None:
            return
        for pop, sc in self.world.species:
            if pop.name != self.selected[0]:
                continue
            hit = np.nonzero(pop.uid == self.selected[1])[0]
            if hit.size:
                x, y = self._to_screen(pop.pos[hit].copy())[0]
                pygame.draw.circle(surf, HUD_TEXT, (x, y), int(sc.vision * self.scale), 1)
                pygame.draw.circle(surf, INK, (x, y), int(sc.radius * self.scale * 2) + 6, 2)

    def _draw_hud(self, surf: pygame.Surface) -> None:
        world = self.world
        pygame.draw.rect(surf, HUD_BG, (0, 0, self.size[0], HUD_HEIGHT))
        left = self.font_big.render(self.title, True, HUD_TEXT)
        surf.blit(left, (12, (HUD_HEIGHT - left.get_height()) // 2))
        counts = [f"{sc.label} {len(pop)}" for pop, sc in world.species]
        with_gen = [f"{sc.label} {len(pop)} (gén. {pop.generation.mean() if len(pop) else 0:.0f})" for pop, sc in world.species]
        sep = "  ·  " if len(counts) > 2 else "   ·   "
        tick = f"tick {world.tick:,}".replace(",", " ")
        # longest text that fits beside the title (a 640 px GIF cannot show every generation)
        options = [sep.join(counts)] if self.compact else [sep.join([tick] + with_gen), sep.join([tick] + counts), sep.join(counts)]
        room = self.size[0] - left.get_width() - 36
        if self.caption:
            room -= self.font.size(self.caption)[0] + 12
        text = next((o for o in options if self.font.size(o)[0] <= room), options[-1])
        label = self.font.render(text, True, HUD_TEXT)
        surf.blit(label, (24 + left.get_width(), (HUD_HEIGHT - label.get_height()) // 2 + 1))
        if self.caption:
            cap = self.font.render(self.caption, True, HUD_TEXT)
            surf.blit(cap, (self.size[0] - cap.get_width() - 12, (HUD_HEIGHT - cap.get_height()) // 2 + 1))

    def _draw_panel(self, surf: pygame.Surface) -> None:
        world = self.world
        x0 = self.map_size[0]
        top = self.map_top
        h = self.map_size[1]
        pygame.draw.rect(surf, PANEL_BG, (x0, top, PANEL_WIDTH, h))
        pad = 18
        surf.blit(self.font.render("Populations", True, INK), (x0 + pad, top + 14))
        hist = np.array(self.history) if self.history else np.zeros((0, 1 + len(world.populations)))
        n = len(world.populations)
        gap = 34
        chart_h = (h - 130 - gap * (n - 1)) // n
        for k, (pop, sc) in enumerate(world.species):
            y0 = top + 44 + k * (chart_h + gap)
            rect = pygame.Rect(x0 + pad, y0 + 18, PANEL_WIDTH - 2 * pad, chart_h - 18)
            for frac in (0.0, 0.5, 1.0):
                yy = rect.bottom - int(frac * rect.height)
                pygame.draw.line(surf, GRID, (rect.left, yy), (rect.right, yy), 1)
            current = int(hist[-1, k + 1]) if len(hist) else len(pop)
            surf.blit(self.font_small.render(f"{sc.label}  {current}", True, INK), (rect.left, y0))
            if len(hist) >= 2:
                values = hist[:, k + 1].astype(np.float64)
                vmax = max(10.0, values.max() * 1.1)
                xs = rect.left + rect.width * (1 - (hist[-1, 0] - hist[:, 0]) / self.window)
                ys = rect.bottom - values / vmax * rect.height
                pts = np.stack([xs, ys], axis=1)
                colour = hex_rgb(sc.colour)
                pygame.draw.aalines(surf, colour, False, pts.tolist())
                pygame.draw.aalines(surf, colour, False, (pts + [0, 1]).tolist())
                tick_label = self.font_small.render(f"{vmax:.0f}", True, MUTED)
                surf.blit(tick_label, (rect.right - tick_label.get_width(), y0))
        axis = self.font_small.render(f"{self.window // 1000}k derniers ticks", True, MUTED)
        surf.blit(axis, (x0 + PANEL_WIDTH - pad - axis.get_width(), top + h - 64))
        self._draw_legend(surf, x0 + pad, top + h - 40)
        pygame.draw.line(surf, GRID, (x0, top), (x0, top + h), 1)

    def _draw_legend(self, surf: pygame.Surface, x: int, y: int) -> None:
        for i, (pop, sc) in enumerate(self.world.species):
            if self._sheets is not None:
                icon = self._sheets[i].frames[0]
                if icon.get_width() > 30:
                    icon = pygame.transform.smoothscale(icon, (30, max(1, icon.get_height() * 30 // icon.get_width())))
            else:
                _, _, _, fill, _ = sprites.SPRITES[sc.sprite]
                icon = pygame.Surface((12, 12), pygame.SRCALPHA)
                pygame.draw.circle(icon, fill, (6, 6), 5)
            surf.blit(icon, (x, y + 8 - icon.get_height() // 2))
            name = self.font_small.render(singular(sc.label), True, INK)
            surf.blit(name, (x + icon.get_width() + 4, y + 2))
            x += icon.get_width() + name.get_width() + 12
        if len(self.world.populations) < 3:
            sw = pygame.Rect(x, y + 2, 12, 12)
            pygame.draw.rect(surf, self.palette["rock"], sw)
            surf.blit(self.font_small.render(self.palette["rock_label"], True, INK), (sw.right + 4, y + 2))

    # ------------------------------------------------------------------ public
    def record(self, tick: int | None = None, counts: tuple[int, ...] | None = None) -> None:
        """Add a point to the population panel (defaults to the current world state)."""
        w = self.world
        tick = w.tick if tick is None else tick
        counts = tuple(len(p) for p in w.populations) if counts is None else tuple(counts)
        self.history.append((tick, *counts))
        while self.history and self.history[0][0] < self.history[-1][0] - self.window:
            self.history.popleft()

    def draw(self, surf: pygame.Surface | None = None) -> pygame.Surface:
        if surf is None:
            surf = pygame.Surface(self.size)
        surf.blit(self._map_surface(), (0, self.map_top))
        self._draw_animals(surf)
        if self.hud:
            self._draw_hud(surf)
        if self.panel:
            self._draw_panel(surf)
        return surf

    def frame(self, crop: tuple[int, int, int, int] | None = None) -> np.ndarray:
        """Render to an ``(H, W, 3)`` uint8 array.

        ``crop = (x, y, w, h)`` in world units keeps only that part of the map
        (the HUD stays on top, cut to the same width).
        """
        img = pygame.surfarray.array3d(self.draw()).swapaxes(0, 1)
        if crop is not None:
            x, y, w, h = (v * self.scale for v in crop)
            top = self.map_top
            img = np.concatenate([img[:top, :w], img[top + y : top + y + h, x : x + w]], axis=0)
        return np.ascontiguousarray(img)
