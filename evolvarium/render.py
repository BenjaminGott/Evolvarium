"""Pygame renderer, shared by the live window and the GIF / video exporters.

The renderer only draws onto ``pygame.Surface`` objects, so it also works
headless (``SDL_VIDEODRIVER=dummy``) for exports.
"""

from __future__ import annotations

import os
from collections import deque

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402
import pygame.gfxdraw  # noqa: E402

from . import sprites  # noqa: E402
from .world import World  # noqa: E402

# Map palette: fir green, olive, beige, stone grey.
SAPIN = (36, 74, 50)
OLIVE = (118, 124, 60)
BEIGE = (216, 201, 163)
PIERRE = (139, 138, 131)
# Animals and UI.
LAPIN = (246, 241, 226)
LAPIN_EDGE = (60, 52, 40)
RENARD = (196, 98, 45)
RENARD_EDGE = (58, 30, 16)
INK = (40, 42, 38)
PANEL_BG = (247, 243, 234)
HUD_BG = (28, 36, 30)
HUD_TEXT = (232, 224, 204)
# Chart series (validated for colour-blind separation on PANEL_BG).
SERIES_PREY = (20, 128, 92)
SERIES_PRED = (212, 130, 58)
GRID = (222, 214, 196)

HUD_HEIGHT = 40
PANEL_WIDTH = 320


def _grass_lut() -> np.ndarray:
    """256-entry colour ramp: bare beige -> olive -> fir green."""
    t = np.linspace(0.0, 1.0, 256)[:, None]
    beige, olive, sapin = (np.array(c, dtype=np.float64) for c in (BEIGE, OLIVE, SAPIN))
    mid = 0.45
    low = beige + (olive - beige) * np.clip(t / mid, 0, 1)
    high = olive + (sapin - olive) * np.clip((t - mid) / (1 - mid), 0, 1)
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
        self.lut = _grass_lut()
        self.font = pygame.font.Font(None, 22)
        self.font_small = pygame.font.Font(None, 18)
        self.font_big = pygame.font.Font(None, 30)
        self.window = window  # ticks shown in the population panel
        self.history: deque[tuple[int, int, int]] = deque()
        self.title = "Evolvarium"
        self.caption: str | None = None
        self.compact = False  # short HUD (for small side-by-side exports)
        self.selected: tuple[str, int] | None = None  # (population name, uid)
        self._rock_rgb = self._make_rock_texture()
        # "sprites" = drawn rabbits and foxes, "simple" = dots and triangles
        self.skin = skin or getattr(world.config.render, "skin", "sprites")
        self._sheets = None
        if self.skin == "sprites":
            self._sheets = (
                sprites.rabbit_sheet(scale, 1.5 * world.config.prey.radius / 0.6),
                sprites.fox_sheet(scale, 1.3 * world.config.predator.radius / 0.9),
            )

    # ------------------------------------------------------------------ layers
    def _make_rock_texture(self) -> np.ndarray:
        rng = np.random.default_rng(7)
        h, w = self.world.grass.shape
        jitter = rng.normal(0, 7, size=(h, w, 1))
        return np.clip(np.array(PIERRE, dtype=np.float64)[None, None, :] + jitter, 0, 255).astype(np.uint8)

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
        prey_r = max(2, int(round(world.config.prey.radius * s * 1.1)))
        pred_r = max(3, int(round(world.config.predator.radius * s * 1.1)))
        if self._sheets is not None:
            rabbits, foxes = self._sheets
            rabbits.blit_many(surf, self._to_screen(world.prey.pos.copy()), world.prey.heading)
            foxes.blit_many(surf, self._to_screen(world.predators.pos.copy()), world.predators.heading)
            self._draw_selection(surf, pred_r)
            return
        for (x, y) in self._to_screen(world.prey.pos.copy()):
            pygame.gfxdraw.filled_circle(surf, x, y, prey_r, LAPIN)
            pygame.gfxdraw.aacircle(surf, x, y, prey_r, LAPIN_EDGE)
        pts = self._to_screen(world.predators.pos.copy())
        for (x, y), a in zip(pts, world.predators.heading):
            c, si = np.cos(a), np.sin(a)
            tip = (x + c * pred_r * 1.9, y + si * pred_r * 1.9)
            left = (x + np.cos(a + 2.5) * pred_r, y + np.sin(a + 2.5) * pred_r)
            right = (x + np.cos(a - 2.5) * pred_r, y + np.sin(a - 2.5) * pred_r)
            poly = [tip, left, right]
            pygame.gfxdraw.filled_polygon(surf, poly, RENARD)
            pygame.gfxdraw.aapolygon(surf, poly, RENARD_EDGE)
        self._draw_selection(surf, pred_r)

    def _draw_selection(self, surf: pygame.Surface, pred_r: int) -> None:
        world, s = self.world, self.scale
        if self.selected is not None:
            for pop in (world.prey, world.predators):
                if pop.name != self.selected[0]:
                    continue
                hit = np.nonzero(pop.uid == self.selected[1])[0]
                if hit.size:
                    x, y = self._to_screen(pop.pos[hit].copy())[0]
                    vision = (world.config.prey if pop is world.prey else world.config.predator).vision
                    pygame.draw.circle(surf, HUD_TEXT, (x, y), int(vision * s), 1)
                    pygame.draw.circle(surf, INK, (x, y), pred_r + 4, 2)

    def _draw_hud(self, surf: pygame.Surface) -> None:
        world = self.world
        pygame.draw.rect(surf, HUD_BG, (0, 0, self.size[0], HUD_HEIGHT))
        prey_gen = world.prey.generation.mean() if len(world.prey) else 0
        pred_gen = world.predators.generation.mean() if len(world.predators) else 0
        left = self.font_big.render(self.title, True, HUD_TEXT)
        surf.blit(left, (12, (HUD_HEIGHT - left.get_height()) // 2))
        if self.compact:
            text = f"lapins {len(world.prey)}   ·   renards {len(world.predators)}"
        else:
            text = (
            f"tick {world.tick:,}".replace(",", " ")
                + f"   ·   lapins {len(world.prey)} (gén. {prey_gen:.0f})"
                + f"   ·   renards {len(world.predators)} (gén. {pred_gen:.0f})"
            )
        label = self.font.render(text, True, HUD_TEXT)
        surf.blit(label, (24 + left.get_width(), (HUD_HEIGHT - label.get_height()) // 2 + 1))
        if self.caption:
            cap = self.font.render(self.caption, True, HUD_TEXT)
            surf.blit(cap, (self.size[0] - cap.get_width() - 12, (HUD_HEIGHT - cap.get_height()) // 2 + 1))

    def _draw_panel(self, surf: pygame.Surface) -> None:
        x0 = self.map_size[0]
        top = self.map_top
        h = self.map_size[1]
        pygame.draw.rect(surf, PANEL_BG, (x0, top, PANEL_WIDTH, h))
        pad = 18
        surf.blit(self.font.render("Populations", True, INK), (x0 + pad, top + 14))
        hist = np.array(self.history) if self.history else np.zeros((0, 3))
        chart_h = (h - 130) // 2
        boxes = [
            ("lapins", 1, SERIES_PREY, top + 44),
            ("renards", 2, SERIES_PRED, top + 44 + chart_h + 34),
        ]
        for name, col, colour, y0 in boxes:
            rect = pygame.Rect(x0 + pad, y0 + 18, PANEL_WIDTH - 2 * pad, chart_h - 18)
            for frac in (0.0, 0.5, 1.0):
                yy = rect.bottom - int(frac * rect.height)
                pygame.draw.line(surf, GRID, (rect.left, yy), (rect.right, yy), 1)
            current = int(hist[-1, col]) if len(hist) else 0
            surf.blit(self.font_small.render(f"{name}  {current}", True, INK), (rect.left, y0))
            if len(hist) >= 2:
                values = hist[:, col].astype(np.float64)
                vmax = max(10.0, values.max() * 1.1)
                t_end = hist[-1, 0]
                xs = rect.left + rect.width * (1 - (t_end - hist[:, 0]) / self.window)
                ys = rect.bottom - values / vmax * rect.height
                pts = np.stack([xs, ys], axis=1)
                pygame.draw.aalines(surf, colour, False, pts.tolist())
                pygame.draw.aalines(surf, colour, False, (pts + [0, 1]).tolist())
                tick_label = self.font_small.render(f"{vmax:.0f}", True, (120, 116, 104))
                surf.blit(tick_label, (rect.right - tick_label.get_width(), y0))
        axis = self.font_small.render(f"{self.window // 1000}k derniers ticks", True, (120, 116, 104))
        surf.blit(axis, (x0 + PANEL_WIDTH - pad - axis.get_width(), top + h - 64))
        # Legend for the map.
        ly = top + h - 40
        if self._sheets is not None:
            rabbit = self._sheets[0].frames[0]
            fox = self._sheets[1].frames[0]
            surf.blit(rabbit, (x0 + pad, ly + 8 - rabbit.get_height() // 2))
            surf.blit(self.font_small.render("lapin", True, INK), (x0 + pad + rabbit.get_width() + 6, ly + 2))
            fx = x0 + pad + 76
            surf.blit(fox, (fx, ly + 8 - fox.get_height() // 2))
            surf.blit(self.font_small.render("renard", True, INK), (fx + fox.get_width() + 6, ly + 2))
        else:
            pygame.gfxdraw.filled_circle(surf, x0 + pad + 6, ly + 8, 5, LAPIN)
            pygame.gfxdraw.aacircle(surf, x0 + pad + 6, ly + 8, 5, LAPIN_EDGE)
            surf.blit(self.font_small.render("lapin", True, INK), (x0 + pad + 16, ly + 2))
            tri = [(x0 + pad + 96, ly + 8), (x0 + pad + 82, ly + 2), (x0 + pad + 82, ly + 14)]
            pygame.gfxdraw.filled_polygon(surf, tri, RENARD)
            surf.blit(self.font_small.render("renard", True, INK), (x0 + pad + 102, ly + 2))
        sw = pygame.Rect(x0 + pad + 170, ly + 2, 12, 12)
        pygame.draw.rect(surf, PIERRE, sw)
        surf.blit(self.font_small.render("roche", True, INK), (sw.right + 6, ly + 2))
        pygame.draw.line(surf, GRID, (x0, top), (x0, top + h), 1)

    # ------------------------------------------------------------------ public
    def record(self, tick: int | None = None, prey: int | None = None, predators: int | None = None) -> None:
        """Add a point to the population panel (defaults to the current world state)."""
        w = self.world
        self.history.append(
            (
                w.tick if tick is None else tick,
                len(w.prey) if prey is None else prey,
                len(w.predators) if predators is None else predators,
            )
        )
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
