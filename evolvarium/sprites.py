"""Procedural top-down sprites for rabbits, foxes, sardines, tunas and sharks.

Sprites are drawn once with plain polygons at 4x resolution, outlined, then
pre-rotated into ``N_ANGLES`` headings and scaled down (cheap anti-aliasing).
No image files: everything is generated from the palette below.
"""

from __future__ import annotations

import math

import numpy as np
import pygame

SUPERSAMPLE = 4
N_ANGLES = 64

# Rabbit
RABBIT_BODY = (240, 233, 214)
RABBIT_EAR = (212, 193, 165)
RABBIT_TAIL = (253, 251, 246)
RABBIT_EYE = (40, 34, 30)
RABBIT_EDGE = (66, 56, 44)
# Fox
FOX_BODY = (206, 104, 44)
FOX_DARK = (112, 50, 22)
FOX_WHITE = (247, 240, 226)
FOX_EDGE = (54, 28, 14)

# Sardine
SARDINE_BODY = (204, 220, 230)
SARDINE_BACK = (96, 132, 162)
SARDINE_EDGE = (24, 44, 64)
# Tuna: warm amber so it stands out from the silver sardines on dark water
# (same family as the tuna curve in the charts)
TUNA_BODY = (236, 150, 58)
TUNA_BACK = (150, 78, 26)
TUNA_FIN = (255, 222, 92)
TUNA_EDGE = (44, 20, 6)
# Shark: large slate-violet silhouette with a pale rim (the shark curve is violet)
SHARK_BODY = (156, 142, 190)
SHARK_DARK = (78, 64, 106)
SHARK_EDGE = (232, 226, 242)

SPRITE_COLOURS = [
    RABBIT_BODY,
    RABBIT_EAR,
    RABBIT_TAIL,
    RABBIT_EYE,
    RABBIT_EDGE,
    FOX_BODY,
    FOX_DARK,
    FOX_WHITE,
    FOX_EDGE,
    SARDINE_BODY,
    SARDINE_BACK,
    SARDINE_EDGE,
    TUNA_BODY,
    TUNA_BACK,
    TUNA_FIN,
    TUNA_EDGE,
    SHARK_BODY,
    SHARK_DARK,
    SHARK_EDGE,
]


def _ellipse(cx: float, cy: float, a: float, b: float, rot: float = 0.0, n: int = 28) -> list[tuple[float, float]]:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = a * np.cos(t), b * np.sin(t)
    c, s = math.cos(rot), math.sin(rot)
    return list(zip(cx + c * x - s * y, cy + s * x + c * y))


def _canvas(half_w: float, half_h: float, ppu: float):
    """A transparent surface covering [-half_w, half_w] x [-half_h, half_h] world units, facing +x."""
    size = (int(math.ceil(2 * half_w * ppu)) + 8, int(math.ceil(2 * half_h * ppu)) + 8)
    surf = pygame.Surface(size, pygame.SRCALPHA)
    ox, oy = size[0] / 2, size[1] / 2

    def to_px(points):
        return [(ox + x * ppu, oy + y * ppu) for x, y in points]

    return surf, to_px


def _outlined(fill: pygame.Surface, edge: tuple[int, int, int], width: int) -> pygame.Surface:
    """Put a solid outline of ``width`` pixels around the opaque part of ``fill``."""
    mask = pygame.mask.from_surface(fill, 127)
    silhouette = mask.to_surface(setcolor=(*edge, 255), unsetcolor=(0, 0, 0, 0))
    out = pygame.Surface(fill.get_size(), pygame.SRCALPHA)
    for dx in range(-width, width + 1):
        for dy in range(-width, width + 1):
            if dx * dx + dy * dy <= width * width:
                out.blit(silhouette, (dx, dy))
    out.blit(fill, (0, 0))
    return out


def draw_rabbit(ppu: float, size: float = 1.0) -> pygame.Surface:
    """Rabbit seen from above, facing +x. ``size`` scales the whole body (1 = 2.2 units long)."""
    k = size
    surf, px = _canvas(1.25 * k, 0.75 * k, ppu)
    pygame.draw.polygon(surf, RABBIT_BODY, px(_ellipse(-0.15 * k, 0, 0.78 * k, 0.55 * k)))
    pygame.draw.polygon(surf, RABBIT_BODY, px(_ellipse(0.62 * k, 0, 0.42 * k, 0.36 * k)))
    pygame.draw.polygon(surf, RABBIT_TAIL, px(_ellipse(-0.93 * k, 0, 0.2 * k, 0.2 * k)))
    # long ears folded back over the shoulders, with a darker rim
    edge_w = max(1, round(ppu * 0.05))
    for side in (-1, 1):
        ear = px(_ellipse(0.12 * k, side * 0.24 * k, 0.48 * k, 0.12 * k, -side * 0.28))
        pygame.draw.polygon(surf, RABBIT_EAR, ear)
        pygame.draw.polygon(surf, RABBIT_EDGE, ear, edge_w)
    for side in (-1, 1):
        pygame.draw.polygon(surf, RABBIT_EYE, px(_ellipse(0.8 * k, side * 0.2 * k, 0.07 * k, 0.07 * k, n=10)))
    return _outlined(surf, RABBIT_EDGE, max(1, round(ppu * 0.09)))


def draw_fox(ppu: float, size: float = 1.0) -> pygame.Surface:
    """Fox seen from above, facing +x, with a white-tipped tail (1 = 3.6 units long)."""
    k = size
    surf, px = _canvas(2.15 * k, 0.8 * k, ppu)
    # tail
    pygame.draw.polygon(surf, FOX_BODY, px(_ellipse(-1.3 * k, 0, 0.75 * k, 0.3 * k)))
    pygame.draw.polygon(surf, FOX_WHITE, px(_ellipse(-1.85 * k, 0, 0.27 * k, 0.22 * k)))
    # body
    pygame.draw.polygon(surf, FOX_BODY, px(_ellipse(-0.15 * k, 0, 0.85 * k, 0.48 * k)))
    # head + snout
    pygame.draw.polygon(surf, FOX_BODY, px(_ellipse(0.72 * k, 0, 0.42 * k, 0.4 * k)))
    # ears
    for side in (-1, 1):
        ear = [(0.48 * k, side * 0.12 * k), (0.36 * k, side * 0.62 * k), (0.8 * k, side * 0.26 * k)]
        pygame.draw.polygon(surf, FOX_DARK, px(ear))
    snout = [(0.85 * k, -0.3 * k), (1.45 * k, 0.0), (0.85 * k, 0.3 * k)]
    pygame.draw.polygon(surf, FOX_BODY, px(snout))
    muzzle = [(1.05 * k, -0.15 * k), (1.45 * k, 0.0), (1.05 * k, 0.15 * k)]
    pygame.draw.polygon(surf, FOX_WHITE, px(muzzle))
    pygame.draw.polygon(surf, FOX_DARK, px(_ellipse(1.42 * k, 0, 0.08 * k, 0.08 * k, n=10)))
    return _outlined(surf, FOX_EDGE, max(1, round(ppu * 0.09)))


def draw_sardine(ppu: float, size: float = 1.0) -> pygame.Surface:
    """Small silver fish with a blue back and a forked tail, facing +x (1 = 2 units long)."""
    k = size
    surf, px = _canvas(1.05 * k, 0.45 * k, ppu)
    tail = [(-0.55 * k, 0), (-1.0 * k, -0.32 * k), (-0.85 * k, 0), (-1.0 * k, 0.32 * k)]
    pygame.draw.polygon(surf, SARDINE_BACK, px(tail))
    pygame.draw.polygon(surf, SARDINE_BODY, px(_ellipse(0.0, 0, 0.72 * k, 0.24 * k)))
    pygame.draw.polygon(surf, SARDINE_BACK, px(_ellipse(-0.05 * k, 0, 0.55 * k, 0.08 * k)))
    for side in (-1, 1):
        pygame.draw.polygon(surf, SARDINE_EDGE, px(_ellipse(0.5 * k, side * 0.1 * k, 0.05 * k, 0.05 * k, n=8)))
    return _outlined(surf, SARDINE_EDGE, max(1, round(ppu * 0.07)))


def draw_tuna(ppu: float, size: float = 1.0) -> pygame.Surface:
    """Spindle-shaped fish, dark back, yellow finlets and crescent tail, facing +x (1 = 3 units long)."""
    k = size
    surf, px = _canvas(1.55 * k, 0.75 * k, ppu)
    tail = [(-0.85 * k, 0), (-1.5 * k, -0.62 * k), (-1.2 * k, 0), (-1.5 * k, 0.62 * k)]
    pygame.draw.polygon(surf, TUNA_FIN, px(tail))
    for side in (-1, 1):  # pectoral fins
        fin = [(0.25 * k, side * 0.25 * k), (-0.35 * k, side * 0.62 * k), (-0.05 * k, side * 0.22 * k)]
        pygame.draw.polygon(surf, TUNA_FIN, px(fin))
    pygame.draw.polygon(surf, TUNA_BODY, px(_ellipse(0.0, 0, 1.0 * k, 0.36 * k)))
    pygame.draw.polygon(surf, TUNA_BACK, px(_ellipse(-0.05 * k, 0, 0.8 * k, 0.14 * k)))
    for x in (-0.45, -0.6, -0.75):  # finlets along the back
        pygame.draw.polygon(surf, TUNA_FIN, px(_ellipse(x * k, 0, 0.05 * k, 0.05 * k, n=8)))
    for side in (-1, 1):
        pygame.draw.polygon(surf, TUNA_EDGE, px(_ellipse(0.72 * k, side * 0.15 * k, 0.06 * k, 0.06 * k, n=8)))
    return _outlined(surf, TUNA_EDGE, max(1, round(ppu * 0.08)))


def draw_shark(ppu: float, size: float = 1.0) -> pygame.Surface:
    """Grey shark seen from above: pointed snout, wide pectoral fins, tall tail, facing +x (1 = 4 units long)."""
    k = size
    surf, px = _canvas(2.1 * k, 1.05 * k, ppu)
    tail = [(-1.2 * k, 0), (-2.05 * k, -0.55 * k), (-1.65 * k, 0), (-1.9 * k, 0.32 * k)]
    pygame.draw.polygon(surf, SHARK_DARK, px(tail))
    for side in (-1, 1):  # pectoral fins swept back
        fin = [(0.45 * k, side * 0.25 * k), (-0.45 * k, side * 1.0 * k), (-0.15 * k, side * 0.25 * k)]
        pygame.draw.polygon(surf, SHARK_DARK, px(fin))
    body = _ellipse(-0.1 * k, 0, 1.3 * k, 0.36 * k)
    pygame.draw.polygon(surf, SHARK_BODY, px(body))
    snout = [(0.9 * k, -0.26 * k), (1.75 * k, 0), (0.9 * k, 0.26 * k)]
    pygame.draw.polygon(surf, SHARK_BODY, px(snout))
    pygame.draw.polygon(surf, SHARK_DARK, px(_ellipse(-0.25 * k, 0, 0.35 * k, 0.1 * k)))  # dorsal fin seen from above
    for side in (-1, 1):
        pygame.draw.polygon(surf, SHARK_EDGE, px(_ellipse(1.05 * k, side * 0.17 * k, 0.06 * k, 0.06 * k, n=8)))
    return _outlined(surf, SHARK_EDGE, max(1, round(ppu * 0.08)))


# kind -> (draw function, nominal body radius, display multiplier, colour for the "simple" skin, edge)
SPRITES = {
    "rabbit": (draw_rabbit, 0.6, 1.5, (246, 241, 226), RABBIT_EDGE),
    "fox": (draw_fox, 0.9, 1.3, (196, 98, 45), FOX_EDGE),
    # sizes are spread out on purpose (about 14, 27 and 44 px long in the video) so the
    # three fish read apart at a glance, not only by colour
    "sardine": (draw_sardine, 0.5, 1.2, SARDINE_BODY, SARDINE_EDGE),
    "tuna": (draw_tuna, 0.8, 1.5, TUNA_BODY, TUNA_EDGE),
    "shark": (draw_shark, 1.1, 1.8, SHARK_BODY, SHARK_EDGE),
}


class SpriteSheet:
    """Pre-rotated, anti-aliased copies of one sprite, looked up by heading."""

    def __init__(self, base_hi: pygame.Surface, n_angles: int = N_ANGLES):
        self.n = n_angles
        self.frames: list[pygame.Surface] = []
        for i in range(n_angles):
            degrees = -360.0 * i / n_angles  # screen y points down: positive heading turns clockwise
            rotated = pygame.transform.rotate(base_hi, degrees)
            w, h = rotated.get_size()
            small = pygame.transform.smoothscale(rotated, (max(1, w // SUPERSAMPLE), max(1, h // SUPERSAMPLE)))
            self.frames.append(small)
        self.half = [(f.get_width() // 2, f.get_height() // 2) for f in self.frames]

    def index(self, heading: np.ndarray) -> np.ndarray:
        return np.round(np.mod(heading, 2 * np.pi) / (2 * np.pi) * self.n).astype(np.int64) % self.n

    def blit_many(self, surf: pygame.Surface, points: np.ndarray, heading: np.ndarray) -> None:
        if len(points) == 0:
            return
        idx = self.index(heading)
        frames, half = self.frames, self.half
        surf.blits(
            [(frames[i], (int(x) - half[i][0], int(y) - half[i][1])) for (x, y), i in zip(points, idx)],
            doreturn=False,
        )


def sheet(kind: str, scale: float, radius: float) -> SpriteSheet:
    """Sprite sheet for ``kind`` at ``scale`` pixels per world unit, sized from the body ``radius``."""
    draw, r0, mult, _, _ = SPRITES[kind]
    return SpriteSheet(draw(scale * SUPERSAMPLE, mult * radius / r0))

