"""Vectorised senses.

Every sense is expressed in the animal's own frame: a target is encoded as
``(proximity, sin(angle), cos(angle))`` where ``angle`` is the bearing of the
target relative to the animal's heading and ``proximity`` is ``1`` when touching
and ``0`` at the edge of vision (or when nothing is visible).
"""

from __future__ import annotations

import numpy as np

from .geometry import pairwise_delta, wrap_angle

PREY_INPUTS = [
    "herbe ici",
    "herbe à gauche",
    "herbe devant",
    "herbe à droite",
    "renard: proximité",
    "renard: sin(angle)",
    "renard: cos(angle)",
    "troupeau: densité",
    "troupeau: sin(angle)",
    "troupeau: cos(angle)",
    "énergie",
    "biais",
]

PREDATOR_INPUTS = [
    "lapin: proximité",
    "lapin: sin(angle)",
    "lapin: cos(angle)",
    "groupe de lapins: densité",
    "groupe de lapins: sin(angle)",
    "groupe de lapins: cos(angle)",
    "renard voisin: proximité",
    "renard voisin: sin(angle)",
    "renard voisin: cos(angle)",
    "énergie",
    "biais",
]

OUTPUTS = ["rotation", "vitesse"]

# Number of neighbours at which the "density" input saturates.
DENSITY_SATURATION = 8.0


class Neighbours:
    """Pairwise displacements between two point sets, computed once and reused."""

    def __init__(self, src: np.ndarray, dst: np.ndarray, size: np.ndarray, torus: bool, same: bool):
        self.dx, self.dy = pairwise_delta(src, dst, size, torus)
        self.d2 = self.dx * self.dx + self.dy * self.dy
        if same and len(src):
            np.fill_diagonal(self.d2, np.inf)

    def nearest(self) -> tuple[np.ndarray, np.ndarray]:
        """Index and distance of the nearest ``dst`` for every ``src`` (``-1, inf`` if none)."""
        n, m = self.d2.shape
        if m == 0:
            return np.full(n, -1), np.full(n, np.inf)
        j = np.argmin(self.d2, axis=1)
        return j, np.sqrt(self.d2[np.arange(n), j])


def nearest_features(nb: Neighbours, heading: np.ndarray, vision: float) -> np.ndarray:
    """``(proximity, sin, cos)`` of the nearest target within ``vision``."""
    n = heading.shape[0]
    out = np.zeros((n, 3))
    j, dist = nb.nearest()
    seen = dist < vision
    if not seen.any():
        return out
    rows = np.nonzero(seen)[0]
    cols = j[rows]
    bearing = wrap_angle(np.arctan2(nb.dy[rows, cols], nb.dx[rows, cols]) - heading[rows])
    out[rows, 0] = 1.0 - dist[rows] / vision
    out[rows, 1] = np.sin(bearing)
    out[rows, 2] = np.cos(bearing)
    return out


def group_features(nb: Neighbours, heading: np.ndarray, vision: float) -> np.ndarray:
    """``(density, sin, cos)`` of the centroid of all targets within ``vision``."""
    n = heading.shape[0]
    out = np.zeros((n, 3))
    if nb.d2.shape[1] == 0:
        return out
    within = nb.d2 < vision * vision
    count = within.sum(axis=1)
    seen = count > 0
    if not seen.any():
        return out
    cx = np.where(within, nb.dx, 0.0).sum(axis=1)
    cy = np.where(within, nb.dy, 0.0).sum(axis=1)
    bearing = wrap_angle(np.arctan2(cy, cx) - heading)
    out[seen, 0] = np.minimum(1.0, count[seen] / DENSITY_SATURATION)
    out[seen, 1] = np.sin(bearing[seen])
    out[seen, 2] = np.cos(bearing[seen])
    return out


def grass_probes(
    grass: np.ndarray, pos: np.ndarray, heading: np.ndarray, distance: float, torus: bool
) -> np.ndarray:
    """Grass level under the animal and at three points ahead (left, front, right)."""
    h, w = grass.shape
    angles = np.array([0.0, 0.6, 0.0, -0.6])  # here, left, front, right (y axis points down on screen)
    dists = np.array([0.0, distance, distance, distance])
    a = heading[:, None] - angles[None, :]
    px = pos[:, 0:1] + dists[None, :] * np.cos(a)
    py = pos[:, 1:2] + dists[None, :] * np.sin(a)
    ix = np.floor(px).astype(np.int64)
    iy = np.floor(py).astype(np.int64)
    if torus:
        ix %= w
        iy %= h
    else:
        ix = np.clip(ix, 0, w - 1)
        iy = np.clip(iy, 0, h - 1)
    return grass[iy, ix]
