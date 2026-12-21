"""Vectorised geometry helpers for a (possibly toroidal) 2D world."""

from __future__ import annotations

import numpy as np

TAU = 2.0 * np.pi


def wrap_angle(a: np.ndarray) -> np.ndarray:
    """Wrap angles to [-pi, pi)."""
    return (a + np.pi) % TAU - np.pi


def pairwise_delta(
    src: np.ndarray, dst: np.ndarray, size: np.ndarray, torus: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Displacements from every ``src`` point to every ``dst`` point.

    Returns ``(dx, dy)`` of shape ``(len(src), len(dst))``. On a torus the
    shortest wrapped displacement is used.
    """
    dx = dst[None, :, 0] - src[:, None, 0]
    dy = dst[None, :, 1] - src[:, None, 1]
    if torus:
        w, h = size
        dx -= w * np.round(dx / w)
        dy -= h * np.round(dy / h)
    return dx, dy


def wrap_positions(pos: np.ndarray, heading: np.ndarray, size: np.ndarray, torus: bool) -> None:
    """Keep positions inside the world, in place.

    Torus: wrap around. Bounded box: clamp and bounce the heading off the wall.
    """
    if torus:
        np.mod(pos, size, out=pos)
        return
    for axis in (0, 1):
        low = pos[:, axis] < 0
        high = pos[:, axis] >= size[axis]
        hit = low | high
        if hit.any():
            if axis == 0:
                heading[hit] = np.pi - heading[hit]
            else:
                heading[hit] = -heading[hit]
            pos[low, axis] = 0.0
            pos[high, axis] = np.nextafter(size[axis], 0)
    heading[:] = wrap_angle(heading)
