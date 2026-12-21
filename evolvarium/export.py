"""GIF and MP4 export (headless)."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from . import render, sprites  # noqa: E402
from .render import Renderer  # noqa: E402


def frames(
    renderer: Renderer,
    n_frames: int,
    steps_per_frame: int,
    record_every: int = 1,
    on_frame: Callable[[int], None] | None = None,
) -> Iterator[np.ndarray]:
    """Step the renderer's world and yield one RGB frame every ``steps_per_frame`` ticks."""
    world = renderer.world
    for i in range(n_frames):
        if on_frame is not None:
            on_frame(i)
        for _ in range(steps_per_frame):
            world.step()
            if world.tick % record_every == 0:
                renderer.record()
        yield renderer.frame()


def _palette_image(first: Image.Image, colours: int) -> Image.Image:
    """Palette = the renderer's key colours (animals, UI) + the best colours of the first frame."""
    keys = [
        render.LAPIN,
        render.LAPIN_EDGE,
        render.RENARD,
        render.RENARD_EDGE,
        render.INK,
        render.HUD_BG,
        render.HUD_TEXT,
        render.PANEL_BG,
        render.SERIES_PREY,
        render.SERIES_PRED,
        render.GRID,
        render.PIERRE,
    ]
    keys += sprites.SPRITE_COLOURS
    # half-tones between animals and the ground, for anti-aliased edges
    for a in (render.RENARD, render.LAPIN, sprites.FOX_BODY, sprites.RABBIT_BODY):
        for b in (render.BEIGE, render.OLIVE, render.SAPIN):
            keys.append(tuple((np.array(a) + np.array(b)) // 2))
    base = first.quantize(colors=colours - len(keys), method=Image.Quantize.MEDIANCUT)
    pal = base.getpalette()[: 3 * (colours - len(keys))]
    for c in keys:
        pal += list(map(int, c))
    pal += [0, 0, 0] * (256 - colours)
    out = Image.new("P", (1, 1))
    out.putpalette(pal)
    return out


def write_gif(images: Iterable[np.ndarray], path: str | Path, fps: int = 20, colours: int = 127) -> int:
    """Write a looping GIF small enough for a README.

    All frames share one palette (no dithering), and every pixel that did not
    change since the previous frame is written as transparent, so each frame
    only stores what moved. Returns the number of frames.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    transparent = colours  # palette index reserved for "unchanged"
    reference: Image.Image | None = None
    previous: np.ndarray | None = None
    out: list[Image.Image] = []
    palette: list[int] = []
    for img in images:
        frame = Image.fromarray(img)
        if reference is None:
            reference = _palette_image(frame, colours)
            palette = reference.getpalette()[: 3 * colours]
            palette += [0, 0, 0] * (256 - colours)
        idx = np.asarray(frame.quantize(palette=reference, dither=Image.Dither.NONE))
        delta = idx.copy()
        if previous is not None:
            delta[idx == previous] = transparent
        previous = idx
        p = Image.fromarray(delta, mode="P")
        p.putpalette(palette)
        out.append(p)
    if not out:
        return 0
    out[0].save(
        path,
        save_all=True,
        append_images=out[1:],
        duration=int(round(1000 / fps)),
        loop=0,
        optimize=False,
        disposal=1,
        transparency=transparent,
    )
    return len(out)


def write_video(images: Iterable[np.ndarray], path: str | Path, fps: int = 30, crf: int = 31) -> int:
    """Write an H.264 MP4 (needs ``imageio-ffmpeg``). ``crf``: 18 = near lossless, 28 = small.

    Returns the number of frames.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with imageio.get_writer(
        path,
        fps=fps,
        codec="libx264",
        quality=None,
        output_params=["-crf", str(crf), "-preset", "slow", "-movflags", "+faststart"],
        pixelformat="yuv420p",
        macro_block_size=8,
        ffmpeg_log_level="error",
    ) as writer:
        for img in images:
            writer.append_data(img)
            n += 1
    return n


def side_by_side(left: np.ndarray, right: np.ndarray, gap: int = 6, colour=(28, 36, 30)) -> np.ndarray:
    h = max(left.shape[0], right.shape[0])
    out = np.empty((h, left.shape[1] + gap + right.shape[1], 3), dtype=np.uint8)
    out[:] = colour
    out[: left.shape[0], : left.shape[1]] = left
    out[: right.shape[0], left.shape[1] + gap :] = right
    return out
