"""Interactive Pygame window.

Controls
--------
Espace      pause / reprise
+ / -       plus / moins de ticks par image
Clic        sélectionner un animal (cercle = champ de vision)
C           sauvegarder un checkpoint dans ``runs/live/``
S           capture d'écran (PNG)
Échap / Q   quitter
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pygame

from .render import Renderer
from .run import save_checkpoint
from .sensors import singular
from .world import World


def run_live(world: World, scale: int, fps: int, out_dir: str | Path = "runs/live") -> None:
    pygame.display.init()
    pygame.font.init()
    renderer = Renderer(world, scale)
    screen = pygame.display.set_mode(renderer.size)
    pygame.display.set_caption("Evolvarium")
    clock = pygame.time.Clock()
    out = Path(out_dir)
    steps = 1
    paused = False
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS, pygame.K_RIGHT):
                    steps = min(steps * 2, 64)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_LEFT):
                    steps = max(steps // 2, 1)
                elif event.key == pygame.K_s:
                    out.mkdir(parents=True, exist_ok=True)
                    path = out / f"capture_{world.tick:07d}.png"
                    pygame.image.save(screen, str(path))
                    print(f"capture -> {path}")
                elif event.key == pygame.K_c:
                    path = out / f"tick_{world.tick:07d}.npz"
                    save_checkpoint(world, path)
                    print(f"checkpoint -> {path}")
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                renderer.selected = _pick(world, renderer, event.pos)

        if not paused:
            for _ in range(steps):
                world.step()
                if world.tick % 5 == 0:
                    renderer.record()
        renderer.caption = ("PAUSE   " if paused else "") + f"x{steps}" + _selection_text(world, renderer)
        renderer.draw(screen)
        pygame.display.flip()
        clock.tick(fps)
    pygame.quit()


def _pick(world: World, renderer: Renderer, pixel: tuple[int, int]) -> tuple[str, int] | None:
    x, y = pixel[0] / renderer.scale, (pixel[1] - renderer.map_top) / renderer.scale
    best, best_d = None, 3.0
    for pop in world.populations:
        if len(pop) == 0:
            continue
        d = np.hypot(pop.pos[:, 0] - x, pop.pos[:, 1] - y)
        i = int(np.argmin(d))
        if d[i] < best_d:
            best, best_d = (pop.name, int(pop.uid[i])), d[i]
    return best


def _selection_text(world: World, renderer: Renderer) -> str:
    if renderer.selected is None:
        return ""
    species, uid = renderer.selected
    for pop, sc in world.species:
        if pop.name != species:
            continue
        name = singular(sc.label)
        hit = np.nonzero(pop.uid == uid)[0]
        if hit.size:
            i = hit[0]
            return f"   ·   {name} #{uid}: énergie {pop.energy[i]:.0f}, gén. {pop.generation[i]}, {pop.children[i]} petits"
    renderer.selected = None
    return ""
