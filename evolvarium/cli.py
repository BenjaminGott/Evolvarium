"""Command line: ``python -m evolvarium <command>``."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .config import load_config


def _cmd_run(args: argparse.Namespace) -> None:
    from .run import run_headless

    config = load_config(args.config, seed=args.seed)
    run_headless(config, args.out, ticks=args.ticks, resume=args.resume)


def _cmd_live(args: argparse.Namespace) -> None:
    from .live import run_live
    from .run import load_world
    from .world import World

    config = load_config(args.config, seed=args.seed)
    if args.skin:
        config.render.skin = args.skin
    world = load_world(args.checkpoint, config) if args.checkpoint else World(config)
    run_live(world, scale=args.scale or config.render.scale, fps=config.render.fps)


def _cmd_assets(args: argparse.Namespace) -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from .assets import build_assets

    build_assets(
        args.run,
        args.out,
        target_generation=args.generation,
        eval_ticks=args.eval_ticks,
        gifs=not args.no_gif,
        video=not args.no_video,
    )


def _cmd_gif(args: argparse.Namespace) -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from .export import frames, write_gif, write_video
    from .render import Renderer
    from .run import load_world
    from .world import World

    config = load_config(args.config, seed=args.seed)
    if args.skin:
        config.render.skin = args.skin
    world = load_world(args.checkpoint, config) if args.checkpoint else World(config)
    renderer = Renderer(world, args.scale or config.render.gif_scale, panel=args.panel)
    images = frames(renderer, args.frames, args.steps)
    if Path(args.out).suffix.lower() == ".mp4":
        write_video(images, args.out, fps=args.fps)
    else:
        write_gif(images, args.out, fps=args.fps)
    print(f"-> {args.out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="evolvarium", description="Écosystème proies / prédateurs par neuroévolution.")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", default="configs/default.yaml", help="fichier YAML")
        p.add_argument("--seed", type=int, default=None, help="remplace la graine du YAML")

    p = sub.add_parser("run", help="simulation sans affichage (stats + checkpoints)")
    common(p)
    p.add_argument("--out", default="runs/default")
    p.add_argument("--ticks", type=int, default=None)
    p.add_argument("--resume", action="store_true", help="reprendre depuis le dernier checkpoint de --out")
    p.set_defaults(func=_cmd_run)

    def skin(p: argparse.ArgumentParser) -> None:
        p.add_argument("--skin", choices=["sprites", "simple"], default=None, help="apparence des animaux")

    p = sub.add_parser("live", help="fenêtre Pygame interactive")
    common(p)
    skin(p)
    p.add_argument("--checkpoint", default=None, help="partir d'un checkpoint .npz")
    p.add_argument("--scale", type=int, default=None)
    p.set_defaults(func=_cmd_live)

    p = sub.add_parser("gif", help="exporter un GIF ou un MP4 (selon l'extension)")
    common(p)
    skin(p)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--out", default="evolvarium.gif")
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--steps", type=int, default=2, help="ticks par image")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--scale", type=int, default=None)
    p.add_argument("--panel", action="store_true", help="ajouter le panneau des populations")
    p.set_defaults(func=_cmd_gif)

    p = sub.add_parser("assets", help="générer figures, GIFs, vidéo et métriques d'un run")
    p.add_argument("run", help="dossier du run (ex. runs/default)")
    p.add_argument("--out", default="assets")
    p.add_argument("--generation", type=float, default=500, help="génération cible pour l'avant / après")
    p.add_argument("--eval-ticks", type=int, default=600)
    p.add_argument("--no-gif", action="store_true")
    p.add_argument("--no-video", action="store_true")
    p.set_defaults(func=_cmd_assets)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
