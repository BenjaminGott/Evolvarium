"""Configuration: typed dataclasses, loadable from YAML.

Every tunable number of the simulation lives here so that a run is fully
described by ``(config, seed)``. A world holds any number of species; who eats
whom is declared with each species' ``eats`` list.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

GRASS = "grass"  # the plant resource on the map (grass, plankton...)


@dataclass
class GrassConfig:
    initial: float = 0.6  # initial grass level on fertile cells, in [0, 1]
    regrow_rate: float = 0.02  # logistic regrowth rate per tick (scaled by fertility)
    seed_rate: float = 0.0005  # spontaneous regrowth on bare cells per tick
    rock_fraction: float = 0.12  # share of the map that is barren (rock, sand bank...)
    fertility_smoothing: int = 7  # size (in cells) of fertile patches


@dataclass
class WorldConfig:
    width: int = 160
    height: int = 100
    torus: bool = True  # wrap-around edges; False = bounded box
    palette: str = "meadow"  # "meadow" or "ocean"
    grass: GrassConfig = field(default_factory=GrassConfig)


@dataclass
class SpeciesConfig:
    name: str = "rabbit"  # identifier used in stats and checkpoints
    label: str = "lapins"  # plural, shown in the HUD and figures
    feminine: bool = False  # grammatical gender of the label, for agreement in figure text
    eats: list[str] = field(default_factory=lambda: [GRASS])  # "grass" and/or other species names
    self_sense: str = "group"  # how it perceives its own kind: "group" (centroid) or "nearest"
    sprite: str = "rabbit"  # rabbit, fox, sardine, tuna, shark
    colour: str = "#14805C"  # series colour in the figures
    initial: int = 300
    max_population: int = 1500
    min_population: int = 30  # floor: immigrants are spawned from the gene pool
    immigration_cooldown: int = 0  # minimum ticks between two immigration waves (0 = any tick)
    radius: float = 0.6  # body radius (rendering + collisions with food)
    vision: float = 13.0
    max_speed: float = 1.0
    max_turn: float = 0.4  # radians per tick
    initial_energy: float = 40.0
    max_energy: float = 100.0
    reproduce_threshold: float = 60.0
    reproduce_min_age: int = 25
    birth_fraction: float = 0.4  # share of parent energy handed to the child
    parent_fraction: float = 0.5  # share of parent energy the parent keeps
    base_cost: float = 0.05  # energy per tick just to stay alive
    move_cost: float = 0.12  # energy per tick at full speed (quadratic in speed)
    max_age: int = 700
    avoids_barren: bool = False  # cannot enter barren cells (sand banks are too shallow for big fish)
    arena_size: int = 0  # head count in the before/after arenas (0 = initial)
    # grazers
    bite: float = 0.2  # grass units eaten per tick
    grass_energy: float = 5.0  # energy per grass unit
    probe_distance: float = 3.0  # where the grass probes look
    # hunters
    catch_radius: float = 1.3
    catch_energy: float = 30.0  # flat energy gained per catch
    catch_energy_fraction: float = 0.5  # plus this share of the prey's energy
    digest_ticks: int = 12  # cooldown after a catch

    @property
    def grazes(self) -> bool:
        return GRASS in self.eats

    @property
    def animal_food(self) -> list[str]:
        return [e for e in self.eats if e != GRASS]


RABBIT = dict(name="rabbit", label="lapins", eats=[GRASS], self_sense="group", sprite="rabbit", colour="#14805C")

FOX = dict(
    name="fox",
    label="renards",
    eats=["rabbit"],
    self_sense="nearest",
    sprite="fox",
    colour="#D4823A",
    initial=20,
    max_population=250,
    min_population=6,
    radius=0.9,
    vision=18.0,
    max_speed=1.1,
    max_turn=0.3,
    initial_energy=60.0,
    max_energy=160.0,
    reproduce_threshold=120.0,
    reproduce_min_age=60,
    base_cost=0.11,
    move_cost=0.25,
    max_age=1500,
    catch_radius=0.9,
    catch_energy=17.0,
    catch_energy_fraction=0.3,
    digest_ticks=25,
    arena_size=30,
)


@dataclass
class BrainConfig:
    hidden: int = 8
    init_std: float = 1.0
    mutation_rate: float = 0.15  # probability that a given weight mutates
    mutation_std: float = 0.25  # std of the gaussian mutation


@dataclass
class RunConfig:
    ticks: int = 130_000
    log_every: int = 10
    checkpoint_every: int = 5_000


@dataclass
class RenderConfig:
    scale: int = 6  # pixels per world unit in the live window
    gif_scale: int = 4  # pixels per world unit in exported GIFs
    fps: int = 30
    skin: str = "sprites"  # "sprites" (drawn animals) or "simple" (dots and triangles)


@dataclass
class Config:
    seed: int = 42
    title: str = "Evolvarium"
    world: WorldConfig = field(default_factory=WorldConfig)
    species: list[SpeciesConfig] = field(default_factory=lambda: [SpeciesConfig(**RABBIT), SpeciesConfig(**FOX)])
    brain: BrainConfig = field(default_factory=BrainConfig)
    run: RunConfig = field(default_factory=RunConfig)
    render: RenderConfig = field(default_factory=RenderConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def species_by_name(self, name: str) -> SpeciesConfig:
        for sc in self.species:
            if sc.name == name:
                return sc
        raise KeyError(name)

    def validate(self) -> None:
        names = [s.name for s in self.species]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate species names: {names}")
        for s in self.species:
            for food in s.eats:
                if food != GRASS and food not in names:
                    raise ValueError(f"{s.name} eats unknown species '{food}'")
            if s.self_sense not in ("group", "nearest"):
                raise ValueError(f"{s.name}: self_sense must be 'group' or 'nearest'")


def _build(cls: type, data: dict[str, Any] | None):
    """Recursively build a dataclass from a (partial) dict, rejecting unknown keys."""
    obj = cls()
    if not data:
        return obj
    known = {f.name: f for f in dataclasses.fields(cls)}
    for key, value in data.items():
        if key not in known:
            raise KeyError(f"Unknown config key '{key}' for {cls.__name__}")
        current = getattr(obj, key)
        if cls is Config and key == "species":
            value = [_build(SpeciesConfig, item) for item in value]
        elif dataclasses.is_dataclass(current):
            value = _build(type(current), value)
        elif isinstance(current, bool):
            value = bool(value)
        elif isinstance(current, int) and not isinstance(value, bool):
            value = int(value)
        elif isinstance(current, float):
            value = float(value)
        elif isinstance(current, list):
            value = list(value)
        setattr(obj, key, value)
    return obj


def from_dict(data: dict[str, Any] | None) -> Config:
    cfg = _build(Config, data)
    cfg.validate()
    return cfg


def load_config(path: str | Path | None = None, **overrides: Any) -> Config:
    """Load a YAML config. ``overrides`` are top-level keys (e.g. ``seed=7``)."""
    data: dict[str, Any] = {}
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    for key, value in overrides.items():
        if value is not None:
            data[key] = value
    return from_dict(data)
