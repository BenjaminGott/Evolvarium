import numpy as np

from evolvarium.assets import oscillations
from evolvarium.behavior import measure
from evolvarium.config import Config
from evolvarium.export import write_gif
from evolvarium.render import Renderer
from evolvarium.world import World


def tiny_world() -> World:
    cfg = Config()
    cfg.world.width, cfg.world.height = 40, 30
    cfg.prey.initial, cfg.predator.initial = 30, 5
    return World(cfg)


def test_renderer_frame_shape_and_crop():
    world = tiny_world()
    r = Renderer(world, scale=4)
    r.record()
    img = r.frame()
    assert img.shape == (30 * 4 + 40, 40 * 4 + 320, 3) and img.dtype == np.uint8
    crop = Renderer(world, scale=4, panel=False).frame(crop=(0, 0, 20, 10))
    assert crop.shape == (10 * 4 + 40, 20 * 4, 3)


def test_gif_writer(tmp_path):
    world = tiny_world()
    r = Renderer(world, scale=3, panel=False)
    frames = []
    for _ in range(4):
        world.step()
        frames.append(r.frame())
    n = write_gif(frames, tmp_path / "a.gif", fps=10)
    assert n == 4 and (tmp_path / "a.gif").stat().st_size > 0


def test_behaviour_report_is_finite_for_core_metrics():
    report = measure(tiny_world(), ticks=30)
    assert 0 <= report.prey_eaten_fraction <= 1
    assert -1 <= report.flee_alignment <= 1 or np.isnan(report.flee_alignment)


def test_oscillation_period_of_a_sine():
    t = np.arange(0, 100_000, 10)
    prey = 300 + 100 * np.sin(2 * np.pi * t / 8000)
    pred = 50 + 20 * np.sin(2 * np.pi * (t - 1500) / 8000)
    osc = oscillations({"tick": t, "prey": prey, "predators": pred}, burn_in=0.0, trend_ticks=0)
    assert abs(osc["period_ticks"] - 8000) < 200
    assert abs(osc["fox_lag_ticks"] - 1500) < 200


def test_sprites_cover_every_heading_and_simple_skin_still_works():
    from evolvarium import sprites

    sheet = sprites.rabbit_sheet(6)
    assert len(sheet.frames) == sprites.N_ANGLES
    idx = sheet.index(np.array([0.0, np.pi / 2, -np.pi / 2, 2 * np.pi - 1e-9]))
    assert idx[0] == 0 and idx[-1] == 0 and idx[1] == sprites.N_ANGLES // 4
    world = tiny_world()
    assert Renderer(world, scale=4, skin="simple").frame().shape == Renderer(world, scale=4).frame().shape
