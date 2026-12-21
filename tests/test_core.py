import numpy as np
import pytest

from evolvarium.brain import BrainLayout, forward, mutate
from evolvarium.config import Config, load_config
from evolvarium.geometry import pairwise_delta, wrap_angle
from evolvarium.sensors import Neighbours, group_features, nearest_features
from evolvarium.world import World


def small_config(**overrides) -> Config:
    cfg = Config()
    cfg.world.width, cfg.world.height = 40, 30
    cfg.prey.initial, cfg.predator.initial = 40, 6
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def test_default_yaml_matches_dataclass_defaults():
    assert load_config("configs/default.yaml").to_dict() == Config().to_dict()


def test_unknown_config_key_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("prey:\n  wings: 2\n")
    with pytest.raises(KeyError):
        load_config(path)


def test_torus_delta_takes_the_short_way_round():
    size = np.array([10.0, 10.0])
    dx, dy = pairwise_delta(np.array([[9.5, 5.0]]), np.array([[0.5, 5.0]]), size, torus=True)
    assert dx[0, 0] == pytest.approx(1.0)
    dx, _ = pairwise_delta(np.array([[9.5, 5.0]]), np.array([[0.5, 5.0]]), size, torus=False)
    assert dx[0, 0] == pytest.approx(-9.0)


def test_wrap_angle_range():
    a = wrap_angle(np.linspace(-20, 20, 1001))
    assert a.min() >= -np.pi and a.max() < np.pi


def test_batched_forward_equals_per_animal_loop():
    rng = np.random.default_rng(0)
    layout = BrainLayout(5, 4, 2)
    genomes = layout.random(7, rng, 1.0)
    x = rng.normal(size=(7, 5))
    out, _ = forward(layout, genomes, x)
    for i in range(7):
        w1, b1, w2, b2 = (a[0] for a in layout.unpack(genomes[i : i + 1]))
        expected = np.tanh(np.tanh(x[i] @ w1 + b1) @ w2 + b2)
        np.testing.assert_allclose(out[i], expected, atol=1e-12)


def test_mutation_rate_and_scale():
    rng = np.random.default_rng(1)
    g = np.zeros((200, 100))
    m = mutate(g, rng, rate=0.1, std=0.5)
    changed = (m != 0).mean()
    assert 0.08 < changed < 0.12
    assert m[m != 0].std() == pytest.approx(0.5, rel=0.1)


def test_sensors_see_target_in_front_and_ignore_far_ones():
    size = np.array([100.0, 100.0])
    me = np.array([[50.0, 50.0]])
    heading = np.array([0.0])  # facing +x
    targets = np.array([[55.0, 50.0], [90.0, 90.0]])
    nb = Neighbours(me, targets, size, torus=True, same=False)
    prox, s, c = nearest_features(nb, heading, vision=10.0)[0]
    assert prox == pytest.approx(0.5)
    assert s == pytest.approx(0.0, abs=1e-12) and c == pytest.approx(1.0)
    density, s, c = group_features(nb, heading, vision=10.0)[0]
    assert density == pytest.approx(1 / 8)
    # nothing in sight -> all zeros
    nb = Neighbours(me, targets[1:], size, torus=True, same=False)
    assert np.all(nearest_features(nb, heading, vision=10.0) == 0)


def test_same_seed_same_world():
    a, b = World(small_config()), World(small_config())
    for _ in range(150):
        a.step()
        b.step()
    np.testing.assert_array_equal(a.prey.pos, b.prey.pos)
    np.testing.assert_array_equal(a.predators.genome, b.predators.genome)
    np.testing.assert_array_equal(a.grass, b.grass)


def test_starving_animals_die():
    cfg = small_config()
    cfg.prey.min_population = cfg.predator.min_population = 0
    world = World(cfg)
    world.prey.energy[:5] = 0.01
    world.prey.genome[:5] = 0.0  # zero brain: stays put, still pays base cost
    world.grass[:] = 0.0
    world.config.world.grass.regrow_rate = world.config.world.grass.seed_rate = 0.0
    uids = world.prey.uid[:5].copy()
    world.step()
    assert not np.isin(uids, world.prey.uid).any()


def test_reproduction_inherits_brain_and_generation():
    cfg = small_config()
    cfg.brain.mutation_rate = 0.0
    world = World(cfg)
    world.prey.energy[0] = cfg.prey.max_energy
    world.prey.age[0] = cfg.prey.reproduce_min_age
    parent_uid = world.prey.uid[0]
    parent_genome = world.prey.genome[0].copy()
    world.step()
    child = np.nonzero(world.prey.parent == parent_uid)[0]
    assert child.size == 1
    np.testing.assert_array_equal(world.prey.genome[child[0]], parent_genome)
    assert world.prey.generation[child[0]] == 1


def test_predator_catches_adjacent_prey():
    cfg = small_config()
    cfg.prey.min_population = 0
    world = World(cfg)
    world.prey.keep(np.arange(len(world.prey)) == 0)
    world.predators.keep(np.arange(len(world.predators)) == 0)
    world.prey.genome[:] = 0.0
    world.predators.genome[:] = 0.0
    world.prey.pos[0] = [10.0, 10.0]
    world.predators.pos[0] = [10.3, 10.0]
    world.prey.heading[:] = 0.0
    world.predators.heading[:] = 0.0
    energy = world.predators.energy[0]
    ev = world.step()
    assert ev.prey_eaten == 1
    assert len(world.prey) == 0
    assert world.predators.energy[0] > energy


def test_checkpoint_round_trip(tmp_path):
    from evolvarium.run import load_world, save_checkpoint

    cfg = small_config()
    world = World(cfg)
    for _ in range(50):
        world.step()
    save_checkpoint(world, tmp_path / "c.npz")
    clone = load_world(tmp_path / "c.npz", cfg)
    for _ in range(50):
        world.step()
        clone.step()
    np.testing.assert_array_equal(world.prey.pos, clone.prey.pos)
    assert world.tick == clone.tick
