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
    cfg.species[0].initial, cfg.species[1].initial = 40, 6
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def test_default_yaml_matches_dataclass_defaults():
    assert load_config("configs/default.yaml").to_dict() == Config().to_dict()


def test_unknown_config_key_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("species:\n  - name: bird\n    wings: 2\n")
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
    np.testing.assert_array_equal(a['rabbit'].pos, b['rabbit'].pos)
    np.testing.assert_array_equal(a['fox'].genome, b['fox'].genome)
    np.testing.assert_array_equal(a.grass, b.grass)


def test_starving_animals_die():
    cfg = small_config()
    cfg.species[0].min_population = cfg.species[1].min_population = 0
    world = World(cfg)
    world['rabbit'].energy[:5] = 0.01
    world['rabbit'].genome[:5] = 0.0  # zero brain: stays put, still pays base cost
    world.grass[:] = 0.0
    world.config.world.grass.regrow_rate = world.config.world.grass.seed_rate = 0.0
    uids = world['rabbit'].uid[:5].copy()
    world.step()
    assert not np.isin(uids, world['rabbit'].uid).any()


def test_reproduction_inherits_brain_and_generation():
    cfg = small_config()
    cfg.brain.mutation_rate = 0.0
    world = World(cfg)
    world['rabbit'].energy[0] = cfg.species[0].max_energy
    world['rabbit'].age[0] = cfg.species[0].reproduce_min_age
    parent_uid = world['rabbit'].uid[0]
    parent_genome = world['rabbit'].genome[0].copy()
    world.step()
    child = np.nonzero(world['rabbit'].parent == parent_uid)[0]
    assert child.size == 1
    np.testing.assert_array_equal(world['rabbit'].genome[child[0]], parent_genome)
    assert world['rabbit'].generation[child[0]] == 1


def test_predator_catches_adjacent_prey():
    cfg = small_config()
    cfg.species[0].min_population = 0
    world = World(cfg)
    world['rabbit'].keep(np.arange(len(world['rabbit'])) == 0)
    world['fox'].keep(np.arange(len(world['fox'])) == 0)
    world['rabbit'].genome[:] = 0.0
    world['fox'].genome[:] = 0.0
    world['rabbit'].pos[0] = [10.0, 10.0]
    world['fox'].pos[0] = [10.3, 10.0]
    world['rabbit'].heading[:] = 0.0
    world['fox'].heading[:] = 0.0
    energy = world['fox'].energy[0]
    ev = world.step()
    assert ev.get('rabbit', 'eaten') == 1 and ev.get('fox', 'catches') == 1
    assert len(world['rabbit']) == 0
    assert world['fox'].energy[0] > energy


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
    np.testing.assert_array_equal(world['rabbit'].pos, clone['rabbit'].pos)
    assert world.tick == clone.tick


def test_resumed_run_matches_uninterrupted_run_with_immigration(tmp_path):
    """The immigration cooldown and the archived gene pool must survive a checkpoint."""
    from evolvarium.run import load_world, save_checkpoint

    cfg = load_config("configs/ocean.yaml")
    cfg.world.width, cfg.world.height = 50, 40
    for sc, n in zip(cfg.species, (60, 8, 2)):
        sc.initial = n
        sc.min_population = n + 10  # always below the floor: immigration on every cooldown
    world = World(cfg)
    for _ in range(260):
        world.step()
    save_checkpoint(world, tmp_path / "c.npz")
    clone = load_world(tmp_path / "c.npz", cfg)
    immigrants = 0
    for _ in range(320):
        a, b = world.step(), clone.step()
        immigrants += sum(a.get(p.name, "immigrants") for p in world.populations)
        assert [len(p) for p in world.populations] == [len(p) for p in clone.populations]
    assert immigrants > 0
    for pa, pb in zip(world.populations, clone.populations):
        np.testing.assert_array_equal(pa.pos, pb.pos)


def test_three_level_food_chain_and_barren_refuge():
    from evolvarium.config import load_config

    cfg = load_config("configs/ocean.yaml")
    world = World(cfg)
    names = [p.name for p in world.populations]
    assert names == ["sardine", "tuna", "shark"]
    assert world.food == [[], [0], [1]]
    # tunas sense sardines (food) and sharks (threat); sharks only sense tunas and each other
    assert any("requin" in label for label in world.input_labels(1))
    assert not any("sardine" in label for label in world.input_labels(2))
    for _ in range(100):
        world.step()
    for name in ("tuna", "shark"):
        assert not world.on_barren(world[name].pos).any()
