"""Numerical checks of H5 sampling, channel folding and the fixed PPO interface."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trust_region_irl.algorithms.spirl.flax_full_jit import h5
from trust_region_irl.algorithms.spirl.flax_full_jit.byol import BYOL
from trust_region_irl.algorithms.spirl.flax_full_jit.default_config import get_config
from trust_region_irl.algorithms.spirl.flax_full_jit.spirl import SPIRL


def params(net, seed, width=24):
    x = jnp.zeros(width)
    p = net.init(jax.random.PRNGKey(seed), x, jnp.zeros(2), x)["params"]
    return dict(p, theta=jax.random.normal(jax.random.PRNGKey(seed + 11), (64,)))


def predict(net, base, path, x):
    cfg = get_config("spirl.flax_full_jit")
    cfg.reward_export_npz = str(path) if path else ""
    agent = SimpleNamespace(discriminator=net, entropy_coef=.001, config=SimpleNamespace(algorithm=cfg),
                            corrected_reward_state=SimpleNamespace(params={"params": base}))
    fn = SPIRL.make_reward_function_fc(agent)
    return jax.jit(fn)(base["theta"], x, jnp.zeros((*x.shape[:-1], 2)), x, jnp.zeros(x.shape[:-1]), None)


@pytest.mark.parametrize("width,indices,quat", [(24, tuple(range(7)), 3), (43, tuple(range(29)), -1),
                                              (256, (0, 1, *range(16, 256)), -1)])
def test_h5(tmp_path, width, indices, quat):
    net = BYOL(input_indices=indices, quat_index=quat)
    a, b = params(net, 0, width), params(net, 1, width)
    x = jax.random.normal(jax.random.PRNGKey(5), (3, 5, width))
    stacked = jax.tree.map(lambda u, v: jnp.stack([u, v]), a, b)
    def step(state, p):
        return h5.update(state, p, 1000.), None

    state, _ = jax.lax.scan(step, h5.init(a, "both", 2), stacked)
    h5.save(tmp_path, state, [10, 20], net, 64, .001)
    scores = [net.apply({"params": p}, x, jnp.zeros((3, 5, 2)), method=net._reward) for p in (a, b)]
    np.testing.assert_allclose(predict(net, a, None, x), .001 * scores[0], atol=2e-7)
    np.testing.assert_allclose(predict(net, a, tmp_path / "h5.npz", x), np.mean(scores, axis=0), atol=2e-5)
    merged = predict(net, a, tmp_path / "h5_channel_merge.npz", x)
    assert merged.shape == (3, 5) and np.isfinite(merged).all()
    with np.load(tmp_path / "h5_channel_merge.npz") as data:
        w = np.stack([np.asarray(p["online_enc3"]["kernel"]) @ np.asarray(p["theta"]) for p in (a, b)])
        np.testing.assert_allclose(data["encoder.online_enc3.kernel"][0, :, 0], w.mean(0) * 1000, atol=.002)
        layers = np.stack([np.asarray(p["online_enc2"]["kernel"]) for p in (a, b)])
        expected = (layers * abs(w[:, None, :])).sum(0) / abs(w).sum(0)
        np.testing.assert_allclose(data["encoder.online_enc2.kernel"][0], expected, atol=2e-5)
    with pytest.raises(ValueError, match="quaternion"):
        h5.load(tmp_path / "h5.npz", BYOL(input_indices=indices, quat_index=quat + 1), {"params": a}, .001)


@pytest.mark.parametrize("mode,filename", [("channel", "h5_channel_merge.npz"), ("h5", "h5.npz")])
def test_identical_snapshots(tmp_path, mode, filename):
    net = BYOL(input_indices=tuple(range(7)))
    p = params(net, 3)
    x = jax.random.normal(jax.random.PRNGKey(9), (3, 24))
    for zero in [False, True]:
        if zero:
            p = dict(p, theta=jnp.zeros_like(p["theta"]))
        state = h5.init(p, mode, 2)
        assert ("members" in state) == (mode == "h5")
        for _ in range(2):
            state = h5.update(state, p, 1000.)
        h5.save(tmp_path, state, [10, 20], net, 64, .001)
        expected = net.apply({"params": p}, x, jnp.zeros((3, 2)), method=net._reward)
        np.testing.assert_allclose(predict(net, p, tmp_path / filename, x), expected, atol=2e-5)



def test_spirl_export_training(tmp_path):
    """Run four small SPIRL updates through both nested scans, including checkpoint callbacks."""
    from typing import NamedTuple
    from ml_collections import ConfigDict
    from rl_x.environments.action_space_type import ActionSpaceType
    from rl_x.environments.observation_space_type import ObservationSpaceType

    class State(NamedTuple):
        next_observation: object
        actual_next_observation: object
        terminated: object
        truncated: object
        reward: object
        info: dict

    class Env:
        general_properties = SimpleNamespace(action_space_type=ActionSpaceType.CONTINUOUS,
                                             observation_space_type=ObservationSpaceType.FLAT_VALUES)
        single_action_space = SimpleNamespace(shape=(2,), low=-jnp.ones(2), high=jnp.ones(2),
                                             sample=lambda key: jnp.zeros(2))
        single_observation_space = SimpleNamespace(shape=(7,))
        encoder_input_indices = tuple(range(7))
        horizon = 16

        def reset(self, keys, eval_mode):
            x = jnp.ones((len(keys), 7))
            done = jnp.zeros(len(keys), dtype=bool)
            return State(x, x, done, done, jnp.zeros(len(keys)), {})

        def step(self, state, action):
            x = state.next_observation.at[:, :2].add(.01 * action)
            return state._replace(next_observation=x, actual_next_observation=x)

        def feature_from_transition(self, x, action):
            return x

    data = tmp_path / "demo.npz"
    x = np.random.default_rng(42).normal(size=(32, 7)).astype('float32')
    np.savez(data, states=x, next_states=x, actions=np.zeros((32, 2)), absorbing=np.zeros(32))
    cfg = ConfigDict(dict(algorithm=get_config("spirl.flax_full_jit"),
                          environment=dict(nr_envs=2, render=False, seed=3),
                          runner=dict(track_tb=False, track_console=False, track_wandb=False, save_model=True)))
    cfg.algorithm.update(dict(nr_steps=8, total_timesteps=64, evaluation_and_save_frequency=32,
                              pretrain_env_steps=0, evaluation_active=False, nr_epochs=1, nr_epochs_disc=1,
                              minibatch_size=16, data_path=str(data), h5_export="both", h5_every=2))
    learner = SPIRL(cfg, Env(), Env(), str(tmp_path), None)
    snapshots = []
    learner.save = lambda policy, critic, disc, corrected: snapshots.append(disc.params["params"])
    learner.train()
    jax.effects_barrier()
    assert len(snapshots) == 2
    with np.load(tmp_path / "models/h5.npz") as saved:
        np.testing.assert_array_equal(saved["meta.iterations"], [2, 4])
        np.testing.assert_allclose(saved["theta"], np.stack([s["theta"] for s in snapshots]) * 1000, atol=1e-5)
    assert (tmp_path / "models/h5_channel_merge.npz").is_file()

    # The export runs alongside the learner and must not feed back into its updates.
    cfg.algorithm.h5_export = ""
    baseline = SPIRL(cfg, Env(), Env(), str(tmp_path / "baseline"), None)
    baseline.save = lambda *args: None
    baseline.train()
    jax.effects_barrier()
    np.testing.assert_allclose(np.load(tmp_path / "baseline/models/theta_matrix.npy"),
                               np.load(tmp_path / "models/theta_matrix.npy"), rtol=1e-5, atol=1e-6)
    assert not (tmp_path / "baseline/models/h5.npz").exists()
