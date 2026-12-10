"""IRLHF reward for OGPO (ogpo/irlhf_reward.py): WGAN f + frozen Robometer progress, takeover ramp."""
import numpy as np
import pytest

from ogpo.irlhf_reward import IRLHFReward
from ogpo.utils.datasets import ReplayBuffer
from ogpo.wgan_reward import WGANReward
from tests.test_wgan_reward import demos


def replay(successes=2, failures=6, length=5, dim=3, size=128):
    template = dict(observations=np.zeros(dim, np.float32), next_observations=np.zeros(dim, np.float32),
                    actions=np.zeros(2, np.float32), rewards=np.float32(0), terminals=np.float32(0),
                    masks=np.float32(1), rbm_progress=np.float32(0))
    rb = ReplayBuffer.create(template, size, numpy_rng=np.random.default_rng(8))
    rng = np.random.default_rng(1)
    for outcome in [1] * successes + [0] * failures:
        centre = .8 if outcome else -1.
        for step in range(length):
            o = (centre + rng.normal(0, .1, dim)).astype(np.float32)
            last = step == length - 1
            rb.add_transition(dict(observations=o, next_observations=o + .05, actions=np.zeros(2, np.float32),
                                   rewards=float(outcome and last), terminals=float(last),
                                   masks=float(not (outcome and last)), is_success=float(outcome),
                                   rbm_progress=np.float32((step + 1) / length * (.9 if outcome else .5))))
    return rb


def trained(ramp_start=100, ramp_steps=50, h_coeff=.2, steps=150):
    rb = replay()
    kw = dict(batch_size=32, gp_coeff=10., hidden_dims=(32, 32), learning_rate=1e-3, success_positive_gate=0.,
              success_positive_ramp=0.)
    r = IRLHFReward(3, 0, demos(), h_coeff=h_coeff, ramp_start=ramp_start, ramp_steps=ramp_steps, **kw)
    w = WGANReward(3, 0, demos(), **kw)
    for _ in range(steps):
        r.update(rb)
        w.update(rb)
    return r, w, rb


def test_ramp_schedule():
    r = IRLHFReward(3, 0, demos(), ramp_start=100, ramp_steps=50)
    assert [r.ramp_w(s) for s in (0, 100, 125, 150, 1000)] == [0., 0., .5, 1., 1.]
    assert IRLHFReward(3, 0, demos(), ramp_steps=0).ramp_w(0) == 1.   # no ramp = plain IRLHF


def test_w1_is_wgan_reward_plus_h_term_and_learner_level_tracks_negatives():
    r, w, rb = trained()
    r.set_step(10_000)                                             # past the ramp: w = 1
    o, n, p = rb['observations'][:40], rb['next_observations'][:40], rb['rbm_progress'][:40]
    zeros = np.zeros(40, np.float32)
    # Same seed and batches -> same critic, so the f term equals the WGAN arm's reward.
    np.testing.assert_allclose(r(o, None, zeros, n, aux=p), w(o, None, zeros, n) + .2 * (p - 1), atol=1e-5)
    assert r.learner_level < r.level                              # run's own transitions sit below the expert


def test_w0_keeps_the_level_and_removes_f_ranking():
    r, _, rb = trained()
    r.set_step(0)                                                  # before the ramp: w = 0
    o, n, p = rb['observations'][:40], rb['next_observations'][:40], rb['rbm_progress'][:40]
    got = r(o, None, np.zeros(40, np.float32), n, aux=p)
    level_term = r.scale * np.clip(r.learner_level - r.level, -r.clip, r.clip)
    np.testing.assert_allclose(got, level_term + .2 * (p - 1), atol=1e-5)
    # Halfway: f's variation at weight 0.5 around the same level.
    r.set_step(125)
    params = r.reward_params()
    half = r.f_term(params, o, n)
    full = r.f_term({**params, 'w': np.float32(1.)}, o, n)
    np.testing.assert_allclose(half - level_term, .5 * (full - level_term), atol=1e-4)


def test_replay_sampling_passes_stored_progress():
    r, _, rb = trained()
    rb.reward_fn = r
    r.set_step(0)
    batch = rb.sample_sequence(16, sequence_length=4, discount=.99)
    assert np.isfinite(np.asarray(batch['rewards'])).all()
    # Without the progress column the reward refuses to guess.
    with pytest.raises(ValueError):
        r(rb['observations'][:2], None, np.zeros(2), rb['next_observations'][:2])
    with pytest.raises(ValueError):
        r.h_term(np.array([1.5]))


def test_relabeler_and_drift_diagnostics():
    r, _, rb = trained()
    r.set_step(125)
    r.log_every = 1
    for _ in range(3):
        r.update(rb)
        r.log_due()
    fn = r.relabeler(r.history[-1])
    assert fn.aux_key == 'rbm_progress' and fn.needs_next_observations
    rb.reward_fn = fn
    rb.sample_sequence(8, sequence_length=4, discount=.99)
    d = r.drift(rb)
    for key in r.diagnostic_keys():
        if key.startswith('qlag'):
            continue
        assert key in d, key
    assert d['ramp_w_now'] == .5 and np.isfinite(d['h_f_raw_std_ratio'])


def test_runner_stores_progress_and_ramps(tmp_path, monkeypatch):
    import csv
    import gymnasium as gym
    from envs.env_utils import EpisodeMonitor
    from ogpo.runners import online_rl_runner as runner
    from ogpo.utils.datasets import Dataset
    from ogpo.utils.log_utils import CsvLogger

    class Env(gym.Env):
        cfg = {'reward': 'irlhf', 'eval_logging': {'enabled': False},
               'wgan': {'batch_size': 8, 'hidden_dims': [16], 'log_every': 4, 'snapshot_every': 1,
                        'drift_lags': [1], 'probe_size': 8, 'success_positive_gate': 0., 'success_positive_ramp': 0.},
               'irlhf': {'h_coeff': .2, 'ramp_start': 9, 'ramp_steps': 10}}
        observation_space = gym.spaces.Box(-1., 1., (3,), dtype=np.float32)
        action_space = gym.spaces.Box(-1., 1., (2,), dtype=np.float32)
        episodes = 0
        t = 0

        def reset(self, **kwargs):
            self.episodes += 1
            self.t = 0
            return np.full(3, self.episodes % 2, dtype=np.float32), {}

        def step(self, action):
            self.t += 1
            done = self.t == 3
            success = done and self.episodes % 2 == 1
            return (np.full(3, self.episodes % 2, dtype=np.float32), float(success), bool(success),
                    bool(done and not success), {'success': float(success), 'robometer_progress': self.t / 4})

    class Agent:
        config = {'use_state': 'proprio'}

        def sample_actions(self, observations, rng):
            return np.zeros(8, np.float32)

        def compute_flow_actions(self, **kwargs):
            return np.zeros(8, np.float32)

        def batch_update(self, batch, batch_success, success_flag):
            return self, {'loss': 0.}

    class Logger:
        def __init__(self):
            self.csv = CsvLogger(str(tmp_path / 'wgan.csv'))

        def log(self, metrics, prefix, step):
            if prefix == 'wgan':
                self.csv.log(metrics, step=step)

    monkeypatch.setattr(runner, 'log_memory', lambda *a, **k: None)
    monkeypatch.setattr(runner, 'save_agent', lambda *a, **k: None)
    monkeypatch.setattr(runner, '_run_evaluation', lambda *a, **k: {'success': 0.})
    d = demos(n_demo=2, length=4)
    ds = Dataset.create(observations=d['observations'], actions=np.zeros((8, 2), np.float32),
                        rewards=np.zeros(8, np.float32), next_observations=d['next_observations'],
                        terminals=d['terminals'], masks=np.ones(8, np.float32))
    _, _, _, rb = runner.run_online_rl(Agent(), EpisodeMonitor(Env()), None, None, ds, {}, Logger(), str(tmp_path),
                                       'ogpo', online_steps=24, start_training=9, batch_size=1, horizon_length=4,
                                       discount=.99, use_success_buffer=False, n_eval_envs=1, eval_interval=0,
                                       eval_episodes=1, save_interval=0, buffer_size=64, force_jax_sync=False,
                                       encode_fn=lambda *a: None)
    assert rb.reward_fn.__class__.__name__ == 'IRLHFReward' and rb.reward_fn.ready
    np.testing.assert_allclose(rb['rbm_progress'][:6], [.25, .5, .75] * 2)
    rows = list(csv.DictReader((tmp_path / 'wgan.csv').open()))
    assert rows and all(k in rows[0] for k in ('ramp_w', 'learner_level', 'ramp_w_now', 'h_f_raw_std_ratio'))
    assert float(rows[-1]['ramp_w_now']) == 1.
    assert (tmp_path / 'irlhf_reward.msgpack').exists() and (tmp_path / 'irlhf_snapshots' / 'manifest.jsonl').exists()


def test_bc_scale_follows_the_ramp_only_when_asked():
    r = IRLHFReward(3, 0, demos(), ramp_start=100, ramp_steps=50, bc_follows_ramp=True)
    assert [r.bc_scale(s) for s in (0, 100, 125, 150, 900)] == [1., 1., .5, 0., 0.]
    r.set_step(125)
    assert r.bc_scale() == .5 and r.bc_scale() == 1. - r.ramp_w()
    off = IRLHFReward(3, 0, demos(), ramp_start=100, ramp_steps=50)
    assert not off.bc_follows_ramp and [off.bc_scale(s) for s in (0, 125, 900)] == [1., 1., 1.]


def test_actor_loss_scales_the_bc_coefficient_from_the_batch():
    import inspect
    from ogpo.agents import ogpo as agent_module
    src = inspect.getsource(agent_module.OGPOAgent.actor_loss)
    assert "jnp.mean(batch[\x27bc_scale\x27]) if \x27bc_scale\x27 in batch else 1.0" in src
    assert "self.config.bc_coeff * bc_scale * bc_loss" in src
