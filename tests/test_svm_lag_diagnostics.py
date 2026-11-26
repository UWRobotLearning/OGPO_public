"""Discriminator snapshots, reward drift and critic-lag diagnostics for learned rewards."""
import csv
import json

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from ogpo.success_visitation import SuccessVisitation
from ogpo.runners.online_rl_runner import _learned_reward_q_lag
from tests.test_success_visitation import replay


def leaves_equal(a, b):
    return all(np.array_equal(np.asarray(x), np.asarray(y))
               for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def test_history_tracks_completed_updates_and_lags():
    rb = replay()
    svm = SuccessVisitation(3, 2, 100, gradient_steps=3, drift_lags=(1, 2))
    after = []
    for _ in range(4):
        svm.update(rb)
        after.append(jax.device_get(svm.state.params))
    assert svm.updates_done == 4 and len(svm.history) == 3
    assert leaves_equal(svm.history[-1], after[3])
    assert leaves_equal(svm.lagged(1), after[2]) and leaves_equal(svm.lagged(2), after[1])
    assert svm.lagged(3) is None


def test_skipped_update_is_not_a_completed_update():
    rb = replay()
    rb.size = 8  # one class only
    svm = SuccessVisitation(3, 2, 100)
    svm.update(rb)
    assert svm.updates_done == 0 and not svm.history


def test_drift_identity_and_undefined_lags():
    rb = replay()
    svm = SuccessVisitation(3, 2, 100, gradient_steps=5, drift_lags=(1, 3), probe_size=16)
    svm.update(rb)
    svm.history.append(svm.history[-1])  # same parameters at lag 1
    out = svm.drift(rb)
    assert out['drift_mae_lag1'] == 0
    assert np.isnan(out['drift_mae_lag3']) and np.isnan(out['drift_pearson_lag3'])
    assert set(out) <= set(svm.diagnostic_keys())


def test_drift_detects_a_changed_reward():
    rb = replay()
    # Distinct observations so the probe has spread.
    rb['observations'][:16] = np.random.default_rng(0).normal(size=(16, 3)).astype(np.float32)
    svm = SuccessVisitation(3, 2, 100, gradient_steps=20, drift_lags=(1,), probe_size=16)
    svm.update(rb)
    svm.update(rb)
    out = svm.drift(rb)
    assert out['drift_mae_lag1'] > 0
    assert -1 <= out['drift_pearson_lag1'] <= 1 and -1 <= out['drift_spearman_lag1'] <= 1


def test_snapshot_is_versioned_params_only_with_manifest(tmp_path):
    rb = replay()
    svm = SuccessVisitation(3, 2, 100, gradient_steps=2)
    svm.update(rb)
    first = svm.snapshot(tmp_path, 1000)
    svm.update(rb)
    second = svm.snapshot(tmp_path, 2000)
    assert first != second and first.exists() and second.exists()
    restored = serialization.from_bytes(jax.device_get(svm.state.params), second.read_bytes())
    assert leaves_equal(restored, svm.state.params)
    rows = [json.loads(line) for line in (tmp_path / 'svm_snapshots' / 'manifest.jsonl').open()]
    assert [r['physical_step'] for r in rows] == [1000, 2000]
    assert [r['completed_updates'] for r in rows] == [1, 2]
    assert rows[-1]['optimizer_steps'] == 4


def test_q_lag_uses_one_batch_and_restores_replay_state():
    rb = replay()
    svm = SuccessVisitation(3, 2, 100, gradient_steps=1, drift_lags=(1,))
    svm.update(rb)
    svm.update(rb)
    rb.reward_fn = svm.reward
    seen = []

    def loss_fn(batch):
        seen.append((batch['observations'].copy(), batch['rewards'].copy()))
        return float(np.mean(batch['rewards'][:, -1] ** 2)) + 1.0

    state = dict(rb.numpy_rng.bit_generator.state)
    out = _learned_reward_q_lag(rb, svm, 4, 4, .99, loss_fn)
    assert len(seen) == 2
    np.testing.assert_array_equal(seen[0][0], seen[1][0])  # same transitions
    assert not np.array_equal(seen[0][1], seen[1][1])     # different reward versions
    assert out['qlag_td_lag1'] / out['qlag_td_current'] == out['qlag_ratio_lag1']
    assert rb.numpy_rng.bit_generator.state == state and rb.reward_fn == svm.reward


def test_q_lag_is_nan_without_history():
    rb = replay()
    svm = SuccessVisitation(3, 2, 100, drift_lags=(1,))
    out = _learned_reward_q_lag(rb, svm, 4, 4, .99, lambda b: 1.0)
    assert all(np.isnan(v) for v in out.values())


def test_critic_eval_runs_on_a_real_agent_and_replay_sample():
    from ogpo.agents.ogpo import OGPOAgent
    from ogpo.runners.online_rl_runner import _critic_eval
    from ogpo.utils.config_loader import load_config, config_to_agent_dict
    from ogpo.utils.datasets import ReplayBuffer
    config = load_config('ogpo', {'agent.q_variance_reduction': True, 'agent.q_vr_num_samples': 4})
    ac = config_to_agent_dict(config)
    ac['q_min'], ac['q_max'] = -100., 200.
    H = ac['horizon_length']
    agent = OGPOAgent.create(0, jnp.zeros(3), jnp.zeros(2), ac, ac.get('adv_clip_min'))
    template = dict(observations=np.zeros(3, np.float32), next_observations=np.zeros(3, np.float32),
                    actions=np.zeros(2, np.float32), rewards=np.float32(0),
                    terminals=np.float32(0), masks=np.float32(1))
    rb = ReplayBuffer.create(template, 64, numpy_rng=np.random.default_rng(1))
    rng = np.random.default_rng(2)
    for t in range(40):
        rb.add_transition(dict(observations=rng.normal(size=3).astype(np.float32),
                               next_observations=rng.normal(size=3).astype(np.float32),
                               actions=rng.uniform(-1, 1, 2).astype(np.float32),
                               rewards=float(t % 20 == 19), terminals=float(t % 20 == 19),
                               masks=float(t % 20 != 19), is_success=float(t >= 20)))
    svm = SuccessVisitation(3, 2, 0, gradient_steps=2, drift_lags=(1,))
    svm.update(rb)
    svm.update(rb)
    rb.reward_fn = svm.reward
    key = jax.random.PRNGKey(0)
    out = _learned_reward_q_lag(rb, svm, 8, H, .99, lambda b: _critic_eval(agent, b, key)[1]['td_loss'])
    assert np.isfinite(out['qlag_td_current']) and np.isfinite(out['qlag_ratio_lag1'])


def test_runner_logs_fixed_diagnostic_columns_and_snapshots(tmp_path, monkeypatch):
    from ogpo.runners import online_rl_runner as runner
    from ogpo.utils.datasets import Dataset
    from ogpo.utils.log_utils import CsvLogger
    import gymnasium as gym
    from envs.env_utils import EpisodeMonitor

    class Env(gym.Env):
        cfg = {'reward': 'svm', 'eval_logging': {'enabled': False},
               'svm': {'gradient_steps': 1, 'update_every': 4, 'snapshot_every': 1,
                       'drift_lags': [1, 2], 'probe_size': 8}}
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
                    bool(done and not success), {'success': float(success)})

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
            self.csv = CsvLogger(str(tmp_path / 'svm.csv'))

        def log(self, metrics, prefix, step):
            if prefix == 'svm':
                self.csv.log(metrics, step=step)

    monkeypatch.setattr(runner, 'log_memory', lambda *a, **k: None)
    monkeypatch.setattr(runner, 'save_agent', lambda *a, **k: None)
    monkeypatch.setattr(runner, '_run_evaluation', lambda *a, **k: {'success': 0.})
    ds = Dataset.create(observations=np.zeros((8, 3), np.float32), actions=np.zeros((8, 2), np.float32),
                        rewards=np.zeros(8, np.float32), next_observations=np.zeros((8, 3), np.float32),
                        terminals=np.array([0, 0, 0, 1, 0, 0, 0, 1], np.float32), masks=np.ones(8, np.float32))
    logger = Logger()
    runner.run_online_rl(Agent(), EpisodeMonitor(Env()), None, None, ds, {}, logger, str(tmp_path), 'ogpo',
                         online_steps=16, start_training=9, batch_size=1, horizon_length=4, discount=.99,
                         use_success_buffer=False, n_eval_envs=1, eval_interval=4, eval_episodes=1,
                         save_interval=0, buffer_size=32, force_jax_sync=False, encode_fn=lambda *a: None)
    logger.csv.close() if hasattr(logger.csv, 'close') else None
    rows = list(csv.DictReader((tmp_path / 'svm.csv').open()))
    assert len(rows) == 4
    for key in ('drift_pearson_lag1', 'drift_mae_lag2', 'qlag_td_current', 'qlag_ratio_lag2'):
        assert key in rows[0]
    assert rows[-1]['drift_mae_lag1'] not in ('', 'nan')  # lag 1 defined once two updates exist
    manifest = [json.loads(l) for l in (tmp_path / 'svm_snapshots' / 'manifest.jsonl').open()]
    assert [m['completed_updates'] for m in manifest] == list(range(1, len(manifest) + 1))
    assert all((tmp_path / 'svm_snapshots' / m['file']).exists() for m in manifest)
