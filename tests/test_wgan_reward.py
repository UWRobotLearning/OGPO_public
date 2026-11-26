"""MPAIL2-style WGAN + success-frame reward for OGPO (ogpo/wgan_reward.py)."""
import csv
import json
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from ogpo.wgan_reward import WGANReward, _gradient_penalty
from ogpo.utils.datasets import ReplayBuffer


def demos(n_demo=4, length=5, dim=3):
    obs = np.ones((n_demo * length, dim), np.float32) + np.random.default_rng(0).normal(0, .1, (n_demo * length, dim)).astype(np.float32)
    terminals = np.zeros(n_demo * length, np.float32)
    terminals[length - 1::length] = 1
    return {'observations': obs, 'next_observations': obs + .05, 'terminals': terminals}


def replay(successes=0, failures=4, length=5, dim=3, size=128):
    template = dict(observations=np.zeros(dim, np.float32), next_observations=np.zeros(dim, np.float32),
                    actions=np.zeros(2, np.float32), rewards=np.float32(0),
                    terminals=np.float32(0), masks=np.float32(1))
    rb = ReplayBuffer.create(template, size, numpy_rng=np.random.default_rng(8))
    rng = np.random.default_rng(1)
    for outcome in [1] * successes + [0] * failures:
        centre = .8 if outcome else -1.
        for step in range(length):
            o = (centre + rng.normal(0, .1, dim)).astype(np.float32)
            last = step == length - 1
            rb.add_transition(dict(observations=o, next_observations=o + .05, actions=np.zeros(2, np.float32),
                                   rewards=float(outcome and last), terminals=float(last),
                                   masks=float(not (outcome and last)), is_success=float(outcome)))
    return rb


def test_gradient_penalty_is_exact_for_a_linear_critic():
    w = jnp.array([3., 4.])  # ||w|| = 5 everywhere
    pos, neg = jnp.ones((7, 2)), -jnp.ones((7, 2))
    gp, gnorm = _gradient_penalty(lambda x: x @ w, pos, neg, jax.random.PRNGKey(0), 1.)
    np.testing.assert_allclose(gp, 16., rtol=1e-5)
    np.testing.assert_allclose(gnorm, 5., rtol=1e-5)


def test_critic_learns_demo_over_learner_and_centres_on_expert():
    rb = replay(failures=6)
    w = WGANReward(3, 0, demos(), batch_size=32, gp_coeff=10., success_frame=False,
                   hidden_dims=(32, 32), learning_rate=1e-3)
    assert not w.ready
    np.testing.assert_array_equal(w(np.zeros((2, 3)), None, np.array([0., 1.]), np.zeros((2, 3))), [0., 0.])
    for _ in range(200):
        info = w.update(rb)
    assert info['wgan_margin'] > 0 and w.ready
    d = demos()
    r_demo = w(d['observations'], None, np.zeros(len(d['observations'])), d['next_observations'])
    r_neg = w(rb['observations'][:30], None, np.zeros(30), rb['next_observations'][:30])
    assert r_demo.mean() > r_neg.mean()
    assert abs(r_demo.mean()) < abs(r_neg.mean())  # centred: expert level ~ 0
    assert np.abs(r_neg).max() <= w.scale * w.clip + 1e-6


def test_success_positive_gate_and_ramp():
    w = WGANReward(3, 0, demos(), success_positive_frac=.5, success_positive_gate=.2, success_positive_ramp=.2)
    assert w.success_positive_frac_now(replay(successes=1, failures=9)) == 0.      # share 0.1 < gate
    np.testing.assert_allclose(w.success_positive_frac_now(replay(successes=3, failures=7)), .25)  # halfway
    assert w.success_positive_frac_now(replay(successes=5, failures=5)) == .5      # past gate + ramp


def test_batch_excludes_success_rows_from_negatives_and_frames_from_sf_negatives():
    rb = replay(successes=5, failures=5)
    w = WGANReward(3, 0, demos(), batch_size=64, success_positive_gate=0., success_positive_ramp=0.)
    batch, stats = w._batch(rb)
    succ_x = rb['observations'][np.flatnonzero(rb._traj_success_mask[:rb.size])]
    frame_x = rb['observations'][np.flatnonzero(rb._traj_success_mask[:rb.size] & (rb['terminals'][:rb.size] > 0))]
    is_in = lambda rows, pool: np.array([np.any(np.all(np.isclose(r, pool), -1)) for r in rows])
    assert not is_in(batch['neg_o'], succ_x).any()                  # success_feedback exclusion
    assert not is_in(batch['sf_neg_o'], frame_x).any()              # minus success-frame rows
    assert is_in(batch['sf_neg_o'], succ_x).any()                   # but before the exclusion
    assert batch['pos_is_demo'].sum() == 64 - 32 and stats['success_positive_frac_eff'] == .5
    demo_frames = w.demo_obs[w.demo_sf]
    assert (is_in(batch['sf_pos_o'], demo_frames) | is_in(batch['sf_pos_o'], frame_x)).all()
    assert 0 < stats['sf_pos_demo_share'] < 1


def test_success_frame_term_trains_and_logs():
    rb = replay(successes=3, failures=5)
    w = WGANReward(3, 0, demos(), batch_size=32, hidden_dims=(32,), gp_coeff=10., learning_rate=1e-3)
    for _ in range(50):
        info = w.update(rb)
    for k in ('sf_margin', 'sf_gp_loss', 'sf_minus_demo', 'wgan_margin', 'expert_level', 'gp_grad_norm'):
        assert np.isfinite(info[k])


def test_replay_relabeling_passes_next_observations():
    rb = replay(failures=4)
    w = WGANReward(3, 0, demos(), batch_size=16, hidden_dims=(16,), success_frame=False)
    w.update(rb)
    rb.reward_fn = w
    a = rb.sample_sequence(4, 3, .99)
    rb['next_observations'][:rb.size] += 5.   # only s' changes
    rb.numpy_rng = np.random.default_rng(8)
    rb2 = rb
    b = rb2.sample_sequence(4, 3, .99)
    assert not np.allclose(a['rewards'], b['rewards'])
    assert rb['rewards'][:rb.size].sum() == 0   # stored outcomes untouched


def test_q_bounds_for_wgan(tmp_path):
    from ogpo.utils.main_helper import get_q_bounds
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps({'reward': 'wgan', 'wgan': {'scale': .05, 'clip': 20}}))
    with patch.dict('os.environ', {'OGPO_LIBERO_SPEC': str(path)}):
        np.testing.assert_allclose(get_q_bounds('libero-90-task02-image', .99), [-100, 100])


def test_diagnostics_lag_and_q_lag_on_a_real_agent():
    from ogpo.agents.ogpo import OGPOAgent
    from ogpo.runners.online_rl_runner import _critic_eval, _learned_reward_q_lag
    from ogpo.utils.config_loader import load_config, config_to_agent_dict
    config = load_config('ogpo', {'agent.q_variance_reduction': True, 'agent.q_vr_num_samples': 4})
    ac = config_to_agent_dict(config)
    ac['q_min'], ac['q_max'] = -100., 100.
    agent = OGPOAgent.create(0, jnp.zeros(3), jnp.zeros(2), ac, ac.get('adv_clip_min'))
    rb = replay(successes=2, failures=6)
    w = WGANReward(3, 0, demos(), batch_size=16, hidden_dims=(16,), log_every=2, drift_lags=(1,),
                   learning_rate=1e-2)
    for _ in range(4):
        w.update(rb)
        w.log_due()
    assert w.updates_done == 2 and w.lagged(1) is not None
    out = w.drift(rb)
    assert out['drift_mae_lag1'] > 0
    rb.reward_fn = w
    key = jax.random.PRNGKey(0)
    q = _learned_reward_q_lag(rb, w, 8, ac['horizon_length'], .99,
                              lambda b: _critic_eval(agent, b, key)[1]['td_loss'])
    assert np.isfinite(q['qlag_td_current']) and np.isfinite(q['qlag_ratio_lag1'])
    assert rb.reward_fn is w


def test_runner_trains_wgan_relabels_and_logs(tmp_path, monkeypatch):
    from ogpo.runners import online_rl_runner as runner
    from ogpo.utils.datasets import Dataset
    from ogpo.utils.log_utils import CsvLogger
    import gymnasium as gym
    from envs.env_utils import EpisodeMonitor

    class Env(gym.Env):
        cfg = {'reward': 'wgan', 'eval_logging': {'enabled': False},
               'wgan': {'batch_size': 8, 'hidden_dims': [16], 'log_every': 4, 'snapshot_every': 1,
                        'drift_lags': [1], 'probe_size': 8, 'success_positive_gate': 0., 'success_positive_ramp': 0.}}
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
        batches = []

        def sample_actions(self, observations, rng):
            return np.zeros(8, np.float32)

        def compute_flow_actions(self, **kwargs):
            return np.zeros(8, np.float32)

        def batch_update(self, batch, batch_success, success_flag):
            self.batches.append(np.array(batch['rewards']))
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
    agent, logger = Agent(), Logger()
    _, _, _, rb = runner.run_online_rl(agent, EpisodeMonitor(Env()), None, None, ds, {}, logger, str(tmp_path), 'ogpo',
                                       online_steps=24, start_training=9, batch_size=1, horizon_length=4, discount=.99,
                                       use_success_buffer=False, n_eval_envs=1, eval_interval=0, eval_episodes=1,
                                       save_interval=0, buffer_size=64, force_jax_sync=False, encode_fn=lambda *a: None)
    assert rb.reward_fn.__class__.__name__ == 'WGANReward' and rb.reward_fn.ready
    assert rb._traj_success_mask[:3].all() and not rb._traj_success_mask[3:6].any()
    rows = list(csv.DictReader((tmp_path / 'wgan.csv').open()))
    assert len(rows) >= 2
    for key in ('wgan_margin', 'sf_margin', 'expert_level', 'drift_mae_lag1', 'qlag_td_current'):
        assert key in rows[0]
    assert (tmp_path / 'wgan_reward.msgpack').exists()
    manifest = [json.loads(l) for l in (tmp_path / 'wgan_snapshots' / 'manifest.jsonl').open()]
    assert len(manifest) == len(rows) and all((tmp_path / 'wgan_snapshots' / m['file']).exists() for m in manifest)
    # The OGPO batches carry the learned reward, not the raw 0/1 outcomes.
    raw = np.array([0., 1.])
    assert any(np.min(np.abs(b[..., None] - raw), -1).max() > 1e-6 for b in agent.batches)


def test_demo_success_frames_use_the_transition_into_the_final_frame():
    d = demos(n_demo=2, length=4)
    # OGPO's encoded demos: the terminal row's next observation is itself.
    d['next_observations'] = np.concatenate([d['observations'][1:], d['observations'][-1:]])
    for t in np.flatnonzero(d['terminals']):
        d['next_observations'][t] = d['observations'][t]
    w = WGANReward(3, 0, d)
    np.testing.assert_array_equal(w.demo_sf, [2, 6])
    # Demos with real next observations keep the terminal rows.
    np.testing.assert_array_equal(WGANReward(3, 0, demos(n_demo=2, length=4)).demo_sf, [3, 7])


def test_saturation_fraction_reports_a_too_small_clip():
    rb = replay(failures=6)
    tight = WGANReward(3, 0, demos(), batch_size=32, hidden_dims=(32,), gp_coeff=10., learning_rate=1e-3,
                       success_frame=False, clip=1e-3, scale=1., log_every=1, drift_lags=(1,), probe_size=16)
    wide = WGANReward(3, 0, demos(), batch_size=32, hidden_dims=(32,), gp_coeff=10., learning_rate=1e-3,
                      success_frame=False, clip=1e6, scale=1., log_every=1, drift_lags=(1,), probe_size=16)
    for w in (tight, wide):
        for _ in range(30):
            w.update(rb)
            w.log_due()
    assert tight.drift(rb)['reward_saturated_frac'] == 1.0
    assert wide.drift(rb)['reward_saturated_frac'] == 0.0
    assert set(wide.drift(rb)) <= set(wide.diagnostic_keys())
