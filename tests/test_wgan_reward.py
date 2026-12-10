"""MPAIL2-style WGAN + success-frame reward for OGPO (ogpo/wgan_reward.py)."""
import csv
import json
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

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


# ---- sf_negatives='success_episodes' (12-04): frame-term negatives from successful episodes only ----

def _is_in(rows, pool):
    return np.array([np.any(np.all(np.isclose(r, pool), -1)) for r in rows])


def test_sf_negatives_success_episodes_draws_only_non_frame_rows_of_successful_episodes():
    rb = replay(successes=3, failures=6)
    w = WGANReward(3, 0, demos(), batch_size=64, sf_negatives='success_episodes')
    batch, stats = w._batch(rb)
    n = rb.size
    succ = rb._traj_success_mask[:n]
    frames = succ & (rb['terminals'][:n] > 0)
    allowed = rb['observations'][np.flatnonzero(succ & ~frames)]
    forbidden = rb['observations'][np.flatnonzero(~succ | frames)]   # failed rows + success frames
    assert _is_in(batch['sf_neg_o'], allowed).all()
    assert not _is_in(batch['sf_neg_o'], forbidden).any()
    assert not _is_in(batch['sf_neg_o'], w.demo_obs).any()            # demos never sfneg
    assert stats['sf_term_active'] == 1. and stats['sf_neg_pool_rows'] == (succ & ~frames).sum() == 12
    np.testing.assert_allclose(stats['sf_neg_replay_success_share'], 12 / (45 - 3))
    # the episode-wise term is untouched by the mode
    assert not _is_in(batch['neg_o'], rb['observations'][np.flatnonzero(succ)]).any()


def test_sf_negatives_success_episodes_skips_the_term_before_the_first_success():
    rb = replay(successes=0, failures=6)
    w = WGANReward(3, 0, demos(), batch_size=32, hidden_dims=(16,), sf_negatives='success_episodes',
                   log_every=1, drift_lags=(1,), probe_size=16)
    batch, stats = w._batch(rb)
    assert 'sf_neg_o' not in batch and stats['sf_term_active'] == 0. and stats['sf_neg_pool_rows'] == 0.
    info = w.update(rb)
    assert np.isfinite(info['wgan_margin']) and w.ready
    for k in ('sf_margin', 'sf_gp_loss', 'sf_minus_demo'):      # columns kept, values NaN
        assert k in info and np.isnan(info[k])
    # once a success arrives the term switches on
    rb2 = replay(successes=2, failures=6)
    info = w.update(rb2)
    assert info['sf_term_active'] == 1. and np.isfinite(info['sf_margin'])


def test_sf_negatives_default_draws_the_same_batches_as_before():
    """Default mode keeps the old pool and the old RNG stream (only extra stats columns)."""
    rb = replay(successes=3, failures=6)
    a = WGANReward(3, 0, demos(), batch_size=32)
    b = WGANReward(3, 0, demos(), batch_size=32, sf_negatives='replay')
    for _ in range(3):
        ba, _ = a._batch(rb)
        bb, sb = b._batch(rb)
        for k in ba:
            np.testing.assert_array_equal(ba[k], bb[k])
    frames = rb._traj_success_mask[:rb.size] & (rb['terminals'][:rb.size] > 0)
    assert sb['sf_neg_pool_rows'] == (~frames).sum()


def test_sf_negatives_rejects_unknown_mode():
    import pytest
    with pytest.raises(ValueError):
        WGANReward(3, 0, demos(), sf_negatives='demos')


def test_sf_negatives_success_episodes_trains_and_ranks_frame_over_its_episode():
    rb = replay(successes=4, failures=6)
    w = WGANReward(3, 0, demos(), batch_size=32, hidden_dims=(32, 32), gp_coeff=10., learning_rate=1e-3,
                   sf_negatives='success_episodes')
    for _ in range(100):
        info = w.update(rb)
    assert np.isfinite(info['sf_margin']) and info['sf_margin'] > 0


# ---- throughput term (wgan.throughput_term) ---------------------------------------------------
def demos_var(lengths=(4, 8, 12, 16), dim=3):
    """Demos of different lengths; column 0 of every row holds its demo's length (to trace rows)."""
    rng = np.random.default_rng(0)
    obs = np.concatenate([np.c_[np.full(L, float(L)), rng.normal(1, .1, (L, dim - 1))] for L in lengths]).astype(np.float32)
    terminals = np.zeros(len(obs), np.float32)
    terminals[np.cumsum(lengths) - 1] = 1
    return {'observations': obs, 'next_observations': obs + .05, 'terminals': terminals}


def replay_var(success_lengths=(3, 6, 9, 20), failures=3, fail_length=10, dim=3, size=256, tag=True, order=None):
    """Column 0 = the episode's length for successful episodes, -1 for failed ones."""
    template = dict(observations=np.zeros(dim, np.float32), next_observations=np.zeros(dim, np.float32),
                    actions=np.zeros(2, np.float32), rewards=np.float32(0), terminals=np.float32(0), masks=np.float32(1))
    rb = ReplayBuffer.create(template, size, numpy_rng=np.random.default_rng(8))
    rng = np.random.default_rng(1)
    episodes = [(1, L) for L in success_lengths] + [(0, fail_length)] * failures
    for outcome, L in (episodes if order is None else [episodes[i] for i in order]):
        for step in range(L):
            o = np.r_[float(L) if outcome else -1., rng.normal(.8 if outcome else -1., .1, dim - 1)].astype(np.float32)
            last = step == L - 1
            rb.add_transition(dict(observations=o, next_observations=o + .05, actions=np.zeros(2, np.float32),
                                   rewards=float(outcome and last), terminals=float(last),
                                   masks=float(not (outcome and last)), is_success=float(outcome)))
    return rb


TP = dict(batch_size=64, success_positive_gate=0., success_positive_ramp=0., throughput_term=True)


def test_throughput_demo_and_replay_episode_lengths():
    w = WGANReward(3, 0, demos_var(), **TP)
    np.testing.assert_array_equal(w.demo_len, w.demo_obs[:, 0].astype(int))
    rb = replay_var(order=[0, 4, 1, 2, 5, 3, 6])      # successes next to each other and split by failures
    lens = w._replay_episode_len(rb)
    np.testing.assert_array_equal(lens, np.maximum(rb['observations'][:rb.size, 0], 0).astype(int))
    # incremental: rows added after the first call are scanned on the next one, earlier rows kept
    rb2 = replay_var(success_lengths=(5,), failures=1)
    w2 = WGANReward(3, 0, demos_var(), **TP)
    assert w2._replay_episode_len(rb2).tolist() == [5] * 5 + [0] * 10
    for step in range(7):
        o = np.r_[7., np.zeros(2)].astype(np.float32)
        rb2.add_transition(dict(observations=o, next_observations=o, actions=np.zeros(2, np.float32), rewards=0.,
                                terminals=float(step == 6), masks=1., is_success=1.))
    assert w2._replay_episode_len(rb2).tolist() == [5] * 5 + [0] * 10 + [7] * 7


def test_throughput_split_is_strict_and_drawn_from_the_sampled_positives():
    w = WGANReward(3, 0, demos_var(), **TP)
    rb = replay_var()
    for _ in range(5):
        batch, stats = w._batch(rb)
        thr = stats['tp_threshold_len']
        pos_len = np.r_[batch['pos_o'][:, 0]]
        assert thr == np.median(pos_len) and stats['tp_term_active'] == 1.
        assert (batch['tp_pos_o'][:, 0] < thr).all() and (batch['tp_neg_o'][:, 0] >= thr).all()
        assert batch['tp_pos_o'].shape == batch['tp_neg_o'].shape == batch['pos_o'].shape
        is_in = lambda rows, pool: np.array([np.any(np.all(r == pool, -1)) for r in rows])
        assert is_in(batch['tp_pos_o'], batch['pos_o']).all() and is_in(batch['tp_neg_o'], batch['pos_o']).all()
        np.testing.assert_allclose(stats['tp_pos_len_mean'], batch['tp_pos_o'][:, 0].mean(), rtol=1e-6)
        np.testing.assert_allclose(stats['tp_pos_share'], (pos_len < thr).mean())
        assert stats['tp_pos_share'] <= .5


def test_throughput_term_leaves_every_other_draw_unchanged():
    rb = replay_var()
    a = WGANReward(3, 0, demos_var(), **{**TP, 'throughput_term': False})
    b = WGANReward(3, 0, demos_var(), **TP)
    for _ in range(3):
        ba, sa = a._batch(rb)
        bb, sb = b._batch(rb)
        assert not any(k.startswith('tp_') for k in list(ba) + list(sa))
        for k in ba:
            np.testing.assert_array_equal(ba[k], bb[k])
        assert {k: v for k, v in sb.items() if not k.startswith('tp_')} == sa


def test_throughput_term_is_skipped_when_every_positive_has_one_length():
    w = WGANReward(3, 0, demos(), batch_size=32, success_positive_gate=0., success_positive_ramp=0., throughput_term=True)
    rb = replay(successes=3, failures=3)                 # demos and successes are all 5 steps long
    batch, stats = w._batch(rb)
    assert 'tp_pos_o' not in batch and stats['tp_term_active'] == 0. and stats['tp_threshold_len'] == 5.
    info = w.update(rb)
    assert np.isnan(info['tp_margin']) and np.isnan(info['tp_gp_loss']) and np.isfinite(info['loss'])
    keys_off = set(info)
    info_on = WGANReward(3, 0, demos_var(), **TP).update(replay_var())
    assert set(info_on) == keys_off and np.isfinite(info_on['tp_margin'])     # CSV header holds either way


def test_throughput_negatives_slow_and_failed_takes_half_from_failed_episodes():
    w = WGANReward(3, 0, demos_var(), **TP, tp_negatives='slow_and_failed')
    batch, stats = w._batch(replay_var())
    assert (batch['tp_neg_o'][:32, 0] >= stats['tp_threshold_len']).all() and (batch['tp_neg_o'][32:, 0] == -1).all()
    assert (batch['tp_pos_o'][:, 0] > 0).all()
    import pytest
    with pytest.raises(ValueError):
        WGANReward(3, 0, demos_var(), throughput_term=True, tp_negatives='nope')


def test_throughput_term_trains_and_ranks_fast_episode_rows_over_slow_ones():
    """Rows carry their episode's length in column 0, so the term alone can order them."""
    d, rb = demos_var(), replay_var()
    on = WGANReward(3, 0, d, **TP, learning_rate=1e-3, gp_coeff=1.)
    off = WGANReward(3, 0, d, **{**TP, 'throughput_term': False}, learning_rate=1e-3, gp_coeff=1.)
    for _ in range(300):
        info = on.update(rb)
        off.update(rb)
    assert info['tp_margin'] > 0 and info['tp_term_active'] == 1.
    succ = np.flatnonzero(rb._traj_success_mask[:rb.size])
    o, nx = rb['observations'][succ], rb['next_observations'][succ]
    fast = o[:, 0] <= 6
    gap = lambda w: (lambda r: r[fast].mean() - r[~fast].mean())(w(o, None, np.zeros(len(o), np.float32), nx))
    assert gap(on) > gap(off) and gap(on) > 0


def test_throughput_resume_state_round_trip_and_irlhf_kwargs():
    from ogpo.irlhf_reward import IRLHFReward
    rb = replay_var()
    a = IRLHFReward(3, 0, demos_var(), **TP, tp_coeff=.5)
    assert a.throughput_term and a.tp_coeff == .5
    for _ in range(3):
        a.update(rb)
    b = IRLHFReward(3, 0, demos_var(), **TP, tp_coeff=.5)
    b.load_resume_state(a.resume_state())
    ia, ib = a.update(rb), b.update(rb)
    for k in ia:
        np.testing.assert_allclose(ia[k], ib[k], rtol=1e-5, err_msg=k)


def test_throughput_pool_own_splits_only_the_learners_rows():
    w = WGANReward(3, 0, demos_var(), **TP, tp_pool='own')
    rb = replay_var()                                   # own successes of 3, 6, 9, 20 steps; demos 4-16
    own_x = rb['observations'][np.flatnonzero(rb._traj_success_mask[:rb.size])]
    is_in = lambda rows, pool: np.array([np.any(np.all(r == pool, -1)) for r in rows])
    for _ in range(4):
        batch, stats = w._batch(rb)
        own_len = batch['pos_o'][batch['pos_is_demo'] == 0][:, 0]
        assert stats['tp_threshold_len'] == np.median(own_len)
        assert is_in(batch['tp_pos_o'], own_x).all() and is_in(batch['tp_neg_o'], own_x).all()
        assert (batch['tp_pos_o'][:, 0] < stats['tp_threshold_len']).all()
        assert stats['tp_pos_demo_share'] == 0. and stats['tp_neg_demo_share'] == 0.
    # no own rows in the sample (gate closed): term off
    closed = WGANReward(3, 0, demos_var(), batch_size=64, success_positive_gate=.99, throughput_term=True, tp_pool='own')
    batch, stats = closed._batch(rb)
    assert stats['tp_term_active'] == 0. and 'tp_pos_o' not in batch
    import pytest
    with pytest.raises(ValueError):
        WGANReward(3, 0, demos_var(), throughput_term=True, tp_pool='nope')


# ---- positive_mode 'uniform' with the throughput term (12-06) ------------------------------------
def test_uniform_positives_draw_by_row_and_feed_the_throughput_split():
    rb = replay_var([3, 5, 9, 12], failures=4)
    gated = dict(success_positive_frac=.5, success_positive_gate=.99, success_positive_ramp=.5)
    assert WGANReward(3, 0, demos_var([4, 6]), **gated).success_positive_frac_now(rb) == 0.
    w = WGANReward(3, 0, demos_var([4, 6]), hidden_dims=(16,), positive_mode='uniform',
                   **{**TP, **gated, 'tp_pool': 'own', 'batch_size': 256})
    n_demo, n_succ = len(w.demo_obs), int(rb._traj_success_mask[:rb.size].sum())
    shares = []
    for _ in range(100):
        batch, stats = w._batch(rb)
        d = int(batch['pos_is_demo'].sum())
        assert (batch['pos_is_demo'][:d] == 1).all() and (batch['pos_is_demo'][d:] == 0).all()
        assert stats['success_positive_frac_eff'] == 1 - d / 256
        shares.append(d / 256)
        assert stats['tp_term_active'] == 1. and stats['tp_pos_demo_share'] == 0. and stats['tp_neg_demo_share'] == 0.
        assert stats['tp_pos_len_mean'] < stats['tp_threshold_len'] <= stats['tp_neg_len_mean']
    p = n_demo / (n_demo + n_succ)
    assert abs(np.mean(shares) - p) < 5 * np.sqrt(p * (1 - p) / 25600)
    for _ in range(3):
        info = w.update(rb)
    assert np.isfinite(info['tp_margin']) and np.isfinite(info['expert_level'])
    with pytest.raises(ValueError, match='positive_mode'):
        WGANReward(3, 0, demos_var([4, 6]), positive_mode='pooled')


def test_uniform_level_is_the_mean_over_all_positives():
    rb = replay_var([3, 5, 9, 12], failures=4)
    w = WGANReward(3, 0, demos_var([4, 6]), batch_size=64, hidden_dims=(16,), positive_mode='uniform', level_ema=0.)
    info = w.update(rb)
    np.testing.assert_allclose(info['expert_level'], info['wgan_margin'] + info['neg_mean'], rtol=1e-5)


def test_fixed_mode_draw_unchanged_by_the_uniform_option():
    rb = replay_var([3, 5, 9, 12], failures=4)
    kw = dict(batch_size=64, hidden_dims=(16,), success_positive_gate=0., success_positive_ramp=0.)
    a, b = WGANReward(3, 0, demos_var([4, 6]), **kw), WGANReward(3, 0, demos_var([4, 6]), positive_mode='fixed', **kw)
    for _ in range(3):
        x, y = a._batch(rb)[0], b._batch(rb)[0]
        for k in x:
            np.testing.assert_array_equal(x[k], y[k])
