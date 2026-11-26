"""MPAIL2-style adversarial reward for OGPO: WGAN-GP critic f(s, s') with success positives
and the success-frame term (the "sfaddabs" stack reward, ported from mpail2/learner.py
update_reward / _success_frame_batch / _compute_gradient_penalty on tyler/libero).

Production term   -E_pos f + E_neg f + gp_coeff * GP(pos, neg)
  pos = demo transitions, plus the learner's success-episode transitions at
        success_positive_frac once the pool's success share passes gate (+ ramp)
  neg = the learner's replay transitions, success episodes excluded
        (success_feedback: on-policy successes are not pushed down)
Success-frame term (add, x sf_coeff)   -E_sfpos f + E_sfneg f + gp_coeff * GP(sfpos, sfneg)
  sfpos = transitions INTO a success frame, uniform over demo last transitions and the
          pool's success-terminal transitions
  sfneg = replay transitions minus success-frame rows (before the success exclusion)
GP = blended-point WGAN-GP: (||grad f(lerp(pos, neg, u))|| - gp_target)^2.

The RL reward relabels replay at sampling (like SVM):
  r = outcome_weight * outcome + scale * clip(f(s, s') - expert_level, -clip, clip)
The clip is in f units and must sit well outside the demo-learner gap, or every policy
transition gets the same -scale*clip and the reward degenerates to "-1 unless demo-like"
(first LIBERO run: gap ~137 at GP 100 against clip 20). reward_saturated_frac logs it.
expert_level is an EMA (0.99) of f's mean on the demo rows of each positive batch
(center_on_expert). Inputs are the frozen observation features, standardised by the
demo statistics. Pure IRL by default (outcome_weight 0): success enters only through
the positives and the success-frame term, as in the stack.
"""
from functools import partial
from pathlib import Path

import flax.linen as nn
from flax import serialization
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from ogpo.learned_reward_diagnostics import LearnedRewardDiagnostics


class Critic(nn.Module):
    hidden_dims: tuple = (512, 512)

    @nn.compact
    def __call__(self, x):
        for width in self.hidden_dims:
            x = nn.silu(nn.LayerNorm()(nn.Dense(width)(x)))
        return nn.Dense(1, use_bias=False)(x)[..., 0]


def _gradient_penalty(f, pos, neg, key, target):
    u = jax.random.uniform(key, (pos.shape[0], 1))
    x = pos + u * (neg - pos)               # torch.lerp(expert, gen, u)
    grads = jax.grad(lambda z: f(z).sum())(x)  # rows are independent (per-row LayerNorm)
    norms = jnp.sqrt(jnp.sum(grads ** 2, axis=-1) + 1e-12)
    return jnp.mean((norms - target) ** 2), norms.mean()


def _standardise(obs, next_obs, mean, std):
    return jnp.concatenate([(obs - mean) / std, (next_obs - mean) / std], -1)


@partial(jax.jit, static_argnames=('use_sf',))
def _update(state, raw, mean, std, key, gp_coeff, gp_target, sf_coeff, use_sf):
    """raw holds UNstandardised (obs, next_obs) rows; standardising on device keeps the
    host to plain gathers (it dominated the per-step cost on the host)."""
    batch = {k: _standardise(raw[k + '_o'], raw[k + '_n'], mean, std)
             for k in (('pos', 'neg', 'sf_pos', 'sf_neg') if use_sf else ('pos', 'neg'))}
    batch['pos_is_demo'] = raw['pos_is_demo']
    def loss_fn(params):
        f = lambda x: state.apply_fn({'params': params}, x)
        k1, k2 = jax.random.split(key)
        pos, neg = f(batch['pos']), f(batch['neg'])
        gp, gnorm = _gradient_penalty(f, batch['pos'], batch['neg'], k1, gp_target)
        loss = -pos.mean() + neg.mean() + gp_coeff * gp
        demo_w = batch['pos_is_demo']
        info = {'wgan_margin': pos.mean() - neg.mean(), 'gp_loss': gp, 'gp_grad_norm': gnorm,
                'demo_mean': jnp.sum(pos * demo_w) / jnp.maximum(demo_w.sum(), 1.),
                'neg_mean': neg.mean()}
        if use_sf:
            sfp, sfn = f(batch['sf_pos']), f(batch['sf_neg'])
            sf_gp, _ = _gradient_penalty(f, batch['sf_pos'], batch['sf_neg'], k2, gp_target)
            loss = loss + sf_coeff * (-sfp.mean() + sfn.mean() + gp_coeff * sf_gp)
            info.update(sf_margin=sfp.mean() - sfn.mean(), sf_gp_loss=sf_gp,
                        sf_minus_demo=sfp.mean() - info['demo_mean'])
        info['loss'] = loss
        return loss, info
    (_, info), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    return state.apply_gradients(grads=grads), info


@partial(jax.jit, static_argnames=('apply_fn',))
def _shape(params, level, apply_fn, obs, next_obs, mean, std, outcomes, outcome_weight, scale, clip):
    f = apply_fn({'params': params}, _standardise(obs, next_obs, mean, std))
    return outcome_weight * outcomes + scale * jnp.clip(f - level, -clip, clip)


class WGANReward(LearnedRewardDiagnostics):
    """Callable as ReplayBuffer.reward_fn: (obs, actions, outcomes, next_obs) -> rewards."""
    snapshot_prefix = 'wgan'
    needs_next_observations = True

    def __init__(self, observation_dim, seed, demo, *, scale=.0025, clip=400., outcome_weight=0.,
                 learning_rate=3e-4, batch_size=256, gradient_steps=1, update_every=1,
                 hidden_dims=(512, 512), gp_coeff=100., gp_target=1.,
                 success_frame=True, sf_coeff=1., success_positive_frac=.5,
                 success_positive_gate=.05, success_positive_ramp=.05, level_ema=.99,
                 log_every=1000, snapshot_every=10, drift_lags=(1, 5, 10), probe_size=4096):
        if not (np.isfinite([scale, clip, learning_rate, gp_coeff, gp_target]).all()
                and scale >= 0 and clip > 0 and learning_rate > 0 and gp_coeff >= 0):
            raise ValueError('WGAN reward requires finite scale >= 0, clip > 0, learning_rate > 0, gp_coeff >= 0')
        if batch_size < 2 or gradient_steps < 1 or update_every < 1 or log_every < 1:
            raise ValueError('WGAN reward requires batch_size >= 2 and positive update counts')
        if not 0 <= success_positive_frac < 1:
            raise ValueError('success_positive_frac must be in [0, 1)')
        self.scale, self.clip, self.outcome_weight = float(scale), float(clip), float(outcome_weight)
        self.batch_size, self.gradient_steps, self.update_every = int(batch_size), int(gradient_steps), int(update_every)
        self.gp_coeff, self.gp_target, self.sf_coeff = float(gp_coeff), float(gp_target), float(sf_coeff)
        self.success_frame = bool(success_frame)
        self.sp_frac, self.sp_gate, self.sp_ramp = float(success_positive_frac), float(success_positive_gate), float(success_positive_ramp)
        # Diagnostics, CSV rows and snapshots run every log_every updates: lag k = k log intervals.
        self.level_ema, self.log_every = float(level_ema), int(log_every)
        self.rng = np.random.default_rng(seed + 74000)
        self.key = jax.random.PRNGKey(seed + 75000)

        # Demonstrations: frozen features with their next observations; success frames are
        # each demonstration's last transition (terminals).
        d_obs = np.asarray(demo['observations'], np.float32)
        d_next = np.asarray(demo['next_observations'], np.float32)
        if d_obs.ndim != 2 or d_obs.shape[-1] != observation_dim or d_next.shape != d_obs.shape:
            raise ValueError(f'WGAN reward needs encoded demo features of dim {observation_dim}')
        self.mean = jnp.asarray(d_obs.mean(0))
        self.std = jnp.asarray(np.maximum(d_obs.std(0), 1e-3).astype(np.float32))
        self.demo_obs, self.demo_next = d_obs, d_next
        # Transitions INTO each demo's final (success) frame. OGPO's frozen-feature demos set the
        # terminal row's next observation to itself (main.py: next_indices[terminal] = terminal;
        # the HDF5 has no post-final frame), so the row INTO the final frame is the one before it.
        terminals = np.flatnonzero(np.asarray(demo['terminals']) > 0)
        degenerate = np.allclose(d_next[terminals], d_obs[terminals]) if len(terminals) else False
        self.demo_sf = terminals - 1 if degenerate else terminals
        self.demo_sf = self.demo_sf[self.demo_sf >= 0]
        if self.success_frame and not len(self.demo_sf):
            raise ValueError('success-frame term needs demo terminals (each demo ends in success)')

        model = Critic(tuple(int(h) for h in hidden_dims))
        params = model.init(jax.random.PRNGKey(seed + 76000), jnp.zeros((1, 2 * observation_dim)))['params']
        self.state = TrainState.create(apply_fn=model.apply, params=params, tx=optax.adam(learning_rate))
        self.level = None          # expert level; None until the first update (copy of the raw mean)
        self.ready = False
        self._steps_since_log, self._last_info = 0, {}
        self._init_diagnostics(seed, snapshot_every, drift_lags, probe_size)

    # ---- data (host does raw gathers only; standardisation happens on device) ------------------
    def _replay_rows(self, replay, idx):
        return replay['observations'][idx], replay['next_observations'][idx]

    def success_positive_frac_now(self, replay):
        if self.sp_frac <= 0 or replay.size == 0:
            return 0.
        share = float(replay._traj_success_mask[:replay.size].mean())
        ramp = 1. if self.sp_ramp <= 0 else (share - self.sp_gate) / self.sp_ramp
        return self.sp_frac * float(np.clip(ramp, 0., 1.)) if share >= self.sp_gate else 0.

    def _batch(self, replay):
        n = replay.size
        succ = replay._traj_success_mask[:n]
        sf_rows = succ & (np.asarray(replay['terminals'][:n]) > 0)
        non_succ = np.flatnonzero(~succ)
        if not len(non_succ):
            return None, {}
        B = self.batch_size
        frac = self.success_positive_frac_now(replay)
        succ_idx = np.flatnonzero(succ)
        n_succ = int(round(frac * B)) if len(succ_idx) else 0
        demo_pick = self.rng.integers(0, len(self.demo_obs), B - n_succ)
        pos_o, pos_n = [self.demo_obs[demo_pick]], [self.demo_next[demo_pick]]
        if n_succ:
            o, nx = self._replay_rows(replay, self.rng.choice(succ_idx, n_succ))
            pos_o.append(o)
            pos_n.append(nx)
        neg_o, neg_n = self._replay_rows(replay, self.rng.choice(non_succ, B))
        batch = {'pos_o': np.concatenate(pos_o), 'pos_n': np.concatenate(pos_n), 'neg_o': neg_o, 'neg_n': neg_n,
                 'pos_is_demo': np.concatenate([np.ones(B - n_succ, np.float32), np.zeros(n_succ, np.float32)])}
        stats = {'success_positive_frac_eff': frac, 'pool_success_share': float(succ.mean()),
                 'pool_success_frames': float(sf_rows.sum())}
        if self.success_frame:
            sf_neg = np.flatnonzero(~sf_rows)
            replay_sf = np.flatnonzero(sf_rows)
            pick = self.rng.integers(0, len(self.demo_sf) + len(replay_sf), B)
            from_demo = pick < len(self.demo_sf)
            sf_o = np.empty((B, self.demo_obs.shape[-1]), np.float32)
            sf_n = np.empty_like(sf_o)
            di = self.demo_sf[pick[from_demo]]
            sf_o[from_demo], sf_n[from_demo] = self.demo_obs[di], self.demo_next[di]
            if (~from_demo).any():
                sf_o[~from_demo], sf_n[~from_demo] = self._replay_rows(replay, replay_sf[pick[~from_demo] - len(self.demo_sf)])
            batch['sf_pos_o'], batch['sf_pos_n'] = sf_o, sf_n
            batch['sf_neg_o'], batch['sf_neg_n'] = self._replay_rows(replay, self.rng.choice(sf_neg, B))
            stats['sf_pos_demo_share'] = float(from_demo.mean())
        return batch, stats

    # ---- training ---------------------------------------------------------------------------
    def update(self, replay):
        """gradient_steps WGAN steps; called every update_every physical steps."""
        info, stats = {}, {}
        for _ in range(self.gradient_steps):
            batch, stats = self._batch(replay)
            if batch is None:
                return {'skipped_no_negatives': 1.}
            self.key, sub = jax.random.split(self.key)
            self.state, info = _update(self.state, batch, self.mean, self.std, sub, self.gp_coeff,
                                       self.gp_target, self.sf_coeff, self.success_frame)
            demo_mean = float(info['demo_mean'])
            self.level = demo_mean if self.level is None else self.level_ema * self.level + (1 - self.level_ema) * demo_mean
        self.ready = True
        self._steps_since_log += 1
        self._last_info = {**{k: float(v) for k, v in info.items()}, **stats,
                           'expert_level': float(self.level), 'skipped_no_negatives': 0.,
                           'optimizer_steps': int(self.state.step)}
        return self._last_info

    def log_due(self):
        """True every log_every reward updates: the diagnostics/log/snapshot cadence."""
        if self._steps_since_log >= self.log_every:
            self._steps_since_log = 0
            self._record_update()
            return True
        return False

    # ---- reward -------------------------------------------------------------------------------
    def reward_with(self, params, observations, actions, outcomes, next_observations):
        outcomes = np.asarray(outcomes, np.float32)
        if params is None or self.scale == 0:
            return (self.outcome_weight * outcomes).astype(np.float32)
        return np.asarray(_shape(params['params'], params['level'], self.state.apply_fn,
                                 np.asarray(observations, np.float32), np.asarray(next_observations, np.float32),
                                 self.mean, self.std, outcomes, self.outcome_weight, self.scale, self.clip),
                          np.float32)

    def __call__(self, observations, actions, outcomes, next_observations):
        return self.reward_with(self.reward_params() if self.ready else None,
                                observations, actions, outcomes, next_observations)

    # ---- LearnedRewardDiagnostics interface -------------------------------------------------------
    def reward_params(self):
        return {'params': self.state.params, 'level': np.float32(self.level if self.level is not None else 0.)}

    def diagnostic_keys(self):
        return ['reward_saturated_frac', 'reward_probe_mean', 'reward_probe_std'] + super().diagnostic_keys()

    def drift(self, replay):
        out = super().drift(replay)
        out.update(reward_saturated_frac=float('nan'), reward_probe_mean=float('nan'), reward_probe_std=float('nan'))
        if self.history and replay.size >= 2 and self.scale > 0:
            idx = self.probe_rng.integers(0, replay.size, size=min(self.probe_size, replay.size))
            r = self.probe_rewards(self.history[-1], replay, idx)
            bound = self.scale * self.clip
            out.update(reward_saturated_frac=float(np.mean(np.abs(r) >= bound * (1 - 1e-6))),
                       reward_probe_mean=float(r.mean()), reward_probe_std=float(r.std()))
        return out

    def probe_rewards(self, params, replay, idx):
        return self.reward_with(params, replay['observations'][idx], None,
                                np.zeros(len(idx), np.float32), replay['next_observations'][idx])

    def relabeler(self, params):
        fn = lambda o, a, r, n: self.reward_with(params, o, a, r, n)
        fn.needs_next_observations = True
        return fn

    def snapshot_extra(self):
        return {'optimizer_steps': int(self.state.step),
                'expert_level': float(self.level) if self.level is not None else None}

    def save(self, directory):
        """Rolling critic/optimizer state plus the expert level."""
        target = Path(directory) / 'wgan_reward.msgpack'
        temporary = target.with_suffix('.tmp')
        temporary.write_bytes(serialization.to_bytes({'state': self.state,
                                                      'level': np.float32(self.level or 0.)}))
        temporary.replace(target)
