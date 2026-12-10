"""IRLHF reward for OGPO: the MPAIL2-style WGAN reward (IR) plus frozen Robometer progress, with the
takeover ramp (MPAIL2 tyler/libero bb69998, reward_cfg.critic_ramp_iters; runner mode irlhframp).

    r = scale * clip(w (f - A) + (1 - w)(L - A), -clip, clip) + h_coeff * (p - 1) + outcome_weight * outcome

- f: the WGAN critic f(s, s') of WGANReward (demos + success positives, success-frame term).
- A: f's expert level (EMA on the demo rows of each positive batch), as in WGANReward.
- L: f's level on the run's own transitions (EMA of f on the WGAN negatives). Feeding L - A while w < 1
  keeps the reward's level where it is under f; only f's VARIATION is ramped in. That is the MPAIL2
  ramp arm: the level drop arrives at once, the ranking moves from h to f gradually.
- p: Robometer-4B progress in [0, 1] for the transition's frame, scored at collection time by the same
  frozen worker as the 'robometer' arm (envs/libero_utils.LiberoEnv.learned_reward) and stored in replay
  as 'rbm_progress'. p - 1 is that arm's reward.
- w = clip((step - ramp_start) / ramp_steps, 0, 1); ramp_steps = 0 means no ramp (w = 1: plain IRLHF).

Success labels stay the simulator's (as in the WGAN arm), not Robometer's success head.
"""
from functools import partial
from pathlib import Path

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from ogpo.wgan_reward import WGANReward, _standardise


@partial(jax.jit, static_argnames=('apply_fn',))
def _shape_ramped(params, level, learner_level, w, apply_fn, obs, next_obs, mean, std, scale, clip):
    f = apply_fn({'params': params}, _standardise(obs, next_obs, mean, std))
    return scale * jnp.clip(w * (f - level) + (1 - w) * (learner_level - level), -clip, clip)


class IRLHFReward(WGANReward):
    """Callable as ReplayBuffer.reward_fn: (obs, actions, outcomes, next_obs, aux=rbm_progress) -> rewards."""
    snapshot_prefix = 'irlhf'
    aux_key = 'rbm_progress'

    def __init__(self, observation_dim, seed, demo, *, h_coeff=.15, ramp_start=20000, ramp_steps=20000,
                 bc_follows_ramp=False, **wgan_kwargs):
        super().__init__(observation_dim, seed, demo, **wgan_kwargs)
        if not (np.isfinite([h_coeff, ramp_start, ramp_steps]).all() and h_coeff >= 0
                and ramp_start >= 0 and ramp_steps >= 0):
            raise ValueError('IRLHF reward requires finite h_coeff >= 0, ramp_start >= 0, ramp_steps >= 0')
        self.h_coeff, self.ramp_start, self.ramp_steps = float(h_coeff), int(ramp_start), int(ramp_steps)
        # Actor BC term tied to the ramp: its weight is bc_coeff * (1 - w), so it is at full weight at the
        # first update and gone when f is at full weight. The runner passes bc_scale() to the actor loss.
        self.bc_follows_ramp = bool(bc_follows_ramp)
        self.learner_level = None
        self.step = 0

    # ---- ramp ---------------------------------------------------------------------------------
    def set_step(self, step):
        self.step = int(step)

    def ramp_w(self, step=None):
        step = self.step if step is None else int(step)
        if self.ramp_steps == 0:
            return 1.
        return float(np.clip((step - self.ramp_start) / self.ramp_steps, 0., 1.))

    def bc_scale(self, step=None):
        """Multiplier on the actor BC coefficient: 1 - w when bc_follows_ramp, else 1."""
        return 1. - self.ramp_w(step) if self.bc_follows_ramp else 1.

    # ---- training -----------------------------------------------------------------------------
    def update(self, replay):
        info = super().update(replay)
        if 'neg_mean' in info:
            neg = float(info['neg_mean'])
            self.learner_level = neg if self.learner_level is None else (
                self.level_ema * self.learner_level + (1 - self.level_ema) * neg)
            info['learner_level'] = float(self.learner_level)
            info['ramp_w'] = self.ramp_w()
            info['bc_scale'] = self.bc_scale()
            self._last_info = info
        return info

    # ---- reward -------------------------------------------------------------------------------
    def reward_params(self):
        level = np.float32(self.level if self.level is not None else 0.)
        return {'params': self.state.params, 'level': level,
                'learner_level': np.float32(self.learner_level if self.learner_level is not None else level),
                'w': np.float32(self.ramp_w())}

    def f_term(self, params, observations, next_observations):
        if params is None or self.scale == 0:
            return np.zeros(np.shape(observations)[:-1], np.float32)
        return np.asarray(_shape_ramped(params['params'], params['level'], params['learner_level'], params['w'],
                                        self.state.apply_fn, np.asarray(observations, np.float32),
                                        np.asarray(next_observations, np.float32), self.mean, self.std,
                                        self.scale, self.clip), np.float32)

    def h_term(self, progress):
        progress = np.asarray(progress, np.float32)
        if not (np.isfinite(progress).all() and (progress >= 0).all() and (progress <= 1).all()):
            raise ValueError('IRLHF needs stored Robometer progress in [0, 1]')
        return (self.h_coeff * (progress - 1.)).astype(np.float32)

    def reward_with(self, params, observations, actions, outcomes, next_observations, aux=None):
        """Full reward when aux (stored progress) is given; the f term alone otherwise (diagnostics)."""
        r = self.f_term(params, observations, next_observations)
        r = r + self.outcome_weight * np.asarray(outcomes, np.float32)
        if aux is not None:
            r = r + self.h_term(aux)
        return r.astype(np.float32)

    def __call__(self, observations, actions, outcomes, next_observations, aux=None):
        if aux is None:
            raise ValueError('IRLHF relabeling needs the stored Robometer progress (aux)')
        return self.reward_with(self.reward_params() if self.ready else None,
                                observations, actions, outcomes, next_observations, aux)

    def relabeler(self, params):
        def fn(o, a, r, n, aux=None):
            if aux is None:
                raise ValueError('IRLHF relabeling needs the stored Robometer progress (aux)')
            return self.reward_with(params, o, a, r, n, aux)
        fn.needs_next_observations = True
        fn.aux_key = self.aux_key
        return fn

    # ---- diagnostics --------------------------------------------------------------------------
    def diagnostic_keys(self):
        return super().diagnostic_keys() + ['ramp_w_now', 'rbm_progress_mean', 'h_term_std', 'f_raw_term_std',
                                            'f_term_std', 'h_f_raw_std_ratio', 'corr_h_f_raw']

    def drift(self, replay):
        out = super().drift(replay)
        keys = ['rbm_progress_mean', 'h_term_std', 'f_raw_term_std', 'f_term_std', 'h_f_raw_std_ratio', 'corr_h_f_raw']
        out.update(dict.fromkeys(keys, float('nan')), ramp_w_now=self.ramp_w())
        if self.history and replay.size >= 2:
            idx = self.probe_rng.integers(0, replay.size, size=min(self.probe_size, replay.size))
            obs, nxt = replay['observations'][idx], replay['next_observations'][idx]
            params = self.history[-1]
            h = self.h_term(replay[self.aux_key][idx])
            f_in_force = self.f_term(params, obs, nxt)
            f_raw = self.f_term({**params, 'w': np.float32(1.)}, obs, nxt)  # f's own variation at w = 1
            out.update(rbm_progress_mean=float(np.mean(replay[self.aux_key][idx])), h_term_std=float(h.std()),
                       f_raw_term_std=float(f_raw.std()), f_term_std=float(f_in_force.std()))
            if f_raw.std() > 0:
                out['h_f_raw_std_ratio'] = float(h.std() / f_raw.std())
                if h.std() > 0:
                    out['corr_h_f_raw'] = float(np.corrcoef(h, f_raw)[0, 1])
        return out

    def snapshot_extra(self):
        return {**super().snapshot_extra(), 'learner_level': self.learner_level, 'ramp_w': self.ramp_w(),
                'step': self.step}

    def resume_state(self):
        return {**super().resume_state(), 'learner_level': self.learner_level, 'step': self.step}

    def load_resume_state(self, saved):
        super().load_resume_state(saved)
        self.learner_level, self.step = saved['learner_level'], int(saved['step'])

    def save(self, directory):
        """Rolling critic/optimizer state plus both levels and the ramp step."""
        target = Path(directory) / 'irlhf_reward.msgpack'
        temporary = target.with_suffix('.tmp')
        temporary.write_bytes(serialization.to_bytes({'state': self.state,
                                                      'level': np.float32(self.level or 0.),
                                                      'learner_level': np.float32(self.learner_level or 0.),
                                                      'step': np.int64(self.step)}))
        temporary.replace(target)
