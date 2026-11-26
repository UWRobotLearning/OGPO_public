"""Success visitation matching: balanced episode-outcome classification + logit reward.

The classifier sees (frozen observation embedding, executed physical action).
Replay keeps outcome rewards; sampling relabels them with the current discriminator.
No expert-vs-policy labels, terminal-state classifier, or learned image encoder.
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


class Discriminator(nn.Module):
    @nn.compact
    def __call__(self, observations, actions):
        x = jnp.concatenate([observations, actions], axis=-1)
        for _ in range(3):
            x = nn.relu(nn.Dense(256)(x))
        return nn.Dense(1)(x)[..., 0]


@jax.jit
def _update(state, pos_obs, pos_actions, neg_obs, neg_actions):
    def loss_fn(params):
        pos = state.apply_fn({'params': params}, pos_obs, pos_actions)
        neg = state.apply_fn({'params': params}, neg_obs, neg_actions)
        # Equal class priors make the optimal logit log(p_success / p_failure).
        loss = .5 * (jax.nn.softplus(-pos).mean() + jax.nn.softplus(neg).mean())
        return loss, {'loss': loss, 'positive_logit': pos.mean(), 'negative_logit': neg.mean(),
                      'balanced_accuracy': .5 * ((pos > 0).mean() + (neg < 0).mean())}
    (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    return state.apply_gradients(grads=grads), metrics


@partial(jax.jit, static_argnames=('apply_fn',))
def _shape(params, apply_fn, observations, actions, outcomes, scale, clip):
    logits = apply_fn({'params': params}, observations, actions)
    return outcomes + scale * jnp.clip(logits, -clip, clip)


class SuccessVisitation(LearnedRewardDiagnostics):
    snapshot_prefix = 'svm'

    def __init__(self, observation_dim, action_dim, seed, *, scale=.05, clip=20.,
                 learning_rate=1e-4, batch_size=64, gradient_steps=32, update_every=1000,
                 snapshot_every=10, drift_lags=(1, 5, 10), probe_size=4096):
        if not (np.isfinite([scale, clip, learning_rate]).all() and scale >= 0 and clip > 0 and learning_rate > 0):
            raise ValueError('SVM requires finite scale >= 0, clip > 0 and learning_rate > 0')
        if batch_size < 2 or batch_size % 2 or gradient_steps < 1 or update_every < 1:
            raise ValueError('SVM requires an even batch size >= 2 and positive update counts')
        self.scale, self.clip = scale, clip
        self.batch_size, self.gradient_steps, self.update_every = batch_size, gradient_steps, update_every
        self.rng = np.random.default_rng(seed + 71000)
        model = Discriminator()
        params = model.init(jax.random.PRNGKey(seed + 72000),
                            jnp.zeros((1, observation_dim)), jnp.zeros((1, action_dim)))['params']
        self.state = TrainState.create(apply_fn=model.apply, params=params, tx=optax.adam(learning_rate))
        self.ready = False
        # Diagnostics only (no effect on training): see LearnedRewardDiagnostics.
        self._init_diagnostics(seed, snapshot_every, drift_lags, probe_size)

    def update(self, replay):
        """Only completed training episodes enter replay; label every step by episode outcome."""
        labels = replay._traj_success_mask[:replay.size]
        pos, neg = np.flatnonzero(labels), np.flatnonzero(~labels)
        metrics = dict(positive_transitions=len(pos), negative_transitions=len(neg),
                       skipped_missing_class=float(not len(pos) or not len(neg)))
        if not len(pos) or not len(neg):
            return {**metrics, 'loss': 0., 'positive_logit': 0., 'negative_logit': 0.,
                    'balanced_accuracy': 0., 'updates': int(self.state.step)}
        for _ in range(self.gradient_steps):
            p = self.rng.choice(pos, self.batch_size // 2)
            n = self.rng.choice(neg, self.batch_size // 2)
            self.state, info = _update(self.state, replay['observations'][p], replay['actions'][p],
                                       replay['observations'][n], replay['actions'][n])
        self.ready = True
        self._record_update()
        return {**metrics, **{k: float(v) for k, v in info.items()}, 'updates': int(self.state.step)}

    def reward(self, observations, actions, outcomes):
        # Do not shape with random logits before both outcome classes are available.
        if not self.ready or self.scale == 0:
            return np.asarray(outcomes, dtype=np.float32)
        return np.asarray(_shape(self.state.params, self.state.apply_fn, observations, actions,
                                 outcomes, self.scale, self.clip), dtype=np.float32)

    def reward_with(self, params, observations, actions, outcomes):
        """Shaped reward under the given discriminator parameters (diagnostics only)."""
        if self.scale == 0:
            return np.asarray(outcomes, dtype=np.float32)
        return np.asarray(_shape(params, self.state.apply_fn, observations, actions,
                                 outcomes, self.scale, self.clip), dtype=np.float32)

    # LearnedRewardDiagnostics interface
    def reward_params(self):
        return self.state.params

    def probe_rewards(self, params, replay, idx):
        """The process term only: the outcome term is identical across reward versions."""
        obs, actions = replay['observations'][idx], replay['actions'][idx]
        return self.reward_with(params, obs, actions, np.zeros(len(idx), np.float32))

    def relabeler(self, params):
        return lambda observations, actions, outcomes: self.reward_with(params, observations, actions, outcomes)

    def snapshot_extra(self):
        return {'optimizer_steps': int(self.state.step)}

    def save(self, directory):
        """Rolling discriminator/optimizer state; policy-only checkpoints are not full resumes."""
        target = Path(directory) / 'svm_discriminator.msgpack'
        temporary = target.with_suffix('.tmp')
        temporary.write_bytes(serialization.to_bytes(self.state))
        temporary.replace(target)
