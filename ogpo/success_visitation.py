"""Success visitation matching: balanced episode-outcome classification + logit reward.

The classifier sees (frozen observation embedding, executed physical action).
Replay keeps outcome rewards; sampling relabels them with the current discriminator.
No expert-vs-policy labels, terminal-state classifier, or learned image encoder.
"""
from collections import deque
from functools import partial
import json
from pathlib import Path

import flax.linen as nn
from flax import serialization
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax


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


class SuccessVisitation:
    def __init__(self, observation_dim, action_dim, seed, *, scale=.05, clip=20.,
                 learning_rate=1e-4, batch_size=64, gradient_steps=32, update_every=1000,
                 snapshot_every=10, drift_lags=(1, 5, 10), probe_size=4096):
        if not (np.isfinite([scale, clip, learning_rate]).all() and scale >= 0 and clip > 0 and learning_rate > 0):
            raise ValueError('SVM requires finite scale >= 0, clip > 0 and learning_rate > 0')
        if batch_size < 2 or batch_size % 2 or gradient_steps < 1 or update_every < 1:
            raise ValueError('SVM requires an even batch size >= 2 and positive update counts')
        drift_lags = tuple(sorted({int(k) for k in drift_lags}))
        if snapshot_every < 0 or probe_size < 2 or any(k < 1 for k in drift_lags):
            raise ValueError('SVM diagnostics need snapshot_every >= 0, probe_size >= 2 and lags >= 1')
        self.scale, self.clip = scale, clip
        self.batch_size, self.gradient_steps, self.update_every = batch_size, gradient_steps, update_every
        self.rng = np.random.default_rng(seed + 71000)
        model = Discriminator()
        params = model.init(jax.random.PRNGKey(seed + 72000),
                            jnp.zeros((1, observation_dim)), jnp.zeros((1, action_dim)))['params']
        self.state = TrainState.create(apply_fn=model.apply, params=params, tx=optax.adam(learning_rate))
        self.ready = False
        # Diagnostics (no effect on training): versioned snapshots, and host copies of the
        # last max(lag)+1 post-update parameters, so the reward in force can be compared
        # with the reward from k discriminator updates earlier.
        self.snapshot_every, self.drift_lags, self.probe_size = int(snapshot_every), drift_lags, int(probe_size)
        self.probe_rng = np.random.default_rng(seed + 73000)
        self.updates_done = 0
        self.history = deque(maxlen=(max(drift_lags) if drift_lags else 0) + 1)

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
        self.updates_done += 1
        self.history.append(jax.device_get(self.state.params))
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

    def lagged(self, k):
        """Parameters from k completed updates before the newest one, or None if unavailable."""
        return self.history[-1 - k] if 0 <= k < len(self.history) else None

    def diagnostic_keys(self):
        keys = []
        for k in self.drift_lags:
            keys += [f'drift_pearson_lag{k}', f'drift_spearman_lag{k}', f'drift_mae_lag{k}']
        keys += ['qlag_td_current']
        for k in self.drift_lags:
            keys += [f'qlag_td_lag{k}', f'qlag_ratio_lag{k}']
        return keys

    def drift(self, replay):
        """Compare the process reward in force with the one k updates earlier on a fresh replay probe.

        The probe is drawn uniformly from current replay, i.e. the data the critic relabels.
        The outcome term is identical across versions, so only scale*clip(logit) is compared.
        """
        out = {f'drift_{m}_lag{k}': float('nan') for k in self.drift_lags for m in ('pearson', 'spearman', 'mae')}
        if not self.history or replay.size < 2:
            return out
        idx = self.probe_rng.integers(0, replay.size, size=min(self.probe_size, replay.size))
        obs, actions = replay['observations'][idx], replay['actions'][idx]
        zeros = np.zeros(len(idx), np.float32)
        current = self.reward_with(self.history[-1], obs, actions, zeros)
        for k in self.drift_lags:
            params = self.lagged(k)
            if params is None:
                continue
            old = self.reward_with(params, obs, actions, zeros)
            out[f'drift_mae_lag{k}'] = float(np.abs(current - old).mean())
            if np.ptp(current) > 0 and np.ptp(old) > 0:
                out[f'drift_pearson_lag{k}'] = float(np.corrcoef(current, old)[0, 1])
                ranks = lambda x: np.argsort(np.argsort(x)).astype(np.float64)
                out[f'drift_spearman_lag{k}'] = float(np.corrcoef(ranks(current), ranks(old))[0, 1])
        return out

    def snapshot(self, directory, physical_step):
        """Versioned params-only snapshot plus a manifest line; the rolling save() is unchanged."""
        folder = Path(directory) / 'svm_snapshots'
        folder.mkdir(parents=True, exist_ok=True)
        name = f'disc_u{self.updates_done:05d}_s{int(physical_step):07d}.msgpack'
        temporary = (folder / name).with_suffix('.tmp')
        temporary.write_bytes(serialization.to_bytes(jax.device_get(self.state.params)))
        temporary.replace(folder / name)
        with (folder / 'manifest.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(file=name, completed_updates=self.updates_done,
                                         physical_step=int(physical_step),
                                         optimizer_steps=int(self.state.step))) + '\n')
        return folder / name

    def save(self, directory):
        """Rolling discriminator/optimizer state; policy-only checkpoints are not full resumes."""
        target = Path(directory) / 'svm_discriminator.msgpack'
        temporary = target.with_suffix('.tmp')
        temporary.write_bytes(serialization.to_bytes(self.state))
        temporary.replace(target)
