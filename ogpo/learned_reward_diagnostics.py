"""Shared diagnostics for learned rewards that relabel replay at sampling (SVM, WGAN).

Nothing here affects training. A reward model keeps host copies of its last
max(drift_lags)+1 post-update parameters, writes versioned params-only snapshots,
and reports how far the reward in force has moved from the one k updates earlier.
Subclasses provide ``reward_params()``, ``probe_rewards(params, replay, idx)`` and
``relabeler(params)`` (a callable usable as ``ReplayBuffer.reward_fn``).
"""
from collections import deque
import json
from pathlib import Path

import jax
import numpy as np
from flax import serialization


class LearnedRewardDiagnostics:
    snapshot_prefix = 'reward'

    def _init_diagnostics(self, seed, snapshot_every, drift_lags, probe_size):
        drift_lags = tuple(sorted({int(k) for k in drift_lags}))
        if snapshot_every < 0 or probe_size < 2 or any(k < 1 for k in drift_lags):
            raise ValueError('Reward diagnostics need snapshot_every >= 0, probe_size >= 2 and lags >= 1')
        self.snapshot_every, self.drift_lags, self.probe_size = int(snapshot_every), drift_lags, int(probe_size)
        self.probe_rng = np.random.default_rng(seed + 73000)
        self.updates_done = 0
        self.history = deque(maxlen=(max(drift_lags) if drift_lags else 0) + 1)

    def _record_update(self):
        self.updates_done += 1
        self.history.append(jax.device_get(self.reward_params()))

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
        """Compare the learned reward term in force with the one k updates earlier on a fresh,
        uniform replay probe (the data the critic relabels)."""
        out = {f'drift_{m}_lag{k}': float('nan') for k in self.drift_lags for m in ('pearson', 'spearman', 'mae')}
        if not self.history or replay.size < 2:
            return out
        idx = self.probe_rng.integers(0, replay.size, size=min(self.probe_size, replay.size))
        current = self.probe_rewards(self.history[-1], replay, idx)
        ranks = lambda x: np.argsort(np.argsort(x)).astype(np.float64)
        for k in self.drift_lags:
            params = self.lagged(k)
            if params is None:
                continue
            old = self.probe_rewards(params, replay, idx)
            out[f'drift_mae_lag{k}'] = float(np.abs(current - old).mean())
            if np.ptp(current) > 0 and np.ptp(old) > 0:
                out[f'drift_pearson_lag{k}'] = float(np.corrcoef(current, old)[0, 1])
                out[f'drift_spearman_lag{k}'] = float(np.corrcoef(ranks(current), ranks(old))[0, 1])
        return out

    def snapshot(self, directory, physical_step):
        """Versioned params-only snapshot plus a manifest line."""
        folder = Path(directory) / f'{self.snapshot_prefix}_snapshots'
        folder.mkdir(parents=True, exist_ok=True)
        name = f'params_u{self.updates_done:05d}_s{int(physical_step):07d}.msgpack'
        temporary = (folder / name).with_suffix('.tmp')
        temporary.write_bytes(serialization.to_bytes(jax.device_get(self.reward_params())))
        temporary.replace(folder / name)
        with (folder / 'manifest.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(file=name, completed_updates=self.updates_done,
                                         physical_step=int(physical_step),
                                         **self.snapshot_extra())) + '\n')
        return folder / name

    def snapshot_extra(self):
        return {}
