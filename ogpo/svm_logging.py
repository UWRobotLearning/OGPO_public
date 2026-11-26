"""Completed-episode statistics and read-only SVM evaluation artifacts."""
from collections import deque
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import numpy as np
import imageio.v2 as imageio


class TrainingEpisodes:
    """One row per completed episode; the curve is constant between completions."""
    def __init__(self, directory, window=20):
        self.path = Path(directory) / 'training_episodes.csv'
        if self.path.exists():
            raise ValueError('Refusing to append a fresh run to existing episode statistics')
        self.window = deque(maxlen=window)
        self.completed = 0

    def finish(self, physical_step, success):
        self.completed += 1
        self.window.append(int(bool(success)))
        row = dict(physical_step=int(physical_step), completed_episodes=self.completed,
                   window_episodes=len(self.window), window_successes=sum(self.window),
                   rolling_success_rate=sum(self.window)/len(self.window))
        exists = self.path.exists()
        with self.path.open('a', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        return row


class EvaluationArtifacts:
    """Observe the same scored rollouts; never train the classifier or add replay data."""
    def __init__(self, directory, physical_step, mode, seed, svm, encode_fn,
                 record_seed=0, record_episodes=4, fps=20):
        self.directory = Path(directory) / f'step_{physical_step:06d}' / mode
        self.directory.mkdir(parents=True, exist_ok=False)
        self.step, self.mode, self.seed = physical_step, mode, seed
        self.svm, self.encode_fn = svm, encode_fn
        self.record_episodes = record_episodes if seed == record_seed else 0
        self.fps = fps
        self.trajectories, self.videos = [], []
        self.background = None
        self.writer = None
        self.current = None
        self.simulator_frames = 0

    def start_episode(self, index, observation, info, image):
        if 'eef_pixel' not in info:
            raise RuntimeError('SVM trajectory logging requires calibrated end-effector telemetry')
        if self.background is None:
            self.background = np.array(image, copy=True)
            self.background_state = int(info['init_state_id'])
        self.current = dict(pixels=[], positions=[], process_rewards=[], rewards=[], actions=[])
        self.telemetry = info
        self.episode_index, self.init_state = index, int(info['init_state_id'])
        self.simulator_frames = 0
        if index < self.record_episodes:
            name = f'episode_{index:02d}.mp4'
            self.writer = imageio.get_writer(str(self.directory/name), fps=self.fps,
                                            codec='libx264', macro_block_size=1)
            self.writer.append_data(np.asarray(image))
            self.videos.append(name)

    def before_step(self, observation, action):
        if isinstance(observation, dict):
            state, images = observation['state'], observation.get('image')
            if images is not None:
                if self.encode_fn is None:
                    raise ValueError('SVM evaluation rewards require the frozen encoder')
                features = np.asarray(self.encode_fn(state[None], images[None])[0])
            else:
                features = state
        else:
            features = np.asarray(observation)
        # Score the PRE-action state with the action actually sent to the simulator.
        reward = float(self.svm.reward(features[None], np.asarray(action)[None], np.zeros(1))[0])
        self.current['pixels'].append(self.telemetry['eef_pixel'])
        self.current['positions'].append(self.telemetry['eef_position'])
        self.current['process_rewards'].append(reward)
        self.current['actions'].append(np.asarray(action))

    def after_step(self, outcome, info, image):
        self.current['rewards'].append(float(outcome)+self.current['process_rewards'][-1])
        self.telemetry = info
        self.simulator_frames += 1
        if self.writer is not None:
            self.writer.append_data(np.asarray(image))

    def end_episode(self, success):
        self.current['pixels'].append(self.telemetry['eef_pixel'])
        self.current['positions'].append(self.telemetry['eef_position'])
        self.current.update(success=bool(success), init_state_id=self.init_state)
        self.trajectories.append(self.current)
        self.current = None
        self.close()

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None

    def finish(self):
        self.close()
        if not self.trajectories:
            raise ValueError('No completed evaluation trajectories to plot')
        bound = self.svm.scale * self.svm.clip
        imageio.imwrite(self.directory/'background.png', self.background)
        arrays = {}
        for i, trajectory in enumerate(self.trajectories):
            for key in ['pixels','positions','process_rewards','rewards','actions']:
                arrays[f'episode_{i:02d}_{key}'] = np.asarray(trajectory[key])
        overlays = {}
        for outcome,filename in [('all','reward_overlay.png'),('success','reward_overlay_success.png'),('failure','reward_overlay_failure.png')]:
            render_reward_overlay(self.background,self.trajectories,self.directory/filename,
                physical_step=self.step,mode=self.mode,seed=self.seed,bound=bound,
                ready=self.svm.ready,outcome=outcome)
            overlays[outcome]=filename
        np.savez_compressed(self.directory/'trajectories.npz', **arrays)
        manifest = dict(physical_step=self.step, mode=self.mode, seed=self.seed,
            episodes=len(self.trajectories), successes=sum(t['success'] for t in self.trajectories),
            background_init_state_id=self.background_state, discriminator_ready=self.svm.ready,
            discriminator_updates=int(self.svm.state.step), color='learned process reward, excluding outcome reward',
            note='All held-out reset trajectories projected on the first episode initial agent-view image.',
            episode_results=[dict(init_state_id=t['init_state_id'],success=t['success'],length=len(t['actions'])) for t in self.trajectories],
            overlay='reward_overlay.png', overlays=overlays,background='background.png',
            reward_color_bound=bound,trajectory_data='trajectories.npz', videos=self.videos)
        temporary = self.directory/'manifest.tmp'
        temporary.write_text(json.dumps(manifest,indent=2)+'\n')
        temporary.replace(self.directory/'manifest.json')
        return manifest


def select_trajectories(trajectories, outcome):
    if outcome not in ('all','success','failure'):
        raise ValueError('Unknown trajectory outcome: '+outcome)
    return [t for t in trajectories if outcome=='all' or bool(t['success'])==(outcome=='success')]


def render_reward_overlay(background, trajectories, path, *, physical_step, mode, seed,
                          bound, ready, outcome='all'):
    """Same background/projection/color scale; filter only by measured episode outcome."""
    selected=select_trajectories(trajectories,outcome)
    norm=Normalize(-max(bound,1e-8),max(bound,1e-8))
    fig,ax=plt.subplots(figsize=(6,5),layout='constrained')
    ax.imshow(background)
    for trajectory in selected:
        pixels=np.asarray(trajectory['pixels'],dtype=float)
        segments=np.stack([pixels[:-1],pixels[1:]],axis=1)
        valid=np.isfinite(segments).all(axis=(1,2))
        ax.add_collection(LineCollection(segments[valid],colors='black',linewidth=2.8,alpha=.35))
        lines=LineCollection(segments[valid],cmap='coolwarm',norm=norm,linewidth=1.6,alpha=.95)
        lines.set_array(np.asarray(trajectory['process_rewards'])[valid])
        ax.add_collection(lines)
    h,w=background.shape[:2]
    label={'all':'All','success':'Successful','failure':'Unsuccessful'}[outcome]
    ax.set(xlim=(-.5,w-.5),ylim=(h-.5,-.5),
           title=f'{mode} · seed {seed} · {physical_step:,} steps\n{label}: {len(selected)} / {len(trajectories)} episodes')
    ax.axis('off')
    fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap='coolwarm'),ax=ax,
                 label='Learned process reward: λ clip(discriminator logit)')
    if not selected:
        ax.text(.5,.5,f'No {label.lower()} episodes',transform=ax.transAxes,ha='center',
                bbox=dict(facecolor='white',alpha=.9))
    elif not ready:
        ax.text(.02,.02,'Classifier not trained: shaping is zero',transform=ax.transAxes,
                fontsize=9,bbox=dict(facecolor='white',alpha=.9))
    path=Path(path);temporary=path.with_name(path.stem+'.tmp.png')
    fig.savefig(temporary,dpi=150);plt.close(fig);temporary.replace(path)
    return len(selected)
