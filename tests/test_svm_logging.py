import csv
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np

from ogpo.svm_logging import TrainingEpisodes, EvaluationArtifacts, select_trajectories
from ogpo.utils.evaluation import evaluate


def test_completed_episode_denominator_and_window(tmp_path):
    log=TrainingEpisodes(tmp_path)
    # No row for an ongoing episode and no denominator before the first completion.
    assert not log.path.exists()
    for i in range(23):
        row=log.finish(13*(i+1),i%2==0)
        assert type(row['completed_episodes']) is int and row['completed_episodes']==i+1
        assert row['window_episodes']==min(i+1,20)
        assert row['rolling_success_rate']==row['window_successes']/row['window_episodes']
    assert row['window_episodes']==20 and row['window_successes']==10
    records=list(csv.DictReader(log.path.open()))
    assert len(records)==23 and records[-1]['physical_step']=='299'


class FakeSVM:
    scale=.05
    clip=20.
    ready=True
    state=SimpleNamespace(step=32)
    calls=0
    def reward(self,observations,actions,outcomes):
        self.calls+=len(observations)
        return outcomes+.1*observations[:,0]+.05*actions[:,0]


class FakeEvalEnv:
    episodes=0
    steps=0
    def info(self):
        return dict(eef_pixel=[2+self.t,5+self.episodes%2],eef_position=[float(self.t),0.,0.],
                    success=float(self.t==3))
    def obs(self):
        return dict(state=np.array([float(self.t),0.,0.],np.float32),image=np.zeros((16,16,6),np.uint8))
    def reset(self,**kwargs):
        self.t=0;self.episodes+=1
        return self.obs(),dict(init_state_id=24+self.episodes,**self.info())
    def step(self,action):
        assert np.abs(action).max()<=1
        self.t+=1;self.steps+=1
        return self.obs(),float(self.t==3),self.t==3,False,self.info()
    def render(self):
        return np.zeros((16,16,3),np.uint8)


def test_records_four_of_twenty_five_without_extra_rollouts(tmp_path):
    env=FakeEvalEnv();svm=FakeSVM()
    agent=SimpleNamespace(config={},sample_actions=lambda observations,rng:np.array([2.,0.]))
    observer=EvaluationArtifacts(tmp_path,10000,'ODE',0,svm,lambda state,images:state)
    stats,trajs,extra_renders=evaluate(agent,env,10000,num_eval_episodes=25,
        action_dim=2,observer=observer)
    manifest=observer.finish()
    assert env.episodes==25 and env.steps==75
    assert len(trajs)==25 and not extra_renders and stats['success']==1
    assert len(manifest['videos'])==4 and manifest['episodes']==25
    assert svm.calls==75  # Each physical pre-action state scored exactly once.
    directory=observer.directory
    assert len(list(directory.glob('*.mp4')))==4
    assert all((directory/v).stat().st_size>0 for v in manifest['videos'])
    assert (directory/'reward_overlay.png').stat().st_size>0
    assert set(manifest['overlays'])=={'all','success','failure'}
    assert all((directory/name).stat().st_size>0 for name in manifest['overlays'].values())
    np.testing.assert_array_equal(__import__('imageio').v2.imread(directory/'background.png'),np.zeros((16,16,3),np.uint8))
    with np.load(directory/'trajectories.npz') as raw:
        np.testing.assert_allclose(raw['episode_00_process_rewards'],[.05,.15,.25])
        np.testing.assert_allclose(raw['episode_00_rewards'],[.05,.15,1.25])
        assert raw['episode_00_pixels'].shape==(4,2)
        assert raw['episode_00_actions'].shape==(3,2)
    assert json.loads((directory/'manifest.json').read_text())['discriminator_updates']==32


def test_other_seeds_get_overlays_but_no_video(tmp_path):
    observer=EvaluationArtifacts(tmp_path,10000,'SDE',101,FakeSVM(),lambda state,images:state,record_seed=100)
    env=FakeEvalEnv();obs,info=env.reset()
    observer.start_episode(0,obs,info,env.render())
    observer.before_step(obs,np.zeros(2))
    obs,outcome,_,_,info=env.step(np.zeros(2));observer.after_step(outcome,info,env.render())
    observer.end_episode(False)
    manifest=observer.finish()
    assert manifest['videos']==[] and not list(observer.directory.glob('*.mp4'))


def test_outcome_filter_uses_episode_labels_not_reward_sign():
    # A successful episode can contain negative learned rewards, and vice versa.
    positive=dict(success=True,process_rewards=[-1.,-.2],pixels=[[0,0],[1,1],[2,2]])
    negative=dict(success=False,process_rewards=[1.,.2],pixels=[[0,0],[1,2],[2,3]])
    trajectories=[positive,negative]
    assert select_trajectories(trajectories,'all')==trajectories
    assert select_trajectories(trajectories,'success')==[positive]
    assert select_trajectories(trajectories,'failure')==[negative]
    assert select_trajectories([positive],'failure')==[]
