"""Numerical checks for episode-outcome labels and current-discriminator replay rewards."""
import json
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from ogpo.success_visitation import SuccessVisitation, Discriminator, _update
from ogpo.utils.datasets import ReplayBuffer


def replay():
    template = dict(observations=np.zeros(3, np.float32), next_observations=np.zeros(3, np.float32),
                    actions=np.zeros(2, np.float32), rewards=np.float32(0),
                    terminals=np.float32(0), masks=np.float32(1))
    rb = ReplayBuffer.create(template, 32, numpy_rng=np.random.default_rng(8))
    for outcome in [0, 1]:
        for step in range(8):
            rb.add_transition(dict(observations=np.full(3, 2*outcome-1, np.float32),
                next_observations=np.full(3, 2*outcome-1, np.float32), actions=np.zeros(2, np.float32),
                rewards=float(outcome and step == 7), terminals=float(step == 7), masks=float(not(outcome and step == 7)),
                is_success=float(outcome)))
    return rb


def test_classifier_labels_entire_episode_and_learns_both_classes():
    rb = replay()
    svm = SuccessVisitation(3, 2, 100, gradient_steps=80)
    metrics = svm.update(rb)
    assert metrics['positive_transitions'] == metrics['negative_transitions'] == 8
    assert metrics['balanced_accuracy'] == 1
    shaped = svm.reward(np.array([[-1]*3, [1]*3], np.float32), np.zeros((2,2), np.float32), np.zeros(2))
    assert shaped[0] < 0 < shaped[1]
    assert np.abs(shaped).max() <= svm.scale * svm.clip
    # Labels are trajectory outcomes; nonterminal successful transitions are positive too.
    assert rb._traj_success_mask[8:15].all() and not rb['rewards'][8:15].any()


def test_missing_class_is_not_treated_as_training_data():
    rb = replay()
    rb.size = 8  # Only the failed episode is visible.
    svm = SuccessVisitation(3, 2, 100)
    before = jax.tree.leaves(svm.state.params)
    metrics = svm.update(rb)
    assert metrics['skipped_missing_class'] == 1 and not svm.ready
    for a,b in zip(before,jax.tree.leaves(svm.state.params)):
        np.testing.assert_array_equal(a,b)
    outcomes = np.array([0,1],np.float32)
    np.testing.assert_array_equal(svm.reward(np.zeros((2,3)), np.zeros((2,2)), outcomes), outcomes)


def test_balanced_bce_has_correct_sign_at_zero_logit():
    svm = SuccessVisitation(3,2,100)
    # Compare the explicit balanced BCE objective to a direct two-class computation.
    obs = np.array([[1,2,3]],np.float32); actions=np.zeros((1,2),np.float32)
    state, metrics = _update(svm.state, obs, actions, -obs, actions)
    model=Discriminator()
    pos=model.apply({'params':svm.state.params},obs,actions)
    neg=model.apply({'params':svm.state.params},-obs,actions)
    expected=.5*(jax.nn.softplus(-pos).mean()+jax.nn.softplus(neg).mean())
    np.testing.assert_allclose(metrics['loss'],expected)
    assert np.isfinite(float(metrics['loss'])) and int(state.step)==1


def test_sampling_relabels_each_physical_step_before_discounting():
    rb = replay()
    # Deterministic start 6 crosses the failure boundary after two valid steps.
    class FixedRng:
        def choice(self,*a,**kw): return np.array([6])
    rb.numpy_rng = FixedRng()
    calls=[]
    def reward(obs,actions,outcomes):
        calls.append(obs.copy())
        return outcomes + obs[...,0]
    rb.reward_fn=reward
    batch=rb.sample_sequence(1,4,.5)
    assert calls[0].shape==(1,4,3)
    np.testing.assert_array_equal(calls[0][0,:,0],[-1,-1,1,1])
    np.testing.assert_allclose(batch['rewards'][0],[-1,-1.5,-1.25,-1.125])
    np.testing.assert_array_equal(batch['valid'][0],[1,1,0,0])
    # Changing the reward model affects old replay immediately; raw outcomes stay unchanged.
    rb.reward_fn=lambda obs,actions,outcomes:outcomes+2
    np.testing.assert_allclose(rb.sample_sequence(1,4,.5)['rewards'][0],[2,3,3.5,3.75])
    assert rb['rewards'][:8].sum()==0


def test_q_bounds_cover_positive_shaped_targets(tmp_path):
    from ogpo.utils.main_helper import get_q_bounds
    path=tmp_path/'spec.json';path.write_text(json.dumps({'reward':'svm','svm':{'scale':.05,'clip':20}}))
    with patch.dict('os.environ',{'OGPO_LIBERO_SPEC':str(path)}):
        np.testing.assert_allclose(get_q_bounds('libero-90-task02-image',.99),[-100,200])


def test_checkpoint_saved_with_optimizer(tmp_path):
    from flax import serialization
    svm=SuccessVisitation(3,2,100,gradient_steps=2);svm.update(replay());svm.save(tmp_path)
    restored=serialization.from_bytes(svm.state,(tmp_path/'svm_discriminator.msgpack').read_bytes())
    assert int(restored.step)==2


def test_online_runner_labels_and_relabels_without_changing_sparse_mode(tmp_path, monkeypatch):
    from ogpo.runners import online_rl_runner as runner
    from ogpo.utils.datasets import Dataset
    class Env:
        cfg={'reward':'svm','svm':{'gradient_steps':1,'update_every':4},'eval_logging':{'enabled':False}}
        episodes=0
        t=0
        @property
        def unwrapped(self): return self
        def reset(self,**kwargs):
            self.episodes+=1;self.t=0
            return np.full(3,self.episodes%2,dtype=np.float32),{}
        def step(self,action):
            self.t+=1;done=self.t==3;success=done and self.episodes%2==1
            return np.full(3,self.episodes%2,dtype=np.float32),float(success),bool(success),bool(done and not success),{'success':float(success)}
    class Agent:
        config={'use_state':'proprio'}
        batches=[]
        def sample_actions(self,observations,rng):return np.zeros(8,np.float32)
        def compute_flow_actions(self,**kwargs):return np.zeros(8,np.float32)
        def batch_update(self,batch,batch_success,success_flag):
            self.batches.append(np.array(batch['rewards']))
            return self,{'loss':0.}
    class Logger:
        records=[]
        def log(self,metrics,prefix,step):self.records.append((prefix,metrics))
    monkeypatch.setattr(runner,'log_memory',lambda *a,**k:None)
    monkeypatch.setattr(runner,'save_agent',lambda *a,**k:None)
    evaluated=[]
    monkeypatch.setattr(runner,'_run_evaluation',lambda *a,**k:evaluated.append(a[6]) or {'success':0.})
    ds=Dataset.create(observations=np.zeros((8,3),np.float32),actions=np.zeros((8,2),np.float32),
        rewards=np.zeros(8,np.float32),next_observations=np.zeros((8,3),np.float32),
        terminals=np.array([0,0,0,1,0,0,0,1],np.float32),masks=np.ones(8,np.float32))
    # Exercise the same EpisodeMonitor wrapper as the production LIBERO path.
    import gymnasium as gym
    from envs.env_utils import EpisodeMonitor
    class WrappedEnv(Env, gym.Env):
        observation_space=gym.spaces.Box(-1.,1.,(3,),dtype=np.float32)
        action_space=gym.spaces.Box(-1.,1.,(2,),dtype=np.float32)
    env=EpisodeMonitor(WrappedEnv())
    assert getattr(env,'cfg',{}) == {}
    agent=Agent();logger=Logger()
    _,_,_,rb=runner.run_online_rl(agent,env,None,None,ds,{},logger,str(tmp_path),'ogpo',
        online_steps=12,start_training=9,batch_size=1,horizon_length=4,discount=.99,
        use_success_buffer=False,n_eval_envs=1,eval_interval=4,eval_episodes=1,
        save_interval=0,buffer_size=32,force_jax_sync=False,encode_fn=lambda *a:None)
    assert rb._traj_success_mask[:3].all() and not rb._traj_success_mask[3:6].any()
    assert len(agent.batches)>0 and (tmp_path/'svm_discriminator.msgpack').exists()
    assert any(prefix=='svm' and row['updates']>0 for prefix,row in logger.records)
    np.testing.assert_array_equal(rb['rewards'][:6],[0,0,1,0,0,0])
    logs=[row for prefix,row in logger.records if prefix=='svm']
    assert len(logs)==3  # Steps 4,8,12; episodes end at 3,6,9,12.
    assert [row['episode'] for row in logs]==[1,2,4]
    assert [row['updates'] for row in logs]==[0,1,2]
    assert callable(rb.reward_fn)
    assert evaluated==[4,4,8,8,12,12]  # ODE/SDE, including checkpoints before RL warm-up ends.
    import csv
    episodes=list(csv.DictReader((tmp_path/'training_episodes.csv').open()))
    assert [int(row['completed_episodes']) for row in episodes]==[1,2,3,4]
    assert [int(row['physical_step']) for row in episodes]==[3,6,9,12]
    # Verify the actual OGPO batch receives shaping, not merely that a callback exists.
    raw_prefix_values=np.array([0.,1.,.99,.99**2,.99**3])
    assert any(np.min(np.abs(batch[...,None]-raw_prefix_values),axis=-1).max()>1e-6
               for batch in agent.batches)
