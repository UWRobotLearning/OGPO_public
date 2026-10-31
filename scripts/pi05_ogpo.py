"""Native pi0.5 LoRA OGPO: one configurable task/reward runner, no offline BC.

Run --smoke before a training launch. Stores rolling adapters/critic only; frozen
pretrained parameters are referenced by checkpoint path, never copied to output.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import pickle
import sys
import time
from collections import OrderedDict

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def write_json(path, value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--spec',required=True);ap.add_argument('--gpu',type=int,default=0)
    ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    cfg=json.loads(Path(args.spec).read_text());out=Path(cfg['output_dir']);out.mkdir(parents=True,exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu),XLA_PYTHON_CLIENT_PREALLOCATE='false',
        MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID=str(args.gpu),EGL_DEVICE_ID=str(args.gpu),
        OGPO_LIBERO_SPEC=str(Path(args.spec).resolve()),WANDB_MODE='disabled',OMP_NUM_THREADS='4')
    import jax
    import jax.numpy as jnp
    import numpy as np
    from flax import linen as nn
    import optax
    from ogpo.pi05_lora import NativeHead
    from envs.libero_utils import LiberoEnv
    started=time.time();rng=np.random.default_rng(cfg['seed']);key=jax.random.key(cfg['seed'])
    def next_key():
        nonlocal key
        key,sub=jax.random.split(key);return sub
    write_json(out/'status.json',dict(status='initializing',started=started,steps=0))
    head=NativeHead(cfg['checkpoint'],cfg['seed'],cfg.get('actor_lr',4.5e-5),cfg.get('group_size',32))
    print('Native action-expert LoRA parameters:',head.parameter_count,flush=True)
    env=LiberoEnv(evaluation=args.smoke);eval_env=None
    try:
        raw,_=env.reset(seed=cfg['seed']);ctx=head.encode(raw,cfg['prompt'])
        jax.block_until_ready(ctx)
        noise=jax.random.normal(next_key(),(1,head.horizon,head.dim))
        original=head.policy._sample_actions(head.observation(raw,cfg['prompt']),noise=noise)
        adapted=head.ode_fn(head.params,ctx,noise)
        difference=float(jnp.max(jnp.abs(original-adapted)))
        print('Zero-LoRA vs native max error:',difference,flush=True)
        np.testing.assert_allclose(np.asarray(original),np.asarray(adapted),atol=.005,rtol=.005)
        provenance=dict(algorithm='OGPO native pi05 LoRA',checkpoint=cfg['checkpoint'],
            trainable_parameters=head.parameter_count,trainable_paths=['/'.join(map(str,p)) for p in head.adapter_paths],
            zero_lora_max_error=difference,offline_bc=False,group_size=head.group_size,
            critic_batch_size=cfg.get('critic_batch_size',16),actor_state_batch_size=1,
            updates='One actor update and one critic update per collected 4-action chunk after 20k physical steps',
            evaluation='Single-sample ODE and single-sample SDE, same EMA adapters; no best-of-N',
            replay='One variable-duration action-chunk transition; discounted chunk rewards and gamma^duration bootstrap',
            reward=cfg['reward'],frozen_backbone=True,flow_steps=10,seed=cfg['seed'])
        write_json(out/'provenance.json',provenance)
        if args.smoke:
            t=time.time();chain=head.sde_fn(head.target,ctx,next_key());jax.block_until_ready(chain)
            print('SDE compiled, elapsed',time.time()-t,flush=True)
            old=jax.tree.map(lambda x:np.asarray(x).copy(),head.params)
            # Controlled nonzero group advantages test likelihood gradients,
            # not task learning. Smoke output is never used to initialize RL.
            advantages=jnp.linspace(-1,1,head.group_size)
            t=time.time();metrics=head.actor_update(ctx,chain,advantages,success_example=(ctx,chain[0][0:1],jax.random.normal(next_key(),(1,head.horizon,head.dim)),jnp.asarray(.5)));jax.block_until_ready(head.params)
            delta=max(float(np.max(np.abs(np.asarray(a)-b))) for a,b in zip(jax.tree.leaves(head.params),jax.tree.leaves(old)))
            assert np.isfinite(list(metrics.values())).all() and delta>0
            print('ADAPTER UPDATE',metrics,'delta',delta,'seconds',time.time()-t,flush=True)
            write_json(out/'smoke.json',dict(**provenance,update=metrics,adapter_delta=delta,update_seconds=time.time()-t))
            write_json(out/'status.json',dict(status='smoke_passed',started=started,finished=time.time(),steps=0))
            return

        class Critic(nn.Module):
            @nn.compact
            def __call__(self,feature,action):
                x=jnp.concatenate([feature,action],-1)
                for _ in range(5):x=nn.relu(nn.LayerNorm()(nn.Dense(512)(x)))
                return nn.Dense(1)(x)[...,0]
        Ensemble=nn.vmap(Critic,variable_axes={'params':0},split_rngs={'params':True},in_axes=None,out_axes=0,axis_size=10)
        critic=Ensemble();feature_dim=ctx[3].shape[-1]+8
        q=critic.init(next_key(),jnp.zeros((1,feature_dim)),jnp.zeros((1,28)))['params'];qt=q
        qopt=optax.adam(3e-4);qstate=qopt.init(q)
        qapply=jax.jit(lambda p,f,a:critic.apply({'params':p},f,a))
        @jax.jit
        def q_update(q,qt,state,features,actions,targets):
            def loss(params):
                predicted=critic.apply({'params':params},features,actions)
                return jnp.mean((predicted-targets[None,:])**2)
            loss,g=jax.value_and_grad(loss)(q);upd,state=qopt.update(g,state,q)
            q=optax.apply_updates(q,upd);qt=optax.incremental_update(q,qt,.005)
            return q,qt,state,loss
        # Store raw observations once per boundary. Bounded CPU prefix LRU
        # avoids putting replay KV caches on disk or retaining them on the GPU.
        replay=[];states=[];cache=OrderedDict();successful=[];episode_ids=[]
        def remember(raw,context=None):
            ident=len(states);states.append(raw)
            if context is not None:put_cache(ident,context)
            return ident
        def put_cache(ident,context):
            cache[ident]=jax.tree.map(np.asarray,context[:4]);cache.move_to_end(ident)
            while len(cache)>64:cache.popitem(last=False)
        def context(ident):
            if ident in cache:
                cache.move_to_end(ident)
                return (*jax.tree.map(jnp.asarray,cache[ident]),head.frozen)
            value=head.encode(states[ident],cfg['prompt']);put_cache(ident,value);return value
        def feature(c,raw):return np.concatenate([np.asarray(c[3][0]),raw['state']]).astype(np.float32)
        def candidate_actions(c,normalized):
            return np.stack([np.asarray(head.actions(c,a)[:4,:7]).clip(-1,1).reshape(-1) for a in np.asarray(normalized)])
        eval_env=LiberoEnv(evaluation=True)
        step=updates=0;last_eval=0;episode=0;gamma=.99
        current=remember(raw,ctx)
        fields=['step','success','episodes','seconds'];streams={}
        for mode in ('ODE','SDE'):
            stream=(out/f'eval_{mode.lower()}.csv').open('w',buffering=1)
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();streams[mode]=(stream,writer)
        diagnostic=(out/'diagnostics.jsonl').open('a',buffering=1)
        def save():
            path=out/'latest.pkl';temp=out/'latest.tmp'
            payload=dict(adapters=jax.device_get(head.params),target_adapters=jax.device_get(head.target),
                actor_optimizer=jax.device_get(head.opt_state),critic=jax.device_get(q),target_critic=jax.device_get(qt),
                critic_optimizer=jax.device_get(qstate),step=step,updates=updates,checkpoint=cfg['checkpoint'])
            with temp.open('wb') as f:pickle.dump(payload,f)
            temp.replace(path)
        def evaluate():
            for mode in ('ODE','SDE'):
                wins=0;t=time.time();eval_env.episode=0
                for ep in range(cfg.get('eval_episodes',25)):
                    write_json(out/'status.json',dict(status='evaluating',started=started,steps=step,budget=cfg.get('steps',50000),mode=mode,episode=ep+1,episodes=cfg.get('eval_episodes',25),updates=updates))
                    ob,_=eval_env.reset(seed=cfg['seed']+10000+ep);steps=0
                    # Fixed episode-specific randomness independent of training RNG.
                    ek=jax.random.key(100000+ep)
                    while steps<cfg.get('horizon',600):
                        c=head.encode(ob,cfg['prompt']);ek,sub=jax.random.split(ek)
                        if mode=='ODE':
                            ns=jax.random.normal(sub,(1,head.horizon,head.dim));a=head.ode_fn(head.target,c,ns)[0]
                        else:a=head.single_sde_fn(head.target,c,sub)[0][0]
                        actions=np.asarray(head.actions(c,a)[:4,:7]).clip(-1,1)
                        for action in actions:
                            ob,_,done,truncated,info=eval_env.step(action);steps+=1
                            if done or truncated:break
                        if done or truncated:
                            wins+=int(info['success']);break
                rate=wins/cfg.get('eval_episodes',25)
                streams[mode][1].writerow(dict(step=step,success=rate,episodes=cfg.get('eval_episodes',25),seconds=time.time()-t))
                print(f'EVAL {mode} step={step} success={rate:.3f}',flush=True)
        evaluate()
        write_json(out/'status.json',dict(status='running',started=started,steps=step,budget=cfg.get('steps',50000)))
        while step<cfg.get('steps',50000):
            c=context(current)
            if step<cfg.get('warmup_steps',20000):
                # Warm-up uses the untouched pretrained ODE policy, no random critic ranking.
                ns=jax.random.normal(next_key(),(1,head.horizon,head.dim));norm=head.ode_fn(head.target,c,ns)[0]
            else:norm=head.single_sde_fn(head.target,c,next_key())[0][0]
            actions=np.asarray(head.actions(c,norm)[:4,:7]).clip(-1,1)
            rewards=[];executed=[]
            for action in actions[:min(4,cfg.get('steps',50000)-step)]:
                next_raw,r,done,truncated,info=env.step(action);rewards.append(r);executed.append(action);step+=1
                if done or truncated:break
            nc=head.encode(next_raw,cfg['prompt']);nxt=remember(next_raw,nc)
            length=len(rewards);padded=np.zeros((4,7),np.float32);padded[:length]=executed
            record=dict(s=current,ns=nxt,f=feature(c,states[current]),nf=feature(nc,next_raw),a=padded.reshape(-1),
                reward=sum(gamma**i*r for i,r in enumerate(rewards)),discount=gamma**length*(1-int(done)),
                normalized=np.asarray(norm),length=length)
            episode_ids.append(len(replay));replay.append(record)
            if done or truncated:
                if info.get('training_success',info['success']):successful.extend(episode_ids)
                episode_ids=[];episode+=1;raw,_=env.reset(seed=cfg['seed']+episode);current=remember(raw)
            else:current=nxt
            if step>=cfg.get('warmup_steps',20000) and len(replay)>=cfg.get('critic_batch_size',16):
                t=time.time();batch=[replay[i] for i in rng.integers(len(replay),size=cfg.get('critic_batch_size',16))]
                targets=[]
                for rec in batch:
                    if rec['discount']==0:targets.append(rec['reward']);continue
                    next_ctx=context(rec['ns']);norms=head.target_sde_fn(head.target,next_ctx,next_key())[0]
                    acts=candidate_actions(next_ctx,norms[:8]);fs=np.repeat(rec['nf'][None],8,axis=0)
                    # Q variance reduction: average over fresh target-policy actions.
                    value=qapply(qt,fs,acts).mean()
                    targets.append(rec['reward']+rec['discount']*float(jnp.clip(value,-100,0)))
                q,qt,qstate,td=q_update(q,qt,qstate,np.stack([r['f'] for r in batch]),np.stack([r['a'] for r in batch]),np.array(targets))
                if not np.isfinite(float(td)): raise FloatingPointError('Non-finite critic loss')
                rec=replay[int(rng.integers(len(replay)))];actor_ctx=context(rec['s'])
                chain=head.sde_fn(head.target,actor_ctx,next_key())
                acts=candidate_actions(actor_ctx,chain[0]);fs=np.repeat(rec['f'][None],head.group_size,axis=0)
                qs=qapply(qt,fs,acts);adv=qs-qs.mean(axis=1,keepdims=True)
                low,high=adv.min(axis=0),adv.max(axis=0)
                advantages=jnp.where(low>0,low,jnp.where(high<0,high,0))
                example=None
                full_success=[i for i in successful if replay[i]['length']==4]
                if full_success:
                    sr=replay[int(rng.choice(full_success))];sc=context(sr['s'])
                    example=(sc,jnp.asarray(sr['normalized'])[None],jax.random.normal(next_key(),(1,head.horizon,head.dim)),jnp.asarray(rng.uniform(.01,.99)))
                if cfg.get('memory_sanity_force_regularizer') and example is None:
                    # Memory-only sanity test: exercise the success-regularizer
                    # allocation even when this short rollout did not succeed.
                    # Never enable in an experiment; these weights are discarded.
                    example=(actor_ctx,jnp.asarray(rec['normalized'])[None],jax.random.normal(next_key(),(1,head.horizon,head.dim)),jnp.asarray(.5))
                metrics=head.actor_update(actor_ctx,chain,advantages,example);updates+=1
                diagnostic.write(json.dumps(dict(step=step,updates=updates,td_loss=float(td),update_seconds=time.time()-t,**metrics))+'\n')
            if step-last_eval>=cfg.get('eval_every',10000) or step==cfg.get('steps',50000):
                save();evaluate();last_eval=step
            if step%100<4:
                write_json(out/'status.json',dict(status='running',started=started,steps=step,budget=cfg.get('steps',50000),updates=updates,elapsed=time.time()-started))
                print(f'RL step={step} updates={updates} elapsed={time.time()-started:.0f}s',flush=True)
        save();write_json(out/'status.json',dict(status='completed',started=started,finished=time.time(),steps=step,updates=updates))
    except BaseException as exc:
        write_json(out/'status.json',dict(status='failed',started=started,finished=time.time(),error=repr(exc)))
        raise
    finally:
        env.close()
        if eval_env is not None:eval_env.close()

if __name__=='__main__':main()
