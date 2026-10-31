"""Warm, synchronized, batch-one latency of native pi0.5 and OGPO heads.

Run each mode in its own Python environment, sequentially on a free GPU.
Cached-conditioning timings exclude vision; complete-policy timings include it.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def measure(fn, repeats=50):
    import jax
    import numpy as np
    started=time.perf_counter(); out=fn(); jax.block_until_ready(out)
    first=time.perf_counter()-started
    for _ in range(5): jax.block_until_ready(fn())
    times=[]
    for _ in range(repeats):
        started=time.perf_counter();out=fn();jax.block_until_ready(out)
        times.append(1000*(time.perf_counter()-started))
    return dict(mean_ms=float(np.mean(times)),median_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times,95)),n=repeats,first_call_seconds=first)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['pi05','ogpo'])
    parser.add_argument('--gpu',default='0');parser.add_argument('--root',type=Path,default=Path('/data/rohan/Reward-Modeling/ogpo_libero'))
    args=parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu,XLA_PYTHON_CLIENT_PREALLOCATE='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
    import jax
    import jax.numpy as jnp
    import numpy as np
    obs=np.load(args.root/'latency/observation.npz')
    prompt='put the black bowl in the top drawer of the cabinet'
    result=dict(mode=args.mode,gpu=args.gpu,device=str(jax.devices()[0]),batch_size=1,flow_steps=10,
                note='50 warm synchronized repetitions on one fixed real demo observation; no simulator, RPC, training updates or compilation in warm latency.')
    if args.mode=='pi05':
        from openpi.training import config
        from openpi.models import model as model_module
        from openpi.models.pi0 import make_attn_mask
        from openpi.policies import policy as policy_module
        from openpi.shared import nnx_utils
        from openpi import transforms
        from openpi.training import checkpoints
        checkpoint=Path('/data/rohan/Reward-Modeling/pi0_checkpoints/pi05_libero')
        cfg=config.get_config('pi05_libero')
        model=cfg.model.load(model_module.restore_params(checkpoint/'params',dtype=jnp.bfloat16))
        data=cfg.data.create(cfg.assets_dirs,cfg.model)
        norm=checkpoints.load_norm_stats(checkpoint/'assets',data.asset_id)
        policy=policy_module.Policy(model,transforms=[*data.data_transforms.inputs,
            transforms.Normalize(norm,use_quantiles=data.use_quantile_norm),*data.model_transforms.inputs],
            output_transforms=[*data.model_transforms.outputs,transforms.Unnormalize(norm,use_quantiles=data.use_quantile_norm),*data.data_transforms.outputs])
        raw={'observation/image':obs['front'],'observation/wrist_image':obs['wrist'],
             'observation/state':obs['state'],'prompt':prompt}
        inp=policy._input_transform(dict(raw))
        observation=model_module.Observation.from_dict(jax.tree.map(lambda a:jnp.asarray(a)[None],inp))
        noise=jax.random.normal(jax.random.key(100),(1,model.action_horizon,model.action_dim))
        def prefix(self, observation):
            observation=model_module.preprocess_observation(None,observation,train=False)
            tokens,mask,ar=self.embed_prefix(observation)
            _,cache=self.PaliGemma.llm([tokens,None],mask=make_attn_mask(mask,ar),positions=jnp.cumsum(mask,axis=1)-1)
            return observation,mask,cache
        def head(self, observation, prefix_mask, cache, noise):
            dt=-1./10
            def step(carry):
                actions,t=carry
                tokens,mask,ar,cond=self.embed_suffix(observation,actions,jnp.broadcast_to(t,1))
                pre=jnp.broadcast_to(prefix_mask[:,None,:],(1,tokens.shape[1],prefix_mask.shape[1]))
                attn=jnp.concatenate([pre,make_attn_mask(mask,ar)],axis=-1)
                positions=jnp.sum(prefix_mask,axis=-1)[:,None]+jnp.cumsum(mask,axis=-1)-1
                (_,out),_=self.PaliGemma.llm([None,tokens],mask=attn,positions=positions,kv_cache=cache,adarms_cond=[None,cond])
                velocity=self.action_out_proj(out[:,-self.action_horizon:])
                return actions+dt*velocity,t+dt
            return jax.lax.while_loop(lambda carry:carry[1]>=-dt/2,step,(noise,1.))[0]
        prefix_fn=nnx_utils.module_jit(types.MethodType(prefix,model))
        head_fn=nnx_utils.module_jit(types.MethodType(head,model))
        cached=prefix_fn(observation);jax.block_until_ready(cached)
        reference=policy._sample_actions(observation,noise=noise)
        split=head_fn(*cached,noise)
        np.testing.assert_allclose(np.asarray(split),np.asarray(reference),rtol=2e-3,atol=2e-3)
        result.update(checkpoint=str(checkpoint),predicted_actions=model.action_horizon,executed_actions_in_prior_dsrl=10,
            split_max_abs_error=float(np.max(np.abs(np.asarray(split)-np.asarray(reference)))),
            prefix=measure(lambda:prefix_fn(observation)),
            head=measure(lambda:head_fn(*cached,noise)),
            complete=measure(lambda:policy.infer(dict(raw),noise=noise)))
    else:
        from libero import overrides
        from ogpo.utils.config_loader import load_config,config_to_agent_dict
        from ogpo.agents.ogpo import OGPOAgent
        from ogpo.agents.modules.flax_utils import restore_agent_with_file
        from ogpo.networks.encoders.paligemma import load_paligemma_encoder
        cfg=json.loads((args.root/'libero_90_task29_bc1k_rl.json').read_text())
        os.environ['OGPO_LIBERO_SPEC']=str(args.root/'libero_90_task29_bc1k_rl.json')
        ac=config_to_agent_dict(load_config('ogpo',overrides(cfg)))
        ac.update(actor_obs='state',critic_obs='state',_encoder_frozen=True,
            _two_tier_img_dim=4096,_two_tier_proprio_dim=8,q_min=-100.,q_max=0.)
        agent=OGPOAgent.create(100,np.zeros(4104,np.float32),np.zeros(7,np.float32),ac,ac.adv_clip_min)
        agent=restore_agent_with_file(agent,cfg['bc_source']['checkpoint'])
        encoder=load_paligemma_encoder(checkpoint_path=cfg['encoder_checkpoint'],env_name=cfg['env_name'],
            encoder_device=0,tokenizer_path=ac.paligemma_tokenizer_path)
        images=np.concatenate([obs['front'],obs['wrist']],axis=-1)[None]
        state=obs['state'][None]; features=encoder(state,images)
        key=jax.random.key(100)
        ode=lambda:agent.compute_flow_actions_corrected(features,rng=key)
        bon=lambda:agent.sample_actions_BON(features,rng=key)
        result.update(checkpoint=cfg['bc_source']['checkpoint'],predicted_actions=4,executed_actions=4,
            actor_parameters=sum(a.size for a in jax.tree.leaves(agent.actor_network.params['modules_actor'])),
            prefix=measure(lambda:encoder(state,images)),head=measure(ode),
            complete=measure(lambda:agent.compute_flow_actions_corrected(encoder(state,images),rng=key)),
            sde_best_of_n=ac.best_of_n,sde_bon_head=measure(bon),
            sde_bon_complete=measure(lambda:agent.sample_actions_BON(encoder(state,images),rng=key)))
    output=args.root/'latency'/f'{args.mode}.json';output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
