"""Native pi05 action expert with LoRA and OGPO denoising-chain likelihoods.

Vision/language weights and all pretrained action weights remain frozen. Only
Gemma action-expert LoRA A/B matrices are optimized. No BC initialization.
"""
from dataclasses import replace
from pathlib import Path
import types
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx, traverse_util
import optax
from openpi.training import config, checkpoints
from openpi.models import model as model_module
from openpi.models.pi0 import make_attn_mask
from openpi.policies import policy as policy_module
from openpi.shared import nnx_utils
from openpi import transforms


def prefix(model, observation):
    observation = model_module.preprocess_observation(None, observation, train=False)
    tokens, mask, ar = model.embed_prefix(observation)
    (hidden, _), cache = model.PaliGemma.llm(
        [tokens, None], mask=make_attn_mask(mask, ar), positions=jnp.cumsum(mask, axis=1)-1)
    feature = (hidden.astype(jnp.float32)*mask[..., None]).sum(1)/jnp.maximum(mask.sum(1,keepdims=True),1)
    return mask, cache, observation.state, feature


class NativeHead:
    def __init__(self, checkpoint, seed=100, learning_rate=4.5e-5, group_size=32):
        checkpoint = Path(checkpoint)
        cfg = config.get_config('pi05_libero')
        base = model_module.restore_params(checkpoint/'params', dtype=jnp.bfloat16)
        self.reference = cfg.model.load(base)
        lora_cfg = replace(cfg.model, action_expert_variant='gemma_300m_lora')
        shape_model = nnx.eval_shape(lambda: lora_cfg.create(jax.random.key(seed)))
        graph, shape_state = nnx.split(shape_model)
        flat_base = traverse_util.flatten_dict(base)
        flat_shapes = traverse_util.flatten_dict(shape_state.to_pure_dict())
        params, self.adapter_paths = {}, []
        key = jax.random.key(seed)
        for path, shape in flat_shapes.items():
            if 'lora' in '/'.join(map(str,path)):
                assert '_1' in '/'.join(map(str,path)), f'Unexpected non-expert adapter: {path}'
                key, init = jax.random.split(key)
                params[path] = (jax.random.normal(init,shape.shape)*.01 if str(path[-1]).endswith('_a')
                                else jnp.zeros(shape.shape)).astype(jnp.float32)
                self.adapter_paths.append(path)
            else:
                if path not in flat_base or flat_base[path].shape != shape.shape:
                    raise ValueError(f'Checkpoint mismatch: {path}')
                params[path] = flat_base[path]
        shape_state.replace_by_pure_dict(traverse_util.unflatten_dict(params))
        model = nnx.merge(graph, shape_state)
        filt = nnx_utils.PathRegex('.*lora.*')
        self.graph, adapters, self.frozen = nnx.split(model, filt, ...)
        self.template = adapters
        self.params = adapters.to_pure_dict()
        self.target = jax.tree.map(lambda x:x.copy(), self.params)
        self.optimizer = optax.chain(optax.clip_by_global_norm(1.),optax.adam(learning_rate))
        self.opt_state = self.optimizer.init(self.params)
        self.group_size = group_size
        self.horizon, self.dim = model.action_horizon, model.action_dim
        data = cfg.data.create(cfg.assets_dirs,cfg.model)
        norms = checkpoints.load_norm_stats(checkpoint/'assets',data.asset_id)
        self.policy = policy_module.Policy(self.reference,
            transforms=[*data.data_transforms.inputs,transforms.Normalize(norms,use_quantiles=data.use_quantile_norm),*data.model_transforms.inputs],
            output_transforms=[*data.model_transforms.outputs,transforms.Unnormalize(norms,use_quantiles=data.use_quantile_norm),*data.data_transforms.outputs])
        self.prefix_fn = nnx_utils.module_jit(types.MethodType(prefix,model))
        self.velocity = jax.jit(self._velocity)
        self.logprob_fn = jax.jit(self.logprob_step)
        self.weighted_grad = jax.jit(jax.value_and_grad(self._weighted_logprob))
        self.bc_grad = jax.jit(jax.value_and_grad(self._bc_loss))
        self.ode_fn = jax.jit(self._ode)
        self.sde_fn = jax.jit(self._sde)
        self.single_sde_fn = jax.jit(lambda p,c,k:self._sde(p,c,k,count=1))
        self.target_sde_fn = jax.jit(lambda p,c,k:self._sde(p,c,k,count=8))
        self.parameter_count = sum(x.size for x in jax.tree.leaves(self.params))

    def observation(self, raw, prompt):
        inp = self.policy._input_transform(dict(
            **{'observation/image':raw['image'][...,:3], 'observation/wrist_image':raw['image'][...,3:],
               'observation/state':raw['state'], 'prompt':prompt}))
        return model_module.Observation.from_dict(jax.tree.map(lambda a:jnp.asarray(a)[None],inp))

    def encode(self, raw, prompt):
        return (*self.prefix_fn(self.observation(raw,prompt)), self.frozen)

    def actions(self, ctx, normalized):
        return self.policy._output_transform({'state':np.asarray(ctx[2][0]),'actions':np.asarray(normalized)})['actions']

    def _velocity(self, adapters, ctx, x, tau):
        # Native pi05 flows from time 1 (noise) to 0 (actions). OGPO uses
        # tau=1-time and forward velocity = -native_velocity.
        state = jax.tree.map(lambda x:x, self.template)
        state.replace_by_pure_dict(adapters)
        mask, cache, robot_state, _, frozen = ctx
        model = nnx.merge(self.graph, state, frozen)
        batch = x.shape[0]
        if mask.shape[0] != batch:
            mask = jnp.repeat(mask,batch,axis=0)
            cache = jax.tree.map(lambda a:jnp.repeat(a,batch,axis=1),cache)
            robot_state = jnp.repeat(robot_state,batch,axis=0)
        obs = model_module.Observation(images={},image_masks={},state=robot_state)
        time = jnp.broadcast_to(1.-tau,(batch,))
        tokens, suffix_mask, ar, cond = model.embed_suffix(obs,x,time)
        pre = jnp.broadcast_to(mask[:,None,:],(batch,tokens.shape[1],mask.shape[1]))
        attn = jnp.concatenate([pre,make_attn_mask(suffix_mask,ar)],axis=-1)
        positions = mask.sum(-1)[:,None]+jnp.cumsum(suffix_mask,axis=-1)-1
        (_,out),_ = model.PaliGemma.llm([None,tokens],mask=attn,positions=positions,
            kv_cache=cache,adarms_cond=[None,cond])
        return -model.action_out_proj(out[:,-self.horizon:]).astype(jnp.float32)

    def _mean(self, adapters, ctx, x, step):
        tau = step/10.
        velocity = self._velocity(adapters,ctx,x,tau)
        # Match upstream OGPO's constant-noise score correction, skipping the
        # deterministic final step. Never clip intermediate native pi05 latents.
        correction = jnp.where(step<9,.5*.005**2*(tau*velocity-x)/(1.-tau),0.)
        return x+.1*(velocity+correction)

    def _ode(self, adapters, ctx, noise):
        def body(i,x):return x+.1*self._velocity(adapters,ctx,x,i/10.)
        return jax.lax.fori_loop(0,10,body,noise)

    def _sde(self, adapters, ctx, key, count=None):
        key, init = jax.random.split(key)
        x = jax.random.normal(init,(self.group_size if count is None else count,self.horizon,self.dim))
        def step(carry, i):
            x,key = carry;key,noise = jax.random.split(key)
            mu = self._mean(adapters,ctx,x,i)
            next_x = mu+jnp.where(i<9,.005,0.)*jax.random.normal(noise,x.shape)
            return (next_x,key),(x,next_x)
        (last,_),(before,after) = jax.lax.scan(step,(x,key),jnp.arange(10))
        return last,before,after

    def logprob_step(self, adapters, ctx, x, y, step):
        mu = self._mean(adapters,ctx,jax.lax.stop_gradient(x),step)
        # Action-dimension and denoising-horizon normalization as in OGPO.
        return (-.5*((jax.lax.stop_gradient(y)-mu)/.005)**2-jnp.log(.005*jnp.sqrt(2*jnp.pi))).mean((1,2))/10.

    def _weighted_logprob(self, adapters, ctx, x, y, step, coefficients):
        return jnp.sum(self.logprob_step(adapters,ctx,x,y,step)*jax.lax.stop_gradient(coefficients))

    def _bc_loss(self, adapters, ctx, target, noise, tau):
        x = (1-tau)*noise+tau*target
        velocity = self._velocity(adapters,ctx,x,tau)
        # Only the executed physical action coordinates are supervised.
        return .1*jnp.mean((velocity[:,:4,:7]-(target-noise)[:,:4,:7])**2)

    def actor_update(self, ctx, chain, advantages, success_example=None):
        _,before,after = chain
        # Candidates are sampled from target EMA policy, which is the reference
        # for the PPO likelihood ratio. Stop-gradient on sampled chains/Q values.
        old = sum(self.logprob_fn(self.target,ctx,before[i],after[i],i) for i in range(9))
        new = sum(self.logprob_fn(self.params,ctx,before[i],after[i],i) for i in range(9))
        def objective(logp):
            ratio = jnp.exp(jnp.clip(logp-old,-20,20))
            return -jnp.mean(jnp.minimum(ratio*advantages,jnp.clip(ratio,.99,1.01)*advantages))
        loss, coefficients = jax.value_and_grad(objective)(new)
        grads = jax.tree.map(jnp.zeros_like,self.params)
        # Exact chain-rule accumulation; avoids retaining all 10 transformer
        # activation graphs at once. No gradient through sampling or critics.
        for i in range(9):
            _,g = self.weighted_grad(self.params,ctx,before[i],after[i],jnp.asarray(i),coefficients)
            grads = jax.tree.map(jnp.add,grads,g)
        bc_loss = 0.
        if success_example is not None:
            bc_loss,g = self.bc_grad(self.params,*success_example)
            grads = jax.tree.map(jnp.add,grads,g)
        norm = optax.global_norm(grads)
        if not np.isfinite([float(norm),float(loss),float(bc_loss)]).all():
            raise FloatingPointError('Non-finite LoRA update; refusing to modify adapters')
        updates,self.opt_state = self.optimizer.update(grads,self.opt_state,self.params)
        self.params = optax.apply_updates(self.params,updates)
        self.target = jax.tree.map(lambda t,p:.995*t+.005*p,self.target,self.params)
        ratio = jnp.exp(jnp.clip(new-old,-20,20))
        return dict(actor_loss=float(loss),bc_loss=float(bc_loss),gradient_norm=float(norm),
            advantage_std=float(jnp.std(advantages)),ratio=float(ratio.mean()),
            clipped_fraction=float(jnp.mean(jnp.abs(ratio-1)>.01)))
