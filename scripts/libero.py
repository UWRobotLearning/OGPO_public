"""One launcher for LIBERO OGPO tasks; benchmarks never save a trained policy."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def overrides(cfg):
    settings = {
        "env.name": cfg["env_name"], "experiment.seed": cfg["seed"],
        "experiment.project": "OGPO_LIBERO", "experiment.run_group": "pi05_features_sparse",
        "experiment.run_name": cfg["env_name"], "experiment.wandb_name": "seed",
        "training.bc_pi_steps": 500000, "training.online_steps": 200000,
        "training.gpu_mode": "single", "buffer.size": 200000,
        "buffer.start_training": 20000, "buffer.utd_q": 1, "buffer.utd_pi": 1,
        "eval.n_eval_envs": 1, "eval.eval_episodes": 25,
        "intervals.eval_interval_bc": 20000, "intervals.eval_interval": 10000,
        "intervals.log_interval": 1000, "intervals.save_interval_bc": 20000,
        "intervals.save_interval": 10000, "intervals.preemption_backup_interval": 10000, "bc.clip_bc": True, "bc.clip_bc_threshold": 0.45,
        "agent.actor_obs": "image", "agent.critic_obs": "image",
        "agent.vit_encoder": "paligemma", "agent.freeze_vision_encoder": True,
        "agent.encoder_device": 0,
        "agent.paligemma_tokenizer_path": "/data/rohan/Reward-Modeling/pi0_cache/openpi/big_vision/paligemma_tokenizer.model",
        "agent.actor_hidden_dims": [512,512,512,512], "agent.value_hidden_dims": [512,512,512,512,512],
        "agent.actor_layer_norm": False, "agent.layer_norm": True,
        "agent.actor_tau": 0.005, "agent.horizon_length": 4,
        "agent.actor_lr": 3e-4, "agent.critic_lr": 3e-4, "agent.ppo_lr": 4.5e-5,
        "agent.actor_scheduler": "cosine", "agent.actor_warmup_steps": 2000,
        "agent.actor_decay_steps": 50000, "agent.actor_end_value": 2e-5,
        "agent.critic_scheduler": "cosine", "agent.critic_warmup_steps": 500,
        "agent.critic_decay_steps": 5000, "agent.critic_end_value": 1e-8,
        "agent.obs_two_tier": True, "agent.use_state": "proprio",
        "agent.q_variance_reduction": True, "agent.adv_strategy": "conservative",
        "agent.time_embedding": "sinusoidal", "agent.time_embedding_dim": 32,
        "dataset.p_aug": None, "checkpoint.restore_encoder_path": cfg["encoder_checkpoint"],
    }
    settings.update(cfg.get("overrides", {}))
    return settings



def resolve_bc_selection(cfg):
    """Resolve an immutable selected BC checkpoint after its producer completes."""
    import hashlib
    source = json.loads(Path(cfg['bc_selection_spec']).read_text())
    if cfg.get('bc_checkpoint_selection') == 'final':
        import csv
        candidates = list(Path(source['output_dir']).glob('logs/**/flags.json'))
        if len(candidates) != 1:
            raise RuntimeError('No unique completed BC log directory')
        log_dir = candidates[0].parent
        updates = source['overrides']['training.bc_pi_steps']
        rates = {}
        for mode, filename in [('ode', 'eval.csv'), ('sde', 'eval_sde.csv')]:
            with (log_dir / filename).open() as stream:
                rows = list(csv.DictReader(stream))
            final = [row for row in rows if int(float(row['step'])) == updates]
            if len(final) != 1:
                raise RuntimeError('Final BC evaluation is missing or ambiguous')
            rates[mode + '_success'] = float(final[0]['success'])
        ceiling = cfg.get('bc_ode_success_ceiling')
        if ceiling is not None and rates['ode_success'] >= ceiling:
            raise RuntimeError(f"Final BC ODE success {rates['ode_success']:.1%} must be below {ceiling:.1%}")
        checkpoint = log_dir / 'params_latest.pkl'
        selection = dict(bc_updates=updates, **rates,
                         criterion='final BC checkpoint regardless of success rate')
        selection.update(checkpoint=str(checkpoint), sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        cfg['bc_source'] = selection
        cfg.setdefault('overrides', {})['checkpoint.restore_bc_path'] = str(checkpoint)
        return cfg
    matches = list(Path(source['output_dir']).glob('logs/**/bc_selected/selection.json'))
    if len(matches) != 1:
        raise RuntimeError('No unique qualifying BC checkpoint; refusing to launch RL')
    selection = json.loads(matches[0].read_text())
    checkpoint = matches[0].parent / 'params_latest.pkl'
    if not checkpoint.is_file():
        raise RuntimeError('Selected BC checkpoint is missing')
    selection.update(checkpoint=str(checkpoint), sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    cfg['bc_source'] = selection
    cfg.setdefault('overrides', {})['checkpoint.restore_bc_path'] = str(checkpoint)
    return cfg


def start_memory_log(path, every=60.0, delay=120.0):
    """Every `every` s append JAX allocator stats per visible GPU: live bytes, peak live bytes, pool limit."""
    import threading
    def loop():
        time.sleep(delay)
        import jax
        while True:
            row={'time':time.time()}
            for device in jax.local_devices():
                stats=device.memory_stats() or {}
                row[str(device.id)]={k:stats.get(k) for k in ('bytes_in_use','peak_bytes_in_use','bytes_reserved','bytes_limit','largest_alloc_size')}
            with open(path,'a') as stream:
                stream.write(json.dumps(row)+'\n')
            time.sleep(every)
    threading.Thread(target=loop,daemon=True,name='gpu-memory-log').start()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "benchmark", "memory-sanity", "run", "queue", "start"])
    parser.add_argument("--spec", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--encoder-gpu", type=int, default=None,
        help="Put the frozen encoder on this GPU; agent, reward model and rendering stay on --gpu")
    parser.add_argument("--next-spec", action="append", default=[])
    parser.add_argument("--after-spec", action="append", default=[], help="Wait for these runs to complete successfully")
    parser.add_argument("--queue-name", default=None)
    parser.add_argument("--watch-pid", type=int, help="Monitor an already-running first task without restarting it")
    args=parser.parse_args()
    if args.mode == "start":
        import subprocess
        base=Path(args.spec).parent
        queue_name=args.queue_name or f'queue_gpu{args.gpu}'
        pidfile=base/f'{queue_name}.pid'
        if pidfile.exists():
            old=int(pidfile.read_text())
            cmdline=Path(f'/proc/{old}/cmdline')
            if cmdline.exists() and b'libero.py' in cmdline.read_bytes():
                raise RuntimeError(f'Queue still running: {old}')
        command=[sys.executable,'-u',__file__,'queue','--spec',args.spec,'--gpu',str(args.gpu)]
        command.extend(['--queue-name',queue_name])
        if args.encoder_gpu is not None:
            command.extend(['--encoder-gpu',str(args.encoder_gpu)])
        if args.watch_pid:
            command.extend(['--watch-pid',str(args.watch_pid)])
        for path in args.after_spec:
            command.extend(['--after-spec',path])
        for path in args.next_spec:
            command.extend(['--next-spec',path])
        with (base/'queue.log').open('a') as log:
            process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        pidfile.write_text(str(process.pid))
        print('Queue PID',process.pid)
        return
    if args.mode == "queue":
        import subprocess
        specs=[args.spec,*args.next_spec]
        status_file=Path(args.spec).parent/f'{args.queue_name or f"queue_gpu{args.gpu}"}.json'
        state={"tasks": [{"spec": path, "status": "queued"} for path in specs], "gpu": args.gpu}
        state['after_specs']=args.after_spec
        status_file.write_text(json.dumps(state,indent=2))
        while args.after_spec:
            statuses={}
            for path in status_file.parent.glob('queue_gpu*.json'):
                if path == status_file:
                    continue
                for entry in json.loads(path.read_text()).get('tasks',[]):
                    statuses[entry['spec']]=entry['status']
            if any(statuses.get(path) in ('failed','stopped','blocked') for path in args.after_spec):
                state['error']='Dependency did not complete successfully; not launching'
                for task in state['tasks']:
                    task['status']='blocked'
                status_file.write_text(json.dumps(state,indent=2))
                raise SystemExit(1)
            if all(statuses.get(path)=='completed' for path in args.after_spec):
                break
            time.sleep(20)
        for task in state['tasks']:
            cfg=json.loads(Path(task['spec']).read_text())
            if args.watch_pid and task is state['tasks'][0]:
                task.update(status='running',pid=args.watch_pid,started=json.loads((Path(cfg['output_dir'])/'status.json').read_text()).get('started',time.time()))
                status_file.write_text(json.dumps(state,indent=2))
                while Path(f'/proc/{args.watch_pid}').exists():
                    if Path(f'/proc/{args.watch_pid}/stat').read_text().split(') ')[1].startswith('Z'): break
                    time.sleep(20)
                final=json.loads((Path(cfg['output_dir'])/'status.json').read_text())
                task.update(status='completed' if final.get('status')=='completed' else 'failed',finished=final.get('finished',time.time()))
                status_file.write_text(json.dumps(state,indent=2))
                if task['status']=='failed': raise SystemExit(1)
                continue
            if cfg.get('bc_selection_spec'):
                try:
                    cfg = resolve_bc_selection(cfg)
                    if cfg.get('required_sanity') and json.loads(Path(cfg['required_sanity']).read_text()).get('status') != 'passed':
                        raise RuntimeError('Full-batch memory sanity did not pass; refusing to launch RL')
                    Path(task['spec']).write_text(json.dumps(cfg, indent=2))
                except (OSError, ValueError, RuntimeError) as error:
                    task.update(status='blocked', error=str(error))
                    status_file.write_text(json.dumps(state, indent=2))
                    raise
            if cfg.get('reward') in ('robometer', 'irlhf'):
                # Co-location is opt-in after a full-update peak-memory sanity test.
                if cfg['reward_gpu'] == args.gpu and not cfg.get('allow_reward_colocation'):
                    raise ValueError('Use separate policy and Robometer GPUs')
                while True:
                    busy=[]
                    for gpu in set((args.gpu,cfg['reward_gpu'])):
                        output=subprocess.check_output(['nvidia-smi','-i',str(gpu),
                            '--query-compute-apps=pid','--format=csv,noheader'],text=True)
                        if output.strip(): busy.append(gpu)
                    if not busy: break
                    task['status']='waiting_for_gpus'
                    status_file.write_text(json.dumps(state,indent=2))
                    time.sleep(20)
            task.update(status='running',started=time.time())
            with open(Path(cfg['output_dir'])/'console.log','a') as log:
                command = ([sys.executable, '-u', str(ROOT/'scripts/pi05_ogpo.py')] if cfg.get('native_pi05_lora') else [sys.executable, '-u', __file__, 'run'])
                gpu_args=['--gpu',str(args.gpu)]+(['--encoder-gpu',str(args.encoder_gpu)] if args.encoder_gpu is not None else [])
                process=subprocess.Popen([*command,'--spec',task['spec'],*gpu_args],stdout=log,stderr=subprocess.STDOUT)
                task['pid']=process.pid
                status_file.write_text(json.dumps(state,indent=2))
                code=process.wait()
            task.update(status='completed' if code==0 else 'failed',exit_code=code,finished=time.time())
            status_file.write_text(json.dumps(state,indent=2))
            if code:
                raise SystemExit(code)
        return
    cfg=json.loads(Path(args.spec).read_text())
    split=args.encoder_gpu is not None and args.encoder_gpu != args.gpu
    if split:
        # Visible order: agent GPU first (JAX default device), encoder GPU second.
        cfg.setdefault('overrides',{})['agent.encoder_device']=1
    os.environ.update(CUDA_VISIBLE_DEVICES=f"{args.gpu},{args.encoder_gpu}" if split else str(args.gpu), MUJOCO_GL="egl",
        MUJOCO_EGL_DEVICE_ID=str(args.gpu), EGL_DEVICE_ID=str(args.gpu),
        XLA_PYTHON_CLIENT_PREALLOCATE="false", OGPO_LIBERO_SPEC=str(Path(args.spec).resolve()),
        OGPO_LOCAL_ONLY="1", WANDB_MODE="disabled", OGPO_ROLLING_ONLY="1",
        OGPO_SAVE_REPLAY_BUFFER="1" if cfg.get("save_replay_buffer", False) else "0",
        OGPO_ENCODER_BATCH_SIZE="1", OGPO_FEATURE_CACHE=cfg.get("feature_cache", cfg["output_dir"]+"/features.npy"),
        OGPO_EXP_ROOT=cfg["output_dir"]+"/logs", OGPO_CHECKPOINT_ROOT=cfg["output_dir"]+"/checkpoints",
        OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
    # Extra environment for the Robometer worker (inherits ours), e.g. a shared read-only HF cache.
    os.environ.update({k: str(v) for k, v in cfg.get('reward_env', {}).items()})
    if cfg.get('xla_preallocate'):
        # Reserve JAX's pool (default 75% per visible card) at start-up instead of growing it at the
        # first update, so a fleet job that sees the card half-empty during warm-up cannot fill it.
        os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'true'
    if cfg.get('xla_mem_fraction'):
        # Pool size per card when Robometer shares it (JAX's default 75% would leave the worker no room).
        os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = str(cfg['xla_mem_fraction'])
    if args.mode == "smoke":
        from envs.libero_utils import LiberoEnv
        env=LiberoEnv(evaluation=True)
        try:
            obs,info=env.reset(seed=100)
            print('RESET', {k:(v.shape,str(v.dtype)) for k,v in obs.items()},info,flush=True)
            for _ in range(3):
                obs,r,t,tr,info=env.step([0,0,0,0,0,0,-1])
                expected = 0 if cfg.get("reward") == "svm" else -1
                assert r == expected and not t and not tr
            print('SIMULATOR SMOKE PASSED',flush=True)
        finally:
            env.close()
        return
    if args.mode == "memory-sanity":
        # Exercise the unmodified MLP update at production batch/group sizes,
        # while the frozen backbone and reward model are both resident.
        import subprocess
        import threading
        import jax
        import numpy as np
        from envs.libero_utils import LiberoEnv
        from ogpo.utils.config_loader import load_config, config_to_agent_dict
        from ogpo.agents.ogpo import OGPOAgent
        from ogpo.utils.datasets import Dataset
        from ogpo.networks.encoders.paligemma import load_paligemma_encoder
        stop = threading.Event()
        samples = []
        def monitor():
            while not stop.is_set():
                try:
                    values = subprocess.check_output(['nvidia-smi','-i',str(args.gpu),
                        '--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],text=True)
                    used,total = map(int,values.strip().split(','))
                    samples.append([time.time(),used,total])
                except (ValueError, subprocess.SubprocessError):
                    pass
                stop.wait(.5)
        thread = threading.Thread(target=monitor,daemon=True);thread.start()
        env = None
        result = {'status':'failed','gpu':args.gpu,'synthetic_updates':True,'reward':cfg.get('reward')}
        try:
            ac=config_to_agent_dict(load_config('ogpo', overrides(cfg)))
            ac.update(actor_obs='state',critic_obs='state',_encoder_frozen=True,
                _two_tier_img_dim=4096,_two_tier_proprio_dim=8,q_min=-100.,q_max=0.)
            env=LiberoEnv(evaluation=False);ob,_=env.reset(seed=cfg['seed'])
            encoder=load_paligemma_encoder(checkpoint_path=cfg['encoder_checkpoint'],
                env_name=cfg['env_name'],encoder_device=0,tokenizer_path=ac.paligemma_tokenizer_path,
                encoder_dtype=ac.get("encoder_dtype", "float32"))
            feature=encoder(ob['state'][None],ob['image'][None]);jax.block_until_ready(feature)
            result.update(encoder_dtype=encoder.encoder_dtype, parameter_dtypes=encoder.parameter_dtypes)
            if cfg.get('precision_reference_cache'):
                import h5py
                from PIL import Image
                reference=np.load(cfg['precision_reference_cache'],mmap_mode='r')
                actual=[]
                with h5py.File(cfg['demo_file'],'r') as source:
                    demo=source['data']['demo_0']
                    indices=np.linspace(0,len(demo['actions'])-1,8,dtype=int)
                    for i in indices:
                        state=np.concatenate([demo['obs/ee_pos'][i],demo['obs/ee_ori'][i],demo['obs/gripper_states'][i]]).astype(np.float32)
                        images=np.concatenate([np.asarray(Image.fromarray(demo['obs'][key][i][::-1,::-1]).resize((224,224),Image.Resampling.BILINEAR)) for key in ('agentview_rgb','eye_in_hand_rgb')],axis=-1)
                        actual.append(encoder(state[None],images[None])[0])
                actual=np.asarray(actual)
                expected=np.asarray(reference[indices])
                np.testing.assert_array_equal(actual[:,-8:],expected[:,-8:])
                a,b=actual[:,:-8],expected[:,:-8]
                cosine=(a*b).sum(-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))
                relative=float(np.linalg.norm(a-b)/np.linalg.norm(b))
                assert np.isfinite(actual).all() and float(cosine.min())>.98 and relative<.1, 'Unexpected encoder precision deviation'
                result['precision_check']=dict(frames=len(indices),min_cosine=float(cosine.min()),relative_l2=relative,max_abs=float(np.abs(a-b).max()),reference_cache=cfg['precision_reference_cache'],note='Numerical feature check only, not policy-performance equivalence.')
                print('Encoder precision comparison',result['precision_check'],flush=True)
            for _ in range(8):
                ob,reward,done,truncated,info=env.step(np.array([0,0,0,0,0,0,-1],np.float32))
                if done or truncated:ob,_=env.reset(seed=cfg['seed'])
            print('Encoder resident; reward mode:',cfg.get('reward'),flush=True)
            agent=OGPOAgent.create(cfg['seed'],np.zeros(4104,np.float32),np.zeros(7,np.float32),ac,ac.adv_clip_min)
            rng=np.random.default_rng(cfg['seed']);n=2048
            obs=np.repeat(np.asarray(feature),n,axis=0)
            terminals=np.zeros(n,np.float32);terminals[99::100]=1;terminals[-1]=1
            ds=Dataset.create(observations=obs,next_observations=obs,actions=rng.uniform(-1,1,(n,7)).astype(np.float32),
                rewards=-np.ones(n,np.float32),terminals=terminals,masks=1-terminals)
            ds._dict['mc_returns']=ds.compute_mc_returns(.99)
            batch=ds.sample_sequence(ac.batch_size,4,.99)
            agent,_=agent.bc_update(batch);jax.block_until_ready(agent)
            agent=agent.reset_optimizers_with_lr()
            batch=jax.tree.map(lambda x:x[None],batch)
            timings=[]
            for i in range(3):
                start=time.perf_counter()
                agent,metrics=agent.batch_update(batch,batch,True)
                jax.block_until_ready(agent)
                assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(metrics))
                timings.append(time.perf_counter()-start)
                feature=encoder(ob['state'][None],ob['image'][None]);jax.block_until_ready(feature)
                if cfg.get('reward') == 'robometer':env.learned_reward()
                print('Full original OGPO update',i+1,'seconds',timings[-1],flush=True)
            result.update(status='passed',batch_size=ac.batch_size,actor_batch_size=ac.ppo_batch_size,
                group_size=ac.group_num_samples,update_seconds=timings,
                note='Original batch_update with success regularizer; real encoder inference, optional Robometer inference, synthetic replay. No test weights saved.')
        finally:
            if env is not None:env.close()
            stop.set();thread.join(timeout=3)
            if samples:result.update(peak_mib=max(s[1] for s in samples),total_mib=samples[-1][2])
            Path(cfg['output_dir'],'memory_sanity.json').write_text(json.dumps(result,indent=2))
            Path(cfg['output_dir'],'gpu_memory.json').write_text(json.dumps(samples))
        return
    if args.mode == "benchmark":
        import jax
        import numpy as np
        from ogpo.utils.config_loader import load_config,config_to_agent_dict
        from ogpo.agents.ogpo import OGPOAgent
        from ogpo.utils.datasets import Dataset
        config=load_config('ogpo', overrides(cfg)); ac=config_to_agent_dict(config)
        ac.update(actor_obs='state',critic_obs='state',_encoder_frozen=True,
            _two_tier_img_dim=4096,_two_tier_proprio_dim=8)
        ac['q_min']=-100.; ac['q_max']=0.
        agent=OGPOAgent.create(100,np.zeros(4104,np.float32),np.zeros(7,np.float32),ac,ac.adv_clip_min)
        rng=np.random.default_rng(100); n=6107 if cfg['task_id']==29 else 20794
        obs=rng.normal(size=(n,4104)).astype(np.float32)
        terminals=np.zeros(n,np.float32); terminals[-1]=1
        ds=Dataset.create(observations=obs,next_observations=obs,actions=rng.uniform(-1,1,(n,7)).astype(np.float32),
            rewards=-np.ones(n,np.float32),terminals=terminals,masks=1-terminals)
        for i in range(30):
            agent,info=agent.bc_update(ds.sample_sequence(ac.batch_size,4,.99))
        jax.block_until_ready(agent)
        start=time.perf_counter()
        for i in range(1000):
            agent,info=agent.bc_update(ds.sample_sequence(ac.batch_size,4,.99))
        jax.block_until_ready(agent)
        elapsed=time.perf_counter()-start
        result=dict(benchmark='synthetic cached-feature batches; same architecture and sampler; excludes encoder/evaluation/JIT',
            updates=1000,seconds=elapsed,updates_per_second=1000/elapsed,
            estimated_500k_bc_hours=elapsed*500/3600,batch_size=ac.batch_size,
            demo_transitions=n,gpu=args.gpu)
        Path(cfg['output_dir'],'bc_benchmark.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result,indent=2),flush=True)
        return
    if args.mode == "run":
        start_memory_log(Path(cfg['output_dir'])/'gpu_memory.jsonl')
    cli=[]
    for key,value in overrides(cfg).items():
        cli.append('--'+key+'='+(value if isinstance(value,str) else json.dumps(value)))
    sys.argv=['ogpo/main.py','--algo=ogpo',*cli]
    from ogpo.main import main as train
    train()

if __name__ == '__main__':
    main()
