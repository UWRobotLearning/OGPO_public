"""LIBERO bridge: simulator stays in its existing compatible Python environment.

Configure a task with OGPO_LIBERO_SPEC pointing to a JSON file. No OpenPI
policy/action expert is loaded; the OGPO main process owns the frozen encoder.
"""
import atexit
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys

import gymnasium as gym
import h5py
import numpy as np
from PIL import Image


def spec():
    return json.loads(Path(os.environ["OGPO_LIBERO_SPEC"]).read_text())


def task_prompt(env_name):
    cfg = spec()
    if cfg["env_name"] != env_name:
        raise ValueError("Environment does not match LIBERO spec")
    return cfg["prompt"]


class LiberoEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, evaluation=False):
        cfg = spec()
        self.evaluation = evaluation
        self.episode = 0
        self.cfg = cfg
        if cfg.get('reward', 'sparse_minus_one') not in ('sparse_minus_one', 'robometer', 'svm', 'wgan', 'irlhf'):
            raise ValueError('Unknown LIBERO reward')
        self.reward_client = None
        self.reward_history = []
        self.action_space = gym.spaces.Box(-1., 1., (7,), np.float32)
        self.observation_space = gym.spaces.Dict({
            "state": gym.spaces.Box(-np.inf, np.inf, (8,), np.float32),
            "image": gym.spaces.Box(0, 255, (224, 224, 6), np.uint8),
        })
        parent, child = mp.Pipe()
        self.connection = parent
        worker_cfg = dict(suite=cfg["suite"], task_id=cfg["task_id"],
            seed=cfg["seed"] + (10000 if evaluation else 0),
            train_init_states=25, eval_unique_states=25, eval_episodes=25,
            settle_steps=10, horizon=cfg.get("horizon", 600),
            capture_trajectory=evaluation and cfg.get("reward") == "svm")
        code = ("import json,sys; from multiprocessing.connection import Connection; "
                "from experiments.reward_audit.envs import _worker,prepare_libero_paths; "
                "cfg=json.loads(sys.argv[2]); prepare_libero_paths(sys.argv[3],sys.argv[4]); "
                "_worker(Connection(int(sys.argv[1])),cfg,0)")
        env = os.environ.copy()
        repo = cfg["policy_repo"]
        env["PYTHONPATH"] = repo + ":" + repo + "/LIBERO"
        env["MUJOCO_GL"] = "egl"
        self.process = subprocess.Popen([cfg["sim_python"], "-u", "-c", code,
            str(child.fileno()), json.dumps(worker_cfg),
            cfg["output_dir"] + "/libero_paths", repo],
            pass_fds=(child.fileno(),), env=env)
        child.close()
        try:
            metadata = self.receive()
            if metadata["language"].strip().lower() != cfg["prompt"].strip().lower():
                raise ValueError("Simulator task prompt mismatch")
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)
        if (not evaluation and cfg.get('reward') in ('robometer', 'irlhf')
                and cfg.get('reward_worker_at_start')):
            # Load Robometer now rather than at the first training step (after the step-0 eval), so its
            # memory is taken while the card is still ours.
            self._start_reward_worker()

    def receive(self):
        if not self.connection.poll(180):
            raise TimeoutError("LIBERO simulator worker timed out")
        result = self.connection.recv()
        if not result["ok"]:
            raise RuntimeError(result["error"])
        return result["result"]

    def convert(self, result):
        obs = result["obs"]
        self.last_image = obs["agentview_image"]
        self.last_telemetry = result.get("telemetry", {})
        return {"state": obs["state"], "image": np.concatenate(
            [obs["agentview_image"], obs["robot0_eye_in_hand_image"]], axis=-1)}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Evaluation cycles through the held-out official states 25-49. A spec may set eval_init_offset 0 to
        # evaluate on the 25 training start states instead (final-checkpoint generalisation evals).
        index = int(self.cfg.get('eval_init_offset', 25)) + self.episode % 25 if self.evaluation else None
        self.episode += 1
        self.connection.send(("reset", index))
        result = self.receive()
        observation = self.convert(result)
        self.reward_history = [self.last_image.copy()]
        return observation, {"init_state_id": result["init_state_id"], **self.last_telemetry}

    def _start_reward_worker(self):
        sys.path.append(self.cfg['policy_repo'])
        from experiments.reward_audit.rpc import RewardClient
        out = Path(self.cfg['output_dir']) / 'reward_backend'
        out.mkdir(exist_ok=True)
        cfg = dict(reward_python=self.cfg['policy_repo']+'/.venv-reward/bin/python',
                   reward_checkpoint=self.cfg['reward_checkpoint'], torch_threads=4,
                   reward_batch_size=1, worker_timeout=1200)
        (out/'config.json').write_text(json.dumps(cfg, indent=2))
        previous = os.environ.get('PYTHONPATH')
        os.environ['PYTHONPATH'] = self.cfg['policy_repo']
        try:
            self.reward_client = RewardClient(cfg, out, self.cfg['reward_gpu'])
        finally:
            if previous is None:
                os.environ.pop('PYTHONPATH', None)
            else:
                os.environ['PYTHONPATH'] = previous

    def learned_reward(self):
        """Same frozen Robometer worker/decoder as policy-learning experiments.

        Score every physical training transition; evaluations always use the
        simulator. Progress-minus-one matches OGPO's [-1, 0] reward/Q bounds.
        """
        if self.reward_client is None:
            self._start_reward_worker()
        self.reward_history.append(self.last_image.copy())
        indices = np.linspace(0, len(self.reward_history)-1,
                              min(len(self.reward_history), self.cfg.get('max_frames', 8))).astype(int)
        frames = np.stack([self.reward_history[i] for i in indices])
        progress, success = self.reward_client.predict([frames], self.cfg['prompt'])[0]
        if not np.isfinite([progress, success]).all() or not (0 <= progress <= 1 and 0 <= success <= 1):
            raise ValueError('Invalid Robometer output; refusing placeholder rewards')
        return float(progress)-1., float(progress), float(success)

    def step(self, action):
        self.connection.send(("step", np.asarray(action).tolist()))
        result = self.receive()
        success = result["terminated"]
        # Original OGPO's sparse Robomimic convention, recorded in spec.
        reward = float(result["sparse"]) - 1.0
        if self.cfg.get('reward') in ('svm', 'wgan', 'irlhf'):
            # Store the 0/1 outcome. The learned reward is applied at replay sampling.
            reward = float(result['sparse'])
        observation = self.convert(result)
        info = {"success": float(success), "sparse_reward": float(result['sparse']),
                **getattr(self, "last_telemetry", {})}
        if not self.evaluation and self.cfg.get('reward') == 'robometer':
            reward, progress, probability = self.learned_reward()
            info.update(robometer_progress=progress, robometer_success=probability,
                        training_success=float(probability >= self.cfg.get('success_threshold', 0.65)))
        elif not self.evaluation and self.cfg.get('reward') == 'irlhf':
            # Same frozen Robometer scoring; the progress is stored in replay and added to the WGAN
            # reward at sampling. Success labels stay the simulator's, as in the WGAN arm.
            _, progress, probability = self.learned_reward()
            info.update(robometer_progress=progress, robometer_success=probability)
        return observation, reward, success, result["truncated"], info

    def render(self):
        return self.last_image

    def close(self):
        if getattr(self, 'reward_client', None) is not None:
            self.reward_client.close()
            self.reward_client = None
        if getattr(self, "process", None) is None:
            return
        try:
            self.connection.send(("close", None))
        except (OSError, EOFError):
            pass
        self.process.wait(timeout=10) if self.process.poll() is not None else self._wait_close()
        self.connection.close()
        self.process = None

    def _wait_close(self):
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=10)


def get_dataset():
    from ogpo.utils.datasets import Dataset
    cfg = spec()
    fields = {k: [] for k in ("observations", "next_observations", "actions",
        "rewards", "terminals", "masks", "images", "next_images")}
    with h5py.File(cfg["demo_file"], "r") as source:
        prompt = json.loads(source["data"].attrs["problem_info"])["language_instruction"]
        if prompt.strip().lower() != cfg["prompt"].strip().lower():
            raise ValueError("Demonstration task prompt mismatch")
        demos = sorted(source["data"], key=lambda x: int(x.split("_")[-1]))
        count = cfg.get("num_demonstrations", len(demos))
        if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= len(demos):
            raise ValueError(f"num_demonstrations must be between 1 and {len(demos)}")
        demos = demos[:count]
        print(f"Selected LIBERO demonstrations: {demos}", flush=True)
        for name in demos:
            demo = source["data"][name]
            state = np.concatenate([demo["obs/ee_pos"][:], demo["obs/ee_ori"][:],
                                    demo["obs/gripper_states"][:]], axis=-1).astype(np.float32)
            images = np.concatenate([np.stack([np.asarray(Image.fromarray(frame[::-1, ::-1])
                .resize((224,224), Image.Resampling.BILINEAR)) for frame in demo["obs"][key]])
                for key in ("agentview_rgb", "eye_in_hand_rgb")], axis=-1)
            actions = np.asarray(demo["actions"], dtype=np.float32)
            rewards = np.asarray(demo["rewards"], dtype=np.float32)
            if rewards[-1] != 1 or rewards[:-1].any():
                raise ValueError("Expected terminal-success demonstrations")
            terminals = np.zeros(len(actions), np.float32); terminals[-1] = 1
            # LIBERO demos omit next_obs. Shift within each episode, repeat the
            # final observation only at terminal, where its bootstrap mask is 0.
            values = dict(observations=state, next_observations=np.concatenate([state[1:],state[-1:]]),
                actions=actions, rewards=rewards-1, terminals=terminals, masks=1-terminals,
                images=images, next_images=np.concatenate([images[1:],images[-1:]]))
            for key, value in values.items():
                fields[key].append(value)
    print(f"LIBERO BC: {len(demos)} demos, {sum(map(len, fields['actions']))} physical transitions", flush=True)
    return Dataset.create(**{key: np.concatenate(value) for key,value in fields.items()})
