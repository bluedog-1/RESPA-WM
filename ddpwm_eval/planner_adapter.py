import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import plan
from env import serial_vector_env
from env.deformable_env.FlexEnvWrapper import FlexEnvWrapper


class FreshReplayEnv:
    replay_worker = Path(__file__).with_name("reset.py")

    def __init__(self, task, num_envs):
        self.task = task
        self.num_envs = num_envs

    def rollout(self, seeds, initial_states, actions):
        if not len(seeds) == len(initial_states) == len(actions) == self.num_envs:
            raise ValueError("Replay inputs must have one entry per task")
        visuals, proprio, states = [], [], []
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.npz"
            output = Path(directory) / "output.npz"
            for seed, initial, sequence in zip(seeds, initial_states, actions):
                np.savez(source, seed=seed, initial=initial, actions=sequence)
                subprocess.run([sys.executable, str(self.replay_worker), self.task,
                                str(source), str(output)], check=True)
                with np.load(output, allow_pickle=False) as replay:
                    visuals.append(replay["visual"])
                    proprio.append(replay["proprio"])
                    states.append(replay["states"])
        return {"visual": np.stack(visuals), "proprio": np.stack(proprio)}, np.stack(states)

    def update_env(self, env_info):
        return FlexEnvWrapper.update_env(self, env_info)

    def eval_state(self, goal_states, current_states):
        rows = [FlexEnvWrapper.eval_state(self, goal, current)
                for goal, current in zip(goal_states, current_states)]
        return {key: np.asarray([row[key] for row in rows]) for key in rows[0]}


def install(cfg):
    valid_goal = cfg.goal_source == "file" or (
        cfg.goal_source == "dset" and cfg.model_name in ("respa_rope", "respa_granular") and cfg.get("allow_dset", False)
    )
    if not valid_goal or cfg.model_name not in ("respa_rope", "respa_granular"):
        raise ValueError("Expected a fixed deformable snapshot or an explicitly enabled deformable dset run")
    task = cfg.model_name.removeprefix("respa_")
    original = plan.gym.make

    def make_env(name, *args, **kwargs):
        if name == "deformable_env":
            return task
        return original(name, *args, **kwargs)

    plan.gym.make = make_env
    serial_vector_env.LazySerialVectorEnv = FreshReplayEnv
