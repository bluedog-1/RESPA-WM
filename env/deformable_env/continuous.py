import multiprocessing as mp
import traceback
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .FlexEnvWrapper import FlexEnvWrapper


class FreshReplayEnv:
    replay_module = "env.deformable_env.replay_synchronized"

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
                subprocess.run(
                    [sys.executable, "-m", self.replay_module, self.task, str(source), str(output)],
                    check=True, cwd=Path(__file__).resolve().parents[2],
                )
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



def persistent_worker(task, seed, initial, connection):
    from .sync_capture import SynchronizedFlexEnv

    try:
        sim = SynchronizedFlexEnv(task)
        initial_obs, initial_data = sim.prepare(seed, initial)
        cache_obs = {key: value[None] for key, value in initial_obs.items()}
        cache_states = initial_data["state"][None]
        connection.send((cache_obs, cache_states))
        while True:
            actions = connection.recv()
            if actions is None:
                return
            obs, _, _, info = sim.step_multiple(actions)
            cache_obs = {key: np.concatenate((cache_obs[key], values)) for key, values in obs.items()}
            cache_states = np.concatenate((cache_states, info["state"]))
            connection.send((cache_obs, cache_states))
    except Exception:
        connection.send(traceback.format_exc())
    finally:
        connection.close()


class ContinuousReplayEnv(FreshReplayEnv):
    def __init__(self, task, num_envs):
        super().__init__(task, num_envs)
        self.workers = []
        self.previous_actions = None
        self.formal_execution = False

    @staticmethod
    def collect(workers):
        responses = []
        for _, pipe in workers:
            result = pipe.recv()
            if isinstance(result, str):
                raise RuntimeError(result)
            responses.append(result)
        observations, states = zip(*responses)
        return {key: np.stack([item[key] for item in observations])
                for key in observations[0]}, np.stack(states)

    def initialize(self, seeds, initial_states):
        if self.workers or len(seeds) != self.num_envs or len(initial_states) != self.num_envs:
            raise ValueError("Expected one fresh initial state per task")
        context = mp.get_context("spawn")
        for seed, initial in zip(seeds, initial_states):
            parent, child = context.Pipe()
            process = context.Process(
                target=persistent_worker, args=(self.task, seed, initial, child)
            )
            process.start()
            child.close()
            self.workers.append((process, parent))
        return self.collect(self.workers)

    def rollout(self, seeds, initial_states, actions):
        # Inner diagnostic evaluations use independent synchronized solvers.
        if not self.formal_execution:
            return super().rollout(seeds, initial_states, actions)

        if len(self.workers) != len(actions):
            raise ValueError("Expected one persistent solver per task")
        start = 0 if self.previous_actions is None else self.previous_actions.shape[1]
        if self.previous_actions is not None:
            np.testing.assert_array_equal(actions[:, :start], self.previous_actions)
        new_actions = actions[:, start:]
        if not new_actions.shape[1]:
            raise ValueError("Expected one new action segment")
        print(f"Persistent simulator: execute only actions {start + 1}-{actions.shape[1]}", flush=True)
        for (_, pipe), sequence in zip(self.workers, new_actions):
            pipe.send(sequence)
        trajectory = self.collect(self.workers)
        self.previous_actions = actions.copy()
        return trajectory

    def close(self):
        for process, pipe in self.workers:
            try:
                if process.is_alive():
                    pipe.send(None)
            except (BrokenPipeError, EOFError):
                pass
            finally:
                pipe.close()
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join()
