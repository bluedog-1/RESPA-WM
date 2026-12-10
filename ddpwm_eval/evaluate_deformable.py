import json
import multiprocessing as mp
import traceback
from pathlib import Path

import hydra
import numpy as np

import eval_respa
import plan
from planner_adapter import FreshReplayEnv, install
from planning.evaluator import PlanEvaluator


def persistent_worker(task, seed, initial, connection):
    from sync_capture import SynchronizedFlexEnv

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
    replay_worker = Path(__file__).with_name("replay_synchronized.py")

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


original_eval = PlanEvaluator.eval_actions


def route_evaluation(self, actions, action_len=None, filename="output", save_video=False):
    if not isinstance(self.env, ContinuousReplayEnv):
        return original_eval(self, actions, action_len, filename, save_video)
    self.env.formal_execution = filename.startswith("plan") and filename[4:].isdigit()
    try:
        return original_eval(self, actions, action_len, filename, save_video)
    finally:
        self.env.formal_execution = False


def perform_continuous_planning(workspace):
    evaluator = workspace.evaluator
    try:
        initial_obs, initial_states = evaluator.env.initialize(workspace.eval_seed, workspace.state_0)
        evaluator.assign_init_cond(obs_0=initial_obs, state_0=initial_states[:, 0])
        workspace.planner.plan(obs_0=initial_obs, obs_g=workspace.obs_g)
        with open(workspace.log_filename, "r+") as log:
            rounds = {}
            for line in log:
                entry = json.loads(line)
                if "mpc/mean_chamfer_distance" in entry:
                    rounds[entry["step"]] = entry["mpc/mean_chamfer_distance"]
            if not rounds:
                raise RuntimeError("Missing continuous MPC metrics")
            for i in sorted({3, 6, max(rounds)} & rounds.keys()):
                log.write(json.dumps({f"endpoint_iter{i}/mean_chamfer_distance": rounds[i]}) + "\n")
    finally:
        evaluator.env.close()


def load_single_frame_respa(*args, **kwargs):
    model = eval_respa.load_respa(*args, **kwargs)
    if model.num_hist != 1:
        raise ValueError(f"Expected a single-frame checkpoint, received H={model.num_hist}")
    return model


@hydra.main(config_path="conf", config_name="plan", version_base="1.1")
def main(cfg):
    from env import serial_vector_env

    task = cfg.model_name.removeprefix("respa_")
    if task not in ("rope", "granular"):
        raise ValueError("The continuous simulator evaluator supports Rope and Granular.")
    plan.load_model = load_single_frame_respa
    install(cfg)
    serial_vector_env.LazySerialVectorEnv = ContinuousReplayEnv
    PlanEvaluator.eval_actions = route_evaluation
    plan.PlanWorkspace.perform_planning = perform_continuous_planning
    plan.main.__wrapped__(cfg)


if __name__ == "__main__":
    main()
