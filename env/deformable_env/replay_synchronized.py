import sys

import numpy as np

from .sync_capture import SynchronizedFlexEnv


if __name__ == "__main__":
    task, source, output = sys.argv[1:]
    with np.load(source, allow_pickle=False) as inputs:
        sim = SynchronizedFlexEnv(task)
        observations, states = sim.rollout(int(inputs["seed"]), inputs["initial"], inputs["actions"])
    if not np.isfinite(states).all():
        raise ValueError("Simulator returned non-finite particle positions")
    np.savez(output, **observations, states=states)
