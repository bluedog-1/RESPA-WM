import numpy as np
import pybullet as bullet
import pyflex
import sys

from env.deformable_env.FlexEnvWrapper import FlexEnvWrapper


class ResetFlexEnvWrapper(FlexEnvWrapper):
    def prepare(self, seed, init_state):
        if init_state is None:
            return super().prepare(seed, init_state)

        if getattr(self, "_prepared", False):
            raise RuntimeError("Use a fresh simulator process for every replay")
        self._prepared = True
        self.seed(seed)
        self.num_joints = bullet.getNumJoints(self.robotId)
        self.joints_lower = np.zeros(self.num_dofs)
        self.joints_upper = np.zeros(self.num_dofs)
        dof = 0
        for joint in range(self.num_joints):
            info = bullet.getJointInfo(self.robotId, joint)
            if info[2] in (bullet.JOINT_PRISMATIC, bullet.JOINT_REVOLUTE):
                self.joints_lower[dof], self.joints_upper[dof] = info[8:10]
                dof += 1
        self.reset_robot()

        positions = np.ascontiguousarray(init_state, dtype=np.float32).reshape(-1, 4)
        if positions.shape != self.get_states().shape:
            raise ValueError("Snapshot does not match the recreated particle scene")
        self.set_states(positions)
        if np.count_nonzero(pyflex.get_velocities()):
            raise RuntimeError("Fresh solver must start with zero velocities for a position-only snapshot")

        pyflex.set_camPos(self.camPos_list[self.camera_view])
        pyflex.set_camAngle(self.camAngle_list[self.camera_view])
        image = pyflex.render(render_depth=True).reshape(self.screenHeight, self.screenWidth, 5)
        observation = {"visual": image[..., :3][..., ::-1], "proprio": np.zeros(1, dtype=np.float32)}
        actual = self.get_states().copy()
        np.testing.assert_array_equal(actual, positions)
        return observation, {"state": actual}


if __name__ == "__main__":
    task, source, output = sys.argv[1:]
    with np.load(source, allow_pickle=False) as inputs:
        sim = ResetFlexEnvWrapper(task)
        observations, states = sim.rollout(int(inputs["seed"]), inputs["initial"], inputs["actions"])
        assert np.isfinite(states).all()
        result = {}
        if "goal" in inputs:
            result = sim.eval_state(inputs["goal"], states[-1])
        np.savez(output, **observations, states=states, **result)
