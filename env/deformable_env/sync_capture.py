import pyflex

from .reset import ResetFlexEnvWrapper


class SynchronizedFlexEnv(ResetFlexEnvWrapper):
    def render(self, no_return=False):
        if not no_return:
            return pyflex.render(render_depth=True).reshape(self.screenHeight, self.screenWidth, 5)

    def store_data(self, store_cam_param=False, init_fps=False):
        # Keep the old number of physics ticks per recorded frame. Capture all
        # cameras after those ticks so their images share the same particle state.
        for _ in self.camPos_list:
            pyflex.step()
        super().store_data(store_cam_param=store_cam_param, init_fps=init_fps)

    def step(self, action, save_data=False, data=None):
        result = super().step(action, save_data=save_data, data=data)
        if result is None:
            return None
        _, out_data = result
        # The old trailing render advanced once. Retain that physics tick and
        # publish the terminal observation after it.
        pyflex.step()
        if not save_data:
            return self.render(), out_data

        images, particles, robot = out_data
        images.pop()
        particles.pop()
        robot.pop()
        self.count -= 1
        super().store_data()
        return images[-1][-1], out_data
