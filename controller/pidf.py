import math

import constants
from physics import engine


class PIDFController:
    def __init__(self, target, physics_engine, kp, ki, kd, ks):
        self.target = target
        self.physics_engine = physics_engine
        self.kp = kp
        self.ki = ki
        self.i = 0
        self.max_i = constants.max_angle / self.ki if self.ki != 0 else 0.0
        self.kd = kd
        self.ks = ks

    def control(self):
        state = self.physics_engine.get_state()
        error = self.target - state[0]
        self.i += error * constants.timestep
        # self.i = max(min(self.max_i, self.i), -self.max_i)
        return self.kp * error + self.ki * self.i - self.kd * state[1] + self.ks * math.degrees(math.atan(constants.static_friction_coef)) * engine.sign(error)