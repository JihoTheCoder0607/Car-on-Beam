import math

import constants
from physics import engine


class PIDFController:
    def __init__(self, target, physics_engine, kp, ki, kd, ks):
        self.target = target
        self.physics_engine = physics_engine
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.ks = ks
        self.i = 0
    def control(self):
        state = self.physics_engine.get_state()
        error = self.target - state[0]
        self.i += error * constants.timestep
        return self.kp * error + self.ki * self.i - self.kd * state[1] + self.ks * math.degrees(math.atan(constants.static_friction_coef)) * engine.sign(error)