import constants

class PIDController:
    def __init__(self, target, engine, kp, ki, kd):
        self.target = target
        self.engine = engine
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.i = 0
    def control(self):
        state = self.engine.get_state()
        error = self.target - state[0]
        self.i += error * constants.timestep
        return self.kp * error + self.ki * self.i - self.kd * state[1]