class PIDController:
    def __init__(self, target, engine, kp, kd):
        self.target = target
        self.engine = engine
        self.kp = kp
        self.kd = kd
    def control(self):
        state = self.engine.get_state()
        error = self.target - state[0]
        return self.kp * error - self.kd * state[1]