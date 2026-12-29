import constants
import math

def sign(x):
    if x > 0:
        return 1.0
    elif x < 0:
        return -1.0
    return 0.0

class PhysicsEngine:
    def __init__(self, position, velocity, angle):
        self.initial_position = position
        self.initial_velocity = velocity
        self.initial_angle = angle

        self.current_position = position
        self.current_velocity = velocity
        self.current_angle = angle
        self.terminated = False
    def reset(self):
        self.current_position = self.initial_position
        self.current_velocity = self.initial_velocity
        self.current_angle = self.initial_angle
        self.terminated = False
    def step(self, new_angle):
        if self.terminated:
            return self.current_position, self.current_velocity, self.current_angle, self.terminated

        new_angle = self.current_angle + max(min(new_angle-self.current_angle, constants.max_angular_velocity * constants.timestep), -constants.max_angular_velocity * constants.timestep)
        new_angle = max(min(new_angle, constants.max_angle), constants.min_angle)
        if abs(math.tan(math.radians(new_angle))) <= constants.static_friction_coef and self.current_velocity == 0:
            new_acceleration = 0
        elif self.current_velocity == 0:
            new_acceleration = constants.g * (math.sin(math.radians(new_angle)) - constants.kinetic_friction_coef * math.cos(math.radians(new_angle)) * sign(math.tan(math.radians(new_angle))))
        else:
            new_acceleration = constants.g * (math.sin(math.radians(new_angle)) - constants.kinetic_friction_coef * math.cos(math.radians(new_angle)) * sign(self.current_velocity))
        new_velocity = self.current_velocity + new_acceleration * constants.timestep

        if self.current_velocity * new_velocity < 0:
            new_velocity = 0

        new_position = self.current_position + (self.current_velocity + new_velocity) / 2 * constants.timestep
        if abs(new_position) > constants.beam_length/2:
            self.terminated = True

        self.current_position = new_position
        self.current_velocity = new_velocity
        self.current_angle = new_angle

        return new_position, new_velocity, new_angle, self.terminated
    def get_state(self):
        return self.current_position, self.current_velocity, self.current_angle, self.terminated