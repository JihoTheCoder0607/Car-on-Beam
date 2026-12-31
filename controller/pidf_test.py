import numpy as np
from controller.pidf import PIDFController
from physics.engine import PhysicsEngine

target_values = np.linspace(-0.4, 0.4, 100)
# target_values = [-0.4]
final_errors = []

for target in target_values:
    engine = PhysicsEngine(0, 0, 0)
    controller = PIDFController(target, engine, 80, 15, 80, 0.2)

    for i in range(4000):
        engine.step(controller.control())
        state = engine.get_state()

        if state[-1]:
            print(f"{target}: Terminated")
            final_errors.append(abs(target - state[0]))
            break

    else:
        final_errors.append(abs(target - state[0]))

print(np.mean(final_errors))
