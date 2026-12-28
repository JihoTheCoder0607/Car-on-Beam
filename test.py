from physics.engine import PhysicsEngine
from controller.pid import PIDController

engine = PhysicsEngine(0.05, 0.4, 0)
controller = PIDController(0.2, engine, 90, 115, 90)
for i in range(1000):
    engine.step(controller.control())
    if engine.get_state()[-1]:
        print("Terminated")
        break
    print(engine.get_state())