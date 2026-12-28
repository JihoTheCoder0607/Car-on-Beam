from physics.engine import PhysicsEngine
from controller.pid import PIDController

engine = PhysicsEngine(0.05, 0.3, 0)
controller = PIDController(0.10, engine, 80, 63)
for i in range(100):
    engine.step(controller.control())
    if engine.get_state()[-1]:
        print("Terminated")
        break
    print(engine.get_state())