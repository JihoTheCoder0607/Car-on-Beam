from physics.engine import PhysicsEngine
from controller.pidf import PIDFController

engine = PhysicsEngine(0.05, 0.4, 0)
controller = PIDFController(0.35, engine, 90, 115, 90, 1)
for i in range(100):
    engine.step(controller.control())
    if engine.get_state()[-1]:
        print("Terminated")
        break
    print(engine.get_state())