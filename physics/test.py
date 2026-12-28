from physics.engine import PhysicsEngine

engine = PhysicsEngine(0.10, 1, 0)
print(engine.get_state())
for i in range(100):
    engine.step(-20)
    print(engine.get_state())