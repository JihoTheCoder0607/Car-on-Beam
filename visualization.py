import pygame
import math
import constants
from physics import engine
from controller.pidf import PIDFController

pygame.init()
screen = pygame.display.set_mode((800, 600))
pygame.display.set_caption("PIDF Car on Beam Visualization")
clock = pygame.time.Clock()

sim = engine.PhysicsEngine(position=-0.3, velocity=0.0, angle=0.0)

controller = PIDFController(
    target=0.4,
    physics_engine=sim,
    kp=80,
    ki=15,
    kd=80,
    ks=0.2
)

pivot_x = 400
pivot_y = 300
pixels_per_meter = 500
beam_length_px = int(constants.beam_length * pixels_per_meter)
beam_thickness = 20
car_width = 50
car_height = 50

beam_surface = pygame.Surface((beam_length_px, beam_thickness), pygame.SRCALPHA)
beam_surface.fill((220, 50, 50))

car_surface = pygame.Surface((car_width, car_height), pygame.SRCALPHA)
car_surface.fill((255, 255, 0))

font = pygame.font.Font(None, 26)

running = True
time_scale = 0.25
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_r:
                sim.reset()
                controller.i = 0
            elif event.key == pygame.K_1:
                time_scale = 1.0
            elif event.key == pygame.K_2:
                time_scale = 0.1
            elif event.key == pygame.K_3:
                time_scale = 2

    commanded_angle = controller.control()
    pos, vel, angle, terminated = sim.step(commanded_angle)

    screen.fill((30, 30, 30))
    theta = math.radians(angle)

    rotated_beam = pygame.transform.rotate(beam_surface, -angle)
    beam_rect = rotated_beam.get_rect(center=(pivot_x, pivot_y))
    screen.blit(rotated_beam, beam_rect)

    target_dist = controller.target * pixels_per_meter
    target_x = pivot_x + (target_dist * math.cos(theta))
    target_y = pivot_y + (target_dist * math.sin(theta))
    pygame.draw.circle(screen, (0, 255, 120), (int(target_x), int(target_y)), 6)

    distance = pos * pixels_per_meter
    offset = (beam_thickness / 2) + (car_height / 2)
    car_x = pivot_x + (distance * math.cos(theta)) + (offset * math.sin(theta))
    car_y = pivot_y + (distance * math.sin(theta)) - (offset * math.cos(theta))

    rotated_car = pygame.transform.rotate(car_surface, -angle)
    car_rect = rotated_car.get_rect(center=(car_x, car_y))
    screen.blit(rotated_car, car_rect)

    pygame.draw.circle(screen, (255, 255, 255), (pivot_x, pivot_y), 7)

    status = "TERMINATED (Press R to Reset)" if terminated else "RUNNING"
    hud_top = font.render(
        f"Pos: {pos:.3f}m / Target: {controller.target:.3f}m | Vel: {vel:.2f}m/s",
        True,
        (255, 255, 255),
    )
    hud_bot = font.render(
        f"Angle: {angle:.1f}° (Cmd: {commanded_angle:.1f}°) | {status}",
        True,
        (180, 180, 180),
    )
    screen.blit(hud_top, (20, 20))
    screen.blit(hud_bot, (20, 48))

    pygame.display.flip()
    clock.tick(int(1 / constants.timestep * time_scale))

# 5. Clean up
pygame.quit()
