"""
===============================================================================
                            PygameShader
                         CPU Radial Light Demo
===============================================================================

This example demonstrates the CPU-based radial light rendering system from the
PygameShader library.

A radial light map is generated from an alpha texture and blended over a
background image. The light position follows the mouse cursor, allowing
interactive control of the illumination source.

The effect is entirely CPU driven and uses optimized NumPy/Cython routines.
No GPU shader or OpenGL pipeline is required.

## Algorithm

1. Load the background image.
2. Convert the image pixels into a NumPy RGB array.
3. Load a radial alpha mask used as the light footprint.
4. Generate a colored light map around the mouse position.
5. Render the light surface on top of the background.
6. Repeat every frame.

## Controls

ESC
Exit the demonstration.

Mouse
Move the mouse to change the light position.

## Requirements

- Python 3.x
- pygame
- numpy
- PygameShader

## Author

Yoann Berenguer

===============================================================================
"""

import pygame
import numpy

from pygame.surfarray import pixels3d

from PygameShader import render_radial_light_map

pygame.font.init()
font = pygame.font.SysFont("Arial", 15)


def show_fps(screen_, fps_, avg_) -> list:
    """
    Display current and average FPS values.

    Parameters
    ----------
    screen_ : pygame.Surface
        Destination display surface.

    fps_ : float
        Current FPS value.

    avg_ : list
        FPS history.

    Returns
    -------
    list
        Updated FPS history.
    """

    fps_text = font.render(
        f"CPU fps:{fps_:.3f}",
        True,
        pygame.Color("beige")
    )

    screen_.blit(
        fps_text,
        (10, 0)
    )

    average = sum(avg_) / len(avg_) if avg_ else 0

    if average:
        avg_text = font.render(
            f"avg:{average:.3f}",
            True,
            pygame.Color("beige")
        )

        screen_.blit(
            avg_text,
            (140, 0)
        )

    # Keep FPS history buffer bounded.
    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_


# Display configuration.
width = 800
height = 600

SCREENRECT = pygame.Rect(
    0,
    0,
    width,
    height
)

SCREEN = pygame.display.set_mode(
    SCREENRECT.size,
    32
)

pygame.init()

# Load background image.
try:
    background = pygame.image.load(
        "../Assets/Aliens.jpg"
    ).convert()

except FileNotFoundError:
    raise FileNotFoundError(
        "\nImage file Aliens.jpg is missing from the Assets directory."
    )

background = pygame.transform.smoothscale(
    background,
    (width, height)
)

# Convert the surface pixels into a permanent RGB NumPy array.
# The light generator reads from this array every frame.
background_rgb = numpy.asarray(
    pixels3d(background),
    dtype=numpy.uint8
)

pygame.display.set_caption(
    "PygameShader - CPU Radial Light"
)

# Load radial light alpha mask.
try:
    light = pygame.image.load(
        "../Assets/Radial8.png"
    ).convert_alpha()

except FileNotFoundError:
    raise FileNotFoundError(
        "\nImage file Radial8.png is missing from the Assets directory."
    )

light = pygame.transform.smoothscale(
    light,
    (400, 400)
)

# Extract alpha channel used as the light footprint.
light_alpha = numpy.asarray(
    pygame.surfarray.pixels_alpha(light),
    dtype=numpy.uint8
)

lw, lh = light.get_size()
lw2, lh2 = lw >> 1, lh >> 1

# Light color (warm white).
light_color = numpy.array(
    [
        222.0 / 255.0,
        178.0 / 255.0,
        128.0 / 255.0
    ],
    dtype=numpy.float32
)

MOUSE_POS = pygame.math.Vector2(0, 0)

FRAME = 0
clock = pygame.time.Clock()
avg = []

# Cache frequently used functions.
event_pump = pygame.event.pump
event_get = pygame.event.get
get_key = pygame.key.get_pressed
flip = pygame.display.flip

STOP_GAME = True


while STOP_GAME:

    event_pump()

    keys = get_key()

    for event in event_get():

        # Exit application.
        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

        # Update light position.
        if event.type == pygame.MOUSEMOTION:

            MOUSE_POS.update(
                event.pos
            )

            # Keep the light center inside the screen.
            MOUSE_POS.x = max(
                0,
                min(width, MOUSE_POS.x)
            )

            MOUSE_POS.y = max(
                0,
                min(height, MOUSE_POS.y)
            )

    # Generate the radial light surface.
    lit_surface, sw, sh = render_radial_light_map(
        int(MOUSE_POS.x),
        int(MOUSE_POS.y),
        background_rgb,
        light_alpha,
        intensity=5,
        color=light_color,
        smooth=False,
        saturation=False,
        sat_value=0.5,
        bloom=False,
        bloom_threshold=0
    )

    # Center the light texture around the mouse position.
    if sw < lw and MOUSE_POS.x <= lw - lw2:
        xx = 0
    else:
        xx = int(MOUSE_POS.x - lw2)

    if sh < lh and MOUSE_POS.y <= lh - lh2:
        yy = 0
    else:
        yy = int(MOUSE_POS.y - lh2)

    # Clear screen and display light map.
    SCREEN.fill(
        (0, 0, 0)
    )

    SCREEN.blit(
        lit_surface,
        (xx, yy)
    )

    # FPS calculation.
    t = clock.get_fps()

    avg.append(t)

    avg = show_fps(
        SCREEN,
        t,
        avg
    )

    flip()

    clock.tick()

    FRAME += 1


pygame.quit()