"""
===============================================================================
                                PygameShader
                           Burst Surface Demo
===============================================================================

Overview
--------
This example demonstrates the burst surface effect included with the
PygameShader library.

The source image is subdivided into a grid of small rectangular fragments.
Each fragment is converted into an independent sprite (vertex) that stores
its own position, velocity and rotation.

During the animation, the fragments are reconstructed frame by frame,
creating the illusion of an image exploding outward before gradually
disappearing.

This effect is entirely CPU-based and does not require OpenGL or GPU shaders.

Implementation
--------------
The demo performs the following operations:

    • Load the source image.
    • Divide the image into small blocks.
    • Create a vertex for every block.
    • Animate every fragment independently.
    • Rebuild the image from the current animation frame.
    • Display the current frame rate.

Controls
--------
ESC
    Exit the demonstration.

Requirements
------------
- Python 3.x
- pygame
- numpy
- PygameShader

Author
------
Yoann Berenguer

===============================================================================
"""


# ---------------------------------------------------------------------------
# Import the PygameShader library.
# ---------------------------------------------------------------------------
try:
    from PygameShader import *

except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
        "\nTry:\n    pip install PygameShader"
    )

# ---------------------------------------------------------------------------
# Import helper functions.
# ---------------------------------------------------------------------------
try:
    from PygameShader.misc import *

except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
    )

# ---------------------------------------------------------------------------
# Import the BurstSurface module.
# ---------------------------------------------------------------------------
from PygameShader.BurstSurface import *

# ---------------------------------------------------------------------------
# Import NumPy.
# ---------------------------------------------------------------------------
try:
    import numpy
    from numpy import uint8

except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
        "\nTry:\n    pip install numpy"
    )

# ---------------------------------------------------------------------------
# Import pygame.
# ---------------------------------------------------------------------------
try:
    import pygame
    from pygame import (
        Surface,
        RLEACCEL,
        QUIT,
        K_SPACE,
        BLEND_RGB_ADD,
        DOUBLEBUF,
        FULLSCREEN,
        BLEND_RGB_SUB,
        BLEND_RGB_MULT,
    )

except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
        "\nTry:\n    pip install pygame"
    )

pygame.init()
pygame.font.init()

font = pygame.font.SysFont("Arial", 15)

# ---------------------------------------------------------------------------
# Display configuration.
# ---------------------------------------------------------------------------
WIDTH = 800
HEIGHT = 800

SCREEN = pygame.display.set_mode(
    (WIDTH, HEIGHT),
    pygame.SCALED,
    32
)

# ---------------------------------------------------------------------------
# Load the source image.
# ---------------------------------------------------------------------------
try:
    IMAGE = pygame.image.load(
        "../Assets/px.png"
    ).convert_alpha()

except FileNotFoundError:
    raise FileNotFoundError(
        "\nImage file city.jpg is missing from the Assets directory."
    )

IMAGE = smoothscale(
    IMAGE,
    (WIDTH, HEIGHT)
)

clock = pygame.time.Clock()

GAME = True
FRAME = 0

avg = []

# Cache frequently used pygame functions.
event_get = pygame.event.get
get_key = pygame.key.get_pressed
get_pos = pygame.mouse.get_pos

# Small startup delay.
pygame.time.wait(500)

# ---------------------------------------------------------------------------
# Generate the burst animation.
#
# The source image is divided into a grid of fragments. Each fragment
# becomes an independent animated vertex.
# ---------------------------------------------------------------------------
vertex_array = []

burst_effect(
    image_=IMAGE,
    vertex_array_=vertex_array,
    block_size_=8,
    force_convert = True,
    has_alpha = True,
    verbose = False
)


def show_fps(render_, fps_, avg_) -> list:
    """
    Display the current and average frame rates.

    Parameters
    ----------
    render_ : pygame.Surface
        Destination surface.
    fps_ : float
        Current frame rate.
    avg_ : list
        Previous frame-rate measurements.

    Returns
    -------
    list
        Updated frame-rate history.
    """

    fps = str(f"CPU fps:{fps_:.3f}")
    av = sum(avg_) / len(avg_) if avg_ else 0

    fps_text = font.render(
        fps,
        True,
        pygame.Color("beige")
    )

    render_.blit(fps_text, (0, 0))

    if av:
        avg_text = font.render(
            f"avg:{av:.3f}",
            True,
            pygame.Color("beige")
        )

        render_.blit(avg_text, (130, 0))

    # Keep only the most recent measurements.
    if len(avg_) > 10:
        avg_ = avg_[10:]

    return avg_


# ---------------------------------------------------------------------------
# Main application loop.
# ---------------------------------------------------------------------------
while GAME:

    # pygame.event.pump()

    keys = get_key()

    for event in event_get():

        # Exit the application.
        if keys[pygame.K_ESCAPE]:
            GAME = False
            break

    # Clear the screen.
    SCREEN.fill((50, 10, 10))

    # Draw every fragment corresponding to the current animation frame.
    rebuild_from_frame(
        screen_=SCREEN,
        current_frame_=FRAME,
        start_frame_=200,
        sprite_array_=vertex_array,
        blend_=0
    )

    # Update frame timing.
    clock.tick()

    t = clock.get_fps()

    avg.append(t)
    avg = show_fps(SCREEN, t, avg)

    # Present the rendered frame.
    pygame.display.flip()

    # Advance the animation.
    FRAME += 1

# ---------------------------------------------------------------------------
# Shutdown pygame.
# ---------------------------------------------------------------------------
pygame.quit()