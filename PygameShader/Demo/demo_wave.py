"""
===============================================================================
                                PygameShader
                             Wave Distortion Demo
===============================================================================

This example demonstrates the real-time wave distortion effect implemented
by ``wave32()`` from the PygameShader library.

The shader divides the image into square blocks and displaces each block
according to a sine function, producing a dynamic ripple or water-wave
animation.

How it works
------------
1. Load a background image.
2. Create a copy of the original image.
3. Apply the wave shader to the copy.
4. Display the distorted image.
5. Restore the original copy for the next frame.
6. Increase the wave phase to animate the effect.

Controls
--------
ESC
    Quit the demonstration.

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

import math

# ---------------------------------------------------------------------------
# Import the wave shader.
# ---------------------------------------------------------------------------
try:
    from PygameShader.shader import wave32
except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
        "\nTry:\n    pip install PygameShader"
    )

# ---------------------------------------------------------------------------
# NumPy is required by PygameShader.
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
    )
    from pygame.transform import scale

except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
        "\nTry:\n    pip install pygame"
    )

# ---------------------------------------------------------------------------
# Initialize pygame resources.
# ---------------------------------------------------------------------------
pygame.init()
pygame.font.init()

# Font used to display the current frame rate.
font = pygame.font.SysFont("Arial", 15)


def show_fps(screen_, fps_, avg_) -> list:
    """
    Display the current and average frame rates.

    Parameters
    ----------
    screen_ : pygame.Surface
        Display surface.
    fps_ : float
        Current frame rate.
    avg_ : list
        List of previous frame rates used to compute the average.

    Returns
    -------
    list
        Updated FPS history.
    """

    fps = str(f"CPU fps:{fps_:.3f}")
    av = sum(avg_) / len(avg_) if len(avg_) > 0 else 0

    fps_text = font.render(fps, True, pygame.Color("green"))
    screen_.blit(fps_text, (10, 0))

    if av != 0:
        av = str(f"avg:{av:.3f}")
        avg_text = font.render(av, True, pygame.Color("green"))
        screen_.blit(avg_text, (120, 0))

    # Prevent the history from growing indefinitely.
    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_


# ---------------------------------------------------------------------------
# Display configuration.
# ---------------------------------------------------------------------------
WIDTH = 800
HEIGHT = 600

SCREEN = pygame.display.set_mode(
    (WIDTH, HEIGHT),
    pygame.FULLSCREEN | pygame.SCALED,
    32
)

# ---------------------------------------------------------------------------
# Load the background image.
# ---------------------------------------------------------------------------
try:
    BACKGROUND = pygame.image.load("../Assets/px.png").convert_alpha()
    # BACKGROUND = pygame.image.load("../Assets/Aliens.jpg").convert()

except FileNotFoundError:
    raise FileNotFoundError(
        "\nImage file is missing from the Assets directory."
    )

# Extra border added around the image so the wave displacement
# remains visible without exposing empty pixels.
offset_x = 90
offset_y = 90

BACKGROUND = pygame.transform.smoothscale(
    BACKGROUND,
    (WIDTH + offset_x, HEIGHT + offset_y)
)

# Working copy modified every frame.
BCK_COPY = BACKGROUND.copy()

pygame.display.set_caption("PygameShader - Wave Effect")

CLOCK = pygame.time.Clock()
GAME = True

# Current wave phase in degrees.
ANGLE = 0

# History of measured frame rates.
avg = []

# Degrees-to-radians conversion factor.
cvt = math.pi / 180.0

# ---------------------------------------------------------------------------
# Main loop.
# ---------------------------------------------------------------------------
while GAME:

    # pygame.event.pump()

    for event in pygame.event.get():

        keys = pygame.key.get_pressed()

        # Exit the demonstration.
        if keys[pygame.K_ESCAPE]:
            GAME = False
            break

    # Clear the screen.
    SCREEN.fill((80, 20, 20))

    # Apply the wave distortion.
    wave32(
        BCK_COPY,
        ANGLE * cvt,
        12
    )

    # Draw the distorted image.
    SCREEN.blit(
        BCK_COPY,
        (-offset_x, -offset_y)
    )

    # Display frame rate statistics.
    t = CLOCK.get_fps()
    avg.append(t)
    avg = show_fps(SCREEN, t, avg)

    # Present the rendered frame.
    pygame.display.flip()

    # Limit the loop to the monitor refresh rate.
    CLOCK.tick()

    # Advance the wave phase.
    ANGLE += 5
    ANGLE %= 360

    # Update the window title.
    pygame.display.set_caption(
        "Wave Shader Demo  %.2f FPS  (%dx%d)"
        % (CLOCK.get_fps(), WIDTH, HEIGHT)
    )

    # Restore the original image before processing the next frame.
    # The shader always works from an unmodified source image.
    BCK_COPY = BACKGROUND.copy()

# ---------------------------------------------------------------------------
# Shutdown.
# ---------------------------------------------------------------------------
pygame.quit()