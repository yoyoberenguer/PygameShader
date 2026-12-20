"""
===============================================================================
                                PygameShader
                           Bloom Shader Demo (CPU)
======================`=========================================================

Overview
--------
This example demonstrates the ``shader_bloom_fast1()`` post-processing shader
included with the PygameShader library.

The shader generates a bloom (glow) effect by extracting bright pixels from
the rendered image, applying a blur to those highlights, and blending the
result back onto the original scene. The entire effect is computed on the
CPU and does not require OpenGL or GPU shaders.

The bloom threshold is animated throughout the demonstration to illustrate
how the intensity of the glow changes as more or fewer pixels contribute to
the effect.

Implementation
--------------
The demo performs the following operations every frame:

    • Render the background image.
    • Apply the bloom post-processing shader.
    • Display the current and average frame rates.
    • Update the bloom threshold for the next frame.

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

import pygame
import numpy

from pygame import BLEND_RGB_ADD
from pygame.surfarray import pixels_alpha
from pygame.transform import smoothscale

from PygameShader import shader_bloom_fast1

# ---------------------------------------------------------------------------
# Initialize pygame and create the font used to display the frame rate.
# ---------------------------------------------------------------------------
pygame.init()
pygame.font.init()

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
        History of frame-rate measurements.

    Returns
    -------
    list
        Updated frame-rate history.
    """

    fps = str(f"CPU fps:{fps_:.3f}")
    av = sum(avg_) / len(avg_) if avg_ else 0

    fps_text = font.render(fps, True, pygame.Color("beige"))
    screen_.blit(fps_text, (10, 0))

    if av:
        avg_text = font.render(
            f"avg:{av:.3f}",
            True,
            pygame.Color("beige")
        )
        screen_.blit(avg_text, (120, 0))

    # Limit the history length.
    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_


# ---------------------------------------------------------------------------
# Create the application window.
# ---------------------------------------------------------------------------
WIDTH = 800
HEIGHT = 600

SCREEN = pygame.display.set_mode((WIDTH, HEIGHT), pygame.SCALED, 32)


# ---------------------------------------------------------------------------
# Load the background image.
# ---------------------------------------------------------------------------
try:
    background = pygame.image.load(
        "../Assets/space3.jpg"
    ).convert()

except FileNotFoundError:
    raise FileNotFoundError(
        "\nImage file space3.jpg is missing from the Assets directory."
    )

background = pygame.transform.smoothscale(
    background,
    (WIDTH, HEIGHT)
)

# Image displayed each frame.
image = background.copy()

CLOCK = pygame.time.Clock()
GAME = True

# Bloom threshold increment.
V = -1

# Initial bloom threshold.
BPF = 255

# FPS history.
avg = []

# ---------------------------------------------------------------------------
# Optional radial mask.
#
# This alpha mask can be used by bloom shaders that support masking.
# Although not used directly in this demo, it is precomputed once to avoid
# recreating it every frame.
# ---------------------------------------------------------------------------
mask = pixels_alpha(
    smoothscale(
        pygame.image.load("../Assets/radial4.png"),
        (WIDTH, HEIGHT)
    ).convert_alpha()
) / 255.0

# ---------------------------------------------------------------------------
# Main application loop.
# ---------------------------------------------------------------------------
while GAME:

    # pygame.event.pump()

    # Process pending events.
    for event in pygame.event.get():

        keys = pygame.key.get_pressed()

        # Exit the application.
        if keys[pygame.K_ESCAPE]:
            GAME = False
            break

    # Render the background image.
    SCREEN.blit(image, (0, 0))

    # Apply the bloom post-processing effect.
    shader_bloom_fast1(
        SCREEN,
        smooth_=1,
        threshold_=BPF,
        flag_ = BLEND_RGB_ADD,
        saturation_ = False,
        mask_ = None
    )


    # Display frame-rate statistics.
    t = CLOCK.get_fps()
    avg.append(t)
    avg = show_fps(SCREEN, t, avg)

    # Synchronize with the display refresh rate.
    CLOCK.tick()

    # Present the rendered frame.
    pygame.display.flip()

    # Animate the bloom threshold between 0 and 255.
    if BPF >= 255:
        V *= -1

    elif BPF <= 0:
        V *= -1

    BPF += V

    # Clamp the threshold.
    if BPF > 255:
        BPF = 255

    if BPF < 0:
        BPF = 0

    # Update the window title.
    pygame.display.set_caption(
        "Bloom Shader Demo %.2f FPS (%dx%d)"
        % (t, WIDTH, HEIGHT)
    )

# ---------------------------------------------------------------------------
# Shutdown pygame.
# ---------------------------------------------------------------------------
pygame.quit()