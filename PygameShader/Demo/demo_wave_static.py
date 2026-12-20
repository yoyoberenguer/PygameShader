"""
===============================================================================
                                PygameShader
                         Static Wave Distortion Demo
===============================================================================

Overview
--------
This example demonstrates the ``wave_static()`` shader included with the
PygameShader library.

Unlike ``wave32()``, which creates a temporary copy of the source image at
every frame, ``wave_static()`` operates from a precomputed NumPy array
containing the original image pixels. Reusing this immutable source buffer
eliminates repeated memory allocations and significantly improves performance
when the source image remains unchanged.

The shader divides the image into square blocks and displaces each block
according to a sine function, producing a smooth animated wave (ripple)
distortion.

Implementation
--------------
The demo performs the following operations every frame:

    • Read pixels from the immutable source array.
    • Apply the wave displacement.
    • Write the distorted pixels into the destination surface.
    • Display the resulting image.

Since the source pixels never change, only the destination surface is
modified between frames.

Controls
--------
ESC
    Exit the demonstration.

Requirements
------------
- Python 3.x
- pygame
- PygameShader

Author
------
Yoann Berenguer

===============================================================================
"""

import math

# ---------------------------------------------------------------------------
# Import the wave shader optimized for static images.
# ---------------------------------------------------------------------------
try:
    from PygameShader.shader import wave_static

except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
        "\nTry:\n    pip install PygameShader"
    )

# ---------------------------------------------------------------------------
# Import pygame.
# ---------------------------------------------------------------------------
try:
    import pygame

except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
        "\nTry:\n    pip install pygame"
    )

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

    fps_text = font.render(fps, True, pygame.Color("green"))
    screen_.blit(fps_text, (10, 0))

    if av:
        avg_text = font.render(
            f"avg:{av:.3f}",
            True,
            pygame.Color("green")
        )
        screen_.blit(avg_text, (120, 0))

    # Limit the history length to keep the average responsive.
    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_


# ---------------------------------------------------------------------------
# Create the application window.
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
    BACKGROUND = pygame.image.load(
        "../Assets/background2.jpg"
    ).convert()

except FileNotFoundError:
    raise FileNotFoundError(
        "\nImage file background2.jpg is missing from the Assets directory."
    )

# Enlarge the image slightly so displaced pixels outside the original
# boundaries remain visible after the wave transformation.
BACKGROUND = pygame.transform.smoothscale(
    BACKGROUND,
    (WIDTH + 90, HEIGHT + 90)
)

# Destination surface modified by the shader.
image = BACKGROUND.copy()

pygame.display.set_caption("PygameShader - Static Wave Effect")

FRAME = 0
CLOCK = pygame.time.Clock()
GAME = True

avg = []

# Conversion factor from degrees to radians.
cvt = math.pi / 180.0

# ---------------------------------------------------------------------------
# Create a permanent NumPy view of the original image.
#
# This array is never modified. The shader always reads pixels from this
# buffer while writing the distorted image into the destination surface.
# ---------------------------------------------------------------------------
array_cp = pygame.surfarray.pixels3d(BACKGROUND)

# ---------------------------------------------------------------------------
# Main application loop.
# ---------------------------------------------------------------------------
while GAME:

    # Process pending events.
    for event in pygame.event.get():

        keys = pygame.key.get_pressed()

        # Exit the application.
        if keys[pygame.K_ESCAPE]:
            GAME = False
            break

    # Apply the animated wave distortion.
    # The source pixels remain unchanged throughout the animation.
    wave_static(
        image,
        array_cp,
        0.001 * cvt + FRAME / 10,
        10
    )

    # Render the distorted image.
    SCREEN.blit(
        image,
        (-50, -50)
    )

    # Display frame-rate statistics.
    t = CLOCK.get_fps()
    avg.append(t)
    avg = show_fps(SCREEN, t, avg)

    # Present the rendered frame.
    pygame.display.flip()

    # Synchronize the animation with the display refresh rate.
    CLOCK.tick()

    # Advance the animation.
    FRAME += 1

    # Update the window title.
    pygame.display.set_caption(
        "Static Wave Shader Demo %.2f FPS (%dx%d)"
        % (CLOCK.get_fps(), WIDTH, HEIGHT)
    )

# ---------------------------------------------------------------------------
# Shutdown pygame.
# ---------------------------------------------------------------------------
pygame.quit()