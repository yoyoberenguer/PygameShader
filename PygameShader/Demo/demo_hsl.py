"""
===============================================================================

                         PygameShader
                      CPU HSL Color Shift Demo

===============================================================================

This example demonstrates the CPU-based `hsl_effect()` shader included with
the PygameShader library.

The shader performs a real-time HSL color transformation on a pygame surface.
The image colors are modified by adjusting the hue, saturation and lightness
components directly on the CPU.

The effect is animated by continuously changing the HSL parameter, producing
a smooth color cycling effect.

The processing is performed entirely on the CPU using optimized Cython routines.
No GPU, OpenGL, or hardware shader pipeline is required.

## Algorithm

1. Load the source image.
2. Convert the surface to a compatible pixel format.
3. Create a backup copy of the original image.
4. Apply the HSL transformation in-place.
5. Display the modified image.
6. Restore the original image before the next frame.

## Controls

ESC
Exit the demonstration.

## Requirements

- Python 3.x
- pygame
- PygameShader

## Author

Yoann Berenguer

===============================================================================
"""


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
        BLEND_RGB_ADD
    )
except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
        "\nTry:\n    pip install pygame"
    )

# ---------------------------------------------------------------------------
# Import the HSL shader.
# ---------------------------------------------------------------------------
try:
    from PygameShader.shader import hsl_effect
except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
    )

# ---------------------------------------------------------------------------
# Initialize pygame font.
# ---------------------------------------------------------------------------
pygame.font.init()
font = pygame.font.SysFont(
    "Arial",
    15
)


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
        FPS history buffer.

    Returns
    -------
    list
        Updated FPS history.
    """

    fps_text = font.render(
        f"fps:{fps_:.3f}",
        True,
        pygame.Color("coral")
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
            pygame.Color("coral")
        )

        screen_.blit(
            avg_text,
            (100, 0)
        )

    # Limit FPS history size.
    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_


# ---------------------------------------------------------------------------
# Display configuration.
# ---------------------------------------------------------------------------
width = 800
height = 600

SCREENRECT = pygame.Rect(
    0,
    0,
    width,
    height
)

SCREEN = pygame.display.set_mode(
    SCREENRECT.size
)

pygame.init()

# ---------------------------------------------------------------------------
# Load and prepare the source image.
# ---------------------------------------------------------------------------
try:
    background = pygame.image.load(
        "../Assets/Parrot.jpg"
    ).convert()
except FileNotFoundError:
    raise FileNotFoundError(
        "\nImage file Parrot.jpg is missing from the Assets directory."
    )

background = pygame.transform.smoothscale(
    background,
    (width, height)
)


# Keep a copy of the original image.
# The shader modifies the working surface in-place.
bck_copy = background.copy()

# ---------------------------------------------------------------------------
# Application variables.
# ---------------------------------------------------------------------------

clock = pygame.time.Clock()

avg = []

# HSL animation speed and initial value.
v = 0.001
hsl = 0

# ---------------------------------------------------------------------------
# Cache frequently used pygame functions.
# This reduces attribute lookup overhead inside the main loop.
# ---------------------------------------------------------------------------
# event_pump = pygame.event.pump
event_get = pygame.event.get
get_key = pygame.key.get_pressed

STOP_GAME = True

# ---------------------------------------------------------------------------
# Main application loop.
# ---------------------------------------------------------------------------
while STOP_GAME:

    # event_pump()

    keys = get_key()

    for event in event_get():

        # Exit application.
        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

    # Apply animated HSL color transformation.
    # The effect modifies the image surface in-place.
    hsl_effect(
        background,
        hsl
    )

    # Display processed image.
    SCREEN.blit(
        background,
        (0, 0)
    )

    # Update FPS counter.
    t = clock.get_fps()

    avg.append(t)

    avg = show_fps(
        SCREEN,
        t,
        avg
    )

    pygame.display.flip()

    clock.tick()

    # # Animate HSL parameter between 0 and 1.
    hsl_speed = 0.5
    hsl += hsl_speed * clock.get_time() / 1000.0
    hsl %= 1.0

    pygame.display.set_caption(
        "Test HSL effect %.2f fps, value %.2f (%sx%s)"
        % (
            round(clock.get_fps(), 2),
            round(hsl, 2),
            width,
            height
        )
    )

    background.blit(
        bck_copy,
        (0, 0)
    )


# ---------------------------------------------------------------------------
# Shutdown pygame.
# ---------------------------------------------------------------------------
pygame.quit()