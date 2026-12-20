"""
===============================================================================

                         PygameShader
                      CPU HSV Color Shift Demo

===============================================================================

This example demonstrates the CPU-based `hsv_effect()` shader included with
the PygameShader library.

The shader performs a real-time HSV color transformation on a pygame surface.
HSV (Hue, Saturation and Value) is an alternative representation of RGB colors
which allows independent manipulation of color rotation, intensity and
brightness.

The demo animates the HSV parameter over time to create a continuous color
cycling effect.

The processing is performed entirely on the CPU using optimized Cython
routines. No GPU, OpenGL, or hardware shader pipeline is required.

## Algorithm

1. Load the source image.
2. Convert the surface to a compatible pixel format.
3. Create a backup copy of the original image.
4. Modify the HSV parameter progressively.
5. Apply the HSV transformation in-place.
6. Display the processed image.
7. Restore the original image for the next frame.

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
# Import HSV shader.
# ---------------------------------------------------------------------------
try:
    from PygameShader.shader import hsv_effect
except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
    )

# ---------------------------------------------------------------------------
# Initialize pygame and font system.
# ---------------------------------------------------------------------------
pygame.init()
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


# ---------------------------------------------------------------------------
# Load and prepare source image.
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

# Original image used to restore pixels after each frame.
bck_copy = background.copy()

# ---------------------------------------------------------------------------
# Application variables.
# ---------------------------------------------------------------------------
clock = pygame.time.Clock()

avg = []

# HSV animation parameters.
hsv_value = 0.0
hsv_speed = 0.001


# ---------------------------------------------------------------------------
# Cache frequently used pygame functions.
# ---------------------------------------------------------------------------
event_get = pygame.event.get
get_key = pygame.key.get_pressed


STOP_GAME = True


# ---------------------------------------------------------------------------
# Main loop.
# ---------------------------------------------------------------------------
while STOP_GAME:

    keys = get_key()

    for event in event_get():

        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

    # SCREEN.fill((10, 10, 10))
    # Apply HSV color transformation in-place.
    hsv_effect(
        background,
        hsv_value
    )

    # Display processed image.
    SCREEN.blit(
        background,
        (0, 0)
    )

    # Update FPS.
    t = clock.get_fps()

    avg.append(t)

    avg = show_fps(
        SCREEN,
        t,
        avg
    )

    pygame.display.flip()

    clock.tick()

    # Animate HSV value between 0 and 1.
    hsv_value += hsv_speed

    if hsv_value >= 1.0 or hsv_value <= 0.0:
        hsv_speed = -hsv_speed
        hsv_value = max(0.0, min(1.0, hsv_value))

    pygame.display.set_caption(
        "Test HSV effect %.2f fps, value %.2f (%sx%s)"
        % (
            round(clock.get_fps(), 2),
            round(hsv_value, 2),
            width,
            height
        )
    )

    # Restore original image before next HSV transformation.
    background.blit(
        bck_copy,
        (0, 0)
    )


# ---------------------------------------------------------------------------
# Shutdown pygame.
# ---------------------------------------------------------------------------
pygame.quit()