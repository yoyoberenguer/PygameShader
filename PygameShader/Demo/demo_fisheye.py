"""
===============================================================================

                         PygameShader
                         Fisheye Effect Demo

===============================================================================

This example demonstrates the `fisheye()` shader from the PygameShader library.

The fisheye effect simulates a curved lens distortion by remapping pixels
according to a precomputed transformation model. The image is stretched near
the borders and compressed toward the center, reproducing the optical
distortion produced by wide-angle or convex lenses.

The transformation uses a precomputed footprint model generated once at
startup with `fisheye_footprint()`. This avoids recalculating the expensive
coordinate mapping every frame and improves performance.

## Algorithm

1. Load the source image.
2. Create a fisheye coordinate lookup table.
3. Apply an image scrolling effect.
4. Remap pixels using the fisheye transformation.
5. Display the distorted image.
6. Repeat every frame.

## Controls

ESC
Exit the demonstration.

## Requirements

- Python 3.x
- pygame
- numpy
- PygameShader

## Author

Yoann Berenguer

===============================================================================
"""

# ---------------------------------------------------------------------------
# Import PygameShader functions.
# ---------------------------------------------------------------------------
try:
    from PygameShader.shader import *
except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
        "\nTry:\n    pip install PygameShader"
    )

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
        BLEND_RGB_MIN
    )
except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
        "\nTry:\n    pip install pygame"
    )

# ---------------------------------------------------------------------------
# Import PygameShader utility functions.
# ---------------------------------------------------------------------------
try:
    from PygameShader.misc import *
except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
    )

# ---------------------------------------------------------------------------
# Initialize pygame font system.
# ---------------------------------------------------------------------------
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
        Current frame rate.
    avg_ : list
        FPS history buffer.

    Returns
    -------
    list
        Updated FPS history.
    """

    fps = str(f"fps:{fps_:.3f}")
    av = sum(avg_) / len(avg_) if avg_ else 0

    fps_text = font.render(
        fps,
        True,
        pygame.Color("coral")
    )
    screen_.blit(
        fps_text,
        (10, 0)
    )

    if av:
        avg_text = font.render(
            f"avg:{av:.3f}",
            True,
            pygame.Color("coral")
        )
        screen_.blit(
            avg_text,
            (250, 0)
        )

    # Prevent unlimited memory growth.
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
    SCREENRECT.size,
    pygame.SCALED,
    32
)

# ---------------------------------------------------------------------------
# Load background image.
# ---------------------------------------------------------------------------
try:
    BCK = pygame.image.load(
        "../Assets/space1.jpg"
    ).convert()
except FileNotFoundError:
    raise FileNotFoundError(
        "\nImage file space1.jpg is missing from the Assets directory."
    )

BCK = pygame.transform.smoothscale(
    BCK,
    (width, height)
)

pygame.init()

# ---------------------------------------------------------------------------
# Application variables.
# ---------------------------------------------------------------------------
clock = pygame.time.Clock()

FRAME = 0
STOP_GAME = True

# Cache frequently used pygame functions.
event_pump = pygame.event.pump
event_get = pygame.event.get
get_key = pygame.key.get_pressed

# ---------------------------------------------------------------------------
# Create the fisheye lookup table.
#
# The model stores the source coordinates required for each destination pixel.
# It is generated once and reused every frame.
# ---------------------------------------------------------------------------
f_model = fisheye_footprint(
    width,
    height,
    width // 2,
    height // 2
)

SCREEN.blit(
    BCK,
    (0, 0)
)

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

    # Apply a small scrolling displacement to the source image.
    scroll_inplace(
        BCK,
        2,
        2
    )

    # Apply fisheye lens distortion using the precomputed model.
    fisheye(
        SCREEN,
        f_model
    )

    # Update FPS counter.
    clock.tick()
    t = clock.get_fps()

    FRAME += 1

    pygame.display.flip()

    pygame.display.set_caption(
        "Demo fisheye effect %.2f fps (%sx%s)"
        % (
            round(t, 2),
            width,
            height
        )
    )

    # Restore background for next frame.
    SCREEN.blit(
        BCK,
        (0, 0)
    )

# ---------------------------------------------------------------------------
# Shutdown pygame.
# ---------------------------------------------------------------------------
pygame.quit()