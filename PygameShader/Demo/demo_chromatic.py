"""
===============================================================================
                        PygameShader
            CPU Chromatic Aberration Demo
===============================================================================

Overview
--------
This example demonstrates the CPU-based ``chromatic()`` shader from the
PygameShader library.

Chromatic aberration is a lens distortion effect where the red, green and blue
color channels are shifted independently, simulating optical imperfections
found in real camera lenses.

The displacement amount is controlled interactively using the mouse position:

    - Moving horizontally changes the horizontal distortion.
    - Moving vertically changes the vertical distortion.
    - RGB channels are separated around the mouse-controlled origin.

The effect is calculated entirely on the CPU using optimized NumPy/Cython
routines. No GPU shader or OpenGL pipeline is required.

Algorithm
---------
1. Load the source image.
2. Track the mouse position.
3. Compute RGB channel offsets.
4. Apply chromatic aberration.
5. Display the processed image.

Controls
--------
ESC:
    Exit the demonstration.

Mouse:
    Move the mouse to modify the distortion center.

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
    )

    from pygame.surfarray import pixels3d
    from pygame.transform import scale
    from pygame.math import Vector2

except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
        "\nTry:\n    pip install pygame"
    )


# ---------------------------------------------------------------------------
# Import PygameShader chromatic aberration shader.
# ---------------------------------------------------------------------------
try:
    import PygameShader

    from PygameShader.shader import (
        chromatic,
        chromatic_inplace,
    )

except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
        "\nTry:\n    pip install PygameShader"
    )


# ---------------------------------------------------------------------------
# Initialize pygame and font rendering.
# ---------------------------------------------------------------------------
pygame.init()
pygame.font.init()

font = pygame.font.SysFont("Arial", 15)


def show_fps(screen_, fps_, avg_) -> list:
    """
    Display current and average frame rate.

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

    fps_text = font.render(f"fps:{fps_:.3f}", True, pygame.Color("coral"))
    screen_.blit(fps_text, (10, 0))

    average = sum(avg_) / len(avg_) if avg_ else 0

    if average:
        avg_text = font.render(
            f"avg:{average:.3f} MOVE YOUR MOUSE",
            True,
            pygame.Color("coral")
        )
        screen_.blit(avg_text, (100, 0))

    # Limit FPS history memory usage.
    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_


# ---------------------------------------------------------------------------
# Display configuration.
# ---------------------------------------------------------------------------
width = 800
height = 600

SCREENRECT = pygame.Rect(0, 0, width, height)

SCREEN = pygame.display.set_mode(
    SCREENRECT.size,
    32
)


# ---------------------------------------------------------------------------
# Load and prepare source image.
# ---------------------------------------------------------------------------
try:
    background = pygame.image.load(
        "../Assets/city.jpg"
    ).convert()

except FileNotFoundError:
    raise FileNotFoundError(
        "\nImage file city.jpg is missing from the Assets directory."
    )

background = pygame.transform.smoothscale(
    background,
    (width, height)
)


# ---------------------------------------------------------------------------
# Application variables.
# ---------------------------------------------------------------------------
FRAME = 0
clock = pygame.time.Clock()
avg = []


# ---------------------------------------------------------------------------
# Cache frequently used pygame functions.
# Local references reduce attribute lookup overhead.
# ---------------------------------------------------------------------------
event_pump = pygame.event.pump
event_get = pygame.event.get
get_key = pygame.key.get_pressed

STOP_GAME = True


# ---------------------------------------------------------------------------
# Mouse position controlling chromatic aberration center.
# ---------------------------------------------------------------------------
MOUSE_POS = Vector2(0, 0)


# ---------------------------------------------------------------------------
# Main application loop.
# ---------------------------------------------------------------------------
while STOP_GAME:

    event_pump()

    keys = get_key()

    for event in event_get():

        # Exit application.
        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

        # Update distortion origin.
        if event.type == pygame.MOUSEMOTION:

            MOUSE_POS.update(event.pos)

            # Clamp mouse position inside image bounds.
            MOUSE_POS.x = max(0, min(width, MOUSE_POS.x))
            MOUSE_POS.y = max(0, min(height, MOUSE_POS.y))

    # Apply CPU chromatic aberration.
    #
    # MOUSE_POS controls the distortion center.
    # fx controls RGB separation intensity.
    surf = chromatic(
        background,
        MOUSE_POS.x,
        MOUSE_POS.y,
        0.999,
        fx=0.04
    )

    # Display processed image.
    SCREEN.blit(
        surf,
        (0, 0)
    )

    # Update FPS display.
    t = clock.get_fps()
    avg.append(t)
    avg = show_fps(SCREEN, t, avg)

    pygame.display.flip()

    # Synchronize loop.
    clock.tick()

    FRAME += 1

    pygame.display.set_caption(
        "Demo chromatic aberration CPU %.2f fps (%sx%s)"
        % (
            clock.get_fps(),
            width,
            height
        )
    )


# ---------------------------------------------------------------------------
# Shutdown pygame.
# ---------------------------------------------------------------------------
pygame.quit()