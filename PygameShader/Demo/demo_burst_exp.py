
"""
===============================================================================
                                PygameShader
                    Burst Surface SDL2 Renderer Demo
===============================================================================

Overview
--------
This example demonstrates the PygameShader burst/rebuild effect using the
SDL2 renderer backend provided by pygame.

Unlike a conventional Pygame burst effect, where image fragments are rendered
directly onto a ``pygame.Surface``, this implementation uses
``pygame._sdl2.video.Renderer`` and SDL2 textures.

The source image is divided into small square blocks. Each block is converted
into an SDL2 texture and stored in an independent sprite object. The sprites
are then animated individually to create an image explosion / disintegration
effect.

The animation and sprite movement are calculated on the CPU. The SDL2 renderer
is responsible for submitting the texture-backed image fragments to the
rendering pipeline.

This example therefore demonstrates the complete workflow:

    Pygame Surface
        |
        +--> Split into image blocks
        |
        +--> Convert each block to an SDL2 Texture
        |
        +--> Store textures in sprite objects
        |
        +--> Animate sprite positions on the CPU
        |
        +--> Submit visible textures to the SDL2 Renderer
        |
        +--> Present the rendered frame

Rendering Backend
-----------------
The demo uses:

    ``pygame._sdl2.video.Window``
    ``pygame._sdl2.video.Renderer``
    ``pygame._sdl2.video.Texture``
    ``pygame._sdl2.video.Image``

The renderer is attached directly to an SDL2 window rather than using the
traditional ``pygame.display.set_mode()`` display surface.

The image fragments are therefore handled as SDL2 rendering resources.

The ``accelerated`` renderer option is set to ``0`` in this example so that
the CPU cost of the burst/rebuild animation can be observed without relying
on GPU acceleration for the rendering stage.

Set ``accelerated=1`` when testing hardware-accelerated SDL2 texture
rendering.

Animation
---------
The image is divided into 8x8 pixel blocks.

Each block:

    • Becomes an independent sprite.
    • Is converted into an SDL2 texture.
    • Receives an independent random projection angle.
    • Receives a random movement velocity.
    • Retains its original position.
    • Is rendered through the SDL2 renderer.

During the rebuild phase, the movement vectors are reversed and the fragments
return toward their original positions.

The squared distance between the current and original positions is used to
determine when a fragment has reached its destination without requiring a
square-root operation.

Implementation
--------------
The demo performs the following operations:

    1. Import PygameShader and its burst functionality.
    2. Initialize Pygame and the font subsystem.
    3. Load and resize the source image.
    4. Create an SDL2 rendering window.
    5. Create an SDL2 renderer attached to the window.
    6. Split the source image into small square blocks.
    7. Convert each block into an SDL2 texture-backed sprite.
    8. Animate and rebuild the image fragments.
    9. Display the current and average CPU frame rate.
   10. Present the rendered SDL2 frame.
   11. Shut down Pygame when the demonstration ends.

FPS Measurement
---------------
The displayed ``CPU fps`` value is obtained from Pygame's clock and is
intended to provide an indication of the animation/update performance.

The renderer is configured with ``vsync=False`` so that the measured frame
rate is not intentionally limited by the monitor refresh rate.

Controls
--------
ESC
    Exit the demonstration.

Requirements
------------
- Python 3.x
- pygame with SDL2 support
- numpy
- PygameShader

Author
------
Yoann Berenguer

===============================================================================
"""


# ---------------------------------------------------------------------------
# Import PygameShader shader utilities.
#
# These utilities provide functions used by the demonstration, including
# image scaling and other shader-related helpers.
# ---------------------------------------------------------------------------
try:
    from PygameShader.shader import *
except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
        "\nTry:\n    pip install PygameShader"
    )

# ---------------------------------------------------------------------------
# Import PygameShader miscellaneous utilities.
# ---------------------------------------------------------------------------
try:
    from PygameShader.misc import *
except ImportError:
    raise ImportError(
        "\nLibrary is missing on your system."
    )

# ---------------------------------------------------------------------------
# Import the SDL2 burst/rebuild implementation.
#
# ``burst_image_sdl`` converts image blocks into SDL2 texture-backed sprites.
# The corresponding rebuild function animates and renders those textures.
# ---------------------------------------------------------------------------
from PygameShader.BurstSurface import *

# ---------------------------------------------------------------------------
# Import NumPy.
#
# NumPy is required by PygameShader and is included here as an explicit
# dependency check for the demonstration.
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
# Import Pygame.
#
# Only the objects required by this demonstration are imported explicitly.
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

# ---------------------------------------------------------------------------
# Initialize Pygame.
#
# The font subsystem is also initialized because the FPS information is
# rendered as text during the demonstration.
# ---------------------------------------------------------------------------
pygame.init()
pygame.font.init()

font = pygame.font.SysFont(
    "Arial",
    15
)

# ---------------------------------------------------------------------------
# Display configuration.
#
# The SDL2 window and renderer will use these dimensions.
# ---------------------------------------------------------------------------
WIDTH = 800
HEIGHT = 800

SCREENRECT = pygame.Rect(
    0,
    0,
    WIDTH,
    HEIGHT
)

# ---------------------------------------------------------------------------
# Load the source image.
#
# The image is resized to exactly match the SDL2 rendering window so that
# the complete image can be decomposed into equally sized blocks.
# ---------------------------------------------------------------------------
try:
    IMAGE = pygame.image.load(
        "../Assets/city.jpg"
    )
except FileNotFoundError:
    raise FileNotFoundError(
        "\nImage file city.jpg is missing from the Assets directory."
    )

IMAGE = smoothscale(
    IMAGE,
    (WIDTH, HEIGHT)
)

# ---------------------------------------------------------------------------
# Initialize the Pygame clock and animation state.
# ---------------------------------------------------------------------------
clock = pygame.time.Clock()

GAME = True
FRAME = 0

# Store recent FPS measurements for the moving average displayed by the demo.
avg = []

# ---------------------------------------------------------------------------
# Cache frequently accessed Pygame functions.
#
# Local references avoid repeated Python attribute lookups inside the main
# animation loop.
# ---------------------------------------------------------------------------
event_get = pygame.event.get
get_key = pygame.key.get_pressed
get_pos = pygame.mouse.get_pos

# ---------------------------------------------------------------------------
# Import the SDL2 rendering objects.
#
# These classes belong to Pygame's SDL2 video subsystem and are used here
# instead of the traditional Pygame display-surface rendering path.
#
# Window
#     SDL2 application window.
#
# Texture
#     SDL2 texture resource created from a Pygame surface.
#
# Renderer
#     SDL2 rendering context responsible for drawing textures.
#
# Image
#     Pygame SDL2 image wrapper used by the sprite rendering system.
# ---------------------------------------------------------------------------
from pygame._sdl2.video import (
    Window,
    Texture,
    Renderer,
    Image
)

# ---------------------------------------------------------------------------
# Create the SDL2 rendering window.
#
# This is an SDL2 Window object, not a traditional Pygame display Surface.
# The burst fragments will ultimately be rendered through the SDL2 renderer
# attached to this window.
# ---------------------------------------------------------------------------
screen = Window(
    title="PygameShader Burst Demo",
    size=(WIDTH, HEIGHT),
    position=(400, 200),
    fullscreen=False,
    fullscreen_desktop=False
)

# Give SDL2 a short moment to initialize the window before creating the
# rendering resources attached to it.
pygame.time.wait(500)

# ---------------------------------------------------------------------------
# Create the SDL2 renderer attached to the application window.
#
# Parameters
# ----------
# screen:
#     SDL2 Window receiving the rendered output.
#
# index=-1:
#     Let SDL2 automatically select the appropriate renderer.
#
# accelerated=0:
#     Request a software renderer.
#
#     This is intentional for this demonstration because it allows the CPU
#     cost of the burst/rebuild animation to be observed without relying on
#     hardware-accelerated texture rendering.
#
#     Set this to 1 when testing the hardware-accelerated SDL2 renderer.
#
# vsync=False:
#     Disable vertical synchronization so that the measured frame rate is
#     not intentionally limited by the display refresh rate.
#
# target_texture=True:
#     Enable rendering to a texture target when supported by the renderer.
#     This can be useful for SDL2 multi-pass rendering effects.
# ---------------------------------------------------------------------------
rend = Renderer(
    screen,
    index=-1,
    accelerated=0,
    vsync=False,
    target_texture=True
)

# ---------------------------------------------------------------------------
# Create the sprite group containing all generated burst fragments.
#
# Each sprite contains an SDL2 texture-backed Image object together with
# its position, velocity, original position and animation state.
# ---------------------------------------------------------------------------
sg = pygame.sprite.Group()

# ---------------------------------------------------------------------------
# Generate the burst animation.
#
# ``burst_image_sdl`` performs the following operations:
#
#     1. Split the source Pygame Surface into 8x8 pixel blocks.
#     2. Convert every block into an SDL2 texture.
#     3. Wrap the texture in an Image object.
#     4. Store the Image in a sprite.
#     5. Assign a random projection vector to the sprite.
#     6. Store the original sprite position for later reconstruction.
#     7. Add the sprite to ``sg``.
#
# The source image therefore remains a Pygame Surface, while the generated
# fragments are represented by SDL2 texture-backed rendering objects.
# ---------------------------------------------------------------------------
burst_image_sdl(
    render_=rend,
    image_=IMAGE,
    group_=sg,
    block_size_=8,
    x_=0,
    y_=0,
    max_angle_=359
)


def show_fps(render_, fps_, avg_) -> list:
    """
    Render the current and average FPS using the SDL2 renderer.

    The FPS text is first rendered by Pygame into a temporary Surface.
    That surface is then converted into an SDL2 texture and submitted to
    the SDL2 renderer.

    This keeps the demonstration within the same SDL2 rendering path used
    by the burst fragments.

    Parameters
    ----------
    render_ : pygame._sdl2.video.Renderer
        SDL2 rendering context used to submit the FPS texture.

    fps_ : float
        Current frame rate reported by the Pygame clock.

    avg_ : list
        List containing recent FPS measurements.

    Returns
    -------
    list
        Updated FPS history containing only the most recent measurements.
    """

    # Format the current CPU frame rate.
    fps = str(
        f"CPU fps:{fps_:.3f}"
    )

    # Calculate the average FPS from the stored measurements.
    av = sum(avg_) / len(avg_) if avg_ else 0

    # Render the current FPS text into a temporary Pygame Surface.
    fps_text = font.render(
        fps,
        True,
        pygame.Color("beige")
    )

    # Convert the Pygame text Surface into an SDL2 texture-backed Image.
    fps_surf = Image(
        Texture.from_surface(
            render_,
            fps_text
        )
    )

    # Submit the FPS texture to the SDL2 renderer.
    render_.blit(
        fps_surf,
        fps_surf.get_rect(),
        special_flags=0
    )

    # Display the average FPS when measurements are available.
    if av:
        avg_text = font.render(
            f"avg:{av:.3f}",
            True,
            pygame.Color("beige")
        )

        # Convert the average FPS text to an SDL2 texture.
        fps_surf = Image(
            Texture.from_surface(
                render_,
                avg_text
            )
        )

        # Position the average FPS value beside the current FPS value.
        rect = fps_surf.get_rect()
        rect[0] += 150

        # Submit the average FPS texture to the SDL2 renderer.
        render_.blit(
            fps_surf,
            rect,
            special_flags=0
        )

    # Keep only the most recent FPS measurements.
    if len(avg_) > 10:
        avg_ = avg_[10:]

    return avg_


# ---------------------------------------------------------------------------
# Main SDL2 rendering and animation loop.
# ---------------------------------------------------------------------------
while GAME:
    # Process Pygame events.
    for event in event_get():
        keys = get_key()

        # Exit the demonstration when ESC is pressed.
        if keys[pygame.K_ESCAPE]:
            GAME = False
            break

    # Clear the SDL2 renderer before rendering the current frame.
    rend.clear()

    # Update sprite positions and submit visible SDL2 texture-backed
    # fragments to the renderer.
    rebuild_burst_sdl2(
        render_=rend,
        screenrect_=SCREENRECT,
        current_frame_=FRAME,
        start_frame=200,
        group_=sg,
        blend_=0
    )

    # Update frame timing information.
    clock.tick()
    t = clock.get_fps()

    # Store the current FPS measurement.
    avg.append(t)

    # Render the current and average FPS using SDL2 textures.
    avg = show_fps(
        rend,
        t,
        avg
    )

    # Present the completed SDL2 frame.
    rend.present()

    # Advance to the next animation frame.
    FRAME += 1

# ---------------------------------------------------------------------------
# Shutdown Pygame.
# ---------------------------------------------------------------------------
pygame.quit()

