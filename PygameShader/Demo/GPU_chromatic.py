
"""
PygameShader GPU CHROMATIC ABERRATION DEMO
==========================================

This demo showcases a GPU-accelerated chromatic aberration effect using
PygameShader and CuPy.

The program loads a background image and displays it in a Pygame window.
When the mouse moves across the image, ``chromatic_gpu()`` applies a
chromatic aberration effect centered around the mouse position.

Chromatic aberration separates the red, green, and blue color channels
by sampling them at slightly different positions. This produces colored
fringes around objects and gives the image a lens-like optical effect.

The chromatic aberration calculation is performed on the GPU. The
``chromatic_gpu()`` function receives the Pygame surface together with
the mouse coordinates and the CUDA grid/block configuration selected by
``grid_block()``.

The ``fx`` parameter controls the strength of the chromatic displacement,
while the ``0.999`` parameter controls the effect configuration used by
the GPU shader.

The demo continuously updates the effect as the mouse moves and displays
the current and average frame rate in the upper-left corner.

Controls
--------
Mouse
    Move the mouse across the image to control the position of the
    chromatic aberration effect.

ESC
    Exit the demo.

Requirements
------------
The demo requires:

    - Python
    - NumPy
    - Pygame
    - CuPy
    - PygameShader
    - A CUDA-compatible GPU supported by CuPy

Required assets
---------------
The following image must be available in the PygameShader ``Assets``
directory:

    - city.jpg

The image is used as the background on which the GPU chromatic
aberration effect is applied.
"""


# NumPy is required for array and data-type support.
try:
    import numpy
    from numpy import uint8

except ImportError:
    raise ImportError(
        "\n<numpy> library is missing on your system."
        "\nTry: \n   C:\\pip install numpy on a window command prompt."
    )


# Pygame is required for window management, image loading, mouse input,
# surface manipulation, and displaying the processed image.
try:
    import pygame
    from pygame import (
        Surface,
        RLEACCEL,
        QUIT,
        K_SPACE,
        BLEND_RGB_ADD
    )
    from pygame.surfarray import pixels3d
    from pygame.transform import scale
    from pygame.math import Vector2

except ImportError:
    raise ImportError(
        "\n<Pygame> library is missing on your system."
        "\nTry: \n   C:\\pip install pygame on a window command prompt."
    )


# CuPy provides GPU array support and CUDA integration used by
# PygameShader's GPU effects.
try:
    import cupy

except ImportError:
    raise ImportError(
        "\n<Cupy> library is missing on your system."
        "\nTry: \n   C:\\pip install cupy on a window command prompt."
    )


# PygameShader provides the GPU chromatic aberration effect together
# with CUDA grid/block configuration and GPU information utilities.
try:
    import PygameShader
    from PygameShader.shader_gpu import (
        grid_block,
        get_gpu_info,
        grid_and_block_info,
        zoom_gpu,
        chromatic_gpu
    )

except ImportError:
    raise ImportError(
        "\n<PygameShader> library is missing on your system."
        "\nTry: \n   C:\\pip install PygameShader on a window command prompt."
    )


# Initialize the Pygame font system used to display FPS information.
pygame.font.init()
font = pygame.font.SysFont("Arial", 15)


def show_fps(screen_, fps_, avg_) -> list:
    """
    Display the current and average frame rate.

    The current FPS is displayed in the upper-left corner of the screen.
    A running average is calculated from the FPS samples stored in
    ``avg_``.

    The FPS history is limited to the most recent 200 samples.

    Parameters
    ----------
    screen_ : pygame.Surface
        Destination surface on which the FPS information is rendered.

    fps_ : float
        Current frame rate reported by Pygame.

    avg_ : list
        List containing previously measured FPS values.

    Returns
    -------
    list
        Updated FPS history.
    """

    # Format the current FPS value.
    fps = str(f"fps:{fps_:.3f}")

    # Calculate the average FPS from the collected samples.
    av = sum(avg_) / len(avg_) if len(avg_) > 0 else 0

    # Render the current FPS value.
    fps_text = font.render(
        fps,
        True,
        pygame.Color("coral")
    )

    screen_.blit(
        fps_text,
        (10, 0)
    )

    # Display the running average FPS.
    if av != 0:
        av = str(f"avg:{av:.3f} MOVE YOUR MOUSE")

        avg_text = font.render(
            av,
            True,
            pygame.Color("coral")
        )

        screen_.blit(
            avg_text,
            (100, 0)
        )

    # Keep only the most recent FPS samples.
    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_


# Display information about the CUDA GPU used by CuPy.
get_gpu_info()


# ---------------------------------------------------------------------------
# Display configuration
# ---------------------------------------------------------------------------

width = 800
height = 600

# Define the display rectangle.
SCREENRECT = pygame.Rect(
    0,
    0,
    width,
    height
)

# Create the display surface.
#
# FULLSCREEN enables fullscreen rendering, while SCALED allows Pygame
# to scale the logical 800x600 surface to the actual display resolution.
SCREEN = pygame.display.set_mode(
    SCREENRECT.size,
    pygame.FULLSCREEN | pygame.SCALED
)

pygame.font.init()


# ---------------------------------------------------------------------------
# Load the background image
# ---------------------------------------------------------------------------

try:
    background = pygame.image.load(
        '..//Assets//city.jpg'
    ).convert()

except FileNotFoundError:
    raise FileNotFoundError(
        '\nImage file city.jpg is missing from the Assets directory.'
    )


# Resize the image to match the logical display resolution.
background = pygame.transform.smoothscale(
    background,
    (width, height)
)


# ---------------------------------------------------------------------------
# Runtime state
# ---------------------------------------------------------------------------

# Frame counter.
FRAME = 0

# Pygame clock used for FPS measurement and frame timing.
clock = pygame.time.Clock()

# List containing recent FPS measurements.
avg = []


# ---------------------------------------------------------------------------
# Local references to frequently used functions
# ---------------------------------------------------------------------------
#
# These references reduce repeated attribute lookups inside the main loop.

cget_fps = clock.get_fps
event_pump = pygame.event.pump
event_get = pygame.event.get
get_key = pygame.key.get_pressed
get_pos = pygame.mouse.get_pos
flip = pygame.display.flip


# Main-loop control flag.
STOP_GAME = True


# ---------------------------------------------------------------------------
# CUDA grid and block configuration
# ---------------------------------------------------------------------------
#
# Calculate the CUDA execution configuration required to process an
# image of ``width x height`` pixels.
#
# ``grid`` defines the number of CUDA blocks required across the image,
# while ``block`` defines the number of threads contained in each block.

grid, block = grid_block(
    width,
    height
)

# Display information about the selected CUDA grid and block dimensions.
grid_and_block_info(
    width,
    height
)


# ---------------------------------------------------------------------------
# Mouse state
# ---------------------------------------------------------------------------

# Store the mouse position as a Pygame Vector2.
MOUSE_POS = Vector2()

MOUSE_POS.x = 0
MOUSE_POS.y = 0


# ---------------------------------------------------------------------------
# Main application loop
# ---------------------------------------------------------------------------

while STOP_GAME:

    # Process the Pygame event queue.
    event_pump()

    # Obtain the current keyboard state.
    keys = get_key()

    # Process pending events.
    for event in event_get():

        # Exit the demo when the Escape key is pressed.
        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

        # Update the chromatic aberration center when the mouse moves.
        if event.type == pygame.MOUSEMOTION:

            MOUSE_POS = Vector2(event.pos)

            # Clamp the X coordinate to the display boundaries.
            if MOUSE_POS.x < 0:
                MOUSE_POS.x = 0

            if MOUSE_POS.x > width:
                MOUSE_POS.x = width

            # Clamp the Y coordinate to the display boundaries.
            if MOUSE_POS.y < 0:
                MOUSE_POS.y = 0

            if MOUSE_POS.y > height:
                MOUSE_POS.y = height

    # -----------------------------------------------------------------------
    # GPU chromatic aberration
    # -----------------------------------------------------------------------
    #
    # Apply the chromatic aberration effect using the CUDA GPU.
    #
    # The mouse position defines the center of the effect.
    #
    # The ``0.999`` parameter controls the effect configuration, while
    # ``fx=0.04`` controls the amount of chromatic displacement.
    #
    # The function returns a Pygame surface containing the processed image.

    surf = chromatic_gpu(
        background,
        MOUSE_POS.x,
        MOUSE_POS.y,
        grid,
        block,
        0.999,
        fx=0.04
    )

    # -----------------------------------------------------------------------
    # Display the processed image
    # -----------------------------------------------------------------------

    # Draw the GPU-generated chromatic aberration result.
    SCREEN.blit(
        surf,
        (0, 0)
    )

    # -----------------------------------------------------------------------
    # FPS measurement
    # -----------------------------------------------------------------------

    # Obtain the current FPS reported by the Pygame clock.
    t = clock.get_fps()

    # Store the current FPS measurement.
    avg.append(t)

    # Update the on-screen FPS information.
    avg = show_fps(
        SCREEN,
        t,
        avg
    )

    # Present the completed frame.
    pygame.display.flip()

    # Update the Pygame clock.
    clock.tick()

    # Increment the frame counter.
    FRAME += 1


    # Update the window caption with the current FPS and image size.
    pygame.display.set_caption(
        "Demo chromatic aberration GPU %s fps"
        "(%sx%s)" % (
            round(clock.get_fps(), 2),
            width,
            height
        )
    )


# Release Pygame resources after the main loop exits.
pygame.quit()

