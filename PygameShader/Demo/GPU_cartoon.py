"""
PygameShader CARTOON GPU DEMO
=============================

This demo showcases the GPU-accelerated cartoon effect provided by
PygameShader.

The source image is loaded into a Pygame Surface and repeatedly processed
on the GPU by ``cartoon_gpu()``. The effect combines several image-processing
operations to produce a cartoon-style representation of the original image.

Depending on the parameters supplied to ``cartoon_gpu()``, the processing
pipeline can include:

    1. Edge detection using a Sobel-based threshold.
    2. Median filtering for noise reduction.
    3. Color reduction to simplify the image palette.
    4. Optional contour processing.
    5. Blending of the processed image with the original image.

The GPU processing is performed using CuPy/CUDA. Pygame is used for loading
the source image, handling user input, displaying the processed result, and
measuring the frame rate.

The main processing pipeline is:

    city.jpg
        |
        v
    Pygame Surface
        |
        v
    cartoon_gpu()
        |
        +--> Edge detection
        |
        +--> Median filtering
        |
        +--> Color reduction
        |
        +--> Optional contour processing
        |
        v
    Cartoon image
        |
        v
    Pygame display

Controls
--------
ESC
    Exit the demo.

Mouse movement
    The current mouse position is recorded. It is currently not used by the
    cartoon processing itself, but is retained for experimentation.

Requirements
------------
- Python
- Pygame
- NumPy
- CuPy
- PygameShader
- A CUDA-capable NVIDIA GPU

Assets
------
The following image must be available in the ``Assets`` directory:

    city.jpg

The demo uses an 800 x 600 image and continuously processes the image to
measure the GPU cartoon effect performance.
"""

# NumPy is required by PygameShader and provides the uint8 type used by
# several image-processing routines.
try:
    import numpy
    from numpy import uint8
except ImportError:
    raise ImportError(
        "\n<numpy> library is missing on your system."
        "\nTry:"
        "\n   C:\\pip install numpy on a window command prompt."
    )


# Pygame is required for image loading, display management, event handling,
# mouse input, timing, and rendering.
try:
    import pygame
    from pygame import Surface, RLEACCEL, QUIT, K_SPACE, BLEND_RGB_ADD
except ImportError:
    raise ImportError(
        "\n<Pygame> library is missing on your system."
        "\nTry:"
        "\n   C:\\pip install pygame on a window command prompt."
    )


# CuPy provides the CUDA interface used by PygameShader's GPU effects.
try:
    import cupy
except ImportError:
    raise ImportError(
        "\n<Cupy> library is missing on your system."
        "\nTry:"
        "\n   C:\\pip install cupy on a window command prompt."
    )


# Import the CUDA configuration helpers and GPU cartoon effect from
# PygameShader.
try:
    import PygameShader
    from PygameShader.shader_gpu import (
        grid_block,
        cartoon_gpu,
        get_gpu_info,
        grid_and_block_info
    )
except ImportError:
    raise ImportError(
        "\n<PygameShader> library is missing on your system."
        "\nTry:"
        "\n   C:\\pip install PygameShader on a window command prompt."
    )


def show_fps(screen_, fps_, avg_) -> None:
    """
    Display the current FPS and average FPS in the upper-left corner.

    The current frame rate is displayed at the left of the screen while the
    average frame rate is displayed next to it once measurements are available.

    Parameters
    ----------
    screen_ : pygame.Surface
        Surface on which the FPS information is rendered.

    fps_ : float
        Current FPS value reported by the Pygame clock.

    avg_ : list
        List containing previously measured FPS values.
    """

    # Create the font used for the FPS overlay.
    font = pygame.font.SysFont("Arial", 15)

    # Format the current FPS value.
    fps = str(f"fps:{fps_:.3f}")

    # Calculate the average FPS from all stored measurements.
    av = sum(avg_) / len(avg_) if len(avg_) > 0 else 0

    # Render and display the current FPS.
    fps_text = font.render(
        fps,
        1,
        pygame.Color("coral")
    )
    screen_.blit(fps_text, (10, 0))

    # Display the average FPS when at least one measurement is available.
    if av != 0:
        av = str(f"avg:{av:.3f}")

        avg_text = font.render(
            av,
            1,
            pygame.Color("coral")
        )
        screen_.blit(avg_text, (90, 0))

    # Prevent the FPS history from growing indefinitely.
    if len(avg_) > 200:
        avg_ = avg_[200:]


# Display information about the CUDA device used by PygameShader.
get_gpu_info()


# ---------------------------------------------------------------------------
# Display configuration
# ---------------------------------------------------------------------------

# Resolution used by the demo.
width = 800
height = 600

# Create the rectangle describing the display area.
SCREENRECT = pygame.Rect(0, 0, width, height)

# Initialize the Pygame display subsystem.
pygame.display.init()

# Create the application window.
SCREEN = pygame.display.set_mode(SCREENRECT.size)

# Initialize the remaining Pygame subsystems.
pygame.init()


# ---------------------------------------------------------------------------
# Load and prepare the source image
# ---------------------------------------------------------------------------

try:
    background = pygame.image.load(
        "..//Assets//background.jpg"
    ).convert()
except FileNotFoundError:
    raise FileNotFoundError(
        "\nImage file city.jpg is missing from the Assets directory."
    )

# Resize the source image to the demo resolution.
background = pygame.transform.smoothscale(
    background,
    (width, height)
)


# ---------------------------------------------------------------------------
# Runtime state
# ---------------------------------------------------------------------------

# Current mouse position.
#
# The position is currently recorded but is not used by cartoon_gpu().
MOUSE_POS = [0, 0]

# Frame counter.
FRAME = 0

# Pygame clock used for frame-rate measurement and timing.
clock = pygame.time.Clock()

# FPS history used by the FPS overlay.
avg = []


# ---------------------------------------------------------------------------
# Local references to frequently called functions
# ---------------------------------------------------------------------------
#
# Keeping frequently accessed Pygame functions in local variables avoids
# repeated attribute lookups inside the main loop.

cget_fps = clock.get_fps
event_pump = pygame.event.pump
event_get = pygame.event.get
get_key = pygame.key.get_pressed
get_pos = pygame.mouse.get_pos
flip = pygame.display.flip


# Enable the main rendering loop.
STOP_GAME = True


# ---------------------------------------------------------------------------
# CUDA execution configuration
# ---------------------------------------------------------------------------

# Calculate the CUDA grid and block dimensions for the selected image size.
grid, block = grid_block(width, height)

# Display the selected CUDA configuration.
grid_and_block_info(width, height)


# ---------------------------------------------------------------------------
# Main rendering loop
# ---------------------------------------------------------------------------

while STOP_GAME:

    # Process pending Pygame events.
    event_pump()

    # Read the current keyboard state.
    keys = get_key()

    # Process all events received since the previous frame.
    for event in event_get():

        # ESC terminates the demo.
        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

        # Record the current mouse position whenever the mouse moves.
        if event.type == pygame.MOUSEMOTION:
            MOUSE_POS = event.pos

    # -----------------------------------------------------------------------
    # GPU cartoon processing
    # -----------------------------------------------------------------------

    # Process the source image using the GPU cartoon effect.
    #
    # The selected parameters configure the different stages of the effect:
    #
    #   sobel_threshold_
    #       Threshold used by the Sobel edge detector.
    #
    #   median_kernel_
    #       Median-filter size used to reduce image noise.
    #
    #   color_
    #       Number of color levels used for color reduction.
    #
    #   contour_
    #       Disable additional contour processing.
    #
    #   flag_
    #       Pygame blending mode used by the cartoon effect.
    image = cartoon_gpu(
        background,
        sobel_threshold_=40,
        median_kernel_=9,
        color_=16,
        contour_=False,
        flag_=pygame.BLEND_RGB_MAX
    )

    # -----------------------------------------------------------------------
    # Display the processed image
    # -----------------------------------------------------------------------

    # Draw the GPU-generated cartoon image onto the screen.
    SCREEN.blit(image, (0, 0))

    # -----------------------------------------------------------------------
    # FPS measurement
    # -----------------------------------------------------------------------

    # Read the current FPS value.
    t = clock.get_fps()

    # Store the value for the running average.
    avg.append(t)

    # Display the current and average FPS values.
    show_fps(SCREEN, t, avg)

    # Limit the loop to a maximum of 2000 FPS.
    #
    # A high limit is used here primarily to measure the performance of the
    # GPU effect rather than intentionally limiting the demo to a low frame
    # rate.
    clock.tick()

    # Increment the frame counter.
    FRAME += 1

    # -----------------------------------------------------------------------
    # Window title
    # -----------------------------------------------------------------------

    # Display the current FPS and image resolution in the window title.
    pygame.display.set_caption(
        "Cartoon GPU %s fps"
        "(%sx%s)" % (
            round(clock.get_fps(), 2),
            width,
            height
        )
    )

    # Present the completed frame.
    flip()


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

# Release Pygame resources when the demo exits.
pygame.quit()