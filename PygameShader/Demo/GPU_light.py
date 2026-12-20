
"""
PygameShader GPU LIGHT DEMO
===========================

This demo showcases a GPU-accelerated dynamic lighting effect using
PygameShader and CuPy.

The program loads a background image and a radial light-mask image.
The background RGB data and the light mask are transferred to the GPU
and stored as contiguous CuPy arrays.

When the mouse moves across the window, ``area24_gpu()`` calculates a
GPU-accelerated lighting effect centered on the mouse position. The
resulting lit image is then returned to Pygame and additively blended
onto the background using ``BLEND_RGBA_ADD``.

The radial light image controls the shape and falloff of the light,
while the RGB ``color`` parameter controls the light tint. The
``intensity`` parameter controls the strength of the effect.

The demo displays the current frame rate and a running average FPS in
the upper-left corner of the screen.

Controls
--------
Mouse
    Move the mouse to position the light.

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
The following files must be available in the PygameShader ``Assets``
directory:

    - background2.jpg
    - Radial8.png

The background image is used as the scene to illuminate, while
``Radial8.png`` provides the radial alpha mask used by the GPU lighting
effect.
"""

try:
    import numpy
    from numpy import uint8

except ImportError:
    raise ImportError(
        "\n<numpy> library is missing on your system."
        "\nTry: \n   C:\\pip install numpy on a window command prompt."
    )


# Pygame is required for window management, image loading, input
# handling, surface manipulation, and displaying the final result.
try:
    import pygame
    from pygame import Surface, RLEACCEL, QUIT, K_SPACE, BLEND_RGB_ADD

except ImportError:
    raise ImportError(
        "\n<Pygame> library is missing on your system."
        "\nTry: \n   C:\\pip install pygame on a window command prompt."
    )


# CuPy provides GPU arrays used by the CUDA-accelerated lighting effect.
try:
    import cupy

except ImportError:
    raise ImportError(
        "\n<Cupy> library is missing on your system."
        "\nTry: \n   C:\\pip install cupy on a window command prompt."
    )


# PygameShader provides the GPU lighting function and GPU information
# utilities used by this demonstration.
try:
    import PygameShader
    from PygameShader.shader_gpu import (
        grid_block,
        ripple_effect_gpu,
        get_gpu_info,
        grid_and_block_info,
        area24_gpu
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
    A running average is calculated from the values stored in ``avg_``.

    The FPS history is limited to the most recent 200 samples to prevent
    the list from growing indefinitely.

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
        The updated FPS history.
    """

    # Format the current FPS value for display.
    fps = str(f"Move your mouse - fps:{fps_:.3f}")

    # Calculate the average FPS from the collected samples.
    av = sum(avg_) / len(avg_) if len(avg_) > 0 else 0

    # Render and display the current FPS.
    fps_text = font.render(
        fps,
        True,
        pygame.Color("coral")
    )
    screen_.blit(fps_text, (10, 0))

    # Display the average FPS when at least one valid sample exists.
    if av != 0:
        av = str(f"avg:{av:.3f}")

        avg_text = font.render(
            av,
            True,
            pygame.Color("coral")
        )
        screen_.blit(avg_text, (200, 0))

    # Keep only the most recent FPS samples.
    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_


# Print information about the CUDA device used by CuPy/PygameShader.
get_gpu_info()


# ---------------------------------------------------------------------------
# Display configuration
# ---------------------------------------------------------------------------

width = 800
height = 600

# Define the window rectangle.
SCREENRECT = pygame.Rect(
    0,
    0,
    width,
    height
)

# Create the Pygame display using hardware double buffering and scaling.
SCREEN = pygame.display.set_mode(
    SCREENRECT.size,
    pygame.FULLSCREEN | pygame.DOUBLEBUF | pygame.SCALED
)

pygame.init()


# ---------------------------------------------------------------------------
# Background image
# ---------------------------------------------------------------------------

try:
    background = pygame.image.load(
        '..//Assets//background2.jpg'
    ).convert()

except FileNotFoundError:
    raise FileNotFoundError(
        '\nImage file background2.jpg is missing from the Assets directory.'
    )


# Resize the background to a square texture.
background = pygame.transform.smoothscale(
    background,
    (800, 800)
)

# Set a low surface alpha. The original surface is still used for the
# final background rendering.
background.set_alpha(10)


# Obtain the RGB pixel data from the Pygame surface.
#
# Pygame's surfarray uses an image layout where the first two axes
# correspond to X and Y. The array is converted to a CuPy array so
# that the lighting calculation can be performed on the GPU.
background_rgb = cupy.asarray(
    pygame.surfarray.pixels3d(background),
    dtype=cupy.uint8
)

# Ensure that the GPU array is stored in contiguous memory.
background_rgb = cupy.ascontiguousarray(background_rgb)

# Transpose the image so that the array is arranged as:
#
#     (height, width, channels)
#
# This is the layout expected by the GPU lighting routine.
background_rgb = background_rgb.transpose(1, 0, 2)

w, h = background.get_size()

# Keep a copy of the original background surface.
back = background.copy()

# back.set_alpha(255)

pygame.display.set_caption(
    "GPU demo light effect"
)


# ---------------------------------------------------------------------------
# Radial light mask
# ---------------------------------------------------------------------------

try:
    light = pygame.image.load(
        '..//Assets//Radial8.png'
    ).convert_alpha()

except FileNotFoundError:
    raise FileNotFoundError(
        '\nImage file Radial8.png is missing from the Assets directory.'
    )


# Resize the radial light mask to control the size of the illuminated area.
light = pygame.transform.smoothscale(
    light,
    (400, 400)
)

# Extract the alpha channel from the light mask.
#
# Only the alpha channel is required because it describes the spatial
# distribution and falloff of the light.
lalpha = cupy.asarray(
    pygame.surfarray.pixels_alpha(light),
    dtype=cupy.uint8
)

# Ensure that the light-mask data is contiguous in GPU memory.
lalpha = cupy.ascontiguousarray(lalpha)

lw, lh = light.get_size()

# Calculate half the light-mask dimensions. These values are used to
# position the light so that its center follows the mouse cursor.
lw2 = lw >> 1
lh2 = lh >> 1


# RGB light color normalized to the range 0.0 - 1.0.
#
# The values correspond approximately to:
#
#     Red   = 128 / 255
#     Green = 128 / 255
#     Blue  = 200 / 255
#
# This produces a slightly blue-tinted light.
c = cupy.array(
    [
        128.0 / 255.0,
        128.0 / 255.0,
        200.0 / 255.0
    ],
    numpy.float32,
    copy=False,
    order='C'
)


# ---------------------------------------------------------------------------
# Runtime state
# ---------------------------------------------------------------------------

# Initial mouse position.
MOUSE_POS = [200, 200]

# Frame counter.
FRAME = 0

# Pygame clock used for FPS measurement and frame timing.
clock = pygame.time.Clock()

# Store recent FPS measurements for the running average.
avg = []


# ---------------------------------------------------------------------------
# Local references to frequently used functions
# ---------------------------------------------------------------------------
#
# Keeping references to frequently called functions avoids repeated
# attribute lookups inside the main loop.

cget_fps = clock.get_fps
event_pump = pygame.event.pump
event_get = pygame.event.get
get_key = pygame.key.get_pressed
get_pos = pygame.mouse.get_pos
flip = pygame.display.flip


# Main loop control flag.
STOP_GAME = True


# Start the mouse at the center of the display.
MOUSE_POS = pygame.math.Vector2()

MOUSE_POS.x = width >> 1
MOUSE_POS.y = height >> 1

pygame.mouse.set_pos(MOUSE_POS)


# ---------------------------------------------------------------------------
# Main application loop
# ---------------------------------------------------------------------------

while STOP_GAME:

    # Process the Pygame event queue.
    event_pump()

    # Obtain the current keyboard state.
    keys = get_key()

    # Process pending Pygame events.
    for event in event_get():

        # Escape terminates the demo.
        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

        # Update the light position when the mouse moves.
        if event.type == pygame.MOUSEMOTION:

            MOUSE_POS = list(event.pos)

            # Keep the mouse coordinates inside the display boundaries.
            if MOUSE_POS[0] < 0:
                MOUSE_POS[0] = 0

            if MOUSE_POS[0] > width:
                MOUSE_POS[0] = width

            if MOUSE_POS[1] < 0:
                MOUSE_POS[1] = 0

            if MOUSE_POS[1] > height:
                MOUSE_POS[1] = height

    # -----------------------------------------------------------------------
    # GPU lighting calculation
    # -----------------------------------------------------------------------
    #
    # ``area24_gpu()`` calculates the illuminated region from the
    # background RGB image and the radial alpha mask.
    #
    # The calculation is performed on the GPU using the CuPy arrays
    # prepared above.
    #
    # ``intensity`` controls the strength of the light.
    # ``color`` controls its RGB tint.

    lit_surface, sw, sh = area24_gpu(
        MOUSE_POS[0],
        MOUSE_POS[1],
        background_rgb,
        lalpha,
        intensity=3.0,
        color=c
    )

    # -----------------------------------------------------------------------
    # Calculate the position at which the illuminated surface is drawn.
    # -----------------------------------------------------------------------
    #
    # The light surface is centered around the mouse position. When the
    # light reaches an image boundary, its position is clamped so that
    # the resulting surface remains inside the valid drawing region.

    if sw < lw and MOUSE_POS[0] <= lw - lw2:
        xx = 0
    else:
        xx = MOUSE_POS[0] - lw2

    if sh < lh and MOUSE_POS[1] <= lh - lh2:
        yy = 0
    else:
        yy = MOUSE_POS[1] - lh2

    # -----------------------------------------------------------------------
    # Render the frame
    # -----------------------------------------------------------------------

    # Clear the display.
    SCREEN.fill((0, 0, 0))

    # Draw the original background.
    SCREEN.blit(
        background,
        (0, 0)
    )

    # Additively blend the GPU-generated light surface onto the background.
    #
    # BLEND_RGBA_ADD adds the RGB values of the light surface to the
    # corresponding pixels of the background, creating the illumination
    # effect.
    SCREEN.blit(
        lit_surface,
        (xx, yy),
        special_flags=pygame.BLEND_RGBA_ADD
    )

    # -----------------------------------------------------------------------
    # FPS display
    # -----------------------------------------------------------------------

    # Obtain the current measured FPS.
    t = clock.get_fps()

    # Store the FPS sample and update the on-screen statistics.
    avg.append(t)
    avg = show_fps(
        SCREEN,
        t,
        avg
    )

    # Update the Pygame clock and increment the frame counter.
    clock.tick()
    FRAME += 1

    # Optional window-caption FPS display.
    #
    # pygame.display.set_caption(
    #     "Demo light GPU %s fps"
    #     "(%sx%s)" % (round(clock.get_fps(), 2), w, h)
    # )

    # Present the completed frame.
    flip()


# Release Pygame resources after leaving the main loop.
pygame.quit()

