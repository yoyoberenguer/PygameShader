
"""
PygameShader DEMO - Ripple Effect with Bloom
=============================================

FUNCTIONAL DESCRIPTION
-----------------------
This demonstration creates a real-time water ripple simulation driven by
mouse movement and randomly generated water-drop events.

The ripple simulation is calculated by the PygameShader ``ripple`` shader.
Two floating-point height buffers, ``previous`` and ``current``, are used
to propagate the simulated wave across the image.

When the mouse moves over the display, a high-energy disturbance is injected
into the ripple height buffer at the current mouse position. Additional
random disturbances are periodically generated to simulate independent
water drops falling onto the surface.

The resulting ripple displacement is then used by the shader to modify the
background image. The processed image is rendered using additive RGB blending,
which increases the apparent brightness and gives the water surface a
luminous or bloom-like appearance.

FUNCTIONAL PIPELINE
-------------------
1. Load the background texture.
2. Resize the texture to the display resolution.
3. Allocate the two floating-point ripple propagation buffers.
4. Convert the background image into a NumPy RGB array.
5. Monitor mouse movement and keyboard input.
6. Inject ripple disturbances at the mouse position.
7. Randomly generate additional water-drop disturbances.
8. Execute the PygameShader ripple simulation.
9. Convert the processed RGB array back into a pygame.Surface.
10. Render the surface using additive RGB blending.
11. Measure the frame rate and update the window caption.
12. Repeat until the Escape key is pressed.

RIPPLE SIMULATION
-----------------
The simulation uses two floating-point arrays:

previous
    Contains the current ripple disturbance state and receives new
    disturbances.

current
    Temporary/output buffer used by the ripple simulation.

The ``ripple`` shader propagates the disturbance between these buffers.
After each simulation step, the returned buffers are assigned back to
``previous`` and ``current`` for the next frame.

INPUT
-----
Mouse movement
    Creates a strong ripple at the current mouse position.

Random water drops
    Periodically generate additional ripple disturbances at random
    screen coordinates.

ESC
    Terminates the demonstration.

AUDIO
-----
Three water-drop sound effects are loaded from the Assets directory.
A random sound is selected whenever a random ripple event occurs.
The playback volume is randomized to provide variation between drops.

BLOOM / ADDITIVE BLENDING
-------------------------
The final ripple surface is rendered with ``pygame.BLEND_RGB_ADD``.

This additive blending increases the RGB intensity of the affected pixels,
producing a bright, luminous appearance around the ripple pattern.

An optional ``shader_bloom_fast1`` call is included in the source as a
commented-out experimental stage. It can be enabled to apply an additional
brightness/bloom processing step before the final additive blend.

PERFORMANCE
-----------
Frequently accessed pygame functions are cached in local variables to reduce
repeated attribute lookups inside the main rendering loop.

The ripple buffers are allocated as C-contiguous NumPy ``float32`` arrays,
which provides an appropriate memory layout for numerical image processing.

DISPLAY
-------
Resolution: 800 x 600 pixels
Display mode: pygame.SCALED
Pixel depth: 24-bit

REQUIREMENTS
------------
- Python
- pygame
- numpy
- PygameShader
- background2.jpg
- ES_WaterDrip1.wav
- ES_WaterDrip2.wav
- ES_WaterDrip3.wav

ASSET LOCATION
--------------
The image and sound files are expected to be located in the ``../Assets``
directory relative to the script.

PURPOSE
-------
This program is intended as a demonstration of the PygameShader ripple
simulation and additive image blending. It demonstrates how a numerical
wave simulation can be combined with mouse interaction, procedural events,
sound effects and real-time pygame rendering.
"""

# Import pygame surfarray functions used to convert between pygame surfaces
# and NumPy arrays.
from pygame.surfarray import (
    make_surface,
    pixels3d,
    array3d
)

# Import pygame transformation functions.
from pygame.transform import (
    smoothscale,
    scale2x
)

# Import pygame's buffer-based image constructor.
from pygame.image import frombuffer

# Import the PygameShader ripple simulation.
from PygameShader.shader import ripple

# Import optimized random integer and floating-point helpers.
from PygameShader.misc import (
    _randi,
    _randf
)

# NumPy is required for the floating-point ripple buffers and image arrays.
try:
    import numpy
    from numpy import uint8
except ImportError:
    raise ImportError(
        "\n library is missing on your system."
        "\nTry: \n   C:\\pip install numpy on a window command prompt."
    )

# PYGAME IS REQUIRED.
#
# Import pygame and the pygame constants used by the demonstration.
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
        "\n library is missing on your system."
        "\nTry: \n   C:\\pip install pygame on a window command prompt."
    )

# Initialize the pygame font subsystem before creating the FPS font.
pygame.font.init()

# Font used by the optional FPS display function.
font = pygame.font.SysFont(
    "Arial",
    15
)


def show_fps(screen_, fps_, avg_) -> list:
    """
    Display the current and average frame rate.

    The current frame rate is displayed in the upper-left corner of the
    supplied pygame surface. If FPS history is available, its arithmetic
    average is also displayed.

    Parameters
    ----------
    screen_ : pygame.Surface
        Destination surface on which the FPS information is rendered.

    fps_ : float
        Current measured frame rate.

    avg_ : list[float]
        Historical FPS measurements.

    Returns
    -------
    list[float]
        Updated FPS history.

    Notes
    -----
    The function is currently not enabled in the main rendering loop, but is
    retained as an optional performance-monitoring utility.
    """

    # Format the current FPS and display the mouse interaction instruction.
    fps = f"Move your mouse - fps:{fps_:.3f}"

    # Calculate the average FPS when measurements are available.
    av = sum(avg_) / len(avg_) if len(avg_) > 0 else 0

    # Render the current FPS value.
    fps_text = font.render(
        fps,
        True,
        pygame.Color("coral")
    )

    # Draw the current FPS information onto the display.
    screen_.blit(
        fps_text,
        (10, 0)
    )

    # Display the average FPS when a valid history exists.
    if av != 0:
        av = f"avg:{av:.3f}"

        avg_text = font.render(
            av,
            True,
            pygame.Color("coral")
        )

        screen_.blit(
            avg_text,
            (250, 0)
        )

    # Discard the oldest measurements when the history becomes too large.
    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_


# --------------------------------------------------------------------------
# Display configuration.
# --------------------------------------------------------------------------

# Set the display resolution.
width = 800
height = 600

# Create a rectangle describing the complete display area.
SCREENRECT = pygame.Rect(
    0,
    0,
    width,
    height
)

# Create the display surface.
#
# pygame.SCALED allows pygame to scale the logical rendering resolution to
# the actual window size while preserving the requested logical resolution.
SCREEN = pygame.display.set_mode(
    SCREENRECT.size,
    pygame.SCALED,
    32
)

# Initialize the pygame subsystems.
pygame.init()

# Create the pygame frame-rate controller.
clock = pygame.time.Clock()

# Frame counter used by the demonstration.
FRAME = 0

# Main loop control flag.
STOP_GAME = False

# --------------------------------------------------------------------------
# Load and prepare the background texture.
# --------------------------------------------------------------------------

try:
    # Load the background image and convert it to the display pixel format.
    texture = pygame.image.load(
        "../Assets/background2.jpg"
    ).convert()
except FileNotFoundError:
    # Raise an explicit error when the required image is missing.
    raise FileNotFoundError(
        "\nImage file background2.jpg is missing from the Assets directory."
    )

# Resize the background texture to exactly match the logical display size.
texture = pygame.transform.smoothscale(
    texture,
    (width, height)
)

# --------------------------------------------------------------------------
# Allocate the ripple simulation buffers.
# --------------------------------------------------------------------------

# Allocate the previous ripple state.
#
# The array uses float32 values because the ripple simulation operates on
# floating-point wave amplitudes.
#
# The dimensions follow pygame's surfarray convention:
# width x height.
current = numpy.zeros(
    (width, height),
    dtype=numpy.float32,
    order="C"
)

# Allocate the second ripple propagation buffer.
previous = numpy.zeros(
    (width, height),
    dtype=numpy.float32,
    order="C"
)

# Convert the background texture into a NumPy RGB array.
#
# This array is supplied to the ripple shader as the source image.
back_array = array3d(
    texture
)

# --------------------------------------------------------------------------
# Performance optimizations.
# --------------------------------------------------------------------------

# Cache pygame's FPS retrieval function locally.
cget_fps = clock.get_fps

# Cache frequently used event and keyboard functions locally.
#
# Local references avoid repeated attribute lookups inside the main loop.
event_get = pygame.event.get
get_key = pygame.key.get_pressed
get_pos = pygame.mouse.get_pos

# Cache the display flip function.
flip = pygame.display.flip

# FPS history used by the optional show_fps() function.
avg = []

# Enable the main demonstration loop.
STOP_GAME = True

# --------------------------------------------------------------------------
# Load water-drop sound effects.
# --------------------------------------------------------------------------

try:
    # Load the first water-drop sound.
    WaterDrop1 = pygame.mixer.Sound(
        "../Assets/ES_WaterDrip1.wav"
    )
except FileNotFoundError:
    raise FileNotFoundError(
        "\nSound file ES_WaterDrip1.wav is missing from the Assets directory."
    )

try:
    # Load the second water-drop sound.
    WaterDrop2 = pygame.mixer.Sound(
        "../Assets/ES_WaterDrip2.wav"
    )
except FileNotFoundError:
    raise FileNotFoundError(
        "\nSound file ES_WaterDrip2.wav is missing from the Assets directory."
    )

try:
    # Load the third water-drop sound.
    WaterDrop3 = pygame.mixer.Sound(
        "../Assets/ES_WaterDrip3.wav"
    )
except FileNotFoundError:
    raise FileNotFoundError(
        "\nSound file ES_WaterDrip3.wav is missing from the Assets directory."
    )

# Store all water-drop sounds in a single collection so that one can be
# selected randomly when a drop event occurs.
WaterDrops = [
    WaterDrop1,
    WaterDrop2,
    WaterDrop3
]

# --------------------------------------------------------------------------
# Initialize mouse and ripple parameters.
# --------------------------------------------------------------------------

# Store the current mouse position as a floating-point pygame vector.
mouse_pos = pygame.math.Vector2()

mouse_pos.x = 0
mouse_pos.y = 0

# Strong ripple amplitude used for mouse-generated disturbances.
p_2_14 = 10000

# Minimum amplitude used for randomly generated water drops.
p_2_10 = 1000

# Maximum amplitude used for randomly generated water drops.
p_2_15 = 2000

# Allocate the temporary surface used to convert the processed NumPy
# image array back into a pygame surface.
surf = pygame.Surface(
    (width, height)
).convert()

# --------------------------------------------------------------------------
# Main rendering loop.
# --------------------------------------------------------------------------

while STOP_GAME:

    # Restore the original background texture before calculating and
    # displaying the next ripple frame.
    SCREEN.blit(
        texture,
        (0, 0)
    )

    # Update the window caption with the current CPU-side FPS value.
    pygame.display.set_caption(
        "DEMO ripple effect CPU : FPS %s "
        % round(cget_fps(), 2)
    )

    # Retrieve the current keyboard state.
    keys = get_key()

    # Process all pending pygame events.
    for event in event_get():

        # Exit the demonstration when Escape is pressed.
        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

        # Create a strong ripple whenever the mouse moves.
        if event.type == pygame.MOUSEMOTION:

            # Retrieve the current mouse coordinates.
            mouse_pos = pygame.math.Vector2(
                get_pos()
            )

            # Inject a strong disturbance into the previous ripple buffer.
            #
            # max() prevents negative indices when the mouse is located
            # near the top or left edge of the display.
            previous[
                max(int(mouse_pos.x), 0),
                max(int(mouse_pos.y), 0)
            ] = p_2_14

    # Randomly generate an additional water-drop event.
    #
    # _randi(0, 1000) > 980 gives a low probability event on each frame.
    if _randi(0, 1000) > 980:

        # Select one of the available water-drop sounds randomly.
        drip_sound = WaterDrops[
            _randi(0, 2)
        ]

        # Randomize the sound volume to make each drop less uniform.
        drip_sound.set_volume(
            _randf(0.1, 0.8)
        )

        # Play the selected water-drop sound.
        drip_sound.play()

        # Inject a random ripple disturbance into the simulation.
        previous[
            _randi(0, width - 2),
            _randi(0, height - 2)
        ] = _randi(
            p_2_10,
            p_2_15
        )

    # Advance the ripple simulation by one iteration.
    #
    # ``previous`` and ``current`` are exchanged/updated by the shader and
    # the returned arrays become the buffers used by the next iteration.
    previous, current = ripple(
        width,
        height,
        previous,
        current,
        back_array,
        dispersion=0.008
    )

    # Convert the processed NumPy RGB array into the temporary pygame surface.
    pygame.surfarray.array_to_surface(
        surf,
        back_array
    )

    # ----------------------------------------------------------------------
    # Optional bloom processing.
    # ----------------------------------------------------------------------
    #
    # The following shader call can be enabled to increase the brightness
    # and luminance of the ripple before the additive blend.
    #
    # shader_bloom_fast1(
    #     surf,
    #     smooth_=4,
    #     threshold_=0,
    #     flag=pygame.BLEND_RGB_ADD,
    #     saturation_=False
    # )

    # Additively blend the ripple surface onto the display.
    #
    # BLEND_RGB_ADD increases the RGB components of the destination pixels,
    # producing the bright luminous appearance associated with the effect.
    SCREEN.blit(
        surf,
        (0, 0),
        special_flags=pygame.BLEND_RGB_ADD
    )

    # Update the frame-rate controller.
    clock.tick()

    # Retrieve the current measured FPS.
    t = clock.get_fps()

    # Optional FPS history and display.
    #
    # Uncomment these lines to enable the show_fps() overlay.
    #
    # avg.append(t)
    # avg = show_fps(
    #     SCREEN,
    #     t,
    #     avg
    # )

    # Increment the frame counter.
    FRAME += 1

    # Present the completed frame.
    flip()

    # Update the window caption with the current FPS and resolution.
    pygame.display.set_caption(
        "Test ripple effect %s fps (%sx%s)"
        % (
            round(t, 2),
            width,
            height
        )
    )

# --------------------------------------------------------------------------
# Shutdown.
# --------------------------------------------------------------------------

# Properly terminate pygame after leaving the main loop.
pygame.quit()

