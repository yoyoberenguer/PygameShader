"""
PygameShader GPU RIPPLE DEMO
============================

This demo demonstrates a real-time water-ripple effect implemented with
PygameShader and executed on an NVIDIA GPU through CuPy and CUDA.

The Pygame window, mouse input, keyboard input, audio playback, and final
display are handled by Pygame. The computationally intensive ripple simulation
is performed on the GPU.

The main purpose of this demo is to show how a Pygame image can be transferred
to GPU memory, processed by a CUDA-based ripple simulation, and then converted
back into a Pygame Surface for display.

HOW THE RIPPLE SIMULATION WORKS
-------------------------------

The ripple effect is based on a two-dimensional height-field simulation.

Two floating-point GPU arrays are used to represent the state of the simulated
water surface:

    current
    previous

Each element of these arrays represents the ripple state at one pixel position.

When a disturbance is introduced, a value is written into ``previous`` at the
location of the disturbance. Mouse movement therefore creates an initial
"wave" in the simulated water surface.

For example:

    previous[x, y] = 2 ** intensity

creates a strong disturbance at the mouse position.

The CUDA ripple kernel then processes the height field repeatedly. During each
iteration, the kernel calculates the next state of the water surface from the
existing state and uses the resulting surface displacement to distort the
source image.

The simulation therefore consists of two distinct but connected operations:

    1. Calculate the new water height/displacement.
    2. Use that displacement to sample the source texture at a shifted
       position.

The displaced texture produces the visual appearance of light being refracted
through moving water.

DOUBLE-BUFFERED GPU SIMULATION
------------------------------

The ripple simulation uses two GPU buffers:

    previous
    current

One buffer represents the previous simulation state while the other receives
the newly calculated state.

After each call to ``ripple_effect_gpu()``, the buffers are returned in swapped
form:

    previous, current = ripple_effect_gpu(...)

This means that the newly calculated state becomes the input state for the
next simulation step without requiring a complete copy of the GPU arrays.

This technique is commonly called double buffering or ping-pong buffering.

It is particularly useful for GPU simulations because the kernel can read from
one buffer while writing the next state into another buffer.

MULTIPLE SIMULATION STEPS PER FRAME
-----------------------------------

The demo performs several ripple iterations for every displayed frame:

    for i in range(ripple_speed):

        previous, current = ripple_effect_gpu(...)

``ripple_speed`` therefore controls how many simulation steps are performed
before the resulting image is displayed.

Increasing this value advances the simulated water surface more rapidly for
each rendered frame.

GPU IMAGE PROCESSING
--------------------

The original Pygame texture is converted into a CuPy array:

    texture_array

This array contains the RGB source image used by the CUDA ripple kernel.

The destination image is represented by:

    back_array

``back_array`` is also stored in GPU memory.

The CUDA ripple processing therefore follows this general path:

    Pygame Surface
          |
          v
    pygame.surfarray.array3d()
          |
          v
    NumPy array
          |
          v
    CuPy GPU array
          |
          v
    CUDA ripple kernel
          |
          v
    GPU RGB output
          |
          v
    back_array

The ripple kernel modifies the image according to the simulated water
displacement and writes the resulting RGB pixels into ``back_array``.

GPU TO PYGAME CONVERSION
------------------------

After the GPU processing has completed, the resulting CuPy array is converted
back into a Pygame Surface.

The GPU array is transposed before creating the Surface because the array
layout used by the Pygame surfarray interface differs from the conventional
image representation expected by ``pygame.image.frombuffer()``.

The conversion is:

    back_array
        |
        v
    transpose(1, 0, 2)
        |
        v
    tobytes()
        |
        v
    pygame.image.frombuffer()
        |
        v
    Pygame Surface
        |
        v
    SCREEN.blit()

The resulting Surface is then copied to the display.

CUDA GRID AND BLOCK CONFIGURATION
---------------------------------

The CUDA execution configuration is selected using:

    grid_block(width, height)

This determines the CUDA grid and block dimensions used by
``ripple_effect_gpu()``.

The selected configuration is also displayed using:

    grid_and_block_info(width, height)

The GPU kernel processes the image in parallel, with CUDA threads responsible
for individual portions of the simulation/image.

Because the ripple simulation operates over a two-dimensional image,
the CUDA grid and block configuration is also two-dimensional.

MOUSE RIPPLE GENERATION
-----------------------

Mouse movement is monitored through Pygame's event system.

When a ``pygame.MOUSEMOTION`` event is received, the current mouse position is
converted into a two-dimensional vector.

The corresponding location in the ``previous`` GPU height map is then given a
large value:

    previous[x, y] = 2 ** intensity

This creates an energy impulse in the water simulation.

The impulse propagates outward through subsequent CUDA simulation steps,
creating the visible ripple.

AUTOMATIC WATER DROPS
---------------------

In addition to mouse-generated ripples, the demo occasionally creates an
artificial water drop.

A random value is generated:

    rnd = randint(0, 1000)

When the selected condition is satisfied, a random water-drop sound is played
and a random position in the GPU ripple buffer receives a random disturbance.

The sound effects therefore correspond to the simulated automatic drops.

The available sounds are stored in:

    WaterDrops

This allows one of several water-drop sounds to be selected when an automatic
ripple is generated.

IMAGE DATA LAYOUT
-----------------

The demo works with three-channel RGB images.

The GPU texture is created with:

    (width, height, 3)

The three channels represent:

    channel 0 -> Red
    channel 1 -> Green
    channel 2 -> Blue

The pixel data uses ``cupy.uint8``, matching the normal 8-bit RGB representation
used by Pygame.

The ripple state buffers use ``cupy.float32`` because the simulation requires
floating-point values to represent the water displacement.

Therefore, two different data representations are used:

    RGB image:
        uint8

    Ripple height/state:
        float32

This separates the image representation from the numerical representation
required by the simulation.

FRAME PROCESSING PIPELINE
--------------------------

Each frame follows this general sequence:

    1. Update the window title with the current FPS.

    2. Process Pygame events.

    3. Check the keyboard state.

    4. Detect mouse movement.

    5. Inject mouse-generated ripple energy into ``previous``.

    6. Occasionally generate an automatic water drop.

    7. Play the corresponding water-drop sound.

    8. Inject the automatic ripple into ``previous``.

    9. Execute several GPU ripple simulation iterations.

   10. Generate the distorted RGB image in ``back_array``.

   11. Transpose the GPU image into the layout expected by Pygame.

   12. Create a Pygame Surface from the RGB byte buffer.

   13. Draw the Surface onto ``SCREEN``.

   14. Measure the FPS.

   15. Update the running FPS history.

   16. Draw the FPS information.

   17. Present the completed frame using ``pygame.display.flip()``.

The complete processing path can therefore be represented as:

    Mouse input
        |
        v
    Ripple disturbance
        |
        v
    previous GPU height map
        |
        v
    CUDA ripple simulation
        |
        +------------------+
        |                  |
        v                  |
    current GPU state      |
        |                  |
        +------ swap ------+
        |
        v
    Texture distortion
        |
        v
    back_array (GPU RGB)
        |
        v
    NumPy/Python byte buffer
        |
        v
    Pygame Surface
        |
        v
    Screen

GPU MEMORY USAGE
----------------

The main GPU allocations are:

    current
        Floating-point ripple state buffer.

    previous
        Second floating-point ripple state buffer.

    texture_array
        Source RGB texture stored on the GPU.

    back_array
        GPU RGB destination image.

    array
        Temporary RGB GPU array initialized for the GPU processing pipeline.

Keeping the image and simulation buffers on the GPU avoids repeatedly moving
the image between CPU and GPU memory during the ripple calculations.

Only the final image is converted back into a byte representation when it is
time to display the result through Pygame.

FPS MONITORING
--------------

The demo displays both the instantaneous FPS and a running average.

The current FPS is obtained from Pygame's clock:

    clock.get_fps()

The values are stored in ``avg``.

``show_fps()`` calculates the average from these measurements and displays the
result in the upper-left corner of the screen.

Only the most recent 200 values are retained so that the history does not grow
indefinitely.

DISPLAY CONFIGURATION
---------------------

The demo uses a 1280 x 1024 logical rendering resolution.

The display is created using:

    pygame.FULLSCREEN
    pygame.DOUBLEBUF
    pygame.SCALED

Double buffering allows Pygame to prepare the next frame while the previous
frame is being displayed.

The SCALED flag allows Pygame to scale the logical rendering resolution to the
actual display resolution when required.

ASSETS
------

The following files must be available in the ``Assets`` directory:

    background2.jpg
    ES_WaterDrip1.wav
    ES_WaterDrip2.wav
    ES_WaterDrip3.wav

``background2.jpg`` is used as the source texture for the ripple effect.

The three WAV files provide audio feedback for automatically generated water
drops.

CONTROLS
--------

Mouse movement
    Creates a ripple at the current mouse position.

ESC
    Exits the demo.

IMPORTANT PARAMETERS
--------------------

``width`` and ``height``
    Define the simulation and rendering resolution.

``ripple_speed``
    Controls the number of GPU ripple iterations performed for each displayed
    frame.

``dispersion``
    Controls the propagation characteristics of the simulated ripple.

``visual_distorsion``
    Controls how strongly the simulated water displacement distorts the source
    image.

``intensity``
    Controls the initial strength of mouse-generated ripple disturbances.

CUDA-capable NVIDIA GPU
-----------------------

The demo requires an NVIDIA GPU supported by CUDA and a compatible CuPy
installation.

CuPy provides the GPU arrays, while PygameShader provides the CUDA-based
ripple implementation and CUDA execution configuration.

The computationally intensive part of the effect therefore executes in
parallel on the GPU rather than performing the ripple calculations pixel by
pixel in Python.

Cleanup
-------

When the main loop exits, ``pygame.quit()`` releases the Pygame resources
allocated by the demo.
"""

from random import randint, uniform, randrange


# NumPy is required by PygameShader and is used for typed image data.
try:
    import numpy
    from numpy import uint8
except ImportError:
    raise ImportError(
        "\n<numpy> library is missing on your system."
        "\nTry:"
        "\n   C:\\pip install numpy on a window command prompt."
    )


# Pygame provides the display, Surface objects, event handling, mouse input,
# keyboard input, image loading, timing, and audio playback.
try:
    import pygame
    from pygame import Surface, RLEACCEL, QUIT, K_SPACE, BLEND_RGB_ADD
except ImportError:
    raise ImportError(
        "\n<Pygame> library is missing on your system."
        "\nTry:"
        "\n   C:\\pip install pygame on a window command prompt."
    )


# CuPy provides GPU-resident NumPy-compatible arrays and CUDA integration.
# The ripple simulation stores both its state buffers and RGB image buffers
# directly in GPU memory.
try:
    import cupy
except ImportError:
    raise ImportError(
        "\n<Cupy> library is missing on your system."
        "\nTry:"
        "\n   C:\\pip install cupy on a window command prompt."
    )


# Import the GPU ripple implementation and CUDA configuration helpers from
# PygameShader.
#
# ``grid_block()`` determines a suitable CUDA grid/block configuration.
# ``ripple_effect_gpu()`` performs the actual GPU ripple simulation.
# ``get_gpu_info()`` reports information about the CUDA device.
# ``grid_and_block_info()`` displays the selected CUDA execution dimensions.
try:
    import PygameShader
    from PygameShader.shader_gpu import (
        grid_block,
        ripple_effect_gpu,
        get_gpu_info,
        grid_and_block_info
    )
except ImportError:
    raise ImportError(
        "\n<PygameShader> library is missing on your system."
        "\nTry:"
        "\n   C:\\pip install PygameShader on a window command prompt."
    )

# Import the CPU emboss operation from PygameShader.
from PygameShader.shader import emboss_inplace

# Initialize the Pygame font subsystem used by the FPS overlay.
pygame.font.init()

# Create the font used to display the FPS information.
font = pygame.font.SysFont("Arial", 15)


def show_fps(screen_, fps_, avg_) -> list:
    """
    Display the current FPS and running average in the upper-left corner.

    The current FPS value is rendered immediately. The average is calculated
    from the FPS values stored in ``avg_``.

    The history is limited to the most recent 200 values so that the list does
    not grow indefinitely during a long-running demo.

    Parameters
    ----------
    screen_ : pygame.Surface
        Surface on which the FPS information is rendered.

    fps_ : float
        Current FPS reported by Pygame.

    avg_ : list
        Previously recorded FPS values.

    Returns
    -------
    list
        Updated FPS history containing at most 200 values.
    """

    # Format the instantaneous FPS value displayed at the top-left.
    fps = str(f"Move your mouse - fps:{fps_:.3f}")

    # Calculate the average FPS from the stored measurements.
    # When the list is empty, use zero instead of dividing by zero.
    av = sum(avg_) / len(avg_) if len(avg_) > 0 else 0

    # Render the current FPS value.
    fps_text = font.render(fps, True, pygame.Color("coral"))

    # Draw the current FPS value in the upper-left corner.
    screen_.blit(fps_text, (10, 0))

    # Display the average only after at least one measurement is available.
    if av != 0:

        # Convert the average to the formatted text displayed on screen.
        av = str(f"avg:{av:.3f}")

        # Render the average FPS value.
        avg_text = font.render(av, True, pygame.Color("coral"))

        # Draw the average FPS beside the instantaneous FPS.
        screen_.blit(avg_text, (200, 0))

    # Keep only the most recent 200 measurements.
    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_


# Query and display information about the CUDA device used by CuPy and
# PygameShader.
get_gpu_info()


# ---------------------------------------------------------------------------
# Display configuration
# ---------------------------------------------------------------------------

# Logical resolution used by both the display and GPU ripple simulation.
width = 1280
height = 1024

# Rectangle describing the complete display area.
SCREENRECT = pygame.Rect(0, 0, width, height)

# Create a fullscreen, double-buffered, hardware-scaled Pygame display.
SCREEN = pygame.display.set_mode(
    SCREENRECT.size,
    pygame.FULLSCREEN | pygame.DOUBLEBUF | pygame.SCALED,
    32
)


# ---------------------------------------------------------------------------
# Load the source texture used by the ripple effect
# ---------------------------------------------------------------------------

try:

    # Load the source image and convert it to the display pixel format.
    texture = pygame.image.load("../Assets/background2.jpg").convert()

except FileNotFoundError:

    # Report a specific error when the required source texture is unavailable.
    raise FileNotFoundError(
        "\nImage file background2.jpg is missing from the Assets directory."
    )

# Resize the source texture to exactly match the GPU simulation dimensions.
texture = pygame.transform.smoothscale(texture, (width, height))

# Configure the surface for efficient Pygame rendering.
texture.set_colorkey((0, 0, 0, 0), pygame.RLEACCEL)

# Disable per-surface alpha because the ripple texture is an RGB image.
texture.set_alpha(None)


# Load a second copy of the background.
#
# This surface provides the pixel storage that will be exposed to the GPU and
# used as the destination of the generated ripple image.
try:

    # Load the background image and convert it to the display pixel format.
    BACKGROUND = pygame.image.load("../Assets/background2.jpg").convert()

except FileNotFoundError:

    # Report a specific error when the required background texture is missing.
    raise FileNotFoundError(
        "\nImage file background2.jpg is missing from the Assets directory."
    )

# Match the background dimensions to the GPU simulation dimensions.
BACKGROUND = pygame.transform.smoothscale(BACKGROUND, (width, height))

# Configure the background surface for efficient access.
BACKGROUND.set_colorkey((0, 0, 0, 0), pygame.RLEACCEL)


# Initialize the remaining Pygame subsystems.
pygame.init()

# Create the Pygame clock used for frame timing and FPS measurements.
clock = pygame.time.Clock()

# Frame counter.
FRAME = 0

# Main loop control flag.
STOP_GAME = False


# ---------------------------------------------------------------------------
# GPU buffers
# ---------------------------------------------------------------------------

# Ripple simulation buffers.
#
# ``current`` and ``previous`` form the two buffers used by the ripple
# simulation. Both are stored directly in GPU memory.
#
# Each element represents the simulated water state at a particular image
# coordinate.
#
# float32 is used because the ripple simulation works with floating-point
# displacement/state values.
current = cupy.empty((width, height), dtype=cupy.float32, order='C')
previous = cupy.empty((width, height), dtype=cupy.float32, order='C')


# Convert the Pygame texture into a contiguous CuPy GPU array.
#
# ``pygame.surfarray.array3d()`` extracts the RGB pixels from the Pygame
# Surface. ``cupy.asarray()`` transfers the resulting data into GPU memory.
# ``cupy.ascontiguousarray()`` ensures the resulting GPU array has contiguous
# memory suitable for CUDA processing.
texture_array = \
    cupy.ascontiguousarray(
        cupy.asarray(
            pygame.surfarray.array3d(texture),
            dtype=cupy.uint8
        )
    )


# Create a contiguous GPU array backed by the RGB pixels of the Pygame
# background.
#
# ``pixels3d()`` exposes the Pygame Surface pixel data. The resulting data is
# converted into a CuPy array and made contiguous for GPU processing.
#
# ``back_array`` is the destination RGB image generated by the ripple kernel.
back_array = \
    cupy.ascontiguousarray(
        cupy.asarray(pygame.surfarray.pixels3d(BACKGROUND),
            dtype=cupy.uint8
            )
    )


# ---------------------------------------------------------------------------
# Local references to frequently called functions
# ---------------------------------------------------------------------------
#
# These local references avoid repeatedly resolving attributes through the
# Pygame modules inside the main rendering loop.

# Retrieve the current FPS.
cget_fps = clock.get_fps

# Process pending Pygame events without retrieving them.
event_pump = pygame.event.pump

# Retrieve the pending Pygame events.
event_get = pygame.event.get

# Retrieve the current keyboard state.
get_key = pygame.key.get_pressed

# Retrieve the current mouse position.
get_pos = pygame.mouse.get_pos

# Present the completed display frame.
flip = pygame.display.flip


# Temporary RGB GPU array.
#
# This array is initialized for use by the GPU processing pipeline.
array = cupy.full(
    (width, height, 3),
    0,
    dtype=cupy.uint8,
    order='C'
)


# Determine the CUDA grid and block dimensions used by the ripple kernel.
#
# The selected dimensions determine how CUDA threads are distributed across
# the two-dimensional image.
grid, block = grid_block(width, height)

# Display the selected CUDA block/grid configuration.
grid_and_block_info(width, height)

# FPS history used by ``show_fps()``.
avg = []

# Enable the main demo loop.
STOP_GAME = True


# ---------------------------------------------------------------------------
# Load water-drop sound effects
# ---------------------------------------------------------------------------

try:

    # Load the first water-drop sound.
    WaterDrop1 = pygame.mixer.Sound("../Assets/ES_WaterDrip1.wav")

except FileNotFoundError:

    # Report the missing sound asset.
    raise FileNotFoundError(
        "\nSound file ES_WaterDrip1.wav is missing from the Assets directory."
    )

try:

    # Load the second water-drop sound.
    WaterDrop2 = pygame.mixer.Sound("../Assets/ES_WaterDrip2.wav")

except FileNotFoundError:

    # Report the missing sound asset.
    raise FileNotFoundError(
        "\nSound file ES_WaterDrip2.wav is missing from the Assets directory."
    )

try:

    # Load the third water-drop sound.
    WaterDrop3 = pygame.mixer.Sound("../Assets/ES_WaterDrip3.wav")

except FileNotFoundError:

    # Report the missing sound asset.
    raise FileNotFoundError(
        "\nSound file ES_WaterDrip3.wav is missing from the Assets directory."
    )


# Store the available water-drop sounds in a list.
#
# An element is selected randomly whenever an automatic water drop is
# generated.
WaterDrops = [WaterDrop1, WaterDrop2, WaterDrop3]


# Initialize the mouse position used to inject ripples into the simulation.
mouse_pos = pygame.math.Vector2()

# Set the initial horizontal mouse coordinate.
mouse_pos.x = 0

# Set the initial vertical mouse coordinate.
mouse_pos.y = 0.9


# Number of GPU ripple iterations performed for each rendered frame.
ripple_speed = 6

# Controls the dispersion behaviour of the simulated ripple.
dispersion = 1/512

# Controls the amount of visual texture displacement produced by the ripple.
visual_distorsion = 1/128

# Controls the strength of the ripple disturbance generated by mouse movement.
intensity = 10


# ---------------------------------------------------------------------------
# Main simulation and rendering loop
# ---------------------------------------------------------------------------

while STOP_GAME:

    # Update the window title with the current instantaneous FPS.
    pygame.display.set_caption(
        "DEMO ripple effect GPU : FPS %s " % round(cget_fps(), 2)
    )

    # Process pending Pygame events.
    event_pump()

    # Cache the current keyboard state for this frame.
    keys = get_key()

    # Process all pending events.
    for event in event_get():

        # ESC terminates the demo.
        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

        # Mouse movement creates a ripple at the cursor position.
        if event.type == pygame.MOUSEMOTION:

            # Read the current mouse position.
            mouse_pos = pygame.math.Vector2(get_pos())

            # Inject energy into the previous ripple buffer.
            #
            # The mouse coordinates identify the location of the disturbance.
            # The assigned value represents the initial ripple energy.
            previous[
                int(mouse_pos.x % width),
                int(mouse_pos.y % height)
            ] = 2 ** intensity

    # Generate a random value used to occasionally create an automatic
    # water-drop event.
    rnd = randint(0, 1000)

    # Generate an automatic drop for a small fraction of frames.
    if rnd > 990:

        # Select one of the available water-drop sounds.
        drip_sound = WaterDrops[randrange(0, 2)]

        # Randomize the volume of the generated drop.
        drip_sound.set_volume(uniform(0.1, 0.8))

        # Play the selected sound.
        drip_sound.play()

        # Inject a random ripple at a random location.
        #
        # The random amplitude makes each artificial drop slightly different.
        previous[
            randint(0, width - 2),
            randint(0, height - 2)
        ] = randint(2 ** (intensity - 2), 2 ** (intensity + 2))

    # -----------------------------------------------------------------------
    # GPU ripple processing
    # -----------------------------------------------------------------------

    # Run several iterations of the GPU ripple simulation.
    #
    # Each iteration advances the simulated water state. The returned buffers
    # are swapped so that the newly calculated state becomes the input state
    # for the following iteration.
    for i in range(ripple_speed):

        previous, current = ripple_effect_gpu(
            grid,
            block,
            width,
            height,
            current,
            previous,
            texture_array,
            back_array,
            dispersion,
            visual_distorsion
        )

    # -----------------------------------------------------------------------
    # GPU -> Pygame display conversion
    # -----------------------------------------------------------------------

    # ``back_array`` contains the RGB image generated by the CUDA ripple
    # processing.
    #
    # Its first two dimensions are transposed relative to the conventional
    # Pygame Surface representation.
    #
    # Transpose the image before converting it into a Pygame Surface.
    surf = pygame.image.frombuffer(
        back_array.transpose(1, 0, 2).tobytes(),
        (width, height),
        "RGB"
    )

    # Draw the generated ripple image onto the display surface.
    SCREEN.blit(surf, (0, 0), special_flags=0)

    # -----------------------------------------------------------------------
    # Frame timing and FPS statistics
    # -----------------------------------------------------------------------

    # Update the Pygame clock.
    #
    # With no maximum FPS value supplied, this call updates the timing
    # information without explicitly limiting the frame rate.
    clock.tick()

    # Read the FPS measured by Pygame.
    t = clock.get_fps()

    # Add the current value to the FPS history.
    avg.append(t)

    # Draw the FPS information and trim the history if necessary.
    avg = show_fps(SCREEN, t, avg)

    # Increment the frame counter.
    FRAME += 1

    # Optional video capture.
    #
    # capture_video(SCREEN, width, height, compression_=False)

    # Present the completed frame.
    flip()


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

# Release Pygame resources when the main loop exits.
pygame.quit()


# Optional video encoding:
#
# write_video(
#     SCREEN,
#     SCREEN.get_rect(),
#     fast_=False,
#     fps_=120
# )
#
# from PygameShader.combine import montage
# montage("sound_recording.wav", "Video.avi")

