"""
PygameShader FIRE DEMO
======================

Description:
    Demonstrates the PygameShader fire_effect() function by rendering an
    animated fire over a background image using additive RGB blending.

    The fire is generated at reduced resolution and enhanced with several
    visual effects to produce a smooth, luminous flame.

Visual effects:
    - Custom heatmap palette for mapping fire intensity to RGB colors.
    - Reduced-resolution fire simulation for improved performance.
    - Randomized fire intensity and propagation factor.
    - Brightness adjustment with slight frame-to-frame variation.
    - Fast bloom shader for the bright parts of the flame.
    - Blur to soften the fire texture.
    - Smooth upscaling to the original display dimensions.
    - Additive RGB blending to combine the fire with the background.

Performance monitoring:
    - Displays the current FPS in the upper-left corner.
    - Calculates the average FPS from a rolling history of up to 200 samples.
    - Updates the window caption with the current FPS and display dimensions.

Audio:
    - Plays ../Assets/firepit.ogg continuously.
    - Configures the mixer for 48 kHz, signed 32-bit stereo audio.

Controls:
    ESCAPE:
        Exit the demo.

Requirements:
    - PygameShader
    - NumPy
    - Pygame

Required assets:
    ../Assets/img.jpg
        Background image.

    ../Assets/firepit.ogg
        Fire sound effect.

Rendering configuration:
    Display dimensions: 800 x 600 pixels.
    Fire reduction factor: 3.
    Temporary fire surface: 150 x 112 pixels.
    Output blending: BLEND_RGB_ADD.

The fire_effect() function performs the fire simulation and post-processing.
This script handles initialization, resource management, audio playback,
display updates, performance monitoring, and the main rendering loop.
"""

from random import uniform, randint

# Optional GPU utilities reserved for experimentation.
# They are not used in this CPU-based demo.
# from PygameShader.shader_gpu import grid_block, grid_and_block_info, wave_gpu

# Import the custom heatmap generator, RGB packing utility, and fire effect.
# Report a clear dependency error if PygameShader is unavailable.
try:
    from PygameShader.shader import custom_map
    from PygameShader.misc import rgb_to_int
    from PygameShader.Fire import fire_effect
except ImportError:
    raise ImportError(
        "\n<PygameShader> library is missing on your system."
        "\nTry: \n   C:\\pip install PygameShader on a Windows command prompt."
    )

# NumPy is used to allocate the fire intensity array and construct the palette.
# uint8 represents an individual RGB channel using an unsigned 8-bit value.
try:
    import numpy
    from numpy import uint8
except ImportError:
    raise ImportError(
        "\n<numpy> library is missing on your system."
        "\nTry: \n   C:\\pip install numpy on a Windows command prompt."
    )

# Pygame provides the display, surfaces, audio, keyboard input, and timing.
# Some imported names are retained for other demo variations.
try:
    import pygame
    from pygame import Surface, RLEACCEL, QUIT, K_SPACE, BLEND_RGB_MAX

    from pygame.transform import scale
except ImportError:
    raise ImportError(
        "\n<Pygame> library is missing on your system."
        "\nTry: \n   C:\\pip install pygame on a Windows command prompt."
    )

try:
    from PygameShader.Fire import cloud_effect
    from PygameShader.misc import create_line_gradient_rgb, rgb_to_int
except ImportError:
    raise ImportError(
        "\n<PygameShader> library is missing on your system."
        "\nTry: \n   C:\\pip install PygameShader on a Windows command prompt."
    )

# Initialize Pygame before creating the display and font resources.
pygame.init()

# Create the font used to display the current and average frame rates.
pygame.font.init()
font = pygame.font.SysFont("Arial", 15)


def show_fps(screen_, fps_, avg_) -> list:
    """
    Display the current FPS and the average FPS over recent frames.

    Args:
        screen_:
            Pygame surface on which the performance information is drawn.

        fps_:
            Current FPS estimate from pygame.time.Clock.get_fps().

        avg_:
            List containing previously recorded FPS samples.

    Returns:
        list:
            The updated FPS history, retaining at most 200 samples.
    """
    # Format the current FPS value to three decimal places.
    fps = str(f"CPU fps:{fps_:.3f}")

    # Calculate the arithmetic mean of the recorded FPS samples.
    # Return zero when the history is empty.
    av = sum(avg_) / len(avg_) if len(avg_) > 0 else 0

    # Render and display the current FPS in coral-colored text.
    fps_text = font.render(fps, True, pygame.Color("coral"))
    screen_.blit(fps_text, (10, 0))

    # Display the average FPS when a non-zero average is available.
    if av != 0:
        av = str(f"avg:{av:.3f}")
        avg_text = font.render(av, True, pygame.Color("coral"))
        screen_.blit(avg_text, (120, 0))

    # Retain only the most recent 200 FPS samples to limit memory usage.
    if len(avg_) > 200:
        avg_ = avg_[-200:]

    return avg_


# ---------------------------------------------------------------------------
# DISPLAY CONFIGURATION
# ---------------------------------------------------------------------------

# Set the logical display dimensions in pixels.
WIDTH = 800
HEIGHT = 600

# Create a full-screen display using Pygame's logical-resolution scaling.
# pygame.SCALED scales the 800 x 600 render to the display dimensions.
SCREEN = pygame.display.set_mode(
    (WIDTH, HEIGHT),
    pygame.FULLSCREEN | pygame.SCALED,
    32
)

# Load the background image from the Assets directory.
# convert(24) creates a 24-bit surface without an alpha channel.
try:
    BACKGROUND = pygame.image.load("../Assets/img.jpg").convert(24)
except FileNotFoundError:
    raise FileNotFoundError(
        "\nImage file img.jpg is missing from the Assets directory."
    )

# Resize the background to match the logical display dimensions.
# Smooth scaling reduces visible aliasing introduced by resizing.
BACKGROUND = pygame.transform.smoothscale(
    BACKGROUND,
    (WIDTH, HEIGHT)
)

# Keep a separate copy of the prepared background for potential reuse.
# The current rendering loop draws BACKGROUND directly.
BACKGROUND_COPY = BACKGROUND.copy()

# Set the initial display caption.
pygame.display.set_caption("demo fire effect")

# Initialize the frame counter, frame timing clock, and main-loop flag.
FRAME = 0
CLOCK = pygame.time.Clock()
GAME = True




CLOUD_ARRAY = numpy.zeros(
    (HEIGHT, WIDTH),
    dtype=numpy.float32,
)


# ---------------------------------------------------------------------------
# Build the RGB heatmap used to colourize the cloud effect.
# ---------------------------------------------------------------------------

heatmap_rescale = numpy.zeros(
    256 * 2 * 3,
    dtype=numpy.uint32,
    )

arr1 = create_line_gradient_rgb(
    255,
    (0, 0, 0),
    (150, 150, 150),
)

arr2 = create_line_gradient_rgb(
    255,
    (255, 255, 255),
    (0, 0, 0),
)

arr3 = numpy.concatenate(
    (arr1, arr2),
    axis=None,
)

i = 0

for r in range(0, 1530, 3):
    heatmap_rescale[i] = rgb_to_int(
        arr3[r],
        arr3[r + 1],
        arr3[r + 2],
    )
    i += 1


def palette_array():
    """
    Generate a contiguous one-dimensional fire color palette.

    A heatmap is generated from a range of wavelength-like input values.
    Its RGB colors are resampled into 255 packed integer colors using
    rgb_to_int(). The palette is reversed to obtain the desired fire
    color progression.

    Returns:
        numpy.ndarray:
            Contiguous array of dtype numpy.uint32 containing packed
            RGB color values.
    """
    # Define the custom wavelength-to-color mapping configuration.
    # Each pair specifies a range used by custom_map().
    # The exact color mapping depends on the implementation of custom_map().
    arr = numpy.array(
        [
            0, 1,        # Violet
            0, 1,        # Blue
            0, 1,        # Green
            2, 600,      # Yellow
            601, 650,    # Orange
            651, 660     # Red
        ],
        numpy.int32
    )

    # Generate the heatmap over the input range 380 to 799.
    # Subtracting 20 shifts each value before passing it to custom_map().
    heatmap = [
        custom_map(i - 20, arr, 1.0)
        for i in range(380, 800)
    ]

    # Allocate storage for 420 RGB colors.
    # The array uses the layout (number_of_colors, RGB_channels).
    heatmap_array = numpy.zeros(
        (800 - 380, 3),
        uint8
    )

    # Allocate the final 255-entry palette.
    # Each entry stores one packed RGB color as a uint32 value.
    heatmap_rescale = numpy.zeros(
        255,
        numpy.uint32
    )

    # Copy the generated RGB channel values into the NumPy heatmap array.
    for i, t in enumerate(heatmap):
        heatmap_array[i, 0] = t[0]  # Red
        heatmap_array[i, 1] = t[1]  # Green
        heatmap_array[i, 2] = t[2]  # Blue

    # Resample the 420-color heatmap to construct 255 palette entries.
    # The calculated index selects a color from the original heatmap.
    for r in range(255):
        s = int(r * (800.0 - 380.0) / 255.0)

        # Pack the selected RGB components into a single integer color.
        heatmap_rescale[r] = rgb_to_int(
            heatmap_array[s][0],
            heatmap_array[s][1],
            heatmap_array[s][2]
        )

    # Reverse the palette to obtain the intended intensity-to-color order.
    # ascontiguousarray() ensures the result is stored contiguously in memory.
    heatmap_rescale = numpy.ascontiguousarray(
        heatmap_rescale[::-1]
    )

    return heatmap_rescale


# ---------------------------------------------------------------------------
# FIRE SIMULATION DATA
# ---------------------------------------------------------------------------

# Generate the palette used to convert fire intensities into RGB colors.
fire_palette = palette_array()

# Allocate the fire simulation array.
# Its shape is (HEIGHT, WIDTH), meaning (rows, columns).
# fire_effect() modifies this array as the flame propagates.
fire_array = numpy.zeros(
    (HEIGHT, WIDTH),
    dtype=numpy.float32
)

# Store recent FPS measurements for the on-screen performance display.
avg = []

# Initial threshold supplied to the bloom shader.
bpf = 0

# Threshold increment. Its sign is reversed at the upper and lower limits.
delta = +0.1

# Optional GPU grid inspection functions, retained for experimentation.
# grid, block = grid_block(WIDTH, HEIGHT)
# grid_and_block_info(WIDTH, HEIGHT)

# ---------------------------------------------------------------------------
# REUSABLE TEMPORARY FIRE SURFACE
# ---------------------------------------------------------------------------

# reduce_factor_=3 uses a reduced width of 150 pixels.
# Preserve the original 800:600 aspect ratio when determining the height:
#
#     reduced_width  = 150
#     reduced_height = int(150 * HEIGHT / WIDTH) = 112
#
# Reusing this surface reduces repeated temporary-surface allocation.
# convert(24) requests a 24-bit display-compatible surface.
# Create it only after the display has been initialized.
TmpSurface = pygame.Surface((150, 112)).convert(24)

# ---------------------------------------------------------------------------
# AUDIO CONFIGURATION
# ---------------------------------------------------------------------------

# Configure audio playback for 48 kHz, signed 32-bit samples, stereo.
SAMPLERATE = 48000
MODE = -32
CHANNELS = 2

# Restart the mixer to apply the desired audio configuration.
pygame.mixer.quit()
pygame.mixer.pre_init(
    SAMPLERATE,
    -MODE,
    CHANNELS,
    4095
)

# Initialize the mixer.
# Pygame 2 supports allowedchanges=0 to prevent automatic format changes.
if pygame.version.vernum < (2, 0):
    pygame.mixer.init(
        SAMPLERATE,
        -MODE,
        CHANNELS
    )
else:
    pygame.mixer.init(
        SAMPLERATE,
        -MODE,
        CHANNELS,
        allowedchanges=0
    )

# Print the requested mixer configuration for diagnostic purposes.
print("\nMixer settings :")
print("    ...frequency = %s" % SAMPLERATE)
print("    ...modes      = %s" % MODE)
print("    ...channels  = %s" % CHANNELS)
print("\n")

# Load the fire sound and play it continuously.
try:
    fire_sound = pygame.mixer.Sound("../Assets/firepit.ogg")
    fire_sound.play(-1)
except FileNotFoundError:
    raise FileNotFoundError(
        "\nSound file firepit.ogg is missing from the Assets directory."
    )

# ---------------------------------------------------------------------------
# MAIN RENDERING LOOP
# ---------------------------------------------------------------------------

value = -0.9
speed = 0.001
direction = 1

while GAME:

    # Pump pending system events and retrieve queued input events.
    pygame.event.pump()

    for event in pygame.event.get():

        # Check whether Escape is currently held.
        # Note that this check is inside the event loop, so it is only
        # evaluated when at least one event is present in the queue.
        keys = pygame.key.get_pressed()

        if keys[pygame.K_ESCAPE]:
            GAME = False
            break

    # Draw the background first so the fire can be blended over it.
    SCREEN.blit(BACKGROUND, (0, 0))

    # Generate the fire effect and return the resulting Pygame surface.
    #
    # WIDTH / HEIGHT:
    #     Original logical dimensions of the fire effect.
    #
    # factor:
    #     Fire propagation factor, varied slightly to add visual variation.
    #
    # fire_palette / fire_array:
    #     Palette for coloring fire intensities and the reusable simulation
    #     array containing the fire intensity values.
    #
    # fire_intensity_:
    #     Randomized initial fire intensity for the base of the flame.
    #
    # reduce_factor_=3:
    #     Reduces the simulation resolution to improve performance.
    #
    # bloom_ / fast_bloom_:
    #     Enable the bloom effect using the fast bloom implementation.
    #
    # bpf_threshold_:
    #     Controls the brightness threshold passed to the bloom shader.
    #
    # brightness_ / brightness_intensity_:
    #     Enable brightness adjustment with small random variations.
    #
    # transpose_ / border_:
    #     Keep the default orientation and disable the border effect.
    #
    # low_ / high_:
    #     Restrict the horizontal interval where the initial flame is seeded.
    #
    # blur_ / smooth_:
    #     Apply blur and smoothly upscale the reduced-resolution result.
    #
    # surface_:
    #     Reuse TmpSurface to avoid repeatedly allocating a temporary surface.
    fire = fire_effect(
        WIDTH,
        HEIGHT,
        3.97 + uniform(-0.035, 0.012),
        fire_palette,
        fire_array,
        fire_intensity_=randint(0, 32),
        reduce_factor_=3,
        bloom_=True,
        fast_bloom_=True,
        bpf_threshold_=bpf,
        brightness_=True,
        brightness_intensity_=0.065 + uniform(-0.0155, 0.029),
        transpose_=False,
        border_=False,
        low_=20,
        high_=WIDTH - 20,
        blur_=True,
        smooth_=True,
        surface_=TmpSurface,
        perturbation = 0.000099
    )

    # Generate the animated CPU cloud/smoke effect.
    smoke = cloud_effect(
        WIDTH,
        HEIGHT,
        3.9650 + uniform(-0.012, 0.008),
        heatmap_rescale,
        CLOUD_ARRAY,
        reduce_factor_=3,
        cloud_intensity_=randint(0, 128),
        smooth_=True,
        bloom_=True,
        fast_bloom_=True,
        bpf_threshold_=128,
        low_=30,
        high_=WIDTH-30,
        brightness_=True,
        brightness_intensity_=value,
        transpose_=False,
        surface_=None,
        blur_=True,
    )

    fire.blit(smoke, (0, 0), special_flags=BLEND_RGB_MAX)

    value += speed * direction

    if value >= 0.09:
        value = 0.09
        direction = -1
    elif value <= -0.2:
        value = -0.2
        direction = 1

    # Blend the fire over the background using additive RGB blending.
    # Corresponding source and destination RGB channels are added, making
    # the bright fire appear luminous against the background.
    SCREEN.blit(
        fire,
        (0, 0),
        special_flags=pygame.BLEND_RGB_ADD
    )

    # Update frame timing and obtain the current FPS estimate.
    # CLOCK.tick() without a frame-rate limit does not cap the frame rate.
    CLOCK.tick()
    t = CLOCK.get_fps()

    # Record the current FPS sample and render the performance information.
    avg.append(t)
    avg = show_fps(SCREEN, t, avg)

    # Present the completed frame.
    pygame.display.flip()

    # Increment the total number of processed frames.
    FRAME += 1

    # Animate the bloom threshold by adding the current increment.
    bpf += delta

    # Keep the threshold inside the inclusive range [0, 45].
    # The nested min/max operations clamp values that cross either endpoint.
    bpf = max(0, min(bpf, 45))

    # Reverse the increment at each endpoint to make the threshold oscillate.
    if bpf == 45:
        delta = -abs(delta)
    elif bpf == 0:
        delta = abs(delta)

    # Update the display caption with the current FPS and logical resolution.
    pygame.display.set_caption(
        "Test fire_effect %s fps (%sx%s)"
        % (round(CLOCK.get_fps(), 2), WIDTH, HEIGHT)
    )

# ---------------------------------------------------------------------------
# CLEANUP
# ---------------------------------------------------------------------------

# Exit the main loop and release Pygame resources.
pygame.quit()