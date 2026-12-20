"""
PYGAMESHADER GPU FISHEYE DEMO

This demo demonstrates the GPU-accelerated fisheye distortion effect provided
by PygameShader.

The demo loads an image and continuously applies a fisheye lens distortion
using the `fisheye_gpu()` function. The distortion intensity is gradually
increased from zero to its maximum value and then smoothly decreased back to
zero, creating a continuous pulsating lens effect.

The fisheye transformation is calculated on the GPU using CuPy and a CUDA
kernel. Each frame is processed in parallel before the resulting image is
rendered by Pygame.

The demo displays:

    - The current FPS.
    - The average FPS over the recent frames.
    - The current window resolution.
    - The GPU processing configuration.

The fisheye intensity is controlled automatically by `VALUE`. The value
oscillates between 0 and 100, producing a smooth increase and decrease of
the distortion.

Controls:

    ESC
        Exit the demo.

Requirements:

    - Python
    - Pygame
    - NumPy
    - CuPy
    - PygameShader
    - A CUDA-compatible NVIDIA GPU

Required assets:

    Assets/Aliens.jpg
    Assets/city.jpg

The demo runs at 800x600 resolution in fullscreen mode.
"""
from random import randint, uniform, randrange

# NumPy is required for image and pixel-array operations.
try:
    import numpy
    from numpy import uint8
except ImportError:
    raise ImportError(
        "\n<numpy> library is missing on your system."
        "\nTry: \n   C:\\pip install numpy on a window command prompt."
    )

# Pygame is required for image loading, event handling and rendering.
try:
    import pygame
    from pygame import Surface, RLEACCEL, QUIT, K_SPACE, BLEND_RGB_ADD
except ImportError:
    raise ImportError(
        "\n<Pygame> library is missing on your system."
        "\nTry: \n   C:\\pip install pygame on a window command prompt."
    )

# CuPy is required for GPU array processing.
try:
    import cupy
except ImportError:
    raise ImportError(
        "\n<Pygame> library is missing on your system."
        "\nTry: \n   C:\\pip install cupy on a window command prompt."
    )

# Import the PygameShader GPU functions used by this demo.
try:
    import PygameShader
    from PygameShader.shader_gpu import grid_block, ripple_effect_gpu, \
        get_gpu_info, grid_and_block_info, area24_gpu, fisheye_gpu, wave_gpu
    from PygameShader.shader import blend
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
    Display the current and average FPS in the upper-left corner.

    :param screen_:
        Pygame display surface used to render the FPS information.

    :param fps_:
        Current FPS value.

    :param avg_:
        List containing recent FPS measurements.

    :return:
        The updated FPS history list.
    """
    # Format the current FPS value.
    fps = str(f"fps:{fps_:.3f}")

    # Calculate the average FPS from the stored measurements.
    av = sum(avg_) / len(avg_) if len(avg_) > 0 else 0

    # Render and display the current FPS.
    fps_text = font.render(fps, True, pygame.Color("coral"))
    screen_.blit(fps_text, (10, 0))

    # Display the average FPS when measurements are available.
    if av != 0:
        av = str(f"avg:{av:.3f}")
        avg_text = font.render(av, True, pygame.Color("coral"))
        screen_.blit(avg_text, (90, 0))

    # Keep only the most recent FPS measurements.
    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_

# Display information about the CUDA GPU used by PygameShader.
get_gpu_info()

# Demo resolution.
width = 800
height = 600

# Create the fullscreen Pygame display surface.
SCREENRECT = pygame.Rect(0, 0, width, height)
SCREEN = pygame.display.set_mode(
    SCREENRECT.size,
    pygame.FULLSCREEN
)

pygame.init()

# Load the main image used by the fisheye demonstration.
try:
    background = pygame.image.load(
        '..//Assets//Aliens.jpg'
    ).convert()
except FileNotFoundError:
    raise FileNotFoundError(
        '\nImage file Aliens.jpg is missing from the Assets directory.'
    )

# Resize the image to match the demo resolution.
background = pygame.transform.smoothscale(
    background,
    (800, 600)
)

# Load a second image for optional blending experiments.
try:
    city = pygame.image.load(
        '..//Assets//city.jpg'
    ).convert()
except FileNotFoundError:
    raise FileNotFoundError(
        '\nImage file city.jpg is missing from the Assets directory.'
    )

# Resize the second image to match the demo resolution.
city = pygame.transform.smoothscale(
    city,
    (800, 600)
)

# Store the current mouse position.
MOUSE_POS = [0, 0]

# Frame counter used by the demo.
FRAME = 0

# Pygame clock used for FPS measurement and frame timing.
clock = pygame.time.Clock()

# Store recent FPS measurements for the average FPS display.
avg = []

# Cache frequently used Pygame methods locally.
# This avoids repeated attribute lookups inside the main rendering loop.
cget_fps = clock.get_fps
event_pump = pygame.event.pump
event_get = pygame.event.get
get_key = pygame.key.get_pressed
get_pos = pygame.mouse.get_pos
flip = pygame.display.flip

# Main loop control flag.
STOP_GAME = True

# Calculate the CUDA grid and block configuration required to process
# an image of the selected resolution.
grid, block = grid_block(width, height)

# Display the selected CUDA grid and block configuration.
grid_and_block_info(width, height)

# Fisheye distortion animation value.
#
# VALUE oscillates between 0 and 100. It is converted to the fisheye
# intensity inside the rendering loop.
VALUE = 0.0

# Amount by which the fisheye intensity changes every frame.
V = +0.2

while STOP_GAME:
    # Process the Pygame event queue.
    event_pump()

    # Read the current keyboard state.
    keys = get_key()

    for event in event_get():
        # ESC exits the demo.
        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

        # Track the current mouse position.
        if event.type == pygame.MOUSEMOTION:
            MOUSE_POS = event.pos

    # Optional image blending experiment.
    #
    # This code is disabled but can be enabled to blend the Aliens and
    # city images before applying the fisheye effect.
    #
    # transition = blend(
    #     source=background,
    #     destination=city,
    #     percentage=VALUE
    # )

    # Apply the GPU-accelerated fisheye distortion.
    #
    # VALUE / 49.0 gradually changes the fisheye intensity.
    # The value 0.35 controls the strength/shape of the transformation.
    image = fisheye_gpu(
        background,
        VALUE / 49.0,
        0.35,
        grid,
        block
    )

    # Render the GPU-processed image to the screen.
    SCREEN.blit(image, (0, 0))

    # Measure the current frame rate and update the FPS history.
    t = clock.get_fps()
    avg.append(t)
    avg = show_fps(SCREEN, t, avg)

    # Update the frame timing.
    clock.tick()

    # Increment the frame counter.
    FRAME += 1

    # Update the window caption with the current FPS and resolution.
    pygame.display.set_caption(
        "Demo Fisheye GPU %s fps"
        "(%sx%s)" % (
            round(clock.get_fps(), 2),
            width,
            height
        )
    )

    # Present the rendered frame on the display.
    flip()

    # Change the fisheye intensity.
    VALUE += V

    # Reverse the animation when the maximum intensity is reached.
    if VALUE >= 100:
        VALUE = 100
        V = -0.2

    # Reverse the animation when the minimum intensity is reached.
    if VALUE <= 0:
        VALUE = 0
        V = 0.2

# Cleanly shut down Pygame when the demo exits.
pygame.quit()

