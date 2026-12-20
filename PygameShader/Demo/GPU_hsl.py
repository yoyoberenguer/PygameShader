"""
PYGAMESHADER HSL DEMO

This demo demonstrates the GPU-accelerated HSL hue rotation effect provided
by PygameShader.

The demo loads an image and continuously applies a hue rotation using the
`hsl_gpu()` function. The hue value is gradually increased and decreased
between 0.01 and 0.99, creating a continuous color-cycling effect.

The HSL conversion and hue rotation are performed on the GPU using CuPy and
CUDA. Each frame, the source image is transferred to GPU memory, processed
by the HSL shader, and returned as a new Pygame surface for display.

The demo also displays:

    - Current frames per second (FPS).
    - Average FPS over recent frames.
    - CUDA block and grid configuration.
    - GPU information through PygameShader.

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

Assets:

    The image `Parrot.jpg` must be located in the `Assets` directory.

The demo uses an 800x600 display and continuously reverses the hue rotation
direction when the hue value reaches its upper or lower limit.
"""


from random import randint, uniform, randrange


# NumPy is required by PygameShader and the image-processing routines.
try:
    import numpy
    from numpy import uint8

except ImportError:
    raise ImportError(
        "\n<numpy> library is missing on your system."
        "\nTry: \n   C:\\pip install numpy on a window command prompt."
    )


# Pygame is required for window management, image loading and rendering.
try:
    import pygame
    from pygame import Surface, RLEACCEL, QUIT, K_SPACE, BLEND_RGB_ADD
    from pygame.surfarray import pixels3d

except ImportError:
    raise ImportError(
        "\n<Pygame> library is missing on your system."
        "\nTry: \n   C:\\pip install pygame on a window command prompt."
    )


# CuPy is required to execute the HSL effect on the CUDA GPU.
try:
    import cupy

except ImportError:
    raise ImportError(
        "\n<Pygame> library is missing on your system."
        "\nTry: \n   C:\\pip install cupy on a window command prompt."
    )


# PygameShader provides the GPU HSL effect and CUDA configuration helpers.
try:
    import PygameShader
    from PygameShader.shader_gpu import (
        grid_block,
        hsl_gpu,
        get_gpu_info,
        grid_and_block_info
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
    DISPLAY THE CURRENT AND AVERAGE FRAME RATE.

    The current FPS value is displayed in the upper-left corner of the
    supplied Pygame surface. An average FPS value is also displayed when
    previous measurements are available.

    The average FPS history is limited to 200 samples to prevent the list
    from growing indefinitely.

    :param screen_:
        Pygame surface on which the FPS information is rendered.
    :param fps_:
        Current FPS value.
    :param avg_:
        List containing previous FPS measurements.
    :return:
        Updated FPS history.
    """

    # Format the current FPS value for display.
    fps = str(f"fps:{fps_:.3f}")

    # Calculate the average FPS from the collected measurements.
    av = sum(avg_) / len(avg_) if len(avg_) > 0 else 0

    # Render and display the current FPS.
    fps_text = font.render(fps, True, pygame.Color("coral"))
    screen_.blit(fps_text, (10, 0))

    # Display the average FPS when measurements are available.
    if av != 0:
        av = str(f"avg:{av:.3f}")
        avg_text = font.render(av, True, pygame.Color("coral"))
        screen_.blit(avg_text, (100, 0))

    # Keep only the most recent FPS measurements.
    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_


# Display information about the CUDA GPU used by PygameShader.
get_gpu_info()


# Demo window resolution.
width = 800
height = 600


# Create the display surface.
SCREENRECT = pygame.Rect(0, 0, width, height)
SCREEN = pygame.display.set_mode(SCREENRECT.size)

# Initialize the remaining Pygame subsystems.
pygame.init()


# Load the image used as the source for the HSL effect.
try:
    background = pygame.image.load('..//Assets//Parrot.jpg')

except FileNotFoundError:
    raise FileNotFoundError(
        '\nImage file Parrot.jpg is missing from the Assets directory.'
    )


# Resize the source image to match the demo window.
background = pygame.transform.smoothscale(background, (width, height))

# Convert the image to the display pixel format for efficient rendering.
background = background.convert()


# Frame counter.
FRAME = 0

# Pygame clock used for FPS measurement and frame timing.
clock = pygame.time.Clock()

# FPS history used to calculate the average frame rate.
avg = []

# Hue rotation increment. The sign is reversed at the limits.
v = 0.01

# Current normalized HSL hue rotation value.
# The value is maintained approximately in the range [0.01, 0.99].
hsl = 0


# TWEAKS
#
# Cache frequently used Pygame functions locally to reduce attribute
# lookups inside the main rendering loop.
cget_fps = clock.get_fps
event_pump = pygame.event.pump
event_get = pygame.event.get
get_key = pygame.key.get_pressed
get_pos = pygame.mouse.get_pos
flip = pygame.display.flip


# Main demo loop control flag.
STOP_GAME = True


# Calculate the CUDA grid and block configuration for the image dimensions.
grid, block = grid_block(width, height)

# Display the selected CUDA configuration.
grid_and_block_info(width, height)


# Main rendering loop.
while STOP_GAME:

    # Update the internal Pygame event queue.
    event_pump()

    # Read the current keyboard state.
    keys = get_key()

    # Process pending Pygame events.
    for event in event_get():

        # Exit the demo when ESC is pressed.
        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

        # Store the current mouse position when the mouse moves.
        if event.type == pygame.MOUSEMOTION:
            MOUSE_POS = event.pos

    # Apply the current HSL hue rotation using the GPU.
    #
    # hsl_gpu() returns a new Pygame surface containing the processed image.
    image = hsl_gpu(background, hsl, grid, block)

    # Display the GPU-processed image.
    SCREEN.blit(image, (0, 0))

    # Read the current frame rate.
    t = clock.get_fps()

    # Add the current FPS measurement to the history.
    avg.append(t)

    # Render the current and average FPS values.
    avg = show_fps(SCREEN, t, avg)

    # Update the display.
    pygame.display.flip()

    # Allow Pygame to update its internal timing information.
    clock.tick()

    # Increment the frame counter.
    FRAME += 1

    # Increment the hue rotation value.
    hsl += v

    # Reverse the hue direction when the upper limit is reached.
    if hsl > 1.0:
        hsl = 0.99
        v *= -1

    # Reverse the hue direction when the lower limit is reached.
    if hsl < 0.0:
        hsl = 0.01
        v *= -1


# Shut down Pygame when the demo exits.
pygame.quit()