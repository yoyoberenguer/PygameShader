"""
PygameShader GPU ZOOM DEMO
===========================

This demo showcases the GPU-accelerated zoom effect provided by PygameShader.

The program loads a city image, displays it in a fullscreen Pygame window, and
continuously applies the ``zoom_gpu()`` effect using the GPU through CuPy and
CUDA.

The position of the mouse controls the center of the zoom effect. Moving the
mouse therefore changes the point around which the image is magnified or
compressed.

The zoom factor is continuously modified using the frame counter, producing
an animated zoom effect while the mouse position determines its center.

The CUDA execution configuration is selected automatically with
``grid_block()`` and displayed using ``grid_and_block_info()``.

The demo also displays the current FPS and an averaged FPS value in the upper
left corner of the screen.

Controls
--------
- Mouse:
    Move the mouse to change the center of the zoom effect.

- ESC:
    Exit the demo.

Requirements
------------
- NumPy
- Pygame
- CuPy
- PygameShader
- A CUDA-capable NVIDIA GPU

The demo expects the following image file:

    ../Assets/city.jpg
"""

# NumPy is required by PygameShader and is used for array and pixel data.
try:
    import numpy
    from numpy import uint8
except ImportError:
    raise ImportError("\n<numpy> library is missing on your system."
          "\nTry: \n   C:\\pip install numpy on a window command prompt.")

# PYGAME IS REQUIRED
# Pygame provides the window, image loading, mouse input, event handling,
# display management, and timing used by the demo.
try:
    import pygame
    from pygame import Surface, RLEACCEL, QUIT, K_SPACE, BLEND_RGB_ADD
    from pygame.surfarray import pixels3d
    from pygame.transform import scale
    from pygame.math import Vector2

except ImportError:
    raise ImportError("\n<Pygame> library is missing on your system."
          "\nTry: \n   C:\\pip install pygame on a window command prompt.")

# CuPy provides the CUDA interface used by the GPU-accelerated zoom effect.
try:
    import cupy
except ImportError:
    raise ImportError("\n<Pygame> library is missing on your system."
                      "\nTry: \n   C:\\pip install cupy on a window command prompt.")

# Import the PygameShader GPU helpers used to determine the CUDA execution
# configuration and to apply the GPU zoom effect.
try:
    import PygameShader
    from PygameShader.shader_gpu import grid_block, \
        get_gpu_info, grid_and_block_info, zoom_gpu
except ImportError:
    raise ImportError("\n<PygameShader> library is missing on your system."
                      "\nTry: \n   C:\\pip install PygameShader on a window command prompt.")

# Initialize the Pygame font system and create the font used by the FPS display.
pygame.font.init()
font = pygame.font.SysFont("Arial", 15)


def show_fps(screen_, fps_, avg_) -> list:
    """
    Display the current FPS and the average FPS in the upper-left corner.

    The function appends the current FPS value to the supplied history and
    calculates the average over the stored samples. The history is limited to
    approximately 200 entries to prevent it from growing indefinitely.

    Parameters
    ----------
    screen_ : pygame.Surface
        Surface on which the FPS information is rendered.

    fps_ : float
        Current frames-per-second value.

    avg_ : list
        List containing previously measured FPS values.

    Returns
    -------
    list
        Updated FPS history.
    """

    # Convert the current FPS value to a formatted string.
    fps = str(f"fps:{fps_:.3f}")

    # Calculate the average FPS from the stored measurements.
    av = sum(avg_)/len(avg_) if len(avg_) > 0 else 0

    # Render and display the current FPS value.
    fps_text = font.render(fps, True, pygame.Color("coral"))
    screen_.blit(fps_text, (10, 0))

    # Display the average FPS when at least one measurement is available.
    if av != 0:
        av = str(f"avg:{av:.3f} MOVE YOUR MOUSE")
        avg_text = font.render(av, True, pygame.Color("coral"))
        screen_.blit(avg_text, (100, 0))

    # Keep only the most recent FPS measurements.
    if len(avg_) > 200:
        avg_ = avg_[200:]

    return avg_


# Query and display information about the CUDA-capable GPU.
get_gpu_info()

# Set the dimensions of the demonstration window and source image.
width = 800
height = 600

# Create the rectangle describing the size of the display window.
SCREENRECT = pygame.Rect(0, 0, width, height)

# Create a fullscreen, double-buffered, hardware-scaled Pygame display.
SCREEN = pygame.display.set_mode(SCREENRECT.size, pygame.FULLSCREEN | pygame.DOUBLEBUF | pygame.SCALED)

# Initialize the Pygame subsystems.
pygame.init()

# Load the image used as the source for the GPU zoom effect.
try:
    background = pygame.image.load('..//Assets//city.jpg')
except FileNotFoundError:
    raise FileNotFoundError(
        '\nImage file city.jpg is missing from the Assets directory.')

# Scale the source image to match the dimensions of the demonstration window.
background = pygame.transform.smoothscale(background, (width, height))

# Convert the image to a 32-bit display-compatible format and enable RLE
# acceleration for the surface.
background.convert(32, RLEACCEL)

# Disable the surface alpha value so that the image is rendered as opaque.
background.set_alpha(None)

# Frame counter used to animate the zoom factor over time.
FRAME = 0

# Pygame clock used for FPS measurement and frame timing.
clock = pygame.time.Clock()

# Stores recent FPS measurements for the average FPS display.
avg = []


# TWEAKS
# Cache frequently used Pygame functions in local variables. Local lookups are
# faster than repeatedly resolving the corresponding module attributes inside
# the main rendering loop.
cget_fps = clock.get_fps
event_pump = pygame.event.pump
event_get = pygame.event.get
get_key = pygame.key.get_pressed
get_pos = pygame.mouse.get_pos
flip = pygame.display.flip

# Main loop control flag.
STOP_GAME = True

# Select the CUDA grid and block dimensions for the image resolution.
grid, block = grid_block(width, height)

# Display information about the selected CUDA execution configuration.
grid_and_block_info(width, height)

# Store the current mouse position as a floating-point vector.
MOUSE_POS = pygame.math.Vector2()

# Start the zoom center at the middle of the image.
MOUSE_POS.x = width >> 1
MOUSE_POS.y = height >> 1

# Move the system mouse cursor to the initial zoom center.
pygame.mouse.set_pos(MOUSE_POS)

# Main demonstration loop.
while STOP_GAME:

    # Process pending Pygame events.
    event_pump()

    # Read the current keyboard state.
    keys = get_key()

    # Process all pending events.
    for event in event_get():

        # ESC terminates the demonstration.
        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

        # Update the zoom center whenever the mouse moves.
        if event.type == pygame.MOUSEMOTION:
            MOUSE_POS = Vector2(event.pos)

            # Clamp the mouse position to the horizontal image boundaries.
            if MOUSE_POS.x < 0:MOUSE_POS.x = 0
            if MOUSE_POS.x > width:MOUSE_POS.x = width

            # Clamp the mouse position to the vertical image boundaries.
            if MOUSE_POS.y < 0:MOUSE_POS.y = 0
            if MOUSE_POS.y > height:MOUSE_POS.y = height

    # Apply the GPU zoom effect.
    #
    # The mouse position defines the center of the zoom. The zoom factor is
    # continuously changed using FRAME, creating an animated zoom/pulse effect.
    # ``zoom_gpu()`` performs the pixel transformation on the GPU.
    surf = zoom_gpu(background, MOUSE_POS.x, MOUSE_POS.y, grid,
                    block, 0.9999 - ((FRAME % 255) / 255.0))

    # Draw the GPU-generated surface to the display.
    SCREEN.blit(surf, (0, 0))

    # Read the current FPS and add it to the FPS history.
    t = clock.get_fps()
    avg.append(t)

    # Render the current and average FPS values.
    avg = show_fps(SCREEN, t, avg)

    # Present the completed frame.
    pygame.display.flip()

    # Wait according to the Pygame clock timing.
    clock.tick()

    # Advance the animation frame counter.
    FRAME += 1

    # Update the window caption with the current FPS and image resolution.
    pygame.display.set_caption(
        "Demo zoom GPU %s fps"
        "(%sx%s)" % (round(clock.get_fps(), 2), width, height))

# Shut down Pygame after leaving the main loop.
pygame.quit()