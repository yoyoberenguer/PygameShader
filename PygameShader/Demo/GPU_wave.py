"""
PYGAMESHADER GPU WAVE DEMO

This demo demonstrates the GPU-accelerated wave distortion effect provided by
PygameShader.

The demo loads a background image and continuously applies a horizontal and
vertical wave distortion to the image using the `wave_gpu()` function. The
wave phase is incremented every frame, producing a smooth animated ripple
effect across the image.

The wave effect is calculated on the GPU using CuPy, allowing the image to be
processed in parallel while maintaining real-time rendering through Pygame.

The demo also displays:

    - Current frames per second (FPS).
    - Average FPS over the recent frames.
    - The current window resolution.
    - CUDA block and grid configuration used by the GPU effect.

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

The background image `city.jpg` must be located in the `Assets` directory.

The demo runs in fullscreen mode at 800x600 resolution and uses double
buffering for smooth rendering.
"""

try:
    import numpy
    from numpy import uint8
except ImportError:
    raise ImportError("\n<numpy> library is missing on your system."
          "\nTry: \n   C:\\pip install numpy on a window command prompt.")

# PYGAME IS REQUIRED
try:
    import pygame
    from pygame import Surface, RLEACCEL, QUIT, K_SPACE, BLEND_RGB_ADD
    from pygame.surfarray import pixels3d
    from pygame.transform import scale

except ImportError:
    raise ImportError("\n<Pygame> library is missing on your system."
          "\nTry: \n   C:\\pip install pygame on a window command prompt.")

try:
    import cupy
except ImportError:
    raise ImportError("\n<Pygame> library is missing on your system."
                      "\nTry: \n   C:\\pip install cupy on a window command prompt.")

try:
    import PygameShader
    from PygameShader.shader_gpu import grid_block, hsl_gpu, \
        get_gpu_info, grid_and_block_info, area24_gpu, wave_gpu
except ImportError:
    raise ImportError("\n<PygameShader> library is missing on your system."
                      "\nTry: \n   C:\\pip install PygameShader on a window command prompt.")


pygame.font.init()
font = pygame.font.SysFont("Arial", 15)


def show_fps(screen_, fps_, avg_) -> list:
    """ Show framerate in upper left corner """

    fps = str(f"fps:{fps_:.3f}")
    av = sum(avg_)/len(avg_) if len(avg_) > 0 else 0

    fps_text = font.render(fps, True, pygame.Color("coral"))
    screen_.blit(fps_text, (10, 0))
    if av != 0:
        av = str(f"avg:{av:.3f}")
        avg_text = font.render(av, True, pygame.Color("coral"))
        screen_.blit(avg_text, (100, 0))
    if len(avg_) > 200:
        avg_ = avg_[200:]
    return avg_


get_gpu_info()

width = 800
height = 600

SCREENRECT = pygame.Rect(0, 0, width, height)
SCREEN = pygame.display.set_mode(SCREENRECT.size, pygame.DOUBLEBUF, 32)

pygame.init()

try:
    background = pygame.image.load('..//Assets//background2.jpg')
except FileNotFoundError:
    raise FileNotFoundError(
        '\nImage file city.jpg is missing from the Assets directory.')

background = pygame.transform.smoothscale(background, (width, height))
background = background.convert(32)
# background.set_alpha(None)
# background = background.convert(24)

FRAME = 0
clock = pygame.time.Clock()
avg = []


# TWEAKS
cget_fps = clock.get_fps
event_pump = pygame.event.pump
event_get = pygame.event.get
get_key = pygame.key.get_pressed
get_pos = pygame.mouse.get_pos
flip = pygame.display.flip

STOP_GAME = True

grid, block = grid_block(width, height)
grid_and_block_info(width, height)

while STOP_GAME:

    event_pump()

    keys = get_key()
    for event in event_get():

        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

        if event.type == pygame.MOUSEMOTION:
            MOUSE_POS = event.pos

    image = wave_gpu(background, 8 * 3.14 / 180.0 + FRAME / 10, 8, grid, block)
    image = scale(image, (width + 16, height + 16))  # Hide the left and bottom borders

    SCREEN.blit(image, (0, 0))
    t = clock.get_fps()
    avg.append(t)
    avg = show_fps(SCREEN, t, avg)
    pygame.display.flip()
    clock.tick()
    FRAME += 1

    pygame.display.set_caption(
        "Demo Wave GPU %s fps"
        "(%sx%s)" % (round(clock.get_fps(), 2), width, height))

pygame.quit()