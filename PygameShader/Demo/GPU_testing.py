"""
PygameShader GPU WAVE DEMO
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
    from PygameShader.shader_gpu import *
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




width = 800
height = 600

SCREENRECT = pygame.Rect(0, 0, width, height)
SCREEN = pygame.display.set_mode(SCREENRECT.size, 32)

pygame.init()

try:
    background = pygame.image.load('..//Assets//city.jpg').convert()
except FileNotFoundError:
    raise FileNotFoundError(
        '\nImage file city.jpg is missing from the Assets directory.')

background = pygame.transform.smoothscale(background, (width, height))
background_cp = background.copy()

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

grid, block = block_grid(width, height)
block_and_grid_info(width, height)
get_gpu_info()

while STOP_GAME:

    event_pump()

    keys = get_key()
    for event in event_get():

        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

        if event.type == pygame.MOUSEMOTION:
            MOUSE_POS = event.pos

    SCREEN.fill((50, 20, 20))
    # image = median_generic_filter_gpu(background)
    #image = invert_gpu(background)
    #invert_gpu_inplace(background)
    # invert_rgb_array_inplace(pixels3d(background))
    # background = sepia_gpu(background)
    # sepia_rgb_array_gpu(pixels3d(background))
    # sepia_buffer_gpu(grid, block, 800, 600, background.get_buffer(), format_32=True)
    # background = bpf_gpu(background, 200)
    # bpf_inplace_gpu(grid, block, background, threshold_=62)
    # bpf_buffer_gpu(grid, block, 800, 600, background.get_buffer(), 4, 128, True)
    # background = grayscale_bt709_gpu(background)
    # background = median_generic_filter_gpu(background, size_ = 5)
    # background = median_filter_gpu(background)
    # background = gaussian_5x5_gpu(background, 10)
    # background = gaussian_3x3_gpu(background, times = 10)
    # background = sobel_gpu(background)
    # background = prewitt_gpu(background)
    # background = canny_gpu(background)
    # background = color_reduction_gpu(background, 2)
    # background = hsv_gpu(background, 0.9, grid, block)
    # background = fisheye_gpu(background, 1.0, 0.5, grid, block)
    # background = bloom_gpu(background, 128, False, flag_=pygame.BLEND_RGB_ADD, factor_=0)
    # background = sharpen_gpu(background, repeat=1)
    # background = sharpen1_gpu(background, grid, block)
    # background = mirroring_gpu(background, grid, block, 1)
    # background = saturation_gpu(background, grid, block, -0.2)
    # background = bilateral_gpu(background, 9)
    # background = emboss3x3_gpu(background)
    # background = brightness_gpu(background, +0.5, grid, block)
    # background = rgb_split_gpu(background, 10, 10, grid, block)

    # heatmap_gpu_inplace(background, grid, block, invert_=False)
    # background = predator_gpu(background, grid, block, inv_colormap=True)


    # background = swirl_gpu(background, 1.57, grid, block, 400, 300)
    # background = heatmap_gpu(background, grid, block, invert_=True)

    SCREEN.blit(background, (0, 0))

    t = clock.get_fps()
    avg.append(t)
    avg = show_fps(SCREEN, t, avg)

    pygame.display.flip()

    clock.tick()
    FRAME += 1

    background = background_cp.copy()

    pygame.display.set_caption(
        "Demo Wave GPU %s fps"
        "(%sx%s)" % (round(clock.get_fps(), 2), width, height))

pygame.quit()


# cdef unsigned char bytesize
#
# # Get the number of bytes used to represent each pixel.
# bytesize = surface_.get_bytesize()
#
# # Only 24-bit and 32-bit surfaces are supported.
# if bytesize not in (3, 4):
#     raise ValueError(
#         f"Argument `surface_` must have 3 or 4 bytes per pixel, "
#         f"got {bytesize}."
#     )
#
# # Reject surfaces with invalid dimensions.
# if w < 1 or h < 1:
#     raise ValueError(
#         f"Surface width and height must be greater than zero! "
#         f"Got w={w}, h={h}."
#     )