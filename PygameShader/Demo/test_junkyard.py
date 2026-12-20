"""
PygameShader CONVERT DEMO
"""
import math
import sys

# import cupy
import random

from pygame.surfarray import pixels2d

import PygameShader

try:
    from PygameShader.shader import *
except ImportError:
    raise ImportError("\n<PygameShader> library is missing on your system."
                      "\nTry: \n   C:\\pip install PygameShader on a window command prompt.")

try:
    from PygameShader.misc import *
except ImportError:
    raise ImportError("\n<misc> library is missing on your system.")

try:
    from PygameShader.BlendFlags import *
except ImportError:
    raise ImportError("\n<misc> library is missing on your system.")

from PygameShader.PygameTools import *

#from PygameShader.shader_gpu import *
#import cupy

from PygameShader.BurstSurface import *
# from PygameShader.shader_gpu import invert_gpu, bpf_gpu

from PygameShader.diags import *
try:
    import numpy
    from numpy import uint8
except ImportError:
    raise ImportError("\n<numpy> library is missing on your system."
                      "\nTry: \n   C:\\pip install numpy on a window command prompt.")

numpy.set_printoptions(threshold=sys.maxsize)

# PYGAME IS REQUIRED
try:
    import pygame
    from pygame import Surface, RLEACCEL, QUIT, K_SPACE, BLEND_RGB_ADD, \
        DOUBLEBUF, FULLSCREEN, BLEND_RGB_SUB, \
        BLEND_RGB_MULT

except ImportError:
    raise ImportError("\n<Pygame> library is missing on your system."
                      "\nTry: \n   C:\\pip install pygame on a window command prompt.")

import timeit
# try:
#     import matplotlib.pyplot as plt
# except ImportError:
#     raise ImportError("\n<matplotlib> library is missing on your system."
#                       "\nTry: \n   C:\\pip install matplotlib on a window command prompt.")

import colorsys
from colorsys import *



pygame.init()
pygame.font.init()
font = pygame.font.SysFont("Arial", 15)

# Set the display to 1024 x 768
WIDTH = 1280
HEIGHT = 1024
SCREEN = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.init()
SCREEN.fill((0, 0, 0, 255))

from PygameShader.shader import *
from PygameShader.gaussianBlur5x5 import *
from PygameShader.Palette import * 
from PygameShader.BurstSurface import *
from PygameShader.BlendFlags import *

# bck = pygame.image.load("../Assets/px.png").convert()
# bck=dithering(bck)
# # ar = numpy.asarray(bck.get_view('0'), dtype=uint8).reshape(bck.get_width(), bck.get_height(), 3)
# # im = pygame.image.frombuffer(ar, (bck.get_width(), bck.get_height()), "RGB")
# SCREEN.blit(bck, (0, 0))
# pygame.display.flip()
# while 1:
#     pass



from PygameShader.misc import _randf, _randi, randRangeFFast, randRangeTLSFast


im = pygame.image.load("../Assets/img.jpg").convert(24)



from PygameShader.RGBConvert import *

print("Values RGB ", hsv_to_rgb_pixel(1.5, 0.5, 0.5))



# surf = swap_channels_rgb(im, 'BG0')
#
# grad = create_line_gradient_rgb(
#     math.sqrt(800 * 800 + 600 * 600),
#     color_start=(255, 255, 220),
#     color_end=(0, 0, 255))
#
# surf = radial_gradient(w=800, h=600, precomputed_gradient=grad, scale_factor= 1.0 / 1.8, threads = 10)
#
# b = timeit.timeit("radial_gradient(w=800, h=600, precomputed_gradient=grad, scale_factor= 1.0 / 1.8, threads = 10)",
#                   "from __main__ import radial_gradient, grad", number = 1000) / 1000
# print(b)

# grad = create_line_gradient_rgba(
#     math.sqrt(800 * 800 + 600 * 600),
#     color_start=(255, 255, 220, 255),
#     color_end=(0, 0, 255, 255))
#
# surf = radial_gradient_rgba(w=800, h=600, precomputed_gradient=grad, scale_factor= 1.0 / 1.8, threads = 10)
# b = timeit.timeit("radial_gradient_rgba(w=800, h=600, precomputed_gradient=grad, scale_factor= 1.0 / 1.8, threads = 10)",
#                   "from __main__ import radial_gradient_rgba, grad", number = 1000) / 1000
# print(b)

# grad = create_line_gradient_rgb(
#     math.sqrt(800 * 800 + 600 * 600),
#     color_start=(255, 255, 220),
#     color_end=(255, 0, 255))
#
# surf = quadrant_radial_gradient(w=800, h=600, gradient_lut=None, scale_factor= 1.4, threads = 10)
#
# b = timeit.timeit("quadrant_radial_gradient(w=800, h=600, gradient_lut=grad, scale_factor= 1.0, threads = 8)",
#                   "from __main__ import quadrant_radial_gradient, grad", number = 1000) / 1000
# print("quadrant_radial_gradient", b)
#
#
#
# surf = quadrant_radial_gradient_alpha(w=800, h=600, gradient_lut=None, scale_factor= 1.0, threads = 8)
#
# b = timeit.timeit("quadrant_radial_gradient_alpha(w=800, h=600, gradient_lut=grad, scale_factor= 1.0, threads = 8)",
#                   "from __main__ import quadrant_radial_gradient_alpha, grad", number = 1000) / 1000
# print(b)


#
#
# surf = scroll_rgb24_wrap(im, dx=1, dy=0)
#
# b = timeit.timeit("scroll_rgb24_wrap(im, dx=1, dy=1)",
#                   "from __main__ import scroll_rgb24_wrap, im", number = 1000) / 1000
# print(b)


#
#
# b = timeit.timeit("rgb_to_int(255, 16, 128)",
#                   "from __main__ import rgb_to_int", number = 1000000) / 1000000
# print(b)
#
#




# b = timeit.timeit("swap_channels_rgb(im, 'BG0')",
#                   "from __main__ import swap_channels_rgb, im", number = 1000) / 1000
# print(b)
#
#
# b = timeit.timeit("swap_channels_rgb(im, 'BG0')",
#                   "from __main__ import swap_channels_rgb, im", number = 1000) / 1000
# print(b)


# im = pygame.image.load("../Assets/img.jpg").convert_alpha()
#
# surf = swap_channels_rgba(im, 'BG0')
# b = timeit.timeit("swap_channels_rgba(im, 'BG0')",
#                   "from __main__ import swap_channels_rgba, im", number = 1000) / 1000
# print("swap_channels_rgba", b)
#



# temp = numpy.empty((640 * 480 * 3), dtype=numpy.uint8)
#
# b = timeit.timeit("horizontal_rgb_gradient(640, 480)",
#                   "from __main__ import horizontal_rgb_gradient, temp", number = 100000) / 100000
# print("horizontal_rgb_gradient", b)
# surf = horizontal_rgb_gradient(640, 480, convert = False)
#
# temp = pygame.Surface((640, 480))
# b = timeit.timeit("horizontal_rgba_gradient(640, 480, surf=temp)",
#                   "from __main__ import horizontal_rgba_gradient, temp", number = 1000) / 1000
# print(b)
# surf = horizontal_rgba_gradient(640, 480, convert = True, surf=temp)

# arr = create_line_gradient_rgb(640)
# b = timeit.timeit("create_line_gradient_rgb(640)",
#                   "from __main__ import create_line_gradient_rgb", number = 100000) / 100000
# print("create line gradient rgb", b)
# #
# surf = pygame.image.frombuffer(arr, (640, 1), "RGB")
# surf = pygame.transform.smoothscale(surf, (640, 480))
# #
# #
# arr = create_line_gradient_rgba(640)
# b = timeit.timeit("create_line_gradient_rgba(640)",
#                   "from __main__ import create_line_gradient_rgba", number = 1000) / 1000
# print("create_line_gradient_rgba", b)
#
# surf = pygame.image.frombuffer(arr, (640, 1), "RGBA")
# surf = pygame.transform.smoothscale(surf, (640, 480))

# from PygameShader.misc import test_closest_color_rgb, test_closest_color_lab
# from PygameShader.Palette import APOLLO
#
#
# b = timeit.timeit("test_closest_color_rgb([255, 128, 64], APOLLO)",
#     "from __main__ import test_closest_color_rgb, APOLLO", number = 100000) / 100000
# print("close_color", b)
#
# print(test_closest_color_rgb([255, 128, 64], APOLLO))
#
#
# b = timeit.timeit("test_closest_color_lab([255, 128, 64], APOLLO)",
#     "from __main__ import test_closest_color_lab, APOLLO", number = 100000) / 100000
# print("close_color", b)
#
# print(test_closest_color_lab([255, 128, 64], APOLLO))



# surf = render_visible_spectrum(640, 480, 0.5)
# b = timeit.timeit("render_visible_spectrum(640, 480)",
#     "from __main__ import render_visible_spectrum", number = 1000) / 1000
# print("render_visible_spectrum", b)


# surf = pygame.image.load("../Assets/img.jpg").convert_alpha()
# array2d = pygame.surfarray.pixels_alpha(surf)



# b = timeit.timeit("normalize_2darray(array2d)",
#     "from __main__ import normalize_2darray, array2d", number = 1000) / 1000
# print("normalize_2darray", b)
#
#
# b = timeit.timeit("numpy.asarray(array2d, dtype=numpy.float32) / 255.0",
#     "from __main__ import numpy, array2d", number = 1000) / 1000
# print("normalize_2darray", b)


# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# alpha = pixels_alpha(surf).tobytes()
# rgb = pixels3d(surf).tobytes()


# rgb[:, :, 0] = 128
# rgb[:, :, 1] = 0
# rgb[:, :, 2] = 0
# rgb = rgb.tobytes()
# print(rgb[:10])

# tmp = numpy.ndarray((400*345*4), dtype=numpy.uint8)
#
# b = timeit.timeit("combine_rgba_buffers(400, 345, rgb, alpha, tmp, True)",
#     "from __main__ import combine_rgba_buffers, rgb, alpha, tmp", number = 1000) / 1000
# print("combine_rgba_buffers", b)
#
# buff = combine_rgba_buffers(400, 345, rgb, alpha, tmp, True)
# surf=frombuffer(buff, (400, 345), 'RGBA')

# surf = pygame.image.load("../Assets/px.png").convert()
#
#
# b = timeit.timeit("scroll_inplace(surf, dx=5, dy=0)",
#     "from __main__ import scroll_inplace, surf", number = 1000) / 1000
# print("scroll_inplace", b)
#
# b = timeit.timeit("scroll_surface(im, dx=1, dy=0)",
#                   "from __main__ import scroll_surface, im", number = 1000) / 1000
# print("scroll_surface", b)
#
# arr = pixels3d(surf)
#
#
# roll3d_inplace(arr, dx=1, dy=0)
# b = timeit.timeit("roll3d_inplace(arr, dx=1, dy=0)",
#                   "from __main__ import roll3d_inplace, arr", number = 1000) / 1000
# print("roll3d_inplace", b)
#
#
#
#
# surf = pygame.image.load("../Assets/px.png").convert()
# buff = surf.get_buffer()
# w, h = surf.get_size()
# b = timeit.timeit("scroll_buffer(buff, 1, 0, h, w, 3)",
#                   "from __main__ import scroll_buffer, buff, h, w", number = 1000) / 1000
# print("scroll_buffer", b)

#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# w = 400
# h = 345
# alpha = pixels_alpha(surf)
# rgb = pixels3d(surf)
# arr = compose_rgba(rgb, alpha)
#
# b = timeit.timeit("compose_rgba(rgb, alpha, True)",
#                   "from __main__ import compose_rgba, rgb, alpha", number = 10000) / 10000
# print("compose_rgba", b)
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# w = 400
# h = 345
# alpha = pixels_alpha(surf)
# rgb = pixels3d(surf)
# arr = compose_rgba(rgb, alpha, transpose=True)
# surf = frombuffer(arr, (w, h), "RGBA")
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# w = 400
# h = 345
# alpha = pixels_alpha(surf)
# rgb = pixels3d(surf)
# arr = compose_rgba(rgb, alpha, transpose=False)
#
# arr = remove_alpha(arr)
# surf = frombuffer(arr, (w, h), "RGB")
# arr = compose_rgba(rgb, alpha, transpose=False)
# b = timeit.timeit("remove_alpha(arr)",
#                   "from __main__ import remove_alpha,arr", number = 100) / 100
# print("remove_alpha", b)
#
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# w = 400
# h = 345
# alpha = pixels_alpha(surf)
# rgb = pixels3d(surf)
# surf = alpha_to_surface(alpha, invert=True)
# b = timeit.timeit("alpha_to_surface(alpha)",
#                   "from __main__ import alpha_to_surface, alpha", number = 100) / 100
# print("alpha_to_surface", b)

#
# surf = pygame.Surface((200, 100)).convert()
# w, h = surf.get_size()
# print(w, h)
#
# # arr = numpy.asarray(surf.get_view('3'))
# # arr = pixels3d(surf)
# arr = numpy.asarray(array3d(surf), order='C')
#
#
# print(arr.flags)
# h, w, b = arr.shape
# print("Array shape h:%s w:%s b:%s" % (h, w, b))
# print("Strides : %s" % (arr.strides,))
#
#
# h, w, bytesize = arr.shape # h (8), w (4)
#
# s = 0
#
# def Column_traversal(arr):
#     """
#     column traversal
#     Column 0 → all rows
#     Column 1 → all rows
#     Column 2 → all rows
#     """
#     h, w, bytesize = arr.shape
#
#
#     for row in range(w):
#         for column in range(h):
#             for channel in range(bytesize):
#                 arr[column, row, channel] = 0
#
#
#
# def row_traversal(arr):
#     """
#     row traversal
#     row 0 → all columns
#     row 1 → all columns
#     row 2 → all columns
#     """
#     h, w, bytesize = arr.shape
#
#     for column in range(h):
#         for row in range(w):
#             for channel in range(bytesize):
#                 arr[column, row, channel] = 0
#
# def fortran(arr):
#     h, w, bytesize = arr.shape
#
#     for channel in range(bytesize):
#         for row in range(w):
#             for column in range(h):
#                 arr[column, row, channel] = 0
#
# def transposed(arr):
#     h, w, bytesize = arr.shape
#
#     for row in range(w):
#         for col in range(h):
#             for ch in range(bytesize):
#                 arr[col, row, ch] = 0

#
# b = timeit.timeit("row_traversal(arr)",
#                   "from __main__ import row_traversal, arr", number = 100) / 100
# print("row_traversal", b)
#
#
#
# b = timeit.timeit("Column_traversal(arr)",
#                   "from __main__ import Column_traversal, arr", number = 100) / 100
# print("Column_traversal", b)
#
#
# b = timeit.timeit("fortran(arr)",
#                   "from __main__ import fortran, arr", number = 100) / 100
# print("fortran", b)
#
# b = timeit.timeit("transposed(arr)",
#                   "from __main__ import transposed, arr", number = 100) / 100
# print("transposed", b)


# surf = pygame.image.load("../Assets/px.png").convert(24)
# print("surface ", surf.get_size())
# arr = pixels3d(surf)
# s0, s1, s2 = arr.strides
# w, h, b = arr.shape
# print("shape ",arr.shape)
# print("strides ", s0, s1, s2)
# buffer = numpy.empty((w * h * b), dtype=numpy.uint8, order='C')
#
# for j in range(345):
#     for i in range(400):
#         for k in range(3):
#             #print(index3d_to_1d(i, j, k, 400, 3))
#             # buffer[index3d_to_1d(i, j, k, 400, 3)] = arr[i, j, k]
#             # buffer[i*s0 + j*s1 + k*s2] = arr[i, j, k]
#             buffer[(i * h + j) * b + k] = arr[i, j, k]
#
#
#             #print(i*s0 + j*s1 + k*s2)
#
# surf = frombuffer(buffer, (w, h), "RGB")


surf = pygame.image.load("../Assets/px.png").convert(24)
surf = smoothscale(surf, (1280, 1024))
w, h = surf.get_size()
arr = numpy.ascontiguousarray(pixels3d(surf))
#arr = pixels3d(surf)
print(arr.shape)
print(arr.flags)
print(arr.strides)
tmp = numpy.empty((w * h * 3), dtype=numpy.uint8, order='C')
buffer = bufferize(arr, tmp)
#surf = frombuffer(buffer, (w, h), 'RGB')
#del buffer

surf = frombuffer(buffer, (w, h), "RGB")
b = timeit.timeit("bufferize(arr, tmp)",
                  "from __main__ import bufferize, arr, tmp", number = 100) / 100
print("bufferize", b)

b = timeit.timeit("arr.flatten()",
                  "from __main__ import arr", number = 100) / 100
print("bufferize", b)




surf = pygame.image.load("../Assets/px.png").convert(24)
surf = smoothscale(surf, (1280, 1024))
w, h = surf.get_size()
#arr = numpy.ascontiguousarray(pixels3d(surf))
arr = pixels3d(surf)
tmp = numpy.empty((w * h * 3), dtype=numpy.uint8, order='C')
buffer = bufferize(arr)
transpose_image_buffer(w, h, 3, buffer, tmp)
# tmp = flip_bgra_buffer(w, h, buffer, tmp)

#arr = unbufferize(tmp, w, h, 3)


surf = frombuffer(tmp, (w, h), "RGB")
# b = timeit.timeit("unbufferize(buffer, w, h, 3)",
#                   "from __main__ import unbufferize, buffer, w, h", number = 100) / 100
# print("unbufferize", b)

def trans(arr):
    arr = numpy.frombuffer(arr.raw,dtype=numpy.uint8)
    t = arr.reshape(w, h, 4).transpose(1, 0, 2)
    flat = t.flatten()


surf = pygame.image.load("../Assets/px.png").convert_alpha()
surf = smoothscale(surf, (1024, 765))

w, h = surf.get_size()
#arr = numpy.ascontiguousarray(pixels3d(surf))
arr = surf.get_buffer()
arr = numpy.frombuffer(arr.raw,dtype=numpy.uint8)

tmp = numpy.empty((h * w * 4), dtype=numpy.uint8, order='C')
tmp = transpose_bgra_buffer(w, h, arr, tmp)
#t = arr.reshape(w, h, 4).transpose(1, 0, 2)
#flat = t.flatten()

#print(np.all(flat == tmp))

surf = frombuffer(tmp, (w, h), "BGRA")
b = timeit.timeit("transpose_bgra_buffer(w, h, arr, tmp)",
                  "from __main__ import transpose_bgra_buffer, w, h, arr, tmp", number = 1000) / 1000
print("transpose_bgra_buffer", b)

# arr = surf.get_buffer()
# b = timeit.timeit("trans(arr)",
#                   "from __main__ import trans, arr", number = 1000) / 1000
# print("trans", b)

r = pixels_red(surf)
print(r.flags)

surf = pygame.image.load("../Assets/px.png").convert_alpha()
surf = smoothscale(surf, (1024, 765))
red = pygame.surfarray.pixels_red(surf)
green = pygame.surfarray.pixels_green(surf)
blue = pygame.surfarray.pixels_blue(surf)
alpha = pygame.surfarray.pixels_alpha(surf)

rgba_surface = channels_to_surface32(
    red,
    green,
    blue,
    alpha
)

surf = surf.convert_alpha()

# b = timeit.timeit("""channels_to_surface32(
#                                     red,
#                                     green,
#                                     blue,
#                                     alpha
#                                     )""",
#                   "from __main__ import channels_to_surface32, red, green, blue, alpha", number = 1000) / 1000
# print("channels_to_surface32", b)
#
#
# b = timeit.timeit("""channels_to_surface24(
#                                     red,
#                                     green,
#                                     blue,
#
#                                     )""",
#                   "from __main__ import channels_to_surface24, red, green, blue", number = 1000) / 1000
# print("channels_to_surface24", b)


background_1 = pygame.image.load("..\\Assets\\background_1.png").convert_alpha()
background_2 = pygame.image.load("..\\Assets\\background_2.png").convert_alpha()
surf  = compare_png32bit(background_1, background_2, 128)
b = timeit.timeit("""compare_png32bit(background_1, background_2, 128)""",
                  "from __main__ import compare_png32bit, background_1, background_2", number = 1000) / 1000
print("compare_png32bit", b)

surf = pygame.image.load("../Assets/px.png").convert_alpha()
#surf = smoothscale(surf, (800, 600))
print(surf.get_bytesize(), surf.get_bitsize())


arr = pygame.surfarray.pixels2d(surf)

# arra = numpy.empty((600, 800, 4), dtype=uint8, order='C')
new_array = unmapping_array(arr)
#surf = frombuffer(new_array, (800, 600), 'RGBA')
arr = mapping_array(new_array)
new_array = unmapping_array(arr)
surf = frombuffer(new_array, (400, 345), 'RGBA')

surf = pygame.image.load("../Assets/px.png").convert(32)
arr = pixels3d(surf) #.transpose(1, 0, 2)
print(get_rgb_channel_means(arr))
#arr=numpy.asarray(arr, dtype=float32)/255.0
print(analyze_image_channels(arr))
print(is_contiguous(surf, True))
diagnostics3d(numpy.ascontiguousarray(arr), show=True, analyze_colors=True)
del arr

from PygameShader.shader_gpu import *
surf = median_generic_filter_gpu(surf)

# print("TEST")
# print(new_array[0, 0, :])
# # # tmp = numpy.empty((800, 600), dtype=uint32, order='C')
# new_array = mapping_array(new_array.transpose(1, 0, 2), tmp_array=None, has_alpha=False)
# print(new_array[0, 0])
# #surf = frombuffer(new_array, (800, 600), 'RGBA')

# b = timeit.timeit("""unmapping_array(arr)""",
#                   "from __main__ import unmapping_array, arr", number = 1000) / 1000
# print("unmapping_array", b)

# def test1():
#     for j in range(345):
#         for i in range(400):
#             for k in range(3):
#                 #print(index3d_to_1d(i, j, k, 400, 3))
#                 # buffer[index3d_to_1d(i, j, k, 400, 3)] = arr[i, j, k]
#                 buffer[j * 400 * 3 + i * 3 + k] = arr[i, j, k]
# def test2():
#     for i in range(400):
#         for j in range(345):
#             for k in range(3):
#                 #print(index3d_to_1d(i, j, k, 400, 3))
#                 # buffer[index3d_to_1d(i, j, k, 400, 3)] = arr[i, j, k]
#                 buffer[j * 400 * 3 + i * 3 + k] = arr[i, j, k]
#
# b = timeit.timeit("test1()",
#                   "from __main__ import test1", number = 100) / 100
# print("test1", b)
# b = timeit.timeit("test2()",
#                   "from __main__ import test2", number = 100) / 100
# print("test2", b)
# surf = frombuffer(buffer, (w, h), "RGB")


#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
#
# alpha = pixels_alpha(surf)
# print(alpha.shape)
# print(alpha.flags)
# rgb = pixels3d(surf)
#
# tmp = numpy.ndarray((345, 400, 4), order='C', dtype=numpy.uint8)
# b = timeit.timeit("build_rgba_image(rgb, alpha, tmp_array=tmp)",
#                   "from __main__ import build_rgba_image, rgb, alpha, tmp", number = 1000) / 1000
# print("build_rgba_image", b)
#
# tmp = numpy.ndarray((345, 400, 4), order='C', dtype=numpy.uint8)
# surf = build_rgba_image(rgb, alpha, tmp_array=tmp)
#
# tmp = numpy.ndarray((345, 400, 3), order='C', dtype=numpy.uint8)
# b = timeit.timeit("alpha_to_surface(alpha, tmp, False)",
#                   "from __main__ import alpha_to_surface, alpha, tmp", number = 1000) / 1000
# print("alpha_to_surface", b)
# surf = alpha_to_surface(alpha, None, False)
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()



# TESTING PALETTE CHANGE
# BCK = pygame.image.load("../Assets/background2.jpg")
# BCK = pygame.transform.smoothscale(BCK, (805 , 808))
#
# palette = AMSTRAD_CPC.astype(uint8)
# t = timeit.timeit("palette_change(BCK, palette)",
#                    "from __main__ import palette_change, BCK, palette", number=10)
# print("palette_change : ", t/10)
#
# BCK = pygame.image.load("../Assets/background2.jpg").convert_alpha()
# BCK = pygame.transform.smoothscale(BCK, (805 , 808))
# palette_change(BCK, palette)
#
# surf = BCK



# BCK = pygame.image.load("../Assets/background2.jpg").convert()
# BCK = pygame.transform.smoothscale(BCK, (805 , 808))
#
# palette = AMSTRAD_CPC.astype(uint8)
# t = timeit.timeit("palette_quantize_cielab(BCK, palette)",
#                    "from __main__ import palette_quantize_cielab, BCK, palette", number=10)
# print("palette_quantize_cielab : ", t/10)

# BCK = pygame.image.load("../Assets/background2.jpg").convert(24)
# BCK = pygame.transform.smoothscale(BCK, (800 , 800))
# palette_quantize_cielab(BCK, palette)
#
# surf = BCK


# out = numpy.empty(len(IRIDESCENTCRYSTAL), dtype=uint32)
# i = 0
# for r, g, b in IRIDESCENTCRYSTAL:
#     v = rgb_to_int(r, g, b)
#     out[ i ] = v
#     i+=1
# surf = create_surface_from_palette(out)
# surf = smoothscale(surf, (640, 480))
#
#
# out = numpy.empty(len(AMSTRAD_CPC), dtype=uint32)
# i = 0
# for r, g, b in AMSTRAD_CPC:
#     v = rgb_to_int(r, g, b)
#     out[ i ] = v
#     i+=1
# surf = create_surface_from_palette(out, 640, 480)
#
#
# palette = make_palette(256, 1.8, 128.0, 1.0)
# surf = create_surface_from_palette(palette, 640, 480)


# surf = pygame.image.load("../Assets/background2.jpg").convert(24)
# temp = surf.copy()
#
# t = timeit.timeit("emboss1d(surf.get_width(), "
#                   "surf.get_height(), "
#                   "surf.get_view('0'), "b
#                   "temp.get_buffer(), "
#                   "surf.get_flags() & pygame.SRCALPHA)",
#     "from __main__ import emboss1d, surf, temp, pygame", number=100)
# print("emboss1d : ", t/100)
#
# surf = pygame.image.load("../Assets/background2.jpg").convert_alpha()
# temp = surf.copy()
# emboss1d(
#     surf.get_width(),
#     surf.get_height(),
#     surf.get_buffer(),
#     temp.get_buffer(),
#     surf.get_flags() & pygame.SRCALPHA
# )



# surf = pygame.image.load("../Assets/background2.jpg").convert_alpha()
# tmp = numpy.ascontiguousarray(
#             pygame.surfarray.array3d(surf).transpose(1, 0, 2)
#         )
#
# t = timeit.timeit(
#     "emboss_inplace(surf, tmp)",
#     "from __main__ import emboss_inplace, surf, tmp",
#     number=1000
# )
# print("emboss_inplace : ", t/1000)


# surf = pygame.image.load("../Assets/background2.jpg").convert()
# tmp = numpy.ascontiguousarray(
#             pygame.surfarray.array3d(surf).transpose(1, 0, 2)
#         )
# emboss_inplace(
#     surf,
#     tmp
# )
#
# surf = pygame.image.load("../Assets/background2.jpg").convert(32)
# surf = emboss_gray(
#     surf
# )
#
# surf = pygame.image.load("../Assets/background2.jpg").convert(24)
# surf = bilateral(surf, 16.0, 18.0)
# t = timeit.timeit(
#     "bilateral(surf, 16.0, 18.0)",
#     "from __main__ import bilateral, surf",
#     number=100
# )
# print("bilateral : ", t/100)
#
# surf = pygame.image.load("../Assets/background2.jpg").convert(32)
#
# t = timeit.timeit(
#     "convert_27(surf)",
#     "from __main__ import convert_27, surf",
#     number=100
# )
# print("convert_27 : ", t/100)


# surf = pygame.image.load("../Assets/background2.jpg").convert(32)
#
# t = timeit.timeit(
#     "pixelation(surf)",
#     "from __main__ import pixelation, surf",aaa
#     number=100
# )
# print("pixelation : ", t/100)
#
# surf = pygame.image.load("../Assets/background2.jpg").convert(32)
# surf = pixelation(surf)w

# 0.08
# surf = pygame.image.load("../Assets/background2.jpg").convert()
#
# t = timeit.timeit(
#     "dithering_atkinson1d(surf.get_width(), surf.get_height(), surf.get_buffer())",
#     "from __main__ import dithering_atkinson1d, surf",
#     number=100
# )
# print("dithering_atkinson1d : ", t/100)
#
#
# surf = pygame.image.load("../Assets/background2.jpg").convert()
#
# t = timeit.timeit(
#     "dithering_atkinson(surf)",
#     "from __main__ import dithering_atkinson, surf",
#     number=100
# )
# print("dithering_atkinson : ", t/100)
# surf = pygame.image.load("../Assets/background2.jpg").convert()
# surf = dithering_atkinson(surf)

# surf = pygame.image.load("../Assets/background2.jpg").convert_alpha()
# w, h = surf.get_size()
# arr = surf.get_buffer()
# # arr = dithering1d_cp(w, h, arr, True)
# t = timeit.timeit(
#     "dithering1d_cp(w, h, arr, True)",
#     "from __main__ import dithering1d_cp, w, h, arr",
#     number=100
# )
# print("dithering1d_cp : ", t/100)
#
#
# surf = pygame.image.load("../Assets/background2.jpg").convert(24)
# w, h = surf.get_size()
# arr = surf.get_buffer()
# print(len(arr.raw))
# arr = dithering1d_cp(w, h, arr, False)
# surf = frombuffer(arr, (w, h), 'BGR')

# surf = pygame.image.load("../Assets/background2.jpg").convert_alpha()
# t = timeit.timeit(
#     "dithering_inplace(surf)",
#     "from __main__ import dithering_inplace, surf",
#     number=100
# )
# print("dithering_inplace : ", t/100)

# surf = pygame.image.load("../Assets/background2.jpg").convert()
# surf = smoothscale(surf, (1024, 800))
#
# dithering_inplace(surf)

# surf = pygame.image.load("../Assets/background2.jpg").convert_alpha()
# BLOOD_MASK = numpy.asarray(pygame.surfarray.pixels_alpha(surf) / 255.0, numpy.float32)
# # blood(surf, BLOOD_MASK, 0.5)
# t = timeit.timeit(
#     "blood(surf, BLOOD_MASK, 0.5)",
#     "from __main__ import blood, surf, BLOOD_MASK",
#     number=100
# )
# print("blood : ", t/100)
#
# surf = pygame.image.load("../Assets/background2.jpg").convert_alpha()
# t = timeit.timeit(
#     "redscale(surf)",
#     "from __main__ import redscale, surf",
#     number=100
# )
# print("redscale : ", t/100)
# surf = pygame.image.load("../Assets/background2.jpg").convert(32)
# redscale(surf)
#
#
# surf = pygame.image.load("../Assets/background2.jpg").convert_alpha()
# t = timeit.timeit(
#     "bluescale(surf)",
#     "from __main__ import bluescale, surf",
#     number=100
# )
# print("bluescale : ", t/100)
# surf = pygame.image.load("../Assets/background2.jpg").convert(32)
# bluescale(surf)
#
# surf = pygame.image.load("../Assets/background2.jpg").convert_alpha()
# surf = smoothscale(surf, (800, 600))
# f_model = fisheye_footprint(800, 600, 400, 300)
# fisheye(surf, f_model)
#
# surf = pygame.image.load("../Assets/background2.jpg").convert_alpha()
# surf = smoothscale(surf, (800, 600))
#
# t = timeit.timeit(
#     "fisheye(surf, f_model)",
#     "from __main__ import fisheye, surf, f_model",
#     number=100
# )
# print("fisheye : ", t/100)

# surf = pygame.image.load("../Assets/background2.jpg").convert_alpha()
#
# t = timeit.timeit(
#     "tv_scan(surf )",
#     "from __main__ import tv_scan, surf",
#     number=1000
# )
# print("tv_scan : ", t/1000)

# surf = pygame.image.load("../Assets/background2.jpg").convert()
# surf = smoothscale(surf, (800, 600))
#
# t = timeit.timeit(
#     "wave(surf, 0.78, 12 )",
#     "from __main__ import wave, surf",
#     number=1000
# )
# print("wave : ", t/1000)


# surf = pygame.image.load("../Assets/background2.jpg").convert_alpha()
# surf = smoothscale(surf, (800, 600))
#
# t = timeit.timeit(
#     "wave32(surf, 0.78, 12 )",
#     "from __main__ import wave32, surf",
#     number=1000
# )
# print("wave32 : ", t/1000)



#
# surf = pygame.image.load("../Assets/background2.jpg").convert(24)
# temp = surf.copy()
#
# t = timeit.timeit("emboss1d(surf.get_width(), surf.get_height(), surf.get_view('0'), temp.get_buffer(), False)",
#     "from __main__ import emboss1d, surf, temp", number=100)
# print("emboss1d : ", t/100)
#
# surf = pygame.image.load("../Assets/background2.jpg").convert(24)
# temp = surf.copy()
# emboss1d(
#     surf.get_width(),
#     surf.get_height(),
#     surf.get_view("0"),
#     temp.get_buffer(),
#     False
# )


# rgb = pixels3d(surf)
# alpha = pixels_alpha(surf)
# print(rgb.shape)
# print(rgb.flags)
# print(is_contiguous(surf, True))
# print(alpha.shape)
# print(alpha.strides)
#
# print(is_array_contiguous(rgb, True))



# rgb_contiguous = numpy.ascontiguousarray(numpy.asarray(surf.get_buffer()).reshape(400, 345, 4))#rgb)
# buffer1d = bufferize(rgb_contiguous)

# buffer1d = compose_rgba(rgb, alpha, transpose=False)

# buff = bufferize(numpy.ascontiguousarray(rgb))

# arr = unbufferize(buff, 400, 345, 4)
# buff = bufferize(arr)


# buff = numpy.ascontiguousarray(rgb.transpose(1, 0, 2))
# buff = numpy.ascontiguousarray(rgb)

# buff = rgb
# b = timeit.timeit("bufferize(buff)",
#                   "from __main__ import bufferize, buff", number = 10000) / 10000
# print("bufferize", b)
# buff = bufferize(numpy.ascontiguousarray(rgb.transpose(1, 0, 2)))

# buff = numpy.ascontiguousarray(rgb.transpose(1, 0, 2))

# print(buff.strides)
# print(rgb.strides)

# buff = bufferize(rgb)
# transposed_buf = numpy.empty(buff.size, order='C', dtype=numpy.uint8)
# transpose_image_buffer(345, 400, 3, buff, transposed_buf)
# #transposed_buf = bufferize(rgb.transpose(1, 0, 2))
#
# b = timeit.timeit("transpose_image_buffer(345, 400, 3, buff, transposed_buf)",
#                   "from __main__ import transpose_image_buffer, buff, transposed_buf", number = 10000) / 10000
# print("bgr_buffer_transpose", b)

# b = timeit.timeit("bufferize(rgb)",
#                   "from __main__ import bufferize, rgb", number = 10000) / 10000
# print("bufferize", b)



# buff = unbufferize(buff, 345, 400, 3)


# b = timeit.timeit("unbufferize(buff, 345, 400, 3)",
#                   "from __main__ import unbufferize, buff", number = 10000) / 10000
# print("unbufferize", b)
#
# b = timeit.timeit("numpy.asarray(buff).reshape(345, 400, 3)",
#                   "from __main__ import numpy, buff", number = 10000) / 10000
# print("reshape", b)

#
#
# b = timeit.timeit("bufferize(buffer1d)",
#                   "from __main__ import bufferize, buffer1d", number = 10000) / 10000
# print("bufferize", b)

# buff = bufferize(rgb)
#
# b = timeit.timeit("blur1d(transposed_buf, 345, 400, npass=1, format_32=False)",
#                   "from __main__ import blur1d, transposed_buf", number = 10000) / 10000
# print("blur1d", b)
#
# buff = bufferize(rgb)
# transposed_buf = numpy.empty(buff.size, order='C', dtype=numpy.uint8)
# transpose_image_buffer(345, 400, 3, buff, transposed_buf)
# blur1d(transposed_buf, 345, 400, npass=5, format_32=False)

# arr = pixels3d(surf)
# blur3d(arr, 4)
# b = timeit.timeit("blur3d(arr)",
#                   "from __main__ import blur3d, arr", number = 1000) / 1000
# print("blur3d", b)

# surf = gauss_filter24(surf)
#
# b = timeit.timeit("gauss_filter24(surf)",
#                   "from __main__ import gauss_filter24, surf", number = 1000) / 1000
# print("gauss_filter24", b)

# blur1d(surf.get_buffer(), 400, 345, 1, True)
# b = timeit.timeit("blur1d(surf.get_buffer(), 400, 345, 1, True)",
#                   "from __main__ import blur1d, surf", number = 1000) / 1000
# print("blur1d", b)

# surf = pygame.image.load("../Assets/px.png").convert()
# arr = blur1d_cp(surf.get_buffer(), 400, 345, 10, True)
# # b = timeit.timeit("blur1d_cp(surf.get_buffer(), 400, 345, 1, False)",
# #                   "from __main__ import blur1d_cp, surf", number = 1000) / 1000
# # print("blur1d_cp", b)
# surf = pygame.image.frombuffer(arr, (400, 345), "RGBA")
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = gaussian_blur32(surf, 5)
# b = timeit.timeit("gaussian_blur32(surf)",
#                   "from __main__ import gaussian_blur32, surf", number = 100) / 100
# print("gaussian_blur32", b)
#
#
# surf = pygame.image.load("../Assets/px.png").convert(24)
# surf = gaussian_blur24(surf, 5)
# b = timeit.timeit("gaussian_blur24(surf)",
#                   "from __main__ import gaussian_blur24, surf", number = 100) / 100
# print("gaussian_blur24", b)


# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = canny3d(pixels3d(surf), 0, 20)
# b = timeit.timeit("canny3d(pixels3d(surf))",
#                   "from __main__ import canny3d, pixels3d, surf", number = 1000) / 1000
# print("canny3d", b)


# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# heatmap(surf, True)
# b = timeit.timeit("heatmap(surf, True)",
#                   "from __main__ import heatmap, surf", number = 1000) / 1000
# print("heatmap", b)
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# heatmap(surf, True)


# surf = pygame.image.load("../Assets/background.jpg").convert(32)
# b = timeit.timeit("bgr(surf)",
#                   "from __main__ import bgr, surf", number = 1000) / 1000
# print("bgr", b)

def get_surface_flags(surface):
    """
    Return a dictionary of all enabled pygame Surface flags.
    """
    possible_flags = {
        "SWSURFACE": pygame.SWSURFACE,
        "HWSURFACE": getattr(pygame, "HWSURFACE", 0),
        "SRCALPHA": pygame.SRCALPHA,
        "RLEACCEL": pygame.RLEACCEL,
        "PREALLOC": getattr(pygame, "PREALLOC", 0),
    }

    flags = surface.get_flags()

    return {
        name: bool(flags & value)
        for name, value in possible_flags.items()
        if value != 0
    }


#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# b = timeit.timeit("bgr_copy(surf)",
#                   "from __main__ import bgr_copy, surf", number = 1000) / 1000
# print("bgr_copy", b)
# #
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = bgr_copy(surf)
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# arr = surf.get_buffer()
# b = timeit.timeit("bgr_1d(arr), True",
#                   "from __main__ import bgr_1d, arr", number = 1000) / 1000
# print("bgr_1d", b)
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# arr = surf.get_buffer()
# bgr_1d(arr, True)
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# arr = surf.get_buffer()
# b = timeit.timeit("bgr_1d_copy(arr), True",
#                   "from __main__ import bgr_1d_copy, arr", number = 1000) / 1000
# print("bgr_1d_copy", b)
#
# surf = pygame.image.load("../Assets/px.png").convert(24)
# arr = surf.get_buffer()
#
# arr = bgr_1d_copy(arr, False)
# surf = frombuffer(arr, (400, 345), "BGR")
#
# surf = pygame.image.load("../Assets/px.png").convert(24)
# b = timeit.timeit("brg(surf)",
#                   "from __main__ import brg, surf", number = 1000) / 1000
# print("brg", b)
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# b = timeit.timeit("grey(surf)",
#                   "from __main__ import grey, surf", number = 1000) / 1000
# print("grey", b)
# surf = pygame.image.load("../Assets/background.jpg").convert()
# grey(surf)
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# b = timeit.timeit("grey_copy(surf)",
#                   "from __main__ import grey_copy, surf", number = 1000) / 1000
# print("grey_copy", b)
# surf = pygame.image.load("../Assets/px.png").convert()
# surf = grey_copy(surf)
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# grey_3d(pixels3d(surf))
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# b = timeit.timeit("sepia(surf)",
#                   "from __main__ import sepia, surf", number = 1000) / 1000
# print("sepia", b)
# surf = pygame.image.load("../Assets/px.png")
# sepia(surf)
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# arr = surf.get_buffer()
# bytesize = surf.get_bytesize()
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# b = timeit.timeit("sepia_1d_cp(arr, bytesize, True)",
#                   "from __main__ import sepia_1d_cp, arr, bytesize", number = 1000) / 1000
# print("sepia_1d_cp", b)
# surf = pygame.image.load("../Assets/px.png")
# arr = surf.get_buffer()
# bytesize = surf.get_bytesize()
# arr = sepia_1d_cp(arr, bytesize, True)
# surf = frombuffer(arr, (surf.get_width(), surf.get_height()), "RGBA")
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# b = timeit.timeit("sepia_copy(surf)",
#                   "from __main__ import sepia_copy, surf", number = 1000) / 1000
# print("sepia_copy", b)
# surf = pygame.image.load("../Assets/px.png").convert(24)
# surf= sepia_copy(surf)
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# arr = surf.get_buffer()
# bytesize = surf.get_bytesize()
# b = timeit.timeit("sepia_1d(arr, bytesize, True)",
#                   "from __main__ import sepia_1d, arr, bytesize", number = 1000) / 1000
# print("sepia_1d", b)
# surf = pygame.image.load("../Assets/px.png").convert()
# arr = surf.get_buffer()
# bytesize = surf.get_bytesize()
# sepia_1d(arr, bytesize, True)
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# arr = pixels3d(surf)
# b = timeit.timeit("sepia3d(arr)",
#                   "from __main__ import sepia3d, arr", number = 1000) / 1000
# print("sepia3d", b)
# surf = pygame.image.load("../Assets/px.png").convert(32)
# arr = pixels3d(surf)
# sepia3d(arr)


# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# b = timeit.timeit("median(surf,  kernel_size=3, fast=False, mode=0)",
#                   "from __main__ import median, surf", number = 100) / 100
# print("median", b)

# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# median(surf, kernel_size=9, fast=False, reduce_factor=2, mode=1)
#
# surf = pygame.image.load("../Assets/px.png").convert()
# b = timeit.timeit("swirl(surf, 45)",
#                   "from __main__ import swirl, surf", number = 1000) / 1000
# print("swirl", b)
#
#
# surf = pygame.image.load("../Assets/px.png").convert()
# swirl(surf, 10)


#
# surf = pygame.image.load("../Assets/px.png").convert(24)
# buff = surf.get_buffer()
# bytesize = surf.get_bytesize()
# # hsl1d(buff, 0.1, bytesize, False)
#
# b = timeit.timeit("hsl1d(buff, 0.1, bytesize, False)",
#                   "from __main__ import hsl1d,buff, bytesize", number = 1000) / 1000
# print("hsl1d", b)
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# buff = surf.get_buffer()
# bytesize = surf.get_bytesize()
# hsl1d(buff, 0.01, bytesize, True)
# del buff
#
#
# surf = pygame.image.load("../Assets/px.png").convert(24)
# buff = surf.get_buffer()
# bytesize = surf.get_bytesize()
#
#
# b = timeit.timeit("hsl1d_cp(buff, 0.1, bytesize, False)",
#                   "from __main__ import hsl1d_cp,buff, bytesize", number = 1000) / 1000
# print("hsl1d_cp", b)
#
# surf = pygame.image.load("../Assets/px.png").convert(24)
# buff = surf.get_buffer()
# w = surf.get_width()
# h = surf.get_height()
# bytesize = surf.get_bytesize()
# buff = hsl1d_cp(buff, 0.001, bytesize, False)
#
# surf = pygame.image.frombuffer(buff, (w, h), "BGR")
# del buff
#
#
# surf = pygame.image.load("../Assets/px.png").convert(24)
# buff = pixels3d(surf)
# b = timeit.timeit("hsl3d(buff, 0.1)",
#                   "from __main__ import hsl3d, buff", number = 1000) / 1000
# print("hsl3d", b)
# del buff
#
#
# surf = pygame.image.load("../Assets/px.png").convert(24)
# buff = pixels3d(surf)
# hsl3d(buff, 0.01)
# del buff

# surf = pygame.image.load("../Assets/px.png").convert(24)
# buff = surf.get_buffer()
# w = surf.get_width()
# h = surf.get_height()
# arr = hsv1d_cp(buff, 0.1, surf.get_bytesize(), False)
# surf = pygame.image.frombuffer(arr, (w, h), "BGR")
# bytesize = surf.get_bytesize()
# b = timeit.timeit("hsv1d_cp(buff, 0.1, bytesize, False)",
#                   "from __main__ import hsv1d_cp, buff, bytesize, surf", number = 1000) / 1000
# print("hsv1d_cp", b)
# del arr
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# buff = surf.get_buffer()
# w = surf.get_width()
# h = surf.get_height()
#
# has_alpha = surf.get_flags() & pygame.SRCALPHA
# bytesize = surf.get_bytesize()
# arr = hsv1d_cp(buff, 0.052, bytesize, has_alpha)
# if bytesize == 4:
#     pixel_format = "BGRA"
# else:
#     pixel_format = "BGR"
#
# surf = pygame.image.frombuffer(arr, (w, h), pixel_format)



# surf = pygame.image.load("../Assets/px.png").convert()
# surf = smoothscale(surf, (800, 600))
# b = timeit.timeit("bpf_c(surf, 128)",
#                   "from __main__ import bpf_c, surf", number = 1000) / 1000
# print("bpf_c", b)
#
# surf = pygame.image.load("../Assets/px.png").convert()
# surf = smoothscale(surf, (800, 600))
# b = timeit.timeit("bpf_raw_c(surf, 128)",
#                   "from __main__ import bpf_raw_c, surf", number = 1000) / 1000
# print("bpf_raw_c", b)

# surf = pygame.image.load("../Assets/px.png").convert()
# surf = smoothscale(surf, (800, 600))
# b = timeit.timeit("saturation(surf, 0.3)",
#                   "from __main__ import saturation, surf", number = 1000) / 1000
# print("saturation", b)
#
# surf = pygame.image.load("../Assets/px.png").convert()
# surf = smoothscale(surf, (800, 600))
# saturation(surf, 0.3)


# surf = pygame.image.load("../Assets/px.png").convert()
# surf = smoothscale(surf, (800, 600))
# buffer = surf.get_buffer()
# b = timeit.timeit("saturation1d(buffer, 0.3, 4)",
#                   "from __main__ import saturation1d, buffer", number = 1000) / 1000
# print("saturation1d", b)
#
# surf = pygame.image.load("../Assets/px.png").convert()
# surf = smoothscale(surf, (800, 600))
# buffer = surf.get_buffer()
# saturation1d(buffer, 0.3, 4)
#
# del buffer




# surf = pygame.image.load("../Assets/px.png").convert(24)
# b = timeit.timeit("median_fast(surf, kernel_size=5, reduce_factor=2 )",
#                   "from __main__ import median_fast, surf", number = 100) / 100
# print("median_fast", b)
# surf = pygame.image.load("../Assets/px.png").convert(24)
# median_fast(surf, kernel_size=7, reduce_factor=1 )



# b = timeit.timeit("median_inplace_1d_c(surf.get_buffer(), kernel_size=5)",
#                   "from __main__ import median_inplace_1d_c, surf", number = 100) / 100
# print("median_inplace_1d_c", b)
#
# surf = pygame.image.load("../Assets/px.png").convert(24)
# median_inplace_1d_c(surf.get_buffer(), kernel_size=9 )

#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# b = timeit.timeit("median_hist1d(surf, kernel_size=5)",
#                   "from __main__ import median_hist1d, surf", number = 100) / 100
# print("median_hist1d", b)
# surf = pygame.image.load("../Assets/px.png").convert()
# median_hist1d(surf, kernel_size=7)


# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# b = timeit.timeit("painting(surf)",
#                   "from __main__ import painting, surf", number = 10) / 10
# print("painting", b)
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# painting(surf)
#
# b = timeit.timeit("sobel_1d(400, 345, surf.get_buffer(), format_32=True)",
#                   "from __main__ import sobel_1d, surf", number = 1000) / 1000
# print("sobel_1d", b)
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# sobel_1d(400, 345, surf.get_buffer(), format_32=True, threshold=64, greyscale=True)
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# b = timeit.timeit("sobel(surf)",
#                   "from __main__ import sobel, surf", number = 1000) / 1000
# print("sobel", b)
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# sobel(surf, greyscale=True)
#
#
#
# surf = pygame.image.load("../Assets/px.png").convert()
# chromatic_inplace(surf, 0, 0, fx = 0.02)
#
#
# surf = pygame.image.load("../Assets/background.jpg").convert()
# b = timeit.timeit("bpf(surf, 128)",
#                   "from __main__ import bpf, surf", number = 1000) / 1000
# print("bpf", b)
#
#
# surf = pygame.image.load("../Assets/background.jpg").convert()
# surf = smoothscale(surf, (800, 600))
# b = timeit.timeit("blur(surf, 1)",
#                   "from __main__ import blur, surf", number = 1000) / 1000
# print("blur", b)
# surf = pygame.image.load("../Assets/background.jpg").convert()
# surf = smoothscale(surf, (800, 600))
# blur(surf, 1)
#
# surf = pygame.image.load("../Assets/background.jpg").convert()
# surf = smoothscale(surf, (650, 600))
# surf1 = pygame.image.load("../Assets/px.png").convert()
# surf1 = smoothscale(surf1, (650, 600))
# blend_add_array(pixels3d(surf), pixels3d(surf1))
# b = timeit.timeit("blend_add_array(pixels3d(surf), pixels3d(surf1))",
#                   "from __main__ import blend_add_array, surf1, surf, pixels3d", number = 1000) / 1000
# print("blend_add_array", b)
# surf = pygame.image.load("../Assets/background.jpg").convert()
# surf = smoothscale(surf, (650, 600))
# surf1 = pygame.image.load("../Assets/px.png").convert()
# surf1 = smoothscale(surf1, (650, 600))
# blend_add_array(pixels3d(surf), pixels3d(surf1))

# arr = numpy.ascontiguousarray(pixels3d(surf))
# tmp = numpy.full((650, 600), 255, dtype=uint8)
# saturation_mask_inplace((arr), 0.5, tmp, 650, 600)
#
# b = timeit.timeit("saturation_mask_inplace((arr), 0.5, tmp, 650, 600)",
#                   "from __main__ import saturation_mask_inplace, arr, tmp", number = 1000) / 1000
# print("saturation_mask_inplace", b)

#
# surf = pygame.image.load("../Assets/px.png").convert(24)
# surf = smoothscale(surf, (650, 600))
# b = timeit.timeit("bpf24_c2(surf, threshold=64, transpose=False)",
#                   "from __main__ import bpf24_c2, surf", number = 1000) / 1000
# print("bpf24_c2", b)
# surf = pygame.image.load("../Assets/px.png")
# surf = smoothscale(surf, (650, 650))
# surf, arr = bpf24_c2(surf, threshold=32, transpose=False)


# surf = pygame.image.load("../Assets/background.jpg").convert(24)
# # surf = smoothscale(surf, (650, 650))
# b = timeit.timeit("bloom_effect_array24_c2(surf, 128)",
#                   "from __main__ import bloom_effect_array24_c2, surf", number = 1000) / 1000
# print("bloom_effect_array24_c2", b)
# surf = pygame.image.load("../Assets/background.jpg").convert(24)
# surf = smoothscale(surf, (800, 600))
# surf = bloom_effect_array24_c2(surf, 128)


# surf = pygame.image.load("../Assets/background.jpg").convert(24)
# surf = smoothscale(surf, (650, 650))
# surf1 = pygame.image.load("../Assets/px.png").convert_alpha()
# surf1 = smoothscale(surf1, (650, 650))
# surf = blend(surf, surf1, 50)
# b = timeit.timeit("blend(surf, surf1, 50)",
#                   "from __main__ import blend, surf, surf1", number = 1000) / 1000
# print("blend", b)
#
#
# surf = pygame.image.load("../Assets/background.jpg").convert(24)
# surf = smoothscale(surf, (650, 650))
# surf1 = pygame.image.load("../Assets/px.png").convert_alpha()
# surf1 = smoothscale(surf1, (650, 650))
# surf = blend1d(650, 650, tobytes(surf1, 'RGB'), tobytes(surf, 'RGB'), 50, 'RGB(X)')
# b = timeit.timeit("blend1d(650, 650, tobytes(surf1, 'RGB'), tobytes(surf, 'RGB'), 50, 'RGB(X)')",
#                   "from __main__ import blend1d, surf, surf1, tobytes, pixels3d", number = 100) / 100
# print("blend1d", b)
#
# surf = pygame.image.load("../Assets/background.jpg").convert(24)
# surf = smoothscale(surf, (650, 650))
# surf1 = pygame.image.load("../Assets/px.png").convert_alpha()
# surf1 = smoothscale(surf1, (650, 650))
# surf = blend1d(650, 650, tobytes(surf1, 'RGB'), tobytes(surf, 'RGB'), 50, 'BGR(X)')
#
# surf = pygame.image.load("../Assets/background.jpg").convert(24)
# surf = smoothscale(surf, (650, 650))
# surf1 = pygame.image.load("../Assets/px.png").convert_alpha()
# surf1 = smoothscale(surf1, (650, 650))
# b = timeit.timeit("blend_inplace(surf1, surf, 50)",
#                   "from __main__ import blend_inplace, surf, surf1", number = 100) / 100
# print("blend_inplace", b)
#
# surf1 = pygame.image.load("../Assets/background.jpg").convert(32)
# surf1 = smoothscale(surf, (800, 600))
# surf = pygame.image.load("../Assets/Aliens.jpg").convert(32)
# surf = smoothscale(surf, (800, 600))
# blend_inplace(surf, surf1, 100)
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 600))
# rgb_array = mirroring_array(pixels3d(surf))
# surf = make_surface(rgb_array)
#
# arr = pixels3d(surf)
# b = timeit.timeit("mirroring_array(arr)",
#                   "from __main__ import mirroring_array, pixels3d, arr", number = 1000) / 1000
# print("mirroring_array", b)
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 600))
# Luma_GreyScale(surf)
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 600))
# b = timeit.timeit("invert(surf)",
#                   "from __main__ import invert, surf", number = 1000) / 1000
# print("invert", b)
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 600))
# invert(surf)
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 600))
# arr = surf.get_buffer()
# invert1d(arr, True)
# b = timeit.timeit("invert1d(arr, True)",
#                   "from __main__ import invert1d, arr", number = 1000) / 1000
# print("invert1d", b)
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 600))
# arr = surf.get_buffer()
# invert1d(arr, True)
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# b = timeit.timeit("invert_copy(surf)",
#                   "from __main__ import invert_copy, surf", number = 1000) / 1000
# print("invert_copy", b)
# surf = pygame.image.load("../Assets/px.png").convert()
# surf = smoothscale(surf, (800, 800))
# surf = invert_copy(surf)
#
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 800))
# arr = surf.get_buffer()
# b = timeit.timeit("invert1d_cp(arr, True)",
#                   "from __main__ import invert1d_cp, arr", number = 1000) / 1000
# print("invert1d_cp", b)
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 800))
# arr = invert1d_cp(pixels3d(surf).transpose(1, 0, 2).flatten(), False)
# surf = pygame.image.frombuffer(arr, (800, 800), "BGR")
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 800))
# hsl_effect(surf, 0.5)
# b = timeit.timeit("hsl_effect(surf, 0.5)",
#                   "from __main__ import hsl_effect, surf", number = 1000) / 1000
# print("hsl_effect", b)
#
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 800))
# arr = surf.get_buffer()
# b = timeit.timeit("hsl1d(arr, 0.5, True)",
#                   "from __main__ import hsl1d, arr", number = 1000) / 1000
# print("hsl1d", b)
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 800))
# arr = surf.get_buffer()
# hsl1d(arr, 0.5, True)
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 800))
# arr = surf.get_buffer()
# b = timeit.timeit("hsl1d_cp(arr, 0.5, True)",
#                   "from __main__ import hsl1d_cp, arr", number = 1000) / 1000
# print("hsl1d_cp", b)
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 800))
# arr = surf.get_buffer()
# arr = hsl1d_cp(arr, 0.5, True)
# surf = frombuffer(arr, (800, 800), 'BGRA')
#
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 800))
#
# b = timeit.timeit("sharpen(surf)",
#                   "from __main__ import sharpen, surf", number = 1000) / 1000
# print("sharpen", b)
# surf = pygame.image.load("../Assets/px.png")
# surf = smoothscale(surf, (800, 800))
# sharpen(surf)
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 800))
# w, h = surf.get_size()
# arr = surf.get_buffer()
#
# b = timeit.timeit("sharpen_1d_cp(w, h, arr, True)",
#                   "from __main__ import sharpen_1d_cp, arr, w, h", number = 1000) / 1000
# print("sharpen_1d_cp", b)
#
# surf = pygame.image.load("../Assets/px.png")
# surf = smoothscale(surf, (800, 800))
# arr = surf.get_buffer()
# arr = sharpen_1d_cp(w, h, arr, True)
# surf = frombuffer(arr, (w, h), "RGBA")
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 800))
# w, h = surf.get_size()
# arr = surf.get_buffer()
#
# b = timeit.timeit("sharpen_1d(w, h, arr, True)",
#                   "from __main__ import sharpen_1d, arr, w, h", number = 1000) / 1000
# print("sharpen_1d", b)
#
# surf = pygame.image.load("../Assets/px.png")
# surf = smoothscale(surf, (800, 800))
# arr = surf.get_buffer()
# sharpen_1d(w, h, arr, True)


# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf1 = pygame.image.load("../Assets/background.jpg").convert()
# surf = smoothscale(surf, (800, 800))
# surf1 = smoothscale(surf1, (800, 800))
#
# b = timeit.timeit("alpha_blending(surf, surf1)",
#                   "from __main__ import alpha_blending, surf, surf1", number = 1000) / 1000
# print("alpha_blending", b)
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf1 = pygame.image.load("../Assets/film_strip2.png").convert_alpha()
# surf = smoothscale(surf, (800, 800))
# surf1 = smoothscale(surf1, (800, 800))
# surf = alpha_blending(surf, surf1)


#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 800))
# b = timeit.timeit("dithering(surf)",
#                   "from __main__ import dithering, surf", number = 100) / 100
# print("dithering", b)
#
# surf = pygame.image.load("../Assets/background.jpg").convert()
# surf = dithering(surf)
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 800))
# w, h = surf.get_size()
# arr = surf.get_buffer()
#
#
# b = timeit.timeit("dithering1d(w, h, arr, surf.get_bytesize(), True)",
#                   "from __main__ import dithering1d, arr, w, h, surf", number = 100) / 100
# print("dithering1d", b)
#
# surf = pygame.image.load("../Assets/background.jpg").convert()
# arr = surf.get_buffer()
# w, h = surf.get_size()
# dithering1d(w, h, arr, surf.get_bytesize(), surf.get_flags() & pygame.SRCALPHA)
#
#
#
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 800))
# b = timeit.timeit("brightness(surf, 0.3)",
#                   "from __main__ import brightness, surf", number = 1000) / 1000
# print("brightness", b)
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# # grey(surf)
# brightness(surf, 0.8)

# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 600))
#
# t = timeit.timeit('sobel_fast(surf, threshold=64, factor=1)',
#                   'from __main__ import sobel_fast, surf', number=1000)
# print("sobel_fast", t/1000)

# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 800))
# buff = surf.get_buffer()
# bytesize = surf.get_bytesize()
# b = timeit.timeit("brightness1d(buff, 0.3, bytesize, True)",
#                   "from __main__ import brightness1d, buff, bytesize", number = 1000) / 1000
# print("brightness1d", b)
# surf = pygame.image.load("../Assets/px.png").convert(24)
# surf = smoothscale(surf, (800, 800))
#
# brightness1d(surf.get_buffer(), 0.5, surf.get_bytesize(), False)
#
#
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 800))
# buff = surf.get_buffer()
# bytesize = surf.get_bytesize()
# b = timeit.timeit("brightness1d_copy(buff, 0.3, bytesize, True)",
#                   "from __main__ import brightness1d_copy, bytesize, buff", number = 1000) / 1000
# print("brightness1d_copy", b)
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# surf = smoothscale(surf, (800, 800))
# bytesize = surf.get_bytesize()
# arr = brightness1d_copy(surf.get_buffer(), 0.2, bytesize, True)
# surf = frombuffer(arr, (800, 800), 'BGRA')

#
# print(len(arr))
# print(numpy.asarray(arr).flags)
# arr = numpy.frombuffer(arr, dtype=uint8) #, offset=1300)
# print(arr.strides)
#
# print(len(arr))
# surf = frombuffer(arr, (32, 32), 'RGB')


#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# arr = pixels3d(surf)
# b = timeit.timeit("sepia_3d(arr)",
#                   "from __main__ import sepia_3d, arr", number = 1000) / 1000
# print("sepia_3d", b)
# surf = pygame.image.load("../Assets/px.png").convert(24)
# arr = pixels3d(surf)
# sepia_3d(arr)



# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# b = timeit.timeit("grey_2d(surf)",
#                   "from __main__ import grey_2d, surf", number = 1000) / 1000
# print("grey_2d", b)
# surf = pygame.image.load("../Assets/background.jpg").convert()
# grey_2d(surf)


# surf = frombuffer(transposed_buf, (345, 400), "RGB")
#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# arr = numpy.array(surf.get_buffer())
# print(arr.shape)
# print(arr.flags)
#
# b = timeit.timeit("surf.get_buffer()",
#                   "from __main__ import surf", number = 10000) / 10000
# print("get_buffer", b)

# b = timeit.timeit("rgb.flatten()",
#                   "from __main__ import rgb", number = 10000) / 10000
# print("flatten", b)

# del rgb, arr

# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# buff = surf.get_buffer()
# arr = numpy.array(buff).reshape(h, w, 4)
# print(arr.shape)
# # surf = frombuffer(arr, (w, h), "BGRA")
# new_arr = RemoveAlpha(arr) # .transpose(1, 0, 2))
#
# surf = frombuffer(new_arr, (w, h), "BGR")

# new_arr = RemoveAlpha(arr)
# surf = frombuffer(new_arr, (w, h), "RGB")
# # surf = make_surface(new_arr)
#
# b = timeit.timeit("RemoveAlpha(arr)",
#                   "from __main__ import RemoveAlpha, arr", number = 1000) / 1000
# print("RemoveAlpha", b)
#
#
# surf = pygame.image.load("../Assets/px.png").convert(24)
# w = 800
# h = 800
# arr = pixels3d(surf)
# b = timeit.timeit("resize_array(arr, w, h)",
#                   "from __main__ import resize_array, arr, w, h", number = 1000) / 1000
# print("resize_array", b)
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# arr = pixels3d(surf)
# arr = resize_array(arr, 800, 800, False)
# surf = frombuffer(arr, (800, 800), "RGB")

#
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# bytesize = surf.get_bytesize()
# w, h = surf.get_size()
# has_alpha = surf.get_flags() & pygame.SRCALPHA
# arr = surf.get_buffer()
# b = timeit.timeit("resize1d(arr, w, h, 800, 800, bytesize)",
#                   "from __main__ import resize1d, arr, w, h, bytesize", number = 1000) / 1000
# print("resize1d", b)
# surf = pygame.image.load("../Assets/px.png").convert_alpha()
# bytesize = surf.get_bytesize()
# w, h = surf.get_size()
# has_alpha = surf.get_flags() & pygame.SRCALPHA
# arr = surf.get_buffer()
# arr = resize1d(arr, w, h, 800, 800, bytesize)
# surf = frombuffer(arr, (800, 800), "BGRA")
#
#
# surf = pygame.image.load("../Assets/px.png").convert(24)
# buff = surf.get_buffer()
# print(len(buff.raw), surf.get_size())
# # surf = pygame.image.load("../Assets/img.jpg").convert(24)
# # im = pygame.image.load("../Assets/px.png").convert(24)
# # im = pygame.transform.smoothscale(im, (1280, 1024))
# spectrum = render_visible_spectrum(640, 480, 0.5)

#init_crt_flicker()
surf_cp = surf.copy()
free_mem = get_gpu_free_mem()
print(f"Available GPU memory: {free_mem / (1024 ** 2):.2f} MB")

i = 0
# surf = pygame.image.load("../Assets/background2.jpg").convert_alpha()
while 1:
    pygame.event.pump()

    SCREEN.fill((100, 100, 100))

    surf = median_generic_filter_gpu(surf)

    #tv_scan(surf, space=5, frame=i, interlaced = True)

    # im = scroll_surface(im, dx=1, dy=0)

    # arr = pixels3d(surf)
    # roll3d_inplace(arr, dx = 0, dy = 1, format_32=False)
    # del arr

    # buff = scroll_buffer(buff, 1, 0, surf.get_height(), surf.get_width(), 3)
    # surf = frombuffer(buff, (w, h), "BGR")
    # SCREEN.blit(im, (0, 0))
    SCREEN.blit(surf, (0, 0))
    surf = surf_cp.copy()

    pygame.display.flip()
    i+= 1




a = 0
b = 0
c = 0
d = 0
for i in range(10):
    a = timeit.timeit("_randf(0.0, 1.0)", "from __main__ import _randf", number=10000)/10000
    print(a)
    c += a
print("avg randf", c / 10)

for i in range(10):
    b = timeit.timeit("_randi(1, 100)", "from __main__ import _randi", number=10000)/10000
    print(b)
    d +=b
print("avg randi: ", d / 10)

d = 0
for i in range(10):
    b = timeit.timeit("randRangeFFast(0.0, 1.0)", "from __main__ import randRangeFFast", number=10000)/10000
    print(randRangeFFast(-1.0, 10.0))
    # print(b)
    d +=b
print("avg randRangeFFast : ", d / 10)


d = 0
for i in range(10):
    b = timeit.timeit("randRangeTLSFast(0.0, 1.0)", "from __main__ import randRangeTLSFast", number=10000)/10000
    print(randRangeTLSFast(-10, 10))
    # print(b)
    d +=b
print("avg randRangeTLSFast: ", d / 10)


BCK = pygame.image.load("../Assets/background2.jpg").convert()
BCK = pygame.transform.smoothscale(BCK, (805 , 808))
BCK_COPY = BCK.copy()
array_cp = pygame.surfarray.pixels3d(BCK_COPY)
tmp_v = numpy.ascontiguousarray(numpy.zeros(
 (BCK.get_width()*BCK.get_height(),
 IRIDESCENTCRYSTAL.shape[0]), dtype=float32
))
t = timeit.timeit("palette_change(BCK, IRIDESCENTCRYSTAL, tmp_v)",
                    "from __main__ import palette_change, BCK, IRIDESCENTCRYSTAL, tmp_v", number=10)
print("cython : ", t/10)


BCK = pygame.image.load("../Assets/background2.jpg").convert()
t = timeit.timeit("bgr(BCK)",
                    "from __main__ import bgr, BCK", number=10)
print("cython : ", t/10)

while 1:

    pass





im = pygame.image.load("../Assets/background.jpg").convert_alpha()
im = pygame.transform.smoothscale(im, (800, 600))
im1 = pygame.image.load("../Assets/Aliens.jpg").convert_alpha()
im1 = pygame.transform.smoothscale(im1, (800, 600))

from PygameShader.BlendFlags import *


from PygameShader.misc import *
# import timeit
# from random import randint
#
# n = 1000
# nums = numpy.array([randint(0, 255) for i in range(n)], dtype=uint8)
# #bubble_sort(nums, len(nums))
# t = timeit.timeit('bubble_sort(nums, len(nums))',
#      'from __main__ import bubble_sort, nums', number=n)
# print(t/n)
# nums = numpy.array([randint(0, 255) for i in range(n)], dtype=uint8)
# t = timeit.timeit('insertion_sort(nums, len(nums))',
#      'from __main__ import insertion_sort, nums', number=n)
# print(t/n)
#
# nums = numpy.array([randint(0, 255) for i in range(n)], dtype=uint8)
# t = timeit.timeit('partition_cython(nums, 0, len(nums))',
#      'from __main__ import partition_cython, nums', number=n)
# print(t/n)
#
#
# nums = numpy.array([randint(0, 255) for i in range(n)], dtype=uint8)
# t = timeit.timeit('_quick_sort(nums, 0, len(nums))',
#      'from __main__ import _quick_sort, nums', number=n)
# print(t/n)
#
# nums = numpy.array([randint(0, 255) for i in range(n)], dtype=uint8)
# t = timeit.timeit('heap_sort(nums, len(nums))',
#      'from __main__ import heap_sort, nums', number=n)
# print(t/n)
#
# print(nums)
# raise SystemExit


# t = timeit.timeit('blit_s(im, im1, (0, 0))',
#      'from __main__ import im1, im, blit_s', number=1000)
# print(t/1000)
# t = timeit.timeit('im.blit(im1, (0, 0))',
#      'from __main__ import im, im1', number=1000)
# print(t/1000)

# blit_s(im, im1, (100, 100))
# im.blit(im1, (0, 0))

# t = timeit.timeit('invert_gpu(im)',
#       'from __main__ import im, invert_gpu', number=100)
# print(t/100)
#
# t = timeit.timeit('invert1d_gpu(im)',
#       'from __main__ import im, invert1d_gpu', number=100)
# print(t/100)
# t = timeit.timeit('invert1d_gpu_inplace(im)',
#       'from __main__ import im, invert1d_gpu_inplace', number=100)
# print(t/100)
# rgb_array = pixels3d(im)
# t = timeit.timeit('invert_inplace_cupy(rgb_array)',
#       'from __main__ import im, invert_inplace_cupy, rgb_array', number=100)
# print(t/100)

# t = timeit.timeit('invert_buffer_gpu_inplace(im.get_buffer())',
#       'from __main__ import im, invert_buffer_gpu_inplace, im', number=100)
# print(t/100)
# t = timeit.timeit('invert_rgb_array_inplace(rgb_array)',
#       'from __main__ import im, invert_rgb_array_inplace, rgb_array', number=100)
# print(t/100)

# t = timeit.timeit('sepia_gpu(im)',
#       'from __main__ import im, sepia_gpu', number=100)
# print(t/100)

# t = timeit.timeit('sepia_inplace_cupy(rgb_array)',
#       'from __main__ import rgb_array, sepia_inplace_cupy', number=100)
# print(t/100)


# invert1d_gpu_inplace(im)
# im = sepia_gpu(im1)
# sepia_inplace_cupy(rgb_array)

# grid, block = block_grid(im1.get_width(), im1.get_height())
# print(grid, block)
# t = timeit.timeit('sepia_buffer(grid, block, 800, 600, im1.get_buffer())',
#       'from __main__ import grid, block, sepia_buffer, im1', number=100)
# print(t/100)
# sepia_buffer(grid, block, 800, 600, im1.get_buffer(), True)

# t = timeit.timeit('bpf_gpu(im1)',
#       'from __main__ import bpf_gpu, im1', number=100)
# print(t/100)
# im1 = bpf_gpu(im1)
#
# t = timeit.timeit('bpf_inplace_gpu(grid, block, im1)',
#       'from __main__ import grid, block, bpf_inplace_gpu, im1', number=100)
# print(t/100)


# bpf_inplace_gpu(grid, block, im1)


# t = timeit.timeit('bpf_buffer_gpu(grid, block, 800, 600, im1.get_buffer())',
#       'from __main__ import grid, block, bpf_buffer_gpu, im1', number=100)
# print(t/100)
# bpf_buffer_gpu(grid, block, 800, 600, im1.get_buffer(), format_32 = False)

# t = timeit.timeit('grayscale_gpu(im1)',
#       'from __main__ import grid, block, grayscale_gpu, im1', number=100)
# print(t/100)
# im1 = grayscale_gpu(im1)

# t = timeit.timeit('grayscale_lum_gpu(im1)',
#       'from __main__ import grid, block, grayscale_lum_gpu, im1', number=100)
# print(t/100)
# im1 = grayscale_lum_gpu(im1)

# t = timeit.timeit('median_filter_gpu(im1)',
#       'from __main__ import grid, block, median_filter_gpu, im1', number=2)
# print(t/100)
# im1 = median_filter_gpu(im1, size_=5)

# t = timeit.timeit('median_generic_filter_gpu(im1)',
#       'from __main__ import grid, block, median_generic_filter_gpu, im1', number=2)
# print(t/100)
# im1 = median_generic_filter_gpu(im1, size_=5)

# t = timeit.timeit('gaussian_5x5_gpu(im1)',
#       'from __main__ import grid, block, gaussian_5x5_gpu, im1', number=100)
# print(t/100)
# im1 = gaussian_5x5_gpu(im1)

# t = timeit.timeit('gaussian_3x3_gpu(im1)',
#       'from __main__ import grid, block, gaussian_3x3_gpu, im1', number=100)
# print(t/100)
# im1 = gaussian_3x3_gpu(im1)

# t = timeit.timeit('sobel_gpu(im1)',
#       'from __main__ import grid, block, sobel_gpu, im1', number=100)
# print(t/100)
# im1 = sobel_gpu(im1)

# t = timeit.timeit('hsv_gpu(im1, 0.1, grid, block)',
#       'from __main__ import grid, block, hsv_gpu, im1', number=100)
# print(t/100)
# im1 = hsv_gpu(im1, 0.5, grid, block)


im1_copy = im1.copy()

#im.blit(im1, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
# blend_add_surface(im, im1)

# t = timeit.timeit('blend_add_surface(im, im1)',
#        'from __main__ import blend_add_surface, im, im1', number=1000)
# print(t/1000)
#
# t = timeit.timeit('im.blit(im1, (0, 0), special_flags=pygame.BLEND_RGB_ADD)',
#        'from __main__ import im, im1, pygame', number=1000)
# print(t/1000)

# blend_sub_surface(im, im1)
# t = timeit.timeit('blend_sub_surface(im, im1)',
#        'from __main__ import blend_sub_surface,im, im1', number=1000)
# print(t/1000)

# blend_min_surface(im, im1)
# t = timeit.timeit('blend_min_surface(im, im1)',
#        'from __main__ import blend_min_surface,im, im1', number=1000)
# print(t/1000)


# blend_sub_bgra_inplace(im.get_buffer(), im1.get_buffer())
# t = timeit.timeit('blend_sub_bgra_inplace(im.get_buffer(), im1.get_buffer())',
#        'from __main__ import blend_sub_bgra_inplace, im, im1', number=1000)
# print(t/1000)

# blend_min_bgra_inplace(im.get_buffer(), im1.get_buffer())
# t = timeit.timeit('blend_min_bgra_inplace(im.get_buffer(), im1.get_buffer())',
#         'from __main__ import blend_min_bgra_inplace, im, im1', number=1000)
# print(t/1000)


#blend_max_bgra_inplace(im.get_buffer(), im1.get_buffer())
# t = timeit.timeit('blend_max_bgra_inplace(im.get_buffer(), im1.get_buffer())',
#         'from __main__ import blend_max_bgra_inplace, im, im1', number=1000)
# print(t/1000)

grid, block = block_grid(800, 600)
sepia_buffer_gpu(grid, block, 800, 600, im.get_buffer(), format_32=True)

n = 0
delta = 0.001
CLOCK = pygame.time.Clock()
while 1:
    pygame.event.pump()


    SCREEN.fill((100, 100, 100))



    #SCREEN.blit(im, (0, 0))

    SCREEN.blit(im, (0, 0))
    pygame.display.flip()


    pygame.display.set_caption(
        "p %s fps value %s" % (round(CLOCK.get_fps(), 2), round(n, 2)))
    CLOCK.tick()


blur1d(
    im.get_buffer(),
    800, 600,
    npass = 1,
    format_32 = False
    )

t = timeit.timeit('blur1d(\
    im.get_buffer(),\
    800, 600,\
    npass = 1,\
    format_32 = False\
    )',
     'from __main__ import blur1d, im', number=100)
print(t/100)




#0.0015819088999996893
#0.0010254600999760441

# 0.001606974700000137
# 0.0011042894999845885
source = pygame.image.load('../Assets/px.png').convert_alpha()
source = pygame.transform.smoothscale(source, (800, 600))

# source = pygame.transform.smoothscale(source, (800, 600))
# bgr_buffer_transpose(800, 600, source.get_buffer())
# t = timeit.timeit('bgr_buffer_transpose(800, 600, source.get_buffer())',
#      'from __main__ import bgr_buffer_transpose, source', number=1000)
# print(t/1000)
#
# tmp = numpy.empty(800*600*3, dtype=numpy.uint8)
# t = timeit.timeit('bgr_buffer_transpose(800, 600, source.get_buffer(), tmp)',
#      'from __main__ import bgr_buffer_transpose, source, tmp', number=1000)
# print(t/1000)


# arr = pixels3d(source)
#
# palette = make_palette(800, 6, 255, 2)
# print(type(palette))
# surface = create_surface_from_palette(palette)

tmp_array = numpy.empty(800*600*4, dtype=numpy.uint8)
rgb_array = bytearray(array3d(source).tobytes())




alpha_array = bytearray(pixels_alpha(source).tobytes())

buffer3d = combine_rgba_buffers(800, 600, rgb_array, alpha_array, tmp_array, True)


t = timeit.timeit('generate_spectrum_surface(800, 600)',
     'from __main__ import generate_spectrum_surface', number=1000)
print(t/1000)

arr = pixels_alpha(source)
t = timeit.timeit('normalize_2d_array(arr)',
     'from __main__ import normalize_2d_array, arr', number=1000)
print(t/1000)

t = timeit.timeit('combine_rgba_buffers(800, 600,'\
    'rgb_array, alpha_array, tmp_array, False)',
     'from __main__ import combine_rgba_buffers, rgb_array, alpha_array, tmp_array', number=100)
print(t/100)

t = timeit.timeit('combine_rgba_buffers(800, 600,'\
    'rgb_array, alpha_array, tmp_array, True)',
     'from __main__ import combine_rgba_buffers, rgb_array, alpha_array, tmp_array', number=100)
print(t/100)

# surface = pygame.image.frombuffer(
#     numpy.ascontiguousarray(
#         numpy.asarray(
#             buffer3d).reshape(800, 600, 4).transpose(1, 0, 2)),
#     (800, 600), "RGBA")
surface = pygame.image.frombuffer(buffer3d, (800, 600), 'RGBA')

while 1:
    pygame.event.pump()

    buffer3d = combine_rgba_buffers(800, 600, rgb_array, alpha_array, tmp_array, True)
    # surface = pygame.image.frombuffer(buffer3d, (800, 600), 'RGBA')
    surface = generate_spectrum_surface(800, 600)
    SCREEN.fill((0, 0, 0))
    SCREEN.blit(surface, (0, 0))

    pygame.display.flip()


# t = timeit.timeit('get_rgb_channel_means(arr)',
#      'from __main__ import get_rgb_channel_means, arr', number=1000)
# print(t/1000)


# t = timeit.timeit('array3d_stats(arr)',
#      'from __main__ import array3d_stats, arr', number=100)
# print(t/100)
# {'red_mean': 0.15414102375507355,
# 'red_std_dev': 0.26621025800704956,
# 'green_mean': 0.09604772180318832,
# 'green_std_dev': 0.1582203507423401,
# 'blue_mean': 0.16421684622764587,
# 'blue_std_dev': 0.2290326952934265}
# print(array3d_stats(arr))


# import cProfile
# cProfile.run('get_rgb_channel_means(arr)', sort='cumulative')

raise SystemExit

# im = scale(im, (800, 600))
# w, h = im.get_width(), im.get_height()
# invert1d(im.get_buffer())
# arr = invert1d_cp(im.get_buffer())
# # numpy.ndarray(shape=w*h*3, dtype=numpy.uint8, order='C', buffer=im.get_view('0').raw))
# im = pygame.image.frombuffer(arr, (w,h), 'RGB')

# 0.02189
# t = timeit.timeit('invert1d(im.get_buffer())',
#      'from __main__ import invert1d, im', number=100)
# print(t/100)
# t = timeit.timeit('invert3d(pixels3d(im))',
#      'from __main__ import invert3d, im, pixels3d', number=100)
# print(t/100)
# t = timeit.timeit('invert1d_cp(im.get_buffer())',
#      'from __main__ import invert1d_cp, im', number=100)
# print(t/100)
# t = timeit.timeit('mirroring(im)',
#      'from __main__ import mirroring, im', number=1000)
# print(t/1000)

# t = timeit.timeit("hsl_effect(im, 0.5)",
#      'from __main__ import hsl_effect, im', number=100)
# print(t/100)
# hsl_effect(im, -0.5)

#
# t = timeit.timeit("numpy.bck_cp(im.get_view('3'))",
#      'from __main__ import numpy, im', number=1000)
# print(t/1000)
# t = timeit.timeit("numpy.ndarray(shape=(800, 600, 3), dtype=numpy.uint8, buffer=numpy.asarray(im.get_view('0')).reshape(800, 600, 3))",
#      'from __main__ import numpy, im', number=1000)
# print(t/1000)
# t = timeit.timeit("numpy.ndarray(shape=(800, 600, 3), dtype=numpy.uint8, buffer=numpy.asarray(im.get_buffer()).reshape(800, 600, 3))",
#      'from __main__ import numpy, im', number=100)
# print(t/100)
# t = timeit.timeit("numpy.ndarray(shape=(800, 600, 3), dtype=numpy.uint8, buffer=numpy.bck_cp(im.get_buffer(), dtype=numpy.uint8, copy=False).reshape(800, 600, 3))",
#      'from __main__ import numpy, im', number=100)
# print(t/100)
#
# t = timeit.timeit("numpy.ndarray(shape=(800, 600, 3), dtype=numpy.uint8, buffer=array_1d_to_3d(im.get_buffer(), 800, 600, 3))",
#      'from __main__ import numpy, im, array_1d_to_3d', number=100)
# print(t/100)
# t = timeit.timeit("numpy.ndarray(shape=(800, 600, 3), dtype=numpy.uint8, buffer=im.get_buffer())", # .reshape(800, 600, 3))",
#      'from __main__ import numpy, im', number=1000)
# print(t/1000)

# while 1:
#     pygame.event.pump()
#     SCREEN.fill((0, 0, 0))
#     SCREEN.blit(bck, (0, 0))
#     SCREEN.blit(im, (0, 0))
#     pygame.display.flip()







#
# im = pygame.image.load("../Assets/px.png")
#
# w, h = im.get_width(), im.get_height()
# # e = pixels3d(im).transpose(1, 0, 2).flatten()
# # e = pixels3d(im).transpose(1, 0,2).reshape(w*h*3)
# e = array_3d_to_1d(pixels3d(im))
#
# t = timeit.timeit('pixels3d(im).transpose(1, 0, 2).flatten()', 'from __main__ import pixels3d, im', number=1000)
# print(t/1000)
# t = timeit.timeit('pixels3d(im).transpose(1, 0, 2).reshape(w*h*3)', 'from __main__ import pixels3d, im, w, h', number=1000)
# print(t/1000)
# t = timeit.timeit('array_3d_to_1d(pixels3d(im))', 'from __main__ import array_3d_to_1d, pixels3d, im', number=1000)
# print(t/1000)
#
# print(len(e), w, h)
# #import skimage as ski
# #e = ski.io.imread("../Assets/px.png").transpose(1, 0, 2)
# #print(e.shape)
# #f = array_3d_to_1d(e)
# f = grey_1d_cp(e, False)
# im = pygame.image.frombuffer(f, (w, h), "RGB")
# # im = pygame.image.frombuffer(numpy.ascontiguousarray(numpy.bck_cp(g).transpose(1, 0, 2)), (w, h), "RGBA")
# # surf = pygame.image.frombuffer(arr, (w, h), 'RGBA')



# while 1:
#     pygame.event.pump()
#     SCREEN.fill((0, 0, 0))
#     SCREEN.blit(bck, (0, 0))
#     SCREEN.blit(im, (0, 0))
#     pygame.display.flip()




#
# im = pygame.image.load("../Assets/background.jpg").convert()
#
# w, h = im.get_width(), im.get_height()

# arr = bytearray(pixels3d(im).transpose(1, 0, 2).tobytes())
# arr = bytearray(arr.raw)



# grey(im)
# grey_3d(pixels3d(im))
# grey_3d(numpy.asarray(im.get_view('0'), dtype=uint8).reshape(w, h, 4))
# arr = numpy.frombuffer(im.get_view('0'), dtype=uint8)
# print(type(arr), arr.shape, len(arr))
# grey_1d(numpy.frombuffer(im.get_view('0'), dtype=uint8), True)

#
# a = im.get_buffer()
# print(len(a.raw), w, h)
# grey_1d(im.get_buffer(), True)
# grey_1d(im.get_view('0'), True)

# b = numpy.ascontiguousarray(im.get_view('2')).tobytes()
# c = numpy.ascontiguousarray(im.get_view('3')).tobytes()
#d = numpy.asarray(im.get_view('3'), dtype=uint8)

#
#
# im = pygame.image.load("../Assets/px.png")
#
# w, h = im.get_width(), im.get_height()
# e = pixels3d(im)
# import skimage as ski
# e = ski.io.imread("../Assets/px.png").transpose(1, 0, 2)
# print(e.shape)
#
# f = array_3d_to_1d(e)
# g = array_1d_to_3d(f, w, h, 4)
# print(g.shape)
# t = timeit.timeit('array_3d_to_1d(e)', 'from __main__ import array_3d_to_1d, e', number=1000)
# print(t/1000)
# t = timeit.timeit('array_1d_to_3d(f, w, h, 4)', 'from __main__ import array_1d_to_3d, f, w, h', number=1000)
# print(t/1000)
#
# grey_1d(f, True)
#
# im = pygame.image.frombuffer(f, (w, h), "RGBA")
# # im = pygame.image.frombuffer(numpy.ascontiguousarray(numpy.bck_cp(g).transpose(1, 0, 2)), (w, h), "RGBA")
# # surf = pygame.image.frombuffer(arr, (w, h), 'RGBA')
#
# while 1:
#     pygame.event.pump()
#     SCREEN.fill((0, 0, 0))
#     SCREEN.blit(bck, (0, 0))
#     SCREEN.blit(im, (0, 0))
#     pygame.display.flip()




# im = pygame.image.load("../Assets/px.png").convert_alpha()
im = pygame.image.load("../Assets/px.png").convert()
# im = pygame.image.load("../Assets/background.jpg").convert() #.convert_alpha()
a = im.get_buffer()
print(len(a.raw))


im = pygame.transform.smoothscale(im, (800, 600))
im_copy = im.copy()
bck = pygame.transform.smoothscale(bck, (800, 600))
BCK = pygame.transform.smoothscale(BCK, (800, 600)).convert()
# im = im.convert(32, RLEACCEL)
w, h = im.get_width(), im.get_height()
# arr = bytearray(pixels3d(im).transpose(1, 0, 2).tobytes())

blood_surface = pygame.image.load("../Assets/redvignette.png").convert_alpha()
blood_surface = smoothscale(blood_surface, (WIDTH, HEIGHT))
BLOOD_MASK = numpy.asarray(pixels_alpha(blood_surface) / 255.0, numpy.float32)




# bgr(im)
# im = bgr_copy(im)
# arr = brg_1d_cp(arr)
# im = grey_copy(im)
# im = sepia_copy(im)
# median_grayscale(im, 8)
# median(im, 4, False)


# toto = numpy.frombuffer(pygame.image.tostring(im, "RGBA_PREMULT"), dtype=numpy.float32)
# print(len(toto))
# toto = pygame.image.frombuffer(toto.reshape(200, 100, 4), (200, 100), "RGBA")


# toto = alpha_blending(im, BCK)
# alpha_blending_inplace(im, BCK)
# im = blend_1d_c(im.get_buffer(), BCK.get_buffer(), 800, 600, 90, True)

# bgr_array = pixels3d(im)
# print(bgr_array.shape)
# bgr_array[:800,:10,0] = 128
# bgr_array[:10,:600,1] = 100
#
# alpha_array = pixels_alpha(im)
# alpha_array[:800,:10] = 255
# alpha_array[:10, :600] = 255
# bgr_array = compose_rgba(bgr_array, alpha_array, transpose_=True)
#
# # bgr_array = numpy.zeros((800, 600, 4),dtype=numpy.uint8)
# # bgr_array[:800,:10,0] = 128
# # bgr_array[:10,:600,1] = 100
# # bgr_array[:, :, 3] = 190
# bgr_array = scale_array(bgr_array, 800, 400)
# print(bgr_array.shape)

# print(arr.shape)

# arr = im.get_view('2')  # Convert to BGR
# arr = bytearray(arr.raw)
# bgr_1d(arr, False)
# print(arr[:3])
# arr = bgr_1d_cp(arr, False)
# t = timeit.timeit('bgr_1d(arr, False)', 'from __main__ import bgr_1d, arr', number=1000)
# print(t/1000)
# t = timeit.timeit('bgr(im)', 'from __main__ import bgr, im', number=1000)
# print(t/1000)
# t = timeit.timeit('bgr_1d_cp(arr, False)', 'from __main__ import bgr_1d_cp, arr', number=1000)
# print(t/1000)
# t = timeit.timeit('bgr_copy(im)', 'from __main__ import bgr_copy, im', number=1000)
# print(t/1000)
# t = timeit.timeit('median_grayscale(im)', 'from __main__ import median_grayscale, im', number=100)
# print(t/100)
# t = timeit.timeit('median(im, 2, True)', 'from __main__ import median, im', number=100)
# print(t/100)
# print(t/100)
# t = timeit.timeit('scale_array(bgr_array, 900, 900)', 'from __main__ import scale_array,bgr_array', number=1000)
# print(t/1000)
#
# t = timeit.timeit('alpha_blending(im, BCK)', 'from __main__ import alpha_blending, im, BCK', number=100)
# print(t/100)
# t = timeit.timeit('alpha_blending_inplace(im, BCK)', 'from __main__ import alpha_blending_inplace, im, BCK', number=100)
# print(t/100)
# t = timeit.timeit('blend(im, BCK, 50)', 'from __main__ import blend, im, BCK', number=100)
# print(t/100)
# t = timeit.timeit('blend_1d_c(im.get_buffer(), BCK.get_buffer(), 800, 600, 10, True)',
#                   'from __main__ import blend_1d_c, im, BCK', number=100)
# print(t/100)
# t = timeit.timeit('wave32(im, 5 * math.pi / 180.0 + 2*2/180.0, 5)',
#                   'from __main__ import wave32, im, math', number=100)
# print(t/100)
# t = timeit.timeit('swirl(im, 180)',
#                   'from __main__ import swirl, im', number=100)
# print(t/100)
# t = timeit.timeit('brightness(im, 0.2)',
#                   'from __main__ import brightness, im', number=1000)
# print(t/1000)
# t = timeit.timeit('brightness_copy(im, 0.2)',
#                   'from __main__ import brightness_copy, im', number=1000)
# print(t/1000)

# t = timeit.timeit('bloom(im, 128, True)',
#                   'from __main__ import bloom, im', number=100)
# print(t/100)
#
# t = timeit.timeit('bpf_c(im, 128)',
#                   'from __main__ import bpf_c, im', number=1000)
# print(t/1000)

#
# t = timeit.timeit('dithering(im)',
#                   'from __main__ import dithering, im', number=100)
# print(t/100)

# t = timeit.timeit('color_reduction(im, 8)',
#                   'from __main__ import color_reduction, im', number=1000)
# print(t/1000)
# t = timeit.timeit('sobel(im)',
#                   'from __main__ import sobel, im', number=1000)
# print(t/1000)
# t = timeit.timeit('sobel_fast(im)',
#                   'from __main__ import sobel_fast, im', number=1000)
# print(t/1000)

# surf = pygame.image.frombuffer(bgr_array, (400, 800), 'RGBA')

# t = timeit.timeit('brightness_exclude(im, 0.2, (0, 0, 0))',
#                   'from __main__ import brightness_exclude, im', number=1000)
# print(t/1000)

# t = timeit.timeit('hsl_effect(im, 0.1)',
#                   'from __main__ import hsl_effect, im', number=1000)
# print(t/1000)

# t = timeit.timeit('brightness(im, 0.8)',
#                   'from __main__ import brightness, im', number=1000)
# print(t/1000)

# t = timeit.timeit('saturation(im, 0.8)',
#                   'from __main__ import saturation, im', number=1000)
# print(t/1000)
# t = timeit.timeit('brightness_copy(im, 0.2)',
#                   'from __main__ import brightness_copy, im', number=1000)
# print(t/1000)
# t = timeit.timeit('brightness_bpf(im, 0.2)',
#                   'from __main__ import brightness_bpf, im', number=1000)
# print(t/1000)

# t = timeit.timeit('saturation1d(im.get_buffer(), 0.8, True)',
#                   'from __main__ import saturation1d, im', number=1000)
# print(t/1000)
# arr = bytearray(tostring(im, 'RGB', False))
# t = timeit.timeit('saturation1d_cp(arr, 0.5, True)',
#                   'from __main__ import saturation1d_cp, arr', number=1000)
# print(t/1000)

bw = pygame.image.load("../Assets/radial4.png").convert_alpha()
bw = pygame.transform.smoothscale(bw, (w, h))
# bw = pixels_alpha(bw).transpose(1, 0)
arr = pixels_alpha(bw)/255.0

# t = timeit.timeit('saturation_mask(arr, 0.9, bw)',
#                   'from __main__ import saturation_mask, arr, bw', number=1000)
# print(t/1000)
# t = timeit.timeit('saturation_mask_inplace(arr, 0.9, bw, h, w)',
#                   'from __main__ import saturation_mask_inplace, arr, bw, h, w', number=1000)
# print(t/1000)


# t = timeit.timeit('bpf(im, 128)',
#                   'from __main__ import bpf, im', number=1000)
# print(t/1000)

b = 2.0
# t = timeit.timeit('heatconvection(im, abs(b) * random.uniform(20.0, 80.0), 0, sigma = 2.0, mu = 0.0)',
#                   'from __main__ import heatconvection, b, numpy, random, im', number=1000)
# print(t/1000)


# t = timeit.timeit('horizontal_glitch(im, 0.5, 0.08, 10 % 20)',
#                   'from __main__ import horizontal_glitch, im', number=1000)
# print(t/1000)

# t = timeit.timeit('bloom(im, 128, True)',
#                   'from __main__ import bloom, im', number=100)
# print(t/100)
#
# t = timeit.timeit('shader_bloom_fast(im, 128)',
#                   'from __main__ import shader_bloom_fast, im', number=100)
# print(t/100)
#
# t = timeit.timeit('shader_bloom_fast1(im, threshold_=20, smooth_=1)',
#                   'from __main__ import shader_bloom_fast1, im', number=100)
# print(t/100)


# model = fisheye_footprint(800, 800, 400, 400)
#
# t = timeit.timeit('fisheye_footprint(800, 800, 400, 400)', 'from __main__ import fisheye_footprint', number=100)
# print(t/100)
#
#
# t = timeit.timeit('fisheye(im, model)', 'from __main__ import fisheye, model, im', number=100)
# print(t/100)

#t = timeit.timeit('split_channels_inplace(im, 10)', 'from __main__ import split_channels_inplace, im', number=100)
#print(t/100)

# t = timeit.timeit('blood(SCREEN, BLOOD_MASK, 0.5)', 'from __main__ import blood, SCREEN, BLOOD_MASK', number=100)
# print(t/100)

# k = array3d(im)
# t = timeit.timeit('mirroring_array(k)', 'from __main__ import mirroring_array, k', number=100)
# print(t/100)

# t = timeit.timeit('mirroring(im)', 'from __main__ import mirroring, im', number=100)
# print(t/100)

# t = timeit.timeit('sharpen(im)', 'from __main__ import sharpen, im', number=100)
# print(t/100)
# #
# t = timeit.timeit('sharpen32(im)', 'from __main__ import sharpen32, im', number=100)
# print(t/100)

# t = timeit.timeit("sharpen_1d(w, h, im.get_view('0'), True)", 'from __main__ import sharpen_1d, im, w, h', number=100)
# print(t/100)
# t = timeit.timeit("sharpen_1d(w, h, im.get_view('0'), False)", 'from __main__ import sharpen_1d, im, w, h', number=100)
# print(t/100)
#
#
# t = timeit.timeit("sharpen_1d_cp(w, h, im.get_view('0'), True)",
#                   'from __main__ import sharpen_1d_cp, im, w, h', number=100)
# print(t/100)
# t = timeit.timeit("sharpen_1d_cp(w, h, im.get_view('0'), False)",
#                   'from __main__ import sharpen_1d_cp, im, w, h', number=100)
# print(t/100)

# dirt_lens_image = [
#             pygame.image.load("../Assets/Bokeh__Lens_Dirt_9.jpg").convert(),
#             pygame.image.load("../Assets/Bokeh__Lens_Dirt_38.jpg").convert(),
#             pygame.image.load("../Assets/Bokeh__Lens_Dirt_46.jpg").convert(),
#             pygame.image.load("../Assets/Bokeh__Lens_Dirt_50.jpg").convert(),
#             pygame.image.load("../Assets/Bokeh__Lens_Dirt_54.jpg").convert(),
#             pygame.image.load("../Assets/Bokeh__Lens_Dirt_67.jpg").convert()
#         ]
#
# lens = dirt_lens_image[0]
# lens = pygame.transform.scale(lens, (w, h)).convert()
# t = timeit.timeit("dirt_lens(im, flag=BLEND_RGB_ADD, lens_model=lens, light=0.01)",
#                   'from __main__ import dirt_lens, im, BLEND_RGB_ADD, lens', number=100)
# print(t/100)


# t = timeit.timeit("dithering(im)",
#                   'from __main__ import dithering, im', number=100)
# print(t/100)



# t = timeit.timeit("dithering1d(w, h,im.get_buffer(), True)",
#                   'from __main__ import dithering1d,w, h, im', number=100)
# print(t/100)


# buff = pygame.image.tobytes(im, "RGBA")
# t = timeit.timeit("dithering1d_cp(w, h,buff, True)",
#                   'from __main__ import dithering1d_cp,w, h,buff', number=100)
# print(t/100)


# t = timeit.timeit("dithering_atkinson1d(w, h, im.get_buffer(), True)",
#                   'from __main__ import dithering_atkinson1d, w, h, im', number=100)
# print(t/100)


# t = timeit.timeit("blend(im, bck, 20)", 'from __main__ import blend, im, bck', number=1000)
# print(t/1000)

# t = timeit.timeit("blend1d(w, h, im.get_buffer(), BCK.get_buffer(), 50, False)",
#                   'from __main__ import blend1d, w, h, im, BCK', number=1000)
# print(t/1000)

b1 = bytearray(tostring(im, 'RGB', False))
b2 =bytearray(tostring(BCK, 'RGB', False))
t = timeit.timeit("blend1d(w, h, b1, b2, 50, 'RGB(X)', False)",
                  'from __main__ import blend1d, w, h, b1, b2', number=1000)
print(t/1000)



im = im_copy.copy()
# print(im.get_bitsize())
# print(im.get_bytesize())
# print(im.get_flags())
# print(im.get_blendmode())
#print(numpy.frombuffer(im.get_buffer().raw, dtype=uint8).reshape(w, h, 4)[:,:,0])


f_model = fisheye_footprint(w=w, h=h, centre_x=w >> 1, centre_y=h >> 1)


i = 0
while 1:
    pygame.event.pump()
    SCREEN.fill((50, 0, 0))
    SCREEN.blit(bck, (0, 0))
    # wave(im, 5 * math.pi / 180.0 + i*2/180.0, 5)
    # swirl_inplace(im, i)
    # im1 = chromatic(im, 400, 300, .5, fx=0.1)
    # im = brightness_copy(im, 0.5)
    # bloom(im, 128)
    # im = dithering(im)
    # color_reduction(im, 2)
    # sobel_fast(im)
    # brightness(im, -0.5)  # 0.0008222032000048784
    # brightness3d(pixels3d(im), -0.5)
    # im = brightness1d_copy(im.get_buffer(), -0.5, True)
    # im = pygame.image.frombuffer(im, (w, h), "RGBA")
    # brightness_exclude(im, 0.3, (0, 0, 0))
    # hsl_effect(im, 0.1)
    # saturation(im, 0.8)  # 0.002020168400005787
    # im = brightness_copy(im, 0.5)  # 0.0027852815999940502
    # brightness1d(im.get_buffer(), 0.2, format_32=True)
    # brightness_bpf(im, 0.2, bpf_threshold=220)
    # saturation1d(im.get_buffer(), 0.8, True)

    # arr = bytearray(tostring(im, 'RGB', False)) # Convert to BGR
    # im = saturation1d_cp(arr, 0.5, False)
    # im = pygame.image.frombuffer(im, (w, h), "RGB")

    # im = saturation_mask(array3d(im), 0.9, bw)
    # print(im.get_size())


    # saturation_mask_inplace(pixels3d(im), 0.9, bw, h, w)
    # print(im.get_size())
    # b = math.cos(i * 3.14 / 180.0) * random.uniform(0, 2)
    # heatconvection(im,
    #                abs(b) * random.uniform(20.0, 80.0),
    #                0,
    #                sigma = 2.0,  # random.uniform(0.8, 4),
    #                mu = 0.0
    #                )

    # horizontal_glitch(im, 0.1, 0.08, i % 50)
    # bloom(im, 255-i%255, True)
    # im = shader_bloom_fast(im, 255-i%255)
    # shader_bloom_fast1(im, threshold_=255-i%255, smooth_=1, saturation_=False)
    # fisheye(im, f_model)
    # split_channels_inplace(im, 10)

    # im = mirroring_array(pixels3d(im))
    # im = make_surface(im)
    # mirroring(im)
    # sharpen(im)
    # sharpen32(im)

    # arr = sharpen_1d_cp(w, h, pixels3d(im).transpose(1, 0 ,2).flatten(), False)
    # im = pygame.image.frombuffer(arr, (w, h), "RGB")

    # arr = sharpen_1d_cp(w, h, bytearray(pygame.image.tobytes(im, "RGB")), False)
    # im = pygame.image.frombuffer(arr, (w, h), "RGB")

    # arr = sharpen_1d_cp(w, h, im.get_buffer(), True)
    # im = pygame.image.frombuffer(arr, (w, h), "RGBA")
    # # im = pygame.image.frombytes(bytes(arr), (w, h), "RGBA")

    # dirt_lens(im, flag = BLEND_RGB_ADD, lens_model = lens, light = -3)

    # im=dithering(im)

    # buff = pygame.image.tobytes(im, "RGB")
    # arr = dithering1d_cp(w, h,buff, False)
    # im = pygame.image.frombuffer(arr, (w, h), "RGB")
    #
    # buff = pygame.image.tobytes(im, "RGBA")
    # arr = dithering1d_cp(w, h, buff, True)
    # im = pygame.image.frombuffer(arr, (w, h), "RGBA")

    # dithering1d(w, h, im.get_buffer(), True)
    # im = dithering_atkinson(im)

    # dithering_atkinson1d(w, h, im.get_buffer(), True)

    #im = blend(im, BCK, 25)

    #im = blend1d(w, h, im.get_buffer(), BCK.get_buffer(), 25, 'BGR(X)', True)
    # im = blend1d(w, h,
    #               bytearray(tostring(im, 'RGB', False)),
    #               bytearray(tostring(BCK, 'RGB', False)), 50, 'RGB(X)', False)
    # print(im.get_bytesize(), im.get_bitsize())

    # im = blend1d(w, h, im.get_buffer(), BCK.get_buffer(), 25, 'BGR(X)', False)
    # print(im.get_bytesize(), im.get_bitsize())


    # NOTE: THIS WAS THE LAST TEST
    #im = blend1d(w, h,
    #              bytearray(tostring(im, 'RGB', False)),
    #              bytearray(tostring(BCK, 'RGB', False)), 50, 'RGB(X)', False)
    #print(im.get_bytesize(), im.get_bitsize())

    # pygame.time.wait(10)


    #print(im.get_bitsize())
    #print(im.get_bytesize())
    # SCREEN.blit(bck, (0,0))
    # blood(im, BLOOD_MASK, i / 1000)
    SCREEN.blit(im, (0, 0))
    pygame.display.update()
    # pygame.display.flip()
    # pygame.event.wait(800000)
    im = im_copy.copy()
    i+=1


# bgr(im)
# while 1:
#     pygame.event.pump()
#     SCREEN.fill((0, 0, 0))
#     SCREEN.blit(bck, (0, 0))
#     SCREEN.blit(im, (0, 0))
#     pygame.display.flip()


im = pygame.image.load("../Assets/px.png").convert_alpha()


# im = pygame.image.load("../Assets/background.jpg")
# w, h = im.get_width(), im.get_height()
# arr = bytearray(pixels3d(im).transpose(1, 0, 2).tobytes())
# arr = im.get_view('2')
# arr = bytearray(arr.raw)
# print(type(arr), len(arr), w, h)
# brg_1d(arr, True)
# arr = sepia_1d_cp(arr, True)

# tmp3d = numpy.empty((w, h, 3), dtype=numpy.uint8)
# blur3d(pixels3d(im), bgr_array=tmp3d)

# tmp = numpy.empty((w*h*4), dtype=uint8)
# blur1d(arr, w, h, t_=5, bgr_array=tmp, format_32=True)

# arr = blur1d_cp(arr, w, h, t_=10, bgr_array=tmp, format_32=True)
# blur5x5(im)
# im = pygame.image.load("../Assets/aliens.jpg")
im = scale(im, (600, 600))
# im = pygame.image.load("../Assets/px.png").convert_alpha()
w, h = im.get_width(), im.get_height()

# arr = pixels3d(im)
# alp = pixels_alpha(im)
# arr = compose_rgba(arr, alp, transpose_=False)
#
# arr = blur3d_cp(arr)

# grey(im)
# im = gauss_filter32(im)
# arr = bytearray(grey_2d(im).tobytes())
# im = canny1d_2d_c(arr, 600, 600, 70)
#im = dim_2d_to_3d(im)
# t = timeit.timeit("canny1d_2d_c(arr, 600, 600, 70)",
#                   'from __main__ import canny1d_2d_c, arr', number=1000)
# print(t/1000)

im = pygame.image.load("../Assets/px.png")
im = scale(im, (600, 600))

#
# grey(im)
# arr = pixels3d(im)
# arr = double_threshold_hysteresis(arr, 128, 255)
# im = make_surface(numpy.asarray(arr, dtype=numpy.uint8))

#
grey(im)
im = gauss_filter24(im)
# im = gauss_filter32(im)
im = canny3d(pixels3d(im), 50, 28, 80)

# t = timeit.timeit("canny3d(pixels3d(im), 50, 28, 50)",
#                    'from __main__ import canny3d, pixels3d, im', number=100)
# print(t/100)



#arr = bytearray(pixels3d(im).transpose(1, 0, 2).tobytes())
# im = canny1d_c(arr, 1280, 1024, False, 70)
# t = timeit.timeit("canny1d_c(arr, 600, 600, True)",
#                   'from __main__ import canny1d_c, arr', number=1000)
# print(t/1000)
# t = timeit.timeit("gauss_filter24(im)",
#                   'from __main__ import gauss_filter24, im', number=100)
# print(t/100)
# t = timeit.timeit("gauss_filter32(im)",
#                   'from __main__ import gauss_filter32, im', number=100)
# print(t/100)



#
# im = pygame.image.load("../Assets/px.png")
# im = scale(im, (600, 600))
# grey(im)
# im = gauss_filter32(im)
# im = canny3d(pixels3d(im), 70)
# t = timeit.timeit("canny3d(pixels3d(im))",
#                   'from __main__ import canny3d, pixels3d, im', number=1000)
# print(t/1000)

# arr=pixels3d(im)
# alp=pixels_alpha(im)
# arr3 = compose_rgba(arr, alp)

# im = gauss_filter32(im)
# im1 = canny3d(pixels3d(im), 50)
# # sobel(im)
# arr = bytearray(pixels3d(im).transpose(1, 0, 2).tobytes())
# im = canny1d_c(arr, 600, 600, False, 50)
# # # im = canny3d(arr3, 78)
#





# t = timeit.timeit("blur3d(pixels3d(im))",
#                   'from __main__ import blur3d, pixels3d, im', number=1000)
# print(t/1000)
# t = timeit.timeit("blur1d(im.get_view('0'), 600, 600)",
#                   'from __main__ import blur1d, pixels3d, im', number=1000)
# print(t/1000)


# surf = pygame.image.frombuffer(arr, (w, h), "RGBA")

# rgb = pygame.surfarray.pixels3d(im)
# alpha = pygame.surfarray.pixels_alpha(im)
#
#
# rgba = compose_rgba(rgb, alpha, transpose_ = True)
# surf = pygame.image.frombuffer(rgba, (w, h), "RGBA").convert_alpha()
#
# t = timeit.timeit("compose_rgba(rgb, alpha, transpose_ = True)",
#                   'from __main__ import compose_rgba, rgb, alpha', number=1000)
# print(t/1000)


# #
# t = timeit.timeit("blur1d(arr, w, h, mask_=None, t_=1, bgr_array=tmp, format_32=True)",
#                   'from __main__ import blur1d, arr, w, h, tmp', number=1000)
# print(t/1000)
# arr = pixels3d(im)
# t = timeit.timeit("blur3d(pixels3d(im),bgr_array=tmp3d)",
#                   'from __main__ import blur3d, pixels3d, im, tmp3d', number=1000)
# print(t/1000)

# t = timeit.timeit("blur1d_cp(arr, w, h, mask_=None, t_=1, bgr_array=tmp, format_32=True)",
#                   'from __main__ import blur1d_cp, arr, w, h, tmp', number=1000)
# print(t/1000)

while 1:
    pygame.event.pump()
    SCREEN.fill((0, 0, 0))
    SCREEN.blit(bck, (0, 0))
    SCREEN.blit(im, (0, 0))
    # SCREEN.blit(im1, (600, 0))
    pygame.display.flip()

# im = pygame.image.load("../Assets/px.png").convert_alpha()

# w, h = im.get_size()
# bgr(im)
# while 1:
#     pygame.event.pump()
#     SCREEN.fill((0, 0, 0))
#     SCREEN.blit(bck, (0, 0))
#     SCREEN.blit(im, (0, 0))
#     pygame.display.flip()


#
# im = pygame.image.load("../Assets/px.png").convert_alpha()
# bck = pygame.image.load("../Assets/background_checker.png").convert_alpha()
# w, h = im.get_size()
# # arr = pixels3d(im)
# arr = im.get_view('2')
#
# print(len(bytearray(arr.raw)), w, h)
# arr = numpy.bck_cp(bytearray(arr.raw)).reshape(w, h, 4)
#
# bgr_3d(arr)
# # surf = make_surface(arr)
# surf = pygame.image.frombuffer(numpy.ascontiguousarray(arr), (w, h), "RGBA")
# while 1:
#     pygame.event.pump()
#     SCREEN.fill((0, 0, 0))
#     SCREEN.blit(bck, (0, 0))
#     SCREEN.blit(surf, (0, 0))
#     pygame.display.flip()


# im = pygame.image.load("../Assets/background.jpg").convert_alpha()
# bgr(im)
# while 1:
#     pygame.event.pump()
#     SCREEN.fill((0, 0, 0))
#     SCREEN.blit(im, (0, 0))
#     pygame.display.flip()


# im = pygame.image.load("../Assets/background.jpg").convert_alpha()
# arr = pixels3d(im)
# brg_3d(arr)
# surf = make_surface(arr)
# while 1:
#     pygame.event.pump()
#     SCREEN.fill((0, 0, 0))
#     SCREEN.blit(surf, (0, 0))
#     pygame.display.flip()
#
# im = pygame.image.load("../Assets/px.png").convert_alpha()
# brg(im)
# while 1:
#     pygame.event.pump()
#     SCREEN.fill((0, 0, 0))
#     SCREEN.blit(im, (0, 0))
#     pygame.display.flip()

# im = pygame.image.load("../Assets/px.png").convert_alpha()
# w, h = im.get_width(), im.get_height()
# print(im.get_flags(), im.get_bitsize(), im.get_bytesize(), im.get_blendmode())
# rgba = im.get_view('2')
# rgba_raw = bytearray(rgba.raw)
# print(type(rgba_raw))
# rgba_raw_ = numpy.bck_cp(rgba_raw)
# print(rgba_raw_.flags)

# im = pygame.image.load("../Assets/px.png").convert_alpha()
# w, h = im.get_width(), im.get_height()
# # arr = bytearray(pixels3d(im).transpose(1, 0, 2).tobytes())
# arr = im.get_view('2')
# arr = bytearray(arr.raw)
# # print(type(arr), len(arr), w, h)
# brg_1d(arr, True)
# surf = pygame.image.frombuffer(arr, (w, h), 'RGBA')
# while 1:
#     pygame.event.pump()
#     SCREEN.fill((0, 0, 0))
#     SCREEN.blit(surf, (0, 0))
#     pygame.display.flip()


# # Test1 is faster than test2
# def test1(im):
#     im_bytes = im.tobytes()
#     bgr_array = numpy.frombuffer(im_bytes, dtype=numpy.uint8)
#     arr = bgr_array.copy()
#     bgr_1d(arr)
#
# def test2(im):
#     im_bytes = bytearray(im.tobytes())
#     im_bytes = bgr_1d_cp(im_bytes)
#
#
# import PIL
# from PIL import Image
#
# im = Image.open("../Assets/background.jpg")
# w, h = im.size
# t = timeit.timeit('test2(im)', 'from __main__ import test2, im', number=10000)
# print(t/10000)
#
# im = Image.open("../Assets/background.jpg")
# w, h = im.size
# t = timeit.timeit('test1(im)', 'from __main__ import test1, im', number=10000)
# print(t/10000)



# bgr_1d testing
# ----------------------------------

import PIL
from PIL import Image

# load image

# im = Image.open("../Assets/background.bmp")
# im = Image.open("../Assets/background.gif")
# im = Image.open("../Assets/background.pcx")
# im = Image.open("../Assets/background.tga")
# im = Image.open("../Assets/background.tiff")
# im = Image.open("../Assets/background.webp")
# im = Image.open("../Assets/background.pnm")
# im = Image.open("../Assets/background.jpg")


# im = Image.open("../Assets/px.png").convert()
#
# w, h = im.size
# print(w, h)
#
# im_bytes = im.tobytes()
# print(len(im_bytes), w, h)
# bgr_array = numpy.frombuffer(im_bytes, dtype=numpy.uint8)
# arr = bgr_array.copy()
# bgr_1d(arr, True)
# image = Image.frombytes('RGBA', (w, h), arr)
# image.show()

# t = timeit.timeit('bgr_1d(arr)', 'from __main__ import bgr_1d, arr', number=1000)
# print(t/1000.0)


# im = Image.open("../Assets/px.png").convert()
#
# w, h = im.size
# print(w, h)
#
# im_bytes = im.tobytes()
# print(len(im_bytes), w, h)
# bgr_array = numpy.frombuffer(im_bytes, dtype=numpy.uint8)
# arr = bgr_array.copy()
# bgr_1d(arr, True)
# image = Image.frombytes('RGBA', (w, h), arr)
# image.show()


# -------------------------------------

#
# import PIL
# from PIL import Image
#
# # load image
# im = Image.open("../Assets/px.png")
# w, h = im.size
# print(w, h)
# im_bytes = bytearray(im.tobytes())
# print(im_bytes[:3])
# im_bytes = bgr_1d_cp(im_bytes, True)
# print(im_bytes[:3])
# image = Image.frombytes('RGBA', (w, h), im_bytes)
# image.show()
# t = timeit.timeit('bgr_1d_cp(im_bytes)', 'from __main__ import bgr_1d_cp, im_bytes', number=1000)
# print(t/1000.0)

# -------------------------------------
#
# import cv2
# img = cv2.imread("../Assets/background.jpg")
# print(img.shape)
# rgb_to_bgr_arr(img)
# cv2.imshow('image', img.astype(numpy.uint8))
# cv2.waitKey(0)
# cv2.destroyAllWindows()

# --------------------------------------
#
# import skimage as ski
# import os
# import matplotlib
# from matplotlib import pyplot as plt
# matplotlib.use('TkAgg')
# filename = '../Assets/background.jpg'
# bgr_array = ski.io.imread(filename)
# rgb_to_bgr_arr(bgr_array)
# plt.imshow(bgr_array)
# plt.show()



# TESTING GRADIENT
# surf = horizontal_grad3d(256, 256, (12, 25, 210), (200, 198, 0))
# SCREEN.blit(surf, (0, 0))
# pygame.display.flip()

# TESTING SPECTRUM
# surf = spectrum(256, 256, gamma=1.8)
# SCREEN.blit(surf, (0, 0))
# pygame.display.flip()
# pygame.image.save(SCREEN, "../Assets/SPECTRUM.png")
# surf = spectrum(256, 256, gamma=0.25)
# SCREEN.blit(surf, (0, 0))
# pygame.display.flip()
# pygame.image.save(SCREEN, "../Assets/SPECTRUM0.png")


# PROCEDURE FOR SHOWING FPS
def show_fps(screen_, fps_, avg_) -> None:
    """ Show framerate in upper left corner """

    fps = str(f"fps:{fps_:.3f}")
    av = sum(avg_)/len(avg_) if len(avg_) > 0 else 0

    fps_text = font.render(fps, 1, pygame.Color("coral"))
    screen_.blit(fps_text, (10, 0))
    if av != 0:
        av = str(f"avg:{av:.3f}")
        avg_text = font.render(av, 1, pygame.Color("coral"))
        screen_.blit(avg_text, (100, 0))
    if len(avg_) > 200:
        avg_ = avg_[100:]
    return avg_


def load_image(im="aliens.jpg"):
    image = pygame.image.load("../Assets/" + im).convert()
    image = pygame.transform.smoothscale(image, (WIDTH, HEIGHT))
    return image

# TESTING DIRT LENS
# dirt_lens_image = [
#     pygame.image.load("../Assets/Bokeh__Lens_Dirt_9.jpg").convert(),
#     pygame.image.load("../Assets/Bokeh__Lens_Dirt_38.jpg").convert(),
#     pygame.image.load("../Assets/Bokeh__Lens_Dirt_46.jpg").convert(),
#     pygame.image.load("../Assets/Bokeh__Lens_Dirt_50.jpg").convert(),
#     pygame.image.load("../Assets/Bokeh__Lens_Dirt_54.jpg").convert(),
#     pygame.image.load("../Assets/Bokeh__Lens_Dirt_67.jpg").convert()
# ]

# IMAGE TO TEST SCROLLING
# FILM = pygame.image.load("../Assets/film_strip2.png").convert_alpha()
# FILM = pygame.transform.smoothscale(FILM, (WIDTH, HEIGHT))

# BCK1 = pygame.image.load("../Assets/background.jpg").convert()
# BCK1 = pygame.transform.smoothscale(BCK1, (WIDTH, HEIGHT))

raise SystemExit

clock = pygame.time.Clock()
F = 0

BCK = pygame.image.load("../Assets/background2.jpg").convert()
from PygameShader import bgr
bgr(BCK)
import timeit
# t = timeit.timeit("bgr(BCK)", "from __main__ import bgr, BCK", number=10000)


im = pygame.image.load("../Assets/alpha.png").convert_alpha()
rgb = pygame.surfarray.pixels3d(im)
alpha = pygame.surfarray.pixels_alpha(im)
# image = make_surface32(rgb, alpha).convert_alpha()

SPR4 = dim_2d_to_3d(alpha)

# t = timeit.timeit("dim_2d_to_3d(alpha)", "from __main__ import dim_2d_to_3d, alpha", number=10000)
# print(t)

flat_transparency = BW(alpha)
t = timeit.timeit("BW(alpha)", "from __main__ import BW, alpha", number=10000)
print(t)

SPR4 = dim_2d_to_3d(alpha)

avg = []
while 1:
    clock.tick(8000)
    t = clock.get_fps()
    avg.append(t)
    SCREEN.fill((10,25,10,0))
    #SPR4 = dim_2d_to_3d(alpha)
    SCREEN.blit(SPR4,(0, 0))
    avg = show_fps(SCREEN, t, avg)
    pygame.display.flip()





# TESTING FISHEYE
# f_model = fisheye_footprint(800, 800, 400, 400)
# surf, model = rain_footprint(128, 128)
#print(array_cp.shape, model.shape)

# TESTING BLOOD EFFECT
# blood_surface = pygame.image.load("../Assets/redvignette.png").convert_alpha()
# blood_surface = pygame.transform.smoothscale(blood_surface, (WIDTH, HEIGHT))
# BLOOD_MASK = numpy.asarray(
# pygame.surfarray.pixels_alpha(blood_surface) / 255.0, numpy.float32)

# TESTING MAKE_PALETTE / PALETTE_TO_SURFACE
#palette = make_palette(256, 0.5, 350, 1.8)
#surf = palette_to_surface(palette)
#surf = pygame.transform.smoothscale(surf, (800, 800))

# TESTING DIRT LENS
#bo = pygame.image.load("../Assets/Bokeh__Lens_Dirt_9.jpg")
#bo = pygame.transform.smoothscale(bo, (800, 800))

# TESTING PALETTE CHANGE
# BCK = pygame.image.load("../Assets/background2.jpg").convert()
# BCK = pygame.transform.smoothscale(BCK, (805 , 808))
# BCK_COPY = BCK.copy()
# array_cp = pygame.surfarray.pixels3d(BCK_COPY)
# tmp_v = numpy.ascontiguousarray(numpy.zeros(
#     (BCK.get_width()*BCK.get_height(),
#      IRIDESCENTCRYSTAL.shape[0]), dtype=float32
# ))
#
# t = timeit.timeit("palette_change(BCK, IRIDESCENTCRYSTAL, tmp_v)",
#                    "from __main__ import palette_change, BCK, IRIDESCENTCRYSTAL, tmp_v", number=10)
# print("cython : ", t/10)
#
# print(len(IRIDESCENTCRYSTAL))


# t = timeit.timeit("SURF=BCK.copy()",
#                    "from __main__ import BCK", number=100)
# print("cython : ", t/100)
# t = timeit.timeit("surf=surface_copy(BCK)",
#                    "from __main__ import surface_copy, BCK", number=100)
# print("cython : ", t/100)
#
#
# BCK = pygame.transform.smoothscale(
#     pygame.image.load(
#         "../Assets/background2.jpg").convert(), (100, 100))
# t1 = timeit.timeit("smoothscale(BCK, (1600, 1600))",
#                    "from __main__ import smoothscale, BCK", number=100)
# print("cython : ", t1/100)
#
# BCK = pygame.transform.smoothscale(
#     pygame.image.load(
#         "../Assets/background2.jpg").convert(), (100, 100))
#
# t2 = timeit.timeit("bilinear(BCK, (1600, 1600), 1.0, 1.0)",
#                    "from __main__ import bilinear, BCK", number=100)
# print("cython : ", t2/100)
# print(t1/t2)
#
# BCK = pygame.transform.smoothscale(
#     pygame.image.load(
#         "../Assets/background2.jpg").convert(), (1600, 1600))
# t1 = timeit.timeit("smoothscale(BCK, (400, 400))",
#                    "from __main__ import smoothscale, BCK", number=100)
# print("cython : ", t1/100)
#
# BCK = pygame.transform.smoothscale(
#     pygame.image.load(
#         "../Assets/background2.jpg").convert(), (1600, 1600))
#
# t2 = timeit.timeit("bilinear(BCK, (400, 400), 1.0, 1.0)",
#                    "from __main__ import bilinear, BCK", number=100)
# print("cython : ", t2/100)
# print(t1/t2)


#
# t2 = timeit.timeit("saturation(BCK, 0.5)",
#                     "from __main__ import saturation, BCK", number=1000)
# print("cython : ", t2/1000)

# TESTING SCROLL
CHECKER = pygame.transform.smoothscale(
    pygame.image.load("../Assets/background_checker.png").convert_alpha(), (WIDTH, HEIGHT + 10))

SPR1 = pygame.transform.smoothscale(pygame.image.load("../Assets/test_laser_.png").convert_alpha(), (800, 40))
SPR2 = pygame.transform.smoothscale(pygame.image.load("../Assets/teslaColor03.png").convert_alpha(), (800, 100))
SPR3 = pygame.transform.smoothscale(pygame.image.load("../Assets/space1_alpha.jpg").convert_alpha(), (800, 60))
SPR4 = pygame.transform.smoothscale(pygame.image.load("../Assets/perlinnoise.png"), (800, 80))

LASER1 = pygame.transform.smoothscale(pygame.image.load("../Assets/Capture_.PNG").convert_alpha(), (800, 80))
MASK = pygame.transform.smoothscale(pygame.image.load("../Assets/radial.PNG").convert_alpha(), (800, 100))

# TETING blend_min_alpha_xtr
surf1 = numpy.full((100, 100), 255, dtype=numpy.uint8)
surf2 = numpy.full((100, 100), 0, dtype=numpy.uint8)
new_alpha = blend_min_alpha_xtr(surf1, surf2)



#SPR1 = pygame.transform.smoothscale(pygame.image.load("../Assets/alpha.png").convert_alpha(), (800, 40))
# # Get RGB pixels
# laser_rgb_array = pygame.surfarray.pixels3d(LASER1)
# # Get Alpha
# laser_alpha_array = pygame.surfarray.array_alpha(LASER1)
#
# # Create bck_cp RGBA
# laser_rgba_array = compose_rgba(laser_rgb_array, laser_alpha_array)
# # Create Surface with per pixel alpha
# LASER1 = make_surface32(laser_rgb_array, laser_alpha_array).convert_alpha()
# del laser_rgb_array, laser_alpha_array
# MASK_ALPHA = pygame.transform.smoothscale(pygame.image.load("../Assets/alpha.png").convert_alpha(), (800, 80))
# MASK_RGB_ARRAY = array3d(MASK_ALPHA)
# MASK_ALPHA_ARRAY = pixels_alpha(MASK_ALPHA)
a = 1
b = 1
avg = []


# rgb = array3d(LASER1)
# alpha = array_alpha(LASER1)  # read only
# SPR4_ALPHA = array_alpha(SPR4)  # new alpha
# #SPR4_ALPHA = BW(SPR4_ALPHA)
# LASER2 = mask32(rgb, alpha, SPR4_ALPHA).convert_alpha()
# SPR4 = dim_2d_to_3d(SPR4_ALPHA)

while 1:
    clock.tick(8000)
    SCREEN.fill((0, 0, 0, 0))
    pygame.event.pump()

    scroll32_inplace(LASER1, -3, 0)

    # LASER2 = scroll32_horiz(LASER1, a).convert_alpha()
    # rgb = pixels3d(LASER2)
    # alpha = array_alpha(LASER2)  # read only
    # SPR4_ALPHA = array_alpha(SPR4)

    #new_alpha = blend_min_alpha_xtr(SPR4_ALPHA, alpha)


    # scroll32_inplace(SPR4, -7, 0)
    # LASER2 = make_surface32(rgb, new_alpha).convert_alpha()
    # SPR2 = shader_bloom_fast(SPR2, 120, fast_=False, amplitude=1)
    scroll32_inplace(SPR1, -5, 0)
    scroll32_inplace(SPR2, -9, 0)
    scroll32_inplace(SPR3, -8, 0)
    SPR1.convert_alpha()
    #LASER2 = scroll32_vert(LASER2, b).convert_alpha()

    # laser_rgb_array = pygame.surfarray.pixels3d(LASER1)
    # # # # laser_rgb_array = pygame.surfarray.array3d(LASER1)
    # laser_alpha_array = pygame.surfarray.pixels_alpha(LASER1)
    #
    #
    # scroll_alpha_inplace(laser_alpha_array, -5, 0)
    # Create bck_cp RGBA
    # laser_rgba_array = compose_rgba(laser_rgb_array, laser_alpha_array)

    # Create Surface with per pixel alpha


    # blend_add_alpha(MASK_ALPHA_ARRAY)
    # laser_alpha_array1 = blend_add_alpha_xtr(laser_alpha_array, MASK_ALPHA_ARRAY)

    # laser_rgb_array = blend_add_array_xtr(laser_rgb_array, MASK_RGB_ARRAY)

    # LASER2 = scroll32_horiz(LASER1, a).convert_alpha()
    # rgb = array3d(LASER2)
    # alpha = array_alpha(LASER2)  # read only
    #
    # scroll32_inplace(SPR4, -19, 0)
    # SPR4_ALPHA = array_alpha(SPR4)  # new alpha
    # # SPR4_ALPHA = BW(SPR4_ALPHA)
    # LASER2 = mask32(rgb, alpha, SPR4_ALPHA)#.convert_alpha()
    # #SPR4 = dim_2d_to_3d(SPR4_ALPHA)

    a += 10
    b += 0.01
    # LASER1 = make_surface32(laser_rgb_array, laser_alpha_array).convert_alpha()
    # rgb = array3d(SPR2)
    # alpha = array_alpha(SPR2)
    # SPR4_ALPHA = array_alpha(MASK)
    # SPR2 = mask32(rgb, alpha, SPR4_ALPHA).convert_alpha()


    # SCREEN.blit(CHECKER, (0, 0))
    #SCREEN.blit(SPR3, (0, 410))  # , special_flags=BLEND_RGB_ADD)
    SCREEN.blit(SPR2, (0, 390))  # , special_flags=BLEND_RGB_ADD)
    SCREEN.blit(LASER1, (0, 400))
    #SCREEN.blit(LASER2, (0, 500))
    #SCREEN.blit(SPR4, (0, 600))
    #SCREEN.blit(SPR4, (0, 480))
    #SCREEN.blit(SPR4, (0, 400))

    SCREEN.blit(SPR1, (0, 420), special_flags=BLEND_RGB_ADD)







    # SCREEN.blit(MASK_ALPHA, (0, 500))
    t = clock.get_fps()
    avg.append(t)
    avg = show_fps(SCREEN, t, avg)
    pygame.display.flip()


# TESTING MAKE_SURFACE32 & compose_rgba & rgba_to_surface
# pix = pygame.transform.smoothscale(pygame.image.load("../Assets/px.png").convert_alpha(), (WIDTH, HEIGHT + 10))
# rgb = array3d(pix)
# a = array_alpha(pix)
# rgba = make_surface32(rgb, a)
# rgba_array = compose_rgba(rgb, a)
# def da(rgb, a):
#     return numpy.dstack((rgb, a)).astype(dtype=uint8)
#
# t2 = timeit.timeit("make_surface32(rgb, a)",
#                    "from __main__ import make_surface32, rgb, a", number=100)
# print(t2/100)
#
# t2 = timeit.timeit("da(rgb, a)",
#                    "from __main__ import da, rgb, a", number=100)
# print(t2/100)
#
# t2 = timeit.timeit("compose_rgba(rgb, a)",
#                    "from __main__ import compose_rgba, rgb, a", number=100)
#
# print(t2/100)
#
#
# r = pygame.surfarray.array_red(pix)
# g = pygame.surfarray.array_green(pix)
# b = pygame.surfarray.array_blue(pix)
#
# surface = rgba_to_surface(r, g, b, a)
# t2 = timeit.timeit("rgba_to_surface(r, g, b, a)",
#                    "from __main__ import rgba_to_surface, r, g, b, a", number=100)
# print(t2/100)


BCK = pygame.image.load("../Assets/background.jpg").convert()
BCK1 = pygame.image.load("../Assets/background2.jpg").convert()


# TESTING IMAGE COMPARE
# t2 = timeit.timeit("image_compare_24bit(BCK, BCK1)",
#                    "from __main__ import image_compare_24bit, BCK, BCK1", number=1000)
# print(t2/1000)
# surface = image_compare_jpg(BCK, BCK1, 1)


# TESTING CIELAB
array2d = pixels2d(BCK)
array2d_ = pixels2d(BCK1)
R = 9
G = 128
B = 18

XYZ = rgb_to_xyz(R, G, B)

print("\nX, Y, Z", XYZ['x'], XYZ['y'], XYZ['z'])
print("\nR, G, B ", xyz_to_rgb(XYZ['x'], XYZ['y'], XYZ['z']))

LAB = xyz_to_CIELAB(XYZ['x'], XYZ['y'], XYZ['z'])
print("\nL, a, b ", LAB['l'], LAB['a'], LAB['b'])

print("\nX, Y, Z ", CIELAB_to_xyz(LAB['l'], LAB['a'], LAB['b']))
print("\nRGB to CIELAB", rgb_to_CIELAB(R, G, B))
print("\nCIELAB to RGB", CIELAB_to_rgb(LAB['l'], LAB['a'], LAB['b']))

# t2 = timeit.timeit("map2d_to_3d(array2d)",
#                    "from __main__ import map2d_to_3d, array2d", number=1000)
# print(t2/1000)

array3d = map2d_to_3d(array2d)
array3d_ = map2d_to_3d(array2d_)

print("\nArray statistics: ", array3d_stats(pixels3d(BCK)))
# white_balance(array3d, 200.0)

array2d = map3d_to_2d(array3d)
array2d_ = map3d_to_2d(array3d_)

# t2 = timeit.timeit("map3d_to_2d(array3d)",
#                    "from __main__ import map3d_to_2d, array3d", number=1000)
# print(t2/1000)
#
# t2 = timeit.timeit("blend_map_array(array2d, array2d_, 2)",
#                    "from __main__ import blend_map_array, array2d, array2d_", number=1000)
# print(t2/1000)


# blend_map_array(array2d, array2d_, special_flags=BLEND_RGB_MULT)

arr = map2d_to_3d(array2d)
BCK = make_surface(arr)

#BCK.blit(BCK1, (0, 0), special_flags=BLEND_RGB_MULT)


#
# array3d = map2d_to_3d(array2d)
# del array2d
# BCK = make_surface(array3d)

# t1 = timeit.timeit("cielab(array3d, illuminant_='icc')", "from __main__ import cielab, array3d", number=10)
# print(t1/10)
#
import cv2 as cv
# final = cielab(array3d, illuminant_='d50')#.transpose(1, 0, 2)

# final = cv.cvtColor(final, cv.COLOR_LAB2BGR)
# cv.imshow("Temple", final)
# cv.waitKey(0)
# cv.destroyAllWindows()

# cv.imwrite("result.jpg", final)
# final = pixels3d(pygame.image.load("..//Assets//result.jpg").convert())
# print("\nStatistics ", array3d_stats(final))

# t1 = timeit.timeit("array3d_stats(final)", "from __main__ import array3d_stats, final", number=100)
# print(t1/100)


final = pygame.transform.smoothscale(pygame.image.load("..//Assets//dinner.jpg").convert(), (640, 480))
# bgr(final)
final = pixels3d(final)

# new = rgb_2_cielab(final, 'e', im_format=True) # .transpose(1, 0, 2)
# t1 = timeit.timeit("rgb_2_cielab(final, 'e', im_format=True)",
#                    "from __main__ import rgb_2_cielab, final", number=100)
# print("timing rgb_2_cielab", t1/100)
# #
# # new = cielab_2_rgb(final, 'e', im_format=True) # .transpose(1, 0, 2)
# t1 = timeit.timeit("cielab_2_rgb(new, 'e', im_format=True)",
#                    "from __main__ import cielab_2_rgb, new", number=100)
# print("timing cielab_2_rgb", t1/100)
#
# t1 = timeit.timeit("array3d_mean(final)",
#                    "from __main__ import array3d_mean, final", number=1000)
# print("timing array_mean", t1/1000)



# cv.imwrite("..//Assets//lab1.jpg", new1)
# cv.imwrite("..//Assets//lab2.jpg", cv.cvtColor(final, cv.COLOR_RGB2LAB))

# new = cielab_2_rgb(new, 'e', im_format=True)
new = white_balance(final)

# t1 = timeit.timeit("white_balance_grayworld(final)",
#                     "from __main__ import white_balance_grayworld, final", number=1000)
# print("timing array_mean", t1/1000)
#
#
# t1 = timeit.timeit("white_balance(final, illuminant_='d50', c1=1.1)",
#                    "from __main__ import white_balance, final", number=10)
# print("timing ", t1/10)
# raise SystemError

# new = cielab_2_rgb(new, 'd50', im_format=True)
# new = cv.cvtColor(new, cv.COLOR_LAB2RGB)


pygame.image.save(make_surface(new), "..//Assets//lab.jpg")
# cv.imwrite("..//Assets//lab.jpg", new)
# new = cielab(final, 'a').transpose(1, 0, 2)
# new = white_balance_grayworld(final).transpose(1, 0, 2)

#
# def white_balance_(img):
#     import numpy as np
#     # result = cv.cvtColor(img, cv.COLOR_BGR2LAB)
#     result = cv.cvtColor(img, cv.COLOR_RGB2LAB)
#     print(numpy.max(result[:, :, 0]), numpy.max(result[:, :, 1]), numpy.max(result[:, :, 2]))
#     print(numpy.min(result[:, :, 0]), numpy.min(result[:, :, 1]), numpy.min(result[:, :, 2]))
#     avg_a = np.average(result[:, :, 1])
#     avg_b = np.average(result[:, :, 2])
#     print(avg_a, avg_b)
#     result[:, :, 1] = result[:, :, 1] - ((avg_a - 128) * (result[:, :, 0] / 255.0) * 1.1)
#     result[:, :, 2] = result[:, :, 2] - ((avg_b - 128) * (result[:, :, 0] / 255.0) * 1.1)
#     result = result.transpose(1, 0, 2)
#     # cv.imwrite("..//Assets//lab1.jpg", result)
#     # result = cv.cvtColor(result, cv.COLOR_LAB2BGR)
#     result = cv.cvtColor(result, cv.COLOR_LAB2RGB)
#     return result
#
#
# final = pygame.transform.smoothscale(pygame.image.load("..//Assets//dinner.jpg").convert(), (640, 480))
# # bgr(final)
# #
# final = white_balance_(pixels3d(final))
#
# # final = cv.cvtColor(new, cv.COLOR_LAB2BGR)
# cv.imshow("Temple", final)
# cv.waitKey(0)
# cv.destroyAllWindows()

# ---------------------------------------------------------------------------------

#
# while 1:
#     SCREEN.fill((0, 0, 0))
#     # SCREEN.blit(CHECKER, (0, 0))
#     SCREEN.blit(BCK, (0, 0))
#     pygame.display.flip()

# -----------------------------------------------------------------------------------


# BCK = bilinear(BCK, 800, 800, 1.0, 1.0)

# BCK_COPY = BCK.copy()

# grid, block = block_grid(BCK.get_width(), BCK.get_height())

# BCK = BCK_COPY.copy()
# BCK = surface_copy(BCK_COPY)
# while 1:
#     SCREEN.blit(BCK, (0, 0))
#     pygame.display.flip()

# print("done")
#
# tmp_v = numpy.ascontiguousarray(numpy.zeros(
#     (BCK.get_width()*BCK.get_height(),
#      FAMICUBE.shape[0]), dtype=float32
# ))
# while 1:
#     clock.tick(8000)
#     t = clock.get_fps()
#     print(t)
#     palette_change(BCK, FAMICUBE, tmp_v)
#     SCREEN.blit(BCK, (0, 0))
#     BCK = BCK_COPY.copy()
#     pygame.display.flip()
#
# from PygameShader.misc import _test_color_diff_hsl, _test_color_dist_hsl,\
#     _test_color_dist_hsv, _test_color_diff_hsv, _test_close_color
#
# print(IRIDESCENTCRYSTAL)
# IRIDESCENTCRYSTAL = IRIDESCENTCRYSTAL/255.0
#
# print(_test_color_diff_hsl([10, 20, 40], IRIDESCENTCRYSTAL))
# print(_test_color_diff_hsv([10, 20, 40], IRIDESCENTCRYSTAL))
#
# print(_test_color_dist_hsl([10, 20, 40], [30, 77, 88]))
# print(_test_color_dist_hsl([10, 20, 40], [2,  33,  50]))
#
# print(_test_color_dist_hsv([10, 20, 40], [30, 77, 88]))
# print(_test_color_dist_hsv([10, 20, 40], [2,  33,  50]))
#
# print(_test_close_color([10, 20, 40], IRIDESCENTCRYSTAL))
#



# t = timeit.timeit("_test_color_diff_hsl([10, 20, 40], IRIDESCENTCRYSTAL)",
#                   "from __main__ import _test_color_diff_hsl, IRIDESCENTCRYSTAL", number=1000000)
# print("cython : ", t/1000000)
#
# t = timeit.timeit("_test_color_diff_hsv([10, 20, 40], IRIDESCENTCRYSTAL)",
#                   "from __main__ import _test_color_diff_hsv, IRIDESCENTCRYSTAL", number=640000)
# print("cython : ", t, t/640000)

# while 1:
#     SCREEN.blit(surf, (0, 0))
#     pygame.display.flip()


# t = timeit.timeit("bpf(BCK, 128)",
#                   "from __main__ import bpf, BCK", number=100)
# print("cython : ", t/100)

# palette_change(BCK, IRIDESCENTCRYSTAL)

# SCREEN.blit(BCK, (0, 0)) #, special_flags=pygame.BLEND_RGB_ADD)
# fire_array = numpy.zeros((800, 800), dtype=numpy.float32)
# l = 0
# v = 0.001

# bck_array = pixels3d(SCREEN)

avg = []
get_key = pygame.key.get_pressed
event_get = pygame.event.get
MOUSE_POS = Vector2(400, 400)
FRAME = 0
#
# array_cp = pygame.surfarray.pixels3d(BCK_COPY)

# from PygameShader.shader import _hsl_to_rgb, _rgb_to_hsl, _hsv_to_rgb, _rgb_to_hsv
# r, g, b = 100, 100, 80
# h, s, l = list(_rgb_to_hsl(r, g, b).values())
# print(h, s, l)
# r, g, b = list(_hsl_to_rgb(h/360, s/100, l/100).values())
# print(r, g, b)
#
#
# r, g, b = 100, 100, 80
# h, s, v = list(_rgb_to_hsv(r, g, b).values())
# print(h, s, v)
# r, g, b = list(_hsv_to_rgb(h/360, s/100, v/100).values())
# print(r, g, b)
#
# r, g, b = 100, 100, 80
# t1 = timeit.timeit("_rgb_to_hsv(r, g, b)",
#                     "from __main__ import _rgb_to_hsv, r, g, b", number=10000000)
# print("cython : ", t1/10000000)
# t2 = timeit.timeit("_hsv_to_rgb(h/360, s/100, v/100)",
#                     "from __main__ import _hsv_to_rgb, h, s, v", number=10000000)
# print("cython : ", t2/10000000)
# print("hsv ", t1 + t2)
#
# r, g, b = 100, 100, 80
# t1 = timeit.timeit("_rgb_to_hsl(r, g, b)",
#                     "from __main__ import _rgb_to_hsl, r, g, b", number=10000000)
# print("cython : ", t1/10000000)
# t2 = timeit.timeit("_hsl_to_rgb(h/360, s/100, v/100)",
#                     "from __main__ import _hsl_to_rgb, h, s, v", number=10000000)
# print("cython : ", t2/10000000)
# print("hsl ", t1 + t2)

# t2 = timeit.timeit("brg(BCK)",
#                     "from __main__ import brg, BCK", number=1000)
# print("cython : ", t2/1000)

# BCK_TMP = numpy.ascontiguousarray(array3d(BCK).transpose(1, 0, 2))
# BCK_TMP = numpy.empty((BCK.get_height(), BCK.get_width(), 3), dtype=numpy.uint8)
# BCK_TMP = numpy.bck_cp(BCK.get_view('3'), copy=False, order='F', dtype=numpy.uint8)

# brightness_exclude(BCK, 0.3)
# bloom(BCK, 220)

BCK = pygame.image.load("../Assets/background2.jpg").convert()
BCK = pygame.transform.smoothscale(BCK, (805 , 808))
BCK_COPY = BCK.copy()

get_gpu_info()

l = 0
v = 0.00001
while 1:
    pygame.event.pump()

    keys = get_key()
    for event in event_get():

        if keys[pygame.K_ESCAPE]:
            STOP_GAME = False
            break

        if event.type == pygame.MOUSEMOTION:
            MOUSE_POS = Vector2(event.pos)
            if MOUSE_POS.x < 0: MOUSE_POS.x = 0
            if MOUSE_POS.x > WIDTH: MOUSE_POS.x = WIDTH
            if MOUSE_POS.y < 0: MOUSE_POS.y = 0
            if MOUSE_POS.y > HEIGHT: MOUSE_POS.y = HEIGHT
    clock.tick(8000)
    SCREEN.fill((0, 0, 0))
    #SCREEN.blit(BCK, (0, 0))
    t = clock.get_fps()
    # print(t)
    # horizontal_glitch(BCK, deformation=0.5, frequency=0.08, amplitude=F % 20)

    # fisheye(SCREEN, f_model)


    # blood(BCK, BLOOD_MASK, (F % 100)/100)
    # palette = make_palette(256, 6, 255, 2)
    """
    surf = fire_effect(
        width_ = 800,
        height_ = 800,
        amplitude = 3.97,
        palette_ = palette,
        fire_ = fire_array,
        low_ = 0,
        high_ = WIDTH ,
        reduce_factor_=3,
        adjust_palette_ =True,
        hsl_= (0.5, 350, 1.8),
        transpose_ = True,
        border_ = False
    )
    """
    # F += 1
    # (
    #     BCK,
    #     bo,
    #     flag=BLEND_RGB_ADD,
    #     light =l
    # )


    # brightness_exclude(BCK, l)

    # LOST THE ALPHA INFO SINCE RETURN RGB COLORS ONLY
    # BCK = scroll24(BCK, 2, 0)

    # scroll32_inplace(BCK, -2, 0)



    # ALPHA = scroll24(ALPHA, 2, 0)

    # blend_add_alpha(ALPHA_ARRAY, array_alpha(BCK))
    # scroll_alpha_inplace(ALPHA_ARRAY, 3)

    # BCK = split_channels(BCK, 8, BCK_TMP)
    # split_channels_inplace(BCK, 5)

    # color_reduction(BCK, 16)
    # dithering_inplace(BCK)
    # saturation(BCK, 0.2)
    # brightness(BCK, 0.4)
    # bpf(BCK, 180)
    # brightness_bpf(BCK, 0.4)
    # sharpen(BCK)
    # rgb_split(BCK)

    # swirl(BCK, FRAME)
    # swirl_inplace(BCK, FRAME)

    # wave_static(BCK, array_cp, 0.001 * math.pi/180.0 + FRAME/10, 10)
    # sobel(BCK, threshold_=0, bgr_array=BCK_TMP)
    # BCK = chromatic(BCK, 400, 400, 0.999, fx=0.04)
    # palette_change(BCK, IRIDESCENTCRYSTAL, tmp_v)

    # blur(BCK, t_=1, bgr_array=BCK_TMP)
    # BCK = make_surface(numpy.bck_cp(blur3d_cp(array_cp)))

    # BCK = brightness_copy(BCK, 0.5)
    # dirt_lens(BCK, flag=BLEND_RGB_ADD, lens_model=dirt_lens_image[0], light=0.1)
    # shader_bloom_fast1(BCK)
    # BCK = shader_bloom_fast(BCK, threshold_=0, fast_=True)
    # BCK = pixelation(BCK)
    # median(BCK)

    # BCK = bilinear(BCK, (100, 100))
    # BCK = smoothscale(BCK, (100, 100))

    # BCK = bilateral(BCK, sigma_s = 16, sigma_i = 18)
    # BCK = swirl_gpu(BCK, FRAME/2 * 3.14/180.0, grid, block, 400, 300)
    # BCK = rgb_split_gpu(BCK, 10, 10, grid, block)
    # BCK= dithering_gpu(cupy.asarray(pixels3d(BCK)), grid, block)
    # dithering_inplace(BCK)
    # BCK = dithering(BCK)
    # brightness(BCK, 0.6)
    # BCK = brightness_gpu(BCK, 0.6, grid, block)
    # BCK = emboss(BCK, flag=0)
    # BCK = emboss5x5_gpu(BCK)
    # BCK = bilateral_gpu(BCK, 8)
    # BCK = saturation_gpu(BCK, grid, block, 1.0)
    # BCK = sharpen1_gpu(BCK, grid, block)
    # BCK = blending_gpu(BCK, BCK1, 0.5)
    BCK = bloom_gpu(BCK_COPY, fast_=True, threshold_=0)
    # BCK = hsv_gpu(BCK, 0.1, grid_=grid, block_=block)
    # BCK = color_reduction_gpu(BCK)
    # BCK = canny_gpu(BCK)
    # BCK = prewitt_gpu(BCK)
    # BCK = sobel_gpu(BCK)
    # BCK = gaussian_3x3_gpu(BCK)
    # BCK = gaussian_5x5_gpu(BCK)
    # BCK = median1_gpu(BCK)
    # BCK = median_gpu(BCK)
    # BCK = grayscale_lum_gpu(BCK)
    # BCK = bpf1_gpu(BCK, grid_=grid, block_=block)
    # sepia_inplace_cupy(pixels3d(BCK))
    # invert_inplace_cupy(pixels3d(BCK))
    # swirl2(BCK, FRAME)
    # wave(BCK, 8 * math.pi/180.0 + FRAME/10, 6)
    # cartoon(BCK, median_kernel=2, color=8, sobel_threshold=64)
    # sobel_fast(BCK)
    # BCK = smoothscale(BCK, (900, 900))
    # BCK = bilinear(BCK, 900, 900, 1.0, 1.0)
    # BCK = smoothscale(BCK, (850, 850))

    # hsv_effect(BCK, l)
    # blend_add_surface(BCK, bo)
    # BCK.blit(bo, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
    # convert_27(BCK)

    #scroll24_inplace(BCK, 0, 1)

    # scroll24_arr_inplace(bck_array, -2)
    # BCK.scroll(1)
    SCREEN.fill((10, 10, 10))
    SCREEN.blit(CHECKER, (0, 0))

    # SCREEN.blit(ALPHA, (0, 200))

    SCREEN.blit(BCK, (0, 0))  # special_flags=BLEND_RGB_ADD)


    # palette_change(BCK, IRIDESCENTCRYSTAL, tmp_v)

    if l > 0.01:
        v *= -1

    if l < 0.0:
        v *= -1

    l += v


    #print(t)
    avg.append(t)


    # avg = show_fps(SCREEN, t, avg)
    pygame.display.flip()


    pygame.display.set_caption(
        "testing %s fps %s avg"
        "" % ((round(t, 2), sum(avg)/len(avg)+1)))
    # BCK = BCK_COPY.copy()
    FRAME += 1
    avg = avg[100:]

blood_surface = pygame.image.load("../Assets/redvignette.png").convert_alpha()
blood_surface = pygame.transform.smoothscale(blood_surface, (WIDTH, HEIGHT))
BLOOD_MASK = numpy.asarray(
    pygame.surfarray.pixels_alpha(blood_surface) / float(255.0), numpy.float32)


brightness_exclude(BCK, 0.1, (0, 0, 0))
SCREEN.blit(BCK, (0, 0))
pygame.display.flip()



IMAGE = load_image(im="Capture.png")
# palette_change(IMAGE, SILVER)
IMAGE = pygame.transform.smoothscale(IMAGE, (256, 256))
# pygame.image.save(IMAGE, "../Assets/Capture.jpg")



# IMAGE = pygame.image.load("C:\\Users\\yoyob\\Desktop\\jt00c0tnu60b1.webp")

#IMAGE = load_image("city.jpg")
#IMAGE = pygame.transform.smoothscale(IMAGE, (WIDTH, HEIGHT))
# Luma_GreyScale(IMAGE)
# saturation(IMAGE, 2)
# pygame.image.save(IMAGE, "../Assets/CaptureY0.png")
# grid, block = block_grid(IMAGE.get_width(), IMAGE.get_height())
# IMAGE = predator_gpu(
#     IMAGE,
#     grid, block,
# )
#
#
SCREEN.blit(IMAGE, (0, 0))
pygame.display.flip()
#
#
# while 1:
#     SCREEN.blit(IMAGE, (0, 0))
#     pygame.display.flip()
#
#     pass
#
# t = timeit.timeit("dithering_inplace(IMAGE)", "from __main__ import dithering_inplace, IMAGE", number=1000)
# print("cython : ", t/1000)
#
# t = timeit.timeit("dithering(IMAGE)", "from __main__ import dithering, IMAGE", number=100)
# print("cython : ", t/100)

# while 1:
#     SCREEN.blit(IMAGE, (0, 0))
#     pygame.display.flip()
#     pass



#
# BCK = pygame.transform.smoothscale(BCK, (2048, 2048))
# T = 200
# import timeit
# t = timeit.timeit(
#     "blur(BCK)",
#     "from __main__ import blur, BCK",
#     number=T)
# print("cython : ", t/T)


T = 1000
# ------ CYTHON ------------------------
# IMAGE = load_image("background.jpg").convert()
# sepia(IMAGE)
# pygame.image.save(IMAGE, "../Assets/TESTN.png")

# import timeit
# t = timeit.timeit(
#     "sepia(IMAGE)",
#     "from __main__ import sepia, IMAGE",
#     number=T)
# print("cython : ", t/T)
# ----------------------------------------
# # #
# # # # -------- NUMPY ------------------------
# IMAGE = load_image("background.jpg").convert()
# invert_surface_numpy(pixels3d(IMAGE))
# pygame.image.save(IMAGE, "../Assets/TESTCY.png")
#
# arr_ = pixels3d(IMAGE)
# t = timeit.timeit(
#     "invert_surface_numpy(arr_)",
#     "from __main__ import invert_surface_numpy, arr_",
#     number=T)
# print("numpy : ", t/T)
#
#
# # ----------------------------------------
#
# # --------- CUPY INPLACE -------------------------
# #
# T = 1000
# IMAGE = load_image("background.jpg").convert()
# invert_surface_cupy_inplace(pixels3d(IMAGE))
# IMAGE = pygame.transform.smoothscale(IMAGE, (1280, 1024))
# pygame.image.save(IMAGE, "../Assets/TESTCUPY_INPLACE.png")
#
# arr_= pixels3d(IMAGE)
# t = timeit.timeit(
#     "invert_surface_cupy_inplace(arr_)",
#     "from __main__ import invert_surface_cupy_inplace, arr_",
#     number=T)
# print("cupy inplace : ", t/T)
# # # ----------------------------------------


# # --------- CUPY  -------------------------
# T = 1000
#
# IMAGE = load_image("background.jpg").convert()
# IMAGE = pygame.transform.smoothscale(IMAGE, (1280, 1024))
# arr = cp.asarray(pixels3d(IMAGE))
# full_255 = cp.full((1280, 1024, 3), 255, dtype=uint8)
# # IMAGE = invert_gpu(arr, full_255)
# # pygame.image.save(IMAGE, "../Assets/TESTCUPY.png")
#
# t = timeit.timeit(
#     "invert_gpu(arr, full_255)",
#     "from __main__ import arr, invert_gpu, full_255",
#     number=T)
# print("cupy : ", t/T)
# # ----------------------------------------






def show_fps(screen_, fps_, avg_) -> None:
    """ Show framerate in upper left corner """
    font = pygame.font.SysFont("Arial", 15)
    fps = str(f"fps:{fps_:.3f}")
    av = sum(avg_)/len(avg_) if len(avg_) > 0 else 0

    fps_text = font.render(fps, 1, pygame.Color("coral"))
    screen_.blit(fps_text, (10, 0))
    if av != 0:
        av = str(f"avg:{av:.3f}")
        avg_text = font.render(av, 1, pygame.Color("coral"))
        screen_.blit(avg_text, (80, 0))
    if len(avg_) > 200:
        avg_ = avg_[200:]


IMAGE = load_image("city.jpg").convert_alpha()
IMAGE = smoothscale(IMAGE, (WIDTH, HEIGHT))
#
# t = timeit.timeit(
#     "sepia_gpu(IMAGE)",
#     "from __main__ import sepia_gpu, IMAGE",
#     number=T)
# print("SEPIA : ", t/T)
# from scipy import misc
clock = pygame.time.Clock()

# grey(IMAGE)
IMAGE_COPY = IMAGE.copy()

VERTEX_ARRAY = []
burst(IMAGE, VERTEX_ARRAY, block_size_=8, rows_=128, columns_=100, x_=0, y_=0, max_angle_=-5)

#burst_into_memory(200, VERTEX_ARRAY, SCREEN.get_rect(), warn_ = False, auto_n_ = False)



# screen_arr = cp.asarray((pixels3d(SCREEN)))

# arr = pixels3d(IMAGE)


# bpf(IMAGE, 250)


#
# t = timeit.timeit("shader_blur5x5_numba(pixels3d(IMAGE))",
#     "from __main__ import shader_blur5x5_numba, pixels3d, IMAGE", number=100)
# print(t/ 100)
#
#
# t = timeit.timeit("blur(IMAGE)",
#     "from __main__ import blur, IMAGE", number=100)
# print(t/ 100)
#
# from gaussianBlur5x5 import blur5x5_3d
#
# t = timeit.timeit("blur5x5_3d(pixels3d(IMAGE))",
#     "from __main__ import blur5x5_3d, pixels3d, IMAGE", number=100)
# print(t/ 100)

# arr = cp.asarray(pixels3d(IMAGE))



# IMAGE = bilinear(IMAGE, 800, 800)

# print (timeit.timeit("bilinear(IMAGE, 800, 800)", "from __main__ import bilinear, IMAGE", number=1000)/1000)
# print (timeit.timeit("smoothscale(IMAGE, (800, 800))", "from __main__ import smoothscale, IMAGE", number=1000)/1000)

# IMAGE = make_surface(test(pixels3d(IMAGE)))
#
# arr_x2, arr_x4, arr_x8, arr_x16 = downscale_x2_gpu(pixels3d(IMAGE))
# print(arr_x2.shape, arr_x4.shape, arr_x8.shape, arr_x16.shape)
# IMAGE = make_surface(arr_x2)

# arr_x2 = upscale_x2_gpu(pixels3d(IMAGE))
# print(arr_x2.shape)
# IMAGE = make_surface(arr_x2)


#IMAGE, s2, s4, s8, s16 = bloom_gpu(IMAGE, False, threshold_=10)
#
# thresh = 255
# f = 1
# arr = cupy.asarray(pixels3d(IMAGE))
avg = []
grid, block = block_grid(IMAGE.get_width(), IMAGE.get_height())
v = 0.01
s = 0.01
hsv = 0
sat = 0

# source = pygame.image.load("../Assets/Parrot_alpha.png").convert_alpha()
# source = smoothscale(source, (WIDTH, HEIGHT))
# destination = pygame.image.load("../Assets/background_alpha.png").convert_alpha()
# destination = smoothscale(destination, (WIDTH, HEIGHT))
# destination_copy = destination.copy()


#
# get_gpu_info()
# block_and_grid_info(WIDTH, HEIGHT)



# IMAGE = scale(IMAGE, (800, 800))
# t1 = timeit.timeit("test(IMAGE)", "from __main__ import IMAGE, test", number=500)
# print(t1/500)

# test_write_float_surface(IMAGE)

# pred = pygame.mixer.Sound("../Assets/predator.ogg")
# pred_play = False
# vision_swap = pygame.mixer.Sound("../Assets/vision_swap.ogg")
# vision_swap_play = False
# vision_swap_play1 = False
# vision_swap_play2 = False
#
# FISHEYE_MODEL = fisheye_footprint(WIDTH, HEIGHT, 400, 300)

angle = 0
FRAME = 0
GAME = True
event_get = pygame.event.get
get_key = pygame.key.get_pressed
get_pos = pygame.mouse.get_pos
bl = 0
vbl = 1

import time
ti = time.time()

#
# grad = create_line_gradient_between_colors(math.sqrt(800 * 800 + 300 * 300), start_color=(255, 255, 220), end_color=(0, 0, 0))

#
# IMAGE = pygame.image.load("C:\\Users\\yoyob\\Desktop\\jt00c0tnu60b1.webp").convert()
# IMAGE = pygame.transform.smoothscale(IMAGE, (WIDTH, HEIGHT))

from pygame._sdl2.video import Window, Texture, Renderer, Image

screen = Window(title="pygame", size=(800, 800), position=(0,0),
       fullscreen=False, fullscreen_desktop=False)

rend = Renderer(screen, index=-1, accelerated=-1, vsync=False, target_texture=False)
gp = pygame.sprite.Group()
burst_experimental(
    render_=rend,
    image_=IMAGE,
    group_=gp,
    block_size_=8,
    rows_=128,
    columns_=100,
    x_=0,
    y_=0,
    max_angle_=-5
)


while GAME:
    # IMAGE = make_surface(hsv_gpu(cp.asarray(pixels3d(IMAGE).astype(dtype=cp.float32)), 0.1))
    # bloom(IMAGE, thresh, False)
    pygame.event.pump()

    keys = get_key()
    for event in event_get():

        if keys[pygame.K_ESCAPE]:
            GAME = False
            break

        if keys[pygame.K_F9]:
            im = smoothscale(SCREEN, (256, 256))
            pygame.image.save(im, "zoom1.png")

        if event.type == pygame.MOUSEMOTION:
            mouse_pos = pygame.math.Vector2(get_pos())

    SCREEN.fill((1, 1, 1))

    # rebuild_from_memory(SCREEN, VERTEX_ARRAY, blend_=0)

    # rebuild_from_frame(
    #     screen_=SCREEN,
    #     current_frame_=FRAME,
    #     start_frame=300,
    #     vertex_array_=VERTEX_ARRAY,
    #     blend_ = 0
    # )

    # display_burst(SCREEN, VERTEX_ARRAY)
    rend.clear()

    display_burst_experimental(SCREEN, rend, gp)
    rend.present()

    # SCREEN.fill((1, 1, 1))
    #SCREEN.blit(IMAGE, (0, 0), special_flags=BLEND_RGB_ADD)

    #
    # IMAGE = invert_gpu(IMAGE)
    # invert_inplace_cupy(pixels3d(IMAGE))
    #
    # IMAGE = sepia_gpu(IMAGE)
    # sepia_inplace_cupy(pixels3d(IMAGE))

    # IMAGE = bpf_gpu(IMAGE, thresh)
    # IMAGE = bpf1_gpu(IMAGE, grid, block, thresh)
    #
    #
    # IMAGE = grayscale_gpu(IMAGE)
    # IMAGE = grayscale_lum_gpu(IMAGE)
    #
    # IMAGE = median_gpu(IMAGE)
    # IMAGE = median1_gpu(IMAGE)

    # IMAGE = gaussian_3x3_gpu(IMAGE)
    # IMAGE = gaussian_5x5_gpu(IMAGE)

    # IMAGE = sobel_gpu(IMAGE)
    # IMAGE = prewitt_gpu(IMAGE)
    # IMAGE = canny_gpu(IMAGE)

    # IMAGE = color_reduction_gpu(IMAGE)

    # IMAGE = hsv_gpu(IMAGE, hsv, grid, block)

    # surf = hsl_gpu(IMAGE, hsv, grid, block)

    # hsl_effect(IMAGE, hsv)

    # IMAGE = brightness_gpu(IMAGE, sat, grid, block)


    # IMAGE = cartoon_gpu(
    #     IMAGE ,
    #     sobel_threshold= 255,
    #     median_kernel  = 4,
    #     color          = 8,
    #     contour_        = True,
    #     flag           = pygame.BLEND_RGB_ADD)

    # IMAGE = blending_gpu(source, destination, 0)
    # IMAGE = blend(source, destination, 50.0)
    # IMAGE = alpha_blending(source, destination)
    # alpha_blending_inplace(source, destination)

    # IMAGE = sharpen_gpu(IMAGE)

    # IMAGE = bloom_gpu(IMAGE, thresh, False, BLEND_RGB_ADD, factor_ = 3)

    # bpf(IMAGE, thresh)
    # x2, x4, x8, x16 = mult_downscale_gpu(cp.asarray(pixels3d(IMAGE)))

    # bloom(IMAGE, thresh, fast_=False)

    # IMAGE = shader_bloom_fast(IMAGE, threshold_=thresh)

    # shader_bloom_fast1(IMAGE, threshold_=thresh, smooth_=3, flag=BLEND_RGB_ADD, saturation_=False)

    # sharpen1_gpu(IMAGE, grid, block)

    # IMAGE = mirroring_gpu(IMAGE, grid, block, 1)

    # IMAGE = saturation_gpu(IMAGE, grid, block, sat)

    # IMAGE = bilateral_gpu(IMAGE, 4)

    # IMAGE = bilateral(IMAGE, 16.0, 80.0, kernel_size=3)

    # IMAGE = bilateral_fast_gpu(IMAGE, 4)

    # IMAGE = emboss5x5_gpu(IMAGE)

    # IMAGE = dithering_gpu(cp.asarray(pixels3d(IMAGE)), grid, block, 5.0)
    # dithering_int(IMAGE, 10)

    # IMAGE = test(IMAGE, grid, block)

    # surf = fisheye_gpu(IMAGE, thresh/125.0, 0.35, grid, block)
    # fisheye(IMAGE, FISHEYE_MODEL)

    # surf = swirl_gpu(IMAGE, angle/2 * 3.14/180.0, grid, block, 400, 300)
    # swirl2(IMAGE, 170.0)

    # wave(IMAGE, 8 * math.pi/180.0 + FRAME/10, 6)
    # surf = wave_gpu(IMAGE, 8 * math.pi/180.0 + FRAME/10, 8, grid, block)
    # surf = scale(surf, (WIDTH + 16, HEIGHT + 16))

    # surf = rgb_split_gpu(IMAGE, 10, 10, grid, block)

    # surf = zoom_gpu(IMAGE, mouse_pos.x, mouse_pos.y, grid, block, abs(hsv))


    # IMAGE = predator_vision(IMAGE,
    #                 sobel_threshold=1,
    #                 bpf_threshold=0,
    #                 bloom_threshold=0,
    #                 inv_colormap=False,
    #                 blend=pygame.BLEND_RGBA_ADD)

    # surf = chromatic_gpu(IMAGE, mouse_pos.x, mouse_pos.y, grid, block, 0.999, fx=abs(hsv / 12))

    # IMAGE = chromatic(IMAGE, 400, 300, 1.0, fx=0.0)

    # IMAGE = zoom(IMAGE, 400, 300, zx=abs(sat))

    # IMAGE = wavelength_map_gpu(IMAGE, grid, block, 0)

    # IMAGE = heatmap_gpu(IMAGE, grid, block, 1)
    # heatmap_gpu_inplace(IMAGE, grid, block, 0)

    # shader_rgb_to_yiq_inplace(IMAGE)

    # surf = downscale_surface_gpu(IMAGE, (75, 100), (1, 1), 0.9999, 100, 75)

    # surf = create_radial_gradient(800, 600, grad, amplitude=1.0/1.8, threads_=10)
    # grad = create_line_gradient_between_colors(
    #     1000,
    #     start_color=((255 - (thresh + 12)) % 255, (0 + thresh + 2) % 255 , (255 + (thresh + 8) ) % 255 ),
    #     end_color=(0, 0, 0))

    # SCREEN.blit(BCK, (0, 0))
    #SCREEN.fill((0, 0, 0, 0))

    # surf = create_quarter_radial_gradient_alpha\
    #     (800, 600,
    #
    #      start_color_   = (255-thresh, 0+thresh, 0, 255),
    #      end_color_     = (0, 0, 8, 0),
    #      amplitude        = 1.0/1.4,
    #      threads_       = 8
    # )



    # blood(SCREEN, BLOOD_MASK, hsv)



    # shader_bloom_fast1(SCREEN, smooth_=2, threshold_=0, flag=BLEND_RGB_ADD, saturation_=True)

    #IMAGE = zoom(IMAGE, 360, 550, zx=0.291)
    #IMAGE = bilateral_gpu(IMAGE, 8)
    #bloom(IMAGE, 128)




    # if 4 < time.time() - ti <= 9:
    #
    #     if not pred_play:
    #         pred.play()
    #     IMAGE = predator_gpu(
    #         IMAGE,
    #         grid, block,
    #         bloom_smooth = 10,
    #         bloom_threshold = int(bl),
    #         inv_colormap=True,
    #         blend = pygame.BLEND_RGB_MAX,
    #         bloom_flag = pygame.BLEND_RGB_ADD
    #     )
    #     pred_play = True



    # elif 10 < time.time() -ti < 16:
    #     if vision_swap_play is False:
    #         pred.stop()
    #         pred.play()
    #     shader_bloom_fast1(IMAGE, smooth_=int(bl), threshold_=0, flag=pygame.BLEND_RGB_ADD,
    #                        saturation_=True)
    #     IMAGE = wavelength_map_gpu(IMAGE, grid, block, 2)
    #     vision_swap_play = True
    #
    #
    # elif 17 < time.time() -ti < 22:
    #     if vision_swap_play1 is False:
    #         pred.stop()
    #         pred.play()
    #     blur(IMAGE, t_=4)
    #     shader_bloom_fast1(IMAGE, smooth_=int(bl), threshold_=0, flag=pygame.BLEND_RGB_ADD,
    #                        saturation_=True)
    #     IMAGE = wavelength_map_gpu(IMAGE, grid, block, 0)
    #     vision_swap_play1 = True
    #
    #
    # elif 24 < time.time() -ti < 50:
    #     if vision_swap_play2 is False:
    #         pred.stop()
    #         pred.play()
    #     blur(IMAGE, t_=4)
    #     shader_bloom_fast1(IMAGE, smooth_=int(bl), threshold_=0, flag=pygame.BLEND_RGB_ADD,
    #                        saturation_=True)
    #     # IMAGE = wavelength_map_gpu(IMAGE, grid, block, 1)
    #
    #     IMAGE = bpf_gpu(IMAGE, threshold_=150)
    #
    #     #IMAGE = sobel_gpu(IMAGE)
    #     #IMAGE.blit(IMAGE_, (0,0), special_flags=pygame.BLEND_RGB_SUB)
    #     vision_swap_play2 = True



    if bl>=50:
        vbl = -1
    elif bl <=0:
        vbl = +1
    bl += vbl



    # thresh -= f
    # if thresh <= 0:
    #     thresh = 0
    #     f *= -1
    # if thresh >= 255:
    #     f *= -1
    #     tresh = 255
    # thresh %= 255

    hsv += v
    if hsv > 1.0:
        hsv = 0.99
        v *= -1
    if hsv < 0.0:
        hsv = 0.01
        v *= -1

    sat += s
    if sat >= 1.0:
        sat = 0.99
        s *= -1
    if sat <= -1.0:
        sat = -0.99
        s *= -1

    angle += 5
    # angle %= 360

    # im = make_surface(im.transpose(1, 0, 2))
    # arr_x2, arr_x4, arr_x8, arr_x16 = downscale_x2_gpu(pixels3d(IMAGE))
    # arr_x2 = downscale_x2_gpu(pixels3d(IMAGE))
    # im = make_surface(im)
    #SCREEN.fill((0, 0, 0))


    # x16 = smoothscale(make_surface(cp.asnumpy(x2)), (WIDTH, HEIGHT))
    # x2 = make_surface(cp.asnumpy(x2))

    # SCREEN.blit(surf, (0, 0)) # , special_flags=BLEND_RGB_ADD)



    clock.tick(65)
    t = clock.get_fps()
    avg.append(t)

    # show_fps(SCREEN, t, avg)
    print(t)
    FRAME += 1
    # pygame.display.flip()



pygame.quit()









v = 0.01
hsv = 0
avg = []
# grid, block = block_grid(IMAGE.get_width(), IMAGE.get_height())
while 1:
    # arr = hsv_gpu(cp.asarray(pixels3d(IMAGE), dtype=cp.float32), hsv, grid, block)
    # # hsl_effect(IMAGE, hsv)
    # IMAGE = make_surface(arr)

    hsv += v
    if hsv > 1.0:
        hsv = 1.0
        v *= -1
    if hsv < 0.0:
        hsv = 0.0
        v *= -1

    # arr = grayscale_lum_gpu(cp.asarray(pixels3d(IMAGE), dtype=cp.uint8))



    # sobel(IMAGE, 0)
    # cartoon(IMAGE)
    # median(IMAGE, 8)
    # SCREEN.fill((0, 0, 0))
    pygame.event.pump()
    # r = sepia_cupy1(arr)
    # print(r, r.shape)
    # surf = make_surface(r)
    # pygame.surfarray.blit_array(SCREEN, arr)
    SCREEN.blit(IMAGE, (0, 0))
    IMAGE = IMAGE_COPY.copy()
    clock.tick(8000)
    t = clock.get_fps()
    avg.append(t)
    show_fps(SCREEN, t, avg)
    # print(t)
    pygame.display.flip()
    pass


#
# IMAGE = load_image()
# bgr(IMAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_BGR.jpg")
#
# IMAGE = load_image()
# brg(IMAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_BRG.jpg")
#
# IMAGE = load_image()
# grey(IMAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_GRAY.jpg")
#
# IMAGE = load_image()
# sepia(IMAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_SEPIA.jpg")
#
# IMAGE = load_image()
# median(IMAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_MEDIA_F.jpg")
#
# IMAGE = load_image()
# median(IMAGE, kernel_size_=2,
#        fast_=False,
#        reduce_factor_=1)
# pygame.image.save(IMAGE, "../Assets/Aliens_MEDIA_F2.jpg")
#
# IMAGE = load_image()
# median(IMAGE, kernel_size_=4,
#        fast_=False,
#        reduce_factor_=1)
# pygame.image.save(IMAGE, "../Assets/Aliens_MEDIA_F4.jpg")
#
# IMAGE = load_image()
# median(IMAGE, kernel_size_=8,
#        fast_=False,
#        reduce_factor_=1)
# pygame.image.save(IMAGE, "../Assets/Aliens_MEDIA_F8.jpg")
#
# IMAGE = load_image()
# median_grayscale(IMAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_MEDIA_G.jpg")
#
# IMAGE = load_image()
# median_grayscale(IMAGE, kernel_size_=8)
# pygame.image.save(IMAGE, "../Assets/Aliens_MEDIA_G8.jpg")
#
# IMAGE = load_image()
# median_avg(IMAGE, kernel_size_=8)
# pygame.image.save(IMAGE, "../Assets/Aliens_MEDIA_AVG8.jpg")
#
# IMAGE = load_image("background.jpg")
# # IMAGE = load_image(im="cat.png")
# color_reduction(IMAGE, color=4)
# pygame.image.save(IMAGE, "../Assets/bck_COLOR.jpg")
#
# IMAGE = load_image("background.jpg")
# # IMAGE = load_image(im="cat.png")
# color_reduction(IMAGE, color=16)
# pygame.image.save(IMAGE, "../Assets/bck_COLOR1.jpg")
#
# IMAGE = load_image()
# sobel(IMAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_SOBEL.jpg")
#
# IMAGE = load_image()
# sobel(IMAGE, threshold_=1)
# pygame.image.save(IMAGE, "../Assets/Aliens_SOBEL1.jpg")
#
# IMAGE = load_image()
# sobel_fast(IMAGE, amplitude=1)
# pygame.image.save(IMAGE, "../Assets/Aliens_SOBEL_F1.jpg")
#
# IMAGE = load_image()
# sobel_fast(IMAGE, amplitude=2)
# pygame.image.save(IMAGE, "../Assets/Aliens_SOBEL_F2.jpg")
#
# IMAGE = load_image()
# invert(IMAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_INVERT.jpg")
#
# IMAGE = load_image()
# hsl_effect(IMAGE, 0.5)
# pygame.image.save(IMAGE, "../Assets/Aliens_HSL_1.jpg")
#
# IMAGE = load_image()
# hsl_effect(IMAGE, -0.2)
# pygame.image.save(IMAGE, "../Assets/Aliens_HSL_2.jpg")
#
# IMAGE = load_image()
# blur(IMAGE, t_=4)
# pygame.image.save(IMAGE, "../Assets/Aliens_BLUR.jpg")
#
# IMAGE = load_image()
# blur(IMAGE, t_=8)
# pygame.image.save(IMAGE, "../Assets/Aliens_BLUR_2.jpg")
#
# IMAGE = load_image()
# swirl2(IMAGE, 25)
# pygame.image.save(IMAGE, "../Assets/Aliens_SWIRL25.jpg")
#
# IMAGE = load_image()
# swirl2(IMAGE, 90)
# pygame.image.save(IMAGE, "../Assets/Aliens_SWIRL90.jpg")
#
# IMAGE = load_image()
# plasma_config(IMAGE, 50, 0.5, 0.12, 0.38, 0.1)
# pygame.image.save(IMAGE, "../Assets/Aliens_plasma_config.jpg")
#
# IMAGE = load_image()
# plasma_config(IMAGE, 50, 0.5, 0.12, 0.38, 0.1, 0.5, 0.8)
# pygame.image.save(IMAGE, "../Assets/Aliens_plasma_config1.jpg")
#
# IMAGE = load_image()
# brightness(IMAGE, -0.5)
# pygame.image.save(IMAGE, "../Assets/Aliens_BRIGHT1.jpg")
#
# IMAGE = load_image()
# brightness(IMAGE, 0.4)
# pygame.image.save(IMAGE, "../Assets/Aliens_BRIGHT2.jpg")
#
# IMAGE = load_image()
# brightness_exclude(IMAGE, 0.5, color=(0, 0, 0))
# pygame.image.save(IMAGE, "../Assets/Aliens_BRIGHT_EXLUDE.jpg")
#
# IMAGE = load_image()
# brightness_bpf(IMAGE, 0.5, bpf_threshold=10)
# pygame.image.save(IMAGE, "../Assets/Aliens_BRIGHT_PBF.jpg")
#
# IMAGE = load_image()
# saturation(IMAGE, -0.1)
# pygame.image.save(IMAGE, "../Assets/Aliens_SAT0.jpg")
#
# IMAGE = load_image()
# saturation(IMAGE, 0.5)
# pygame.image.save(IMAGE, "../Assets/Aliens_SAT.jpg")
#
# IMAGE = load_image()
# bpf(IMAGE, 64)
# pygame.image.save(IMAGE, "../Assets/Aliens_BPF.jpg")
#
# IMAGE = load_image()
# bpf(IMAGE, 200)
# pygame.image.save(IMAGE, "../Assets/Aliens_BPF1.jpg")
#
# IMAGE = load_image()
# bloom(IMAGE, 128)
# pygame.image.save(IMAGE, "../Assets/Aliens_BLOOM.jpg")
#
# IMAGE = load_image()
# bloom(IMAGE, 1)
# pygame.image.save(IMAGE, "../Assets/Aliens_BLOOM1.jpg")
#
# IMAGE = load_image()
# tv_scan(IMAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_TVSCAN.jpg")
#
# IMAGE = load_image()
# tv_scan(IMAGE, 20)
# pygame.image.save(IMAGE, "../Assets/Aliens_TVSCAN1.jpg")
#
# IMAGE = load_image()
# rgb_split(IMAGE, 16)
# pygame.image.save(IMAGE, "../Assets/Aliens_SPLIT_RGB.jpg")
#
# IMAGE = load_image()
# IMAGE = rgb_split_clean(IMAGE, 2)
# pygame.image.save(IMAGE, "../Assets/Aliens_SPLIT_RGB_CLEAN.jpg")
#
# IMAGE = load_image()
# IMAGE = rgb_split_clean(IMAGE, 8)
# pygame.image.save(IMAGE, "../Assets/Aliens_SPLIT_RGB_CLEAN1.jpg")
#
# IMAGE = load_image()
# heatmap(IMAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_HEATMAP.jpg")
#
# IMAGE = load_image()
# heatmap(IMAGE, False)
# pygame.image.save(IMAGE, "../Assets/Aliens_HEATMAP_INV.jpg")
#
# IMAGE = load_image()
# predator_vision(IMAGE,
#                 sobel_threshold=1,
#                 bpf_threshold=1,
#                 bloom_threshold=20,
#                 inv_colormap=True,
#                 blend=pygame.BLEND_RGBA_ADD)
# pygame.image.save(IMAGE, "../Assets/Aliens_PREDATOR_ADD.jpg")
#
# IMAGE = load_image()
# predator_vision(IMAGE,
#                 sobel_threshold=1,
#                 bpf_threshold=1,
#                 bloom_threshold=20,
#                 inv_colormap=True,
#                 blend=pygame.BLEND_RGBA_MIN)
# pygame.image.save(IMAGE, "../Assets/Aliens_PREDATOR_MIN.jpg")
#
# IMAGE = load_image()
# predator_vision(IMAGE,
#                 sobel_threshold=1,
#                 bpf_threshold=1,
#                 bloom_threshold=20,
#                 inv_colormap=True,
#                 blend=pygame.BLEND_RGBA_MAX)
# pygame.image.save(IMAGE, "../Assets/Aliens_PREDATOR_MAX.jpg")
#
# IMAGE = load_image()
# predator_vision(IMAGE,
#                 sobel_threshold=1,
#                 bpf_threshold=1,
#                 bloom_threshold=20,
#                 inv_colormap=True,
#                 blend=pygame.BLEND_RGBA_SUB)
# pygame.image.save(IMAGE, "../Assets/Aliens_PREDATOR_SUB.jpg")
#
# IMAGE = load_image()
# predator_vision(IMAGE,
#                 sobel_threshold=1,
#                 bpf_threshold=1,
#                 bloom_threshold=20,
#                 inv_colormap=True,
#                 blend=pygame.BLEND_RGBA_MULT)
# pygame.image.save(IMAGE, "../Assets/Aliens_PREDATOR_MULT.jpg")
#
# IMAGE = load_image()
# predator_vision(IMAGE, inv_colormap=True)
# pygame.image.save(IMAGE, "../Assets/Aliens_PREDATOR_INV.jpg")
#
# IMAGE = load_image()
# mirroring(IMAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_MIRROR.jpg")
#
# IMAGE = load_image()
# sharpen(IMAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_SHARP.jpg")
#
# IMAGE = load_image()
# IMAGE = blend(IMAGE, BCK, 50.0)
# pygame.image.save(IMAGE, "../Assets/Aliens_BLEND.jpg")
#
# IMAGE = load_image()
# IMAGE = cartoon(
#     IMAGE,
#     sobel_threshold=32,
#     median_kernel=4,
#     color=32,
#     flag=BLEND_RGB_ADD
# )
# pygame.image.save(IMAGE, "../Assets/Aliens_CARTOON_ADD.jpg")
#
# IMAGE = load_image()
# IMAGE = cartoon(
#     IMAGE,
#     sobel_threshold=32,
#     median_kernel=4,
#     color=32,
#     flag=pygame.BLEND_RGB_SUB
# )
# pygame.image.save(IMAGE, "../Assets/Aliens_CARTOON_SUB.jpg")
#
# IMAGE = load_image()
# IMAGE = cartoon(
#     IMAGE,
#     sobel_threshold=32,
#     median_kernel=4,
#     color=32,
#     flag=pygame.BLEND_RGB_MULT
# )
# pygame.image.save(IMAGE, "../Assets/Aliens_CARTOON_MULT.jpg")
#
# IMAGE = load_image()
# IMAGE = cartoon(
#     IMAGE,
#     sobel_threshold=32,
#     median_kernel=4,
#     color=32,
#     flag=pygame.BLEND_RGB_MIN
# )
# pygame.image.save(IMAGE, "../Assets/Aliens_CARTOON_MIN.jpg")
#
# IMAGE = load_image()
# IMAGE = cartoon(
#     IMAGE,
#     sobel_threshold=32,
#     median_kernel=4,
#     color=32,
#     flag=pygame.BLEND_RGB_MAX
# )
# pygame.image.save(IMAGE, "../Assets/Aliens_CARTOON_MAX.jpg")
#
# IMAGE = load_image()
# bluescale(IMAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_BLUESCALE.jpg")
#
# IMAGE = load_image()
# redscale(IMAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_REDSCALE.jpg")
#
# IMAGE = load_image()
#
# dirt_lens_image = [
#     pygame.image.load("../Assets/Bokeh__Lens_Dirt_9.jpg").convert(),
#     pygame.image.load("../Assets/Bokeh__Lens_Dirt_38.jpg").convert(),
#     pygame.image.load("../Assets/Bokeh__Lens_Dirt_46.jpg").convert(),
#     pygame.image.load("../Assets/Bokeh__Lens_Dirt_50.jpg").convert(),
#     pygame.image.load("../Assets/Bokeh__Lens_Dirt_54.jpg").convert(),
#     pygame.image.load("../Assets/Bokeh__Lens_Dirt_67.jpg").convert()
# ]
#
# lens = dirt_lens_image[ 1 ]
# lens = pygame.transform.scale(lens, (WIDTH, HEIGHT))
# import timeit
#
# dirt_lens(IMAGE, flag=BLEND_RGB_ADD, lens_model=lens, light=0.2)
# pygame.image.save(IMAGE, "../Assets/Aliens_dirt_lens.jpg")
# t = timeit.timeit("dirt_lens(IMAGE, lens_model=lens, flag=BLEND_RGB_ADD,  light=-0.2)",
#                   "from __main__ import dirt_lens, IMAGE, BLEND_RGB_ADD, lens", number=100)
# print("DIRT LENS :", t / 100)
#
# IMAGE = load_image()
# fisheye_model = fisheye_footprint(WIDTH + 1, HEIGHT + 1)
# fisheye(IMAGE, fisheye_model)
# pygame.image.save(IMAGE, "../Assets/Aliens_FISHEYE.jpg")
#
# IMAGE = load_image()
# blood_surface = pygame.image.load("../Assets/redvignette.png").convert_alpha()
# blood_surface = pygame.transform.smoothscale(blood_surface, (WIDTH, HEIGHT))
# BLOOD_MASK = numpy.asarray(pygame.surfarray.pixels_alpha(blood_surface) / 255.0, numpy.float32)
# PERCENTAGE = 0.5
# blood(IMAGE, BLOOD_MASK, PERCENTAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_BLOOD.jpg")
#
# IMAGE = load_image()
# PERCENTAGE = 0.9
# blood(IMAGE, BLOOD_MASK, PERCENTAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_BLOOD1.jpg")

IMAGE = load_image(im="cat.png")
# grey(IMAGE)
IMAGE = dithering(IMAGE, factor_=4)
pygame.image.save(IMAGE, "../Assets/cat_DITHERING.jpg")
IMAGE = load_image(im="cat.png")
# grey(IMAGE)
IMAGE = dithering(IMAGE, factor_=2)
pygame.image.save(IMAGE, "../Assets/cat_DITHERING2.jpg")

import timeit
import time


#
# IMAGE = load_image(im="cat.png")
# new_IMAGE = pixelation(IMAGE)
# pygame.image.save(new_IMAGE,  "../Assets/Aliens_PIXELATE.jpg")

IMAGE = load_image(im="parrot.jpg")
palette_change(IMAGE, PICO_8)
pygame.image.save(IMAGE, "../Assets/parrot_PICO_8_CUSTOM.png")
t = timeit.timeit("palette_change(IMAGE, PICO_8_CUSTOM)",
              "from __main__ import palette_change, IMAGE, PICO_8_CUSTOM",
              number=10)
print(t/10)

#
# IMAGE = load_image(im="parrot.jpg").convert()
# palette_change(pixels3d(IMAGE), COMMODORE_64)
# pygame.image.save(IMAGE, "../Assets/Aliens_APPLE.jpg")
#
#
# IMAGE = load_image(im="cat.png")
# grey(IMAGE)
# IMAGE = emboss(IMAGE, BLEND_RGB_MAX)
# pygame.image.save(IMAGE, "../Assets/Aliens_EMBOSS.jpg")
#
#
# IMAGE = load_image(im="cat.png")
# # grey(IMAGE)
# dithering_int(IMAGE, amplitude=8)
# pygame.image.save(IMAGE, "../Assets/cat_DITHERING_INT.jpg")
# t = timeit.timeit("dithering_int(IMAGE, amplitude=4)",
#                   "from __main__ import dithering_int, IMAGE", number=100)
# print("DITHERING INT : ", t / 100)
# #
# IMAGE = load_image(im="cat.png").convert()
# convert_27(IMAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_CPC64.png")
#
# IMAGE = load_image(im="cat.png").convert()
# cpc464(IMAGE)
# pygame.image.save(IMAGE, "../Assets/Aliens_CPC641.png")
# t = timeit.timeit("cpc464(IMAGE)",
#                   "from __main__ import cpc464, IMAGE, pixels3d", number=100)
# print("CPC464 : ", t / 100)
#
# IMAGE = load_image(im="cat.png").convert()
# IMAGE = bilateral(IMAGE, 2.5, 80)
# pygame.image.save(IMAGE, "../Assets/Aliens_BILATERAL.png")
# t = timeit.timeit("bilateral(IMAGE, 2, 80)",
#                   "from __main__ import bilateral, IMAGE", number=100)
# print("BILATERAL FILTER : ", t / 100)
