# cython: binding=False, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True,
# profile=False, initializedcheck=False, exceptval(check=False)
# cython: optimize.use_switch=True
# cython: warn.maybe_uninitialized=False
# cython: warn.unused=False
# cython: warn.unused_result=False
# cython: warn.unused_arg=False
# cython: language_level=3
# cython: write_stub_file = True
# encoding: utf-8


"""
Library Overview
The functions appear to be part of a library designed for image manipulation and palette management, 
for applications such as graphical rendering, image processing, or creating custom color palettes.
The library may be used in graphics software or visual applications where images need to be rendered 
with specific color palettes, or where images need to be modified dynamically based on palette data.

Image Surface: refers to an object representing an image, where individual pixels can be accessed
and manipulated. Palette: Refers to a collection of colors that can be applied to images, often used in
visual design, digital art, or simulations.Temporary Buffer: This could be used to store intermediate 
results during computations, reducing the need to perform expensive operations multiple times.
Overall, the purpose of the library is to provide tools for manipulating images at the color level, 
either by changing palettes or creating new ones from scratch, optimizing image handling for graphical applications.
"""
import numpy
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ImportWarning)

import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"

try:
    cimport cython
    from cython.parallel cimport prange, parallel
    from cpython cimport PyObject_IsInstance

except ImportError:
    raise ImportError("\n<cython> library is missing on your system."
          "\nTry: \n   C:\\pip install cython on a window command prompt.")

try:
    import pygame
    from pygame import Surface
    from pygame.surfarray import pixels3d, array_alpha, pixels_alpha, array3d, \
        make_surface, blit_array
    from pygame.transform import smoothscale

except ImportError:
    raise ImportError("\n<Pygame> library is missing on your system."
          "\nTry: \n   C:\\pip install pygame on a window command prompt.")


try:
    from numpy import empty, uint8, float32, asarray, \
        ascontiguousarray, zeros, uint32, int32, int8, array, ndarray
except ImportError:
    raise ImportError("\n<numpy> library is missing on your system."
          "\nTry: \n   C:\\pip install numpy on a window command prompt.")

from PygameShader.misc cimport rgb_to_int_c, int_to_rgb_c
from PygameShader.misc cimport is_type_memoryview

from PygameShader.config import OPENMP, THREAD_NUMBER, __VERSION__
from libc.string cimport memcpy
from libc.float cimport FLT_MAX
from libc.stdlib cimport malloc, free


cdef int THREADS = 1

if OPENMP:
     THREADS = THREAD_NUMBER

DEF SCHEDULE = 'static'

DEF ONE_255      = 1.0/255.0
DEF ONE_360      = 1.0/360.0
DEF ONE_1024     = 1.0/1024

"""
Enum of common palettes based on https://en.wikipedia.org/wiki/List_of_color_palettes
All palette definition taken from
https://en.wikipedia.org/wiki/List_of_8-bit_computer_hardware_graphics
"""


# THIS LIBRARY CONTAINS ALL THE PALETTES FOR THE PROJECT
# INCLUDES :
# + TELETEXT
# + BBC_MICRO
# + CGA_MODE4_PAL1_LOW
# + CGA_MODE4_PAL1_HIGH
# + CGA_MODE4_PAL2_LOW
# + CGA_MODE4_PAL2_HIGH
# + CGA_MODE5_LOW
# + CGA_MODE5_HIGH
# + ZX_SPECTRUM_LOW
# + ZX_SPECTRUM_HIGH
# + APPLE_II_LOW
# + APPLE_II_HIGH
# + APPLE_II
# + COMMODORE_64
# + AMSTRAD_CPC
# + MSX
# + TO7
# + PICO_8
# + MICROSOFT_WINDOWS_16
# + MICROSOFT_WINDOWS_20
# + MICROSOFT_WINDOWS_PAINT
# + MONO_PHOSPHOR_AMBER
# + MONO_PHOSPHOR_LTAMBER
# + MONO_PHOSPHOR_GREEN1
# + MONO_PHOSPHOR_GREEN2
# + MONO_PHOSPHOR_GREEN3
# + AAP64
# + APOLLO
# + FUNKYFUTURE
# + VINIK24
# + TWILIOQUEST76
# + IRIDESCENTCRYSTAL
# + AAPSPLENDOR128
# + LOSPEC500
# + FAMICUBE
# SILVER

_CGA_TEST = "The Color Graphics Adapter (CGA) outputs what IBM called digital RGB[1] " \
           "(that is, the R, G, B (and I) signals from the graphics card to the monitor " \
           "can each only have two states: on or off). CGA supports a maximum of 16 colors." \
           " However, its 320×200 graphics modes is restricted to fixed palettes containing " \
           "only four colors, and the 640×200 graphic modes is only two colors. 16 colors are" \
           " only available in text modes or the tweaked text 160×100 modes. A different set" \
           " of 16 colors is available in composite modes with an NTSC composite monitor. " \
           "(Independent groups have also demonstrated much larger composite color sets—over" \
           " 256 colors—on a composite monitor by the use of artifact color techniques." \
           " See Color Graphics Adapter#High color depth.) The full standard RGBI palette is a " \
           "variant of the 4-bit RGBI schema. Although the RGBI signals each have only two " \
           "states, the CGA color monitor decodes them as if RGB signals had four levels. " \
           "Darker colors are the basic RGB 2nd level signals except for brown, which is dark" \
           " yellow with the level for the green component halved (1st level). Brighter colors" \
           " are made by adding a uniform intensity one-level signal to every RGB signal of the" \
           " dark ones, reaching the 3rd level (except dark gray which reaches only the 1st " \
           "level), and in this case yellow is produced as if the brown were ordinary dark " \
           "yellow."

LIST_PALETTES = {
    "TELETEXT" :
        "World System Teletext Level 1 (1976) uses a 3-bit RGB, 8-color palette."
        " Teletext has 40×25 characters per page of which the first row is reserved"
        " for a page header. Every character cell has a background color and a text color."
        " These attributes along with others are set through control codes which each "
        "occupy one character position. Graphics characters consisting of 2×3 cells can "
        "used following a graphics color attribute.",

    "BBC_MICRO":
        "BBC Micro has 8 display modes, with resolutions like 640×256 (max. 2 colors),"
        " 320×256 (max. 4 colors) and 160×256 (max. 16 logical colors). No display modes"
        " have cell attribute clashes. The palette available has only 8 physical colors,"
        " plus a further 8 flashing colors (each being one of the eight non-flashing colors"
        " alternating with its physical complement every second), and the display modes can"
        " have 16, 4 or 2 simultaneous colors.",


    "CGA_MODE4_PAL1_LOW" : _CGA_TEST,
    "CGA_MODE4_PAL1_HIGH": _CGA_TEST,
    "CGA_MODE4_PAL2_LOW" : _CGA_TEST,
    "CGA_MODE4_PAL2_HIGH": _CGA_TEST,
    "CGA_MODE5_LOW"      : _CGA_TEST,
    "CGA_MODE5_HIGH"     : _CGA_TEST,
    "ZX_SPECTRUM_LOW"    :
        "The ZX Spectrum (and compatible) computers use a variation of the 4-bit RGBI palette"
        " philosophy. This results in each of the colors of the 3-bit palette to have a basic"
        " and bright variant, with the exception of black. This was accomplished by having a "
        "maximum voltage level for the bright variant, and a lower voltage level for the basic"
        " variant. Due to this, black is the same in both variants.",
    "ZX_SPECTRUM_HIGH"   :
        "The ZX Spectrum (and compatible) computers use a variation of the 4-bit RGBI palette"
        " philosophy. This results in each of the colors of the 3-bit palette to have a basic"
        " and bright variant, with the exception of black. This was accomplished by having a "
        "maximum voltage level for the bright variant, and a lower voltage level for the basic"
        " variant. Due to this, black is the same in both variants.",

    "APPLE_II_LOW"       :
        "The Apple II series features a 16-color composite video palette, based on the YIQ"
        " color space used by the NTSC color TV system.[10][11]."
        "The Apple II features low-res and hi-res modes. The 40x48 pixel lo-res modes allowed"
        " 15 different colors plus a duplicate gray(**).[12] * The majority of Apple graphic"
        " applications used the hi-res modes, which had 280×192 pixels (effectively 140x192"
        " on a color monitor). The hi-res modes allowed six colors: black, white, blue, orange,"
        "green and purple.",
    "APPLE_II_HIGH"      :
        "The Apple II series features a 16-color composite video palette, based on the YIQ"
        " color space used by the NTSC color TV system.[10][11]."
        "The Apple II features low-res and hi-res modes. The 40x48 pixel lo-res modes allowed"
        " 15 different colors plus a duplicate gray(**).[12] * The majority of Apple graphic"
        " applications used the hi-res modes, which had 280×192 pixels (effectively 140x192"
        " on a color monitor). The hi-res modes allowed six colors: black, white, blue, orange,"
        "green and purple.",
    "APPLE_II"           :
        "The Apple II series features a 16-color composite video palette, based on the YIQ"
        " color space used by the NTSC color TV system.[10][11]."
        "The Apple II features low-res and hi-res modes. The 40x48 pixel lo-res modes allowed"
        " 15 different colors plus a duplicate gray(**).[12] * The majority of Apple graphic"
        " applications used the hi-res modes, which had 280×192 pixels (effectively 140x192"
        " on a color monitor). The hi-res modes allowed six colors: black, white, blue, orange,"
        "green and purple.",
    "COMMODORE_64"       :
        "The Commodore 64 has two graphic modes: Multicolor and High Resolution."
        "In the Multicolor 160×200, 16-color modes, every cell of 4×8, 2:1 aspect ratio "
        "pixels can have one of four colors: one shared with the entire screen, the two"
        " background and foreground colors of the corresponding text modes character, and"
        " one more color also stored in the color RAM area, all of them freely selectable"
        " among the entire palette.In the High Resolution 320×200, 16-color modes, every "
        "cell of 8×8 pixels can have one of the two background and foreground colors of the"
        " correspondent text modes character, both freely selectable among the entire palette.",
    "AMSTRAD_CPC"        :
        "The Amstrad CPC 464/664/6128 series of computers generates the available palette with"
        " 3 levels (not bits) for every RGB primary. Thus, there are 27 different RGB "
        "combinations, from which 16 can be simultaneously displayed in low resolution modes,"
        " four in medium resolution modes and two in high resolution modes.[7]",
    "MSX"                :
        "The MSX series has two graphic modes. The MSX BASIC Screen 3 modes is a low-resolution"
        " modes with 15 colors, in which every pixel can be any of the 15 available colors. "
        "Screen modes 2 is a 256×192 high-resolution modes with 15 colors, in which each of "
        "every eight consecutive pixels can only use 2 colors.",
    "TO7"                :
        "For Thomson computers, a popular brand in France, the most common display modes "
        "are 320×200, with 8×1 attribute cells with 2 colors. Here the intensity byte "
        "affects saturation and not only brightness variations.Thomson MO5 and TO7 "
        "The Thomson MO5 generated graphics based on a EFGJ03L gate array.[2] The palette "
        "was based on 8 RGB primary colors, with an intensity bit that could change its "
        "brightness or saturation.[3] This allowed the machine to generate a 320×200 16 "
        "color display, but subject to proximity constraints (only two colors for a 8x1 pixel"
        " area). The Thomson TO7 had similar graphic abilities and palette.[4]",

    "PICO_8"             :
        "Every pixel on PICO-8 is stored as a 4-bit value in memory. Because a 4-bit value"
        " can only hold the values 0-15, this means pixels can only choose from a list of 16"
        " colors. This list is referred to as the palette. PICO-8 has three layers of palettes. "
        "Only the first two are configurable. The first is used during each draw call, "
        "re-mapping the requested 4-bit indices to the 4-bit indices that are actually written"
        " to screen data memory. The second is used when the frame is presented to the viewer,"
        " re-mapping the 4-bit indices in the screen data to 8-bit system color indices. "
        "The third maps the 8-bit system color indices to pre-defined R,G,B values.",

    "PICO_8_CUSTOM"     :
        "Every pixel on PICO-8 is stored as a 4-bit value in memory. Because a 4-bit value"
        " can only hold the values 0-15, this means pixels can only choose from a list of 16"
        " colors. This list is referred to as the palette. PICO-8 has three layers of palettes. "
        "Only the first two are configurable. The first is used during each draw call, "
        "re-mapping the requested 4-bit indices to the 4-bit indices that are actually written"
        " to screen data memory. The second is used when the frame is presented to the viewer,"
        " re-mapping the 4-bit indices in the screen data to 8-bit system color indices. "
        "The third maps the 8-bit system color indices to pre-defined R,G,B values.",

    "MICROSOFT_WINDOWS_16" : "Microsoft Windows and IBM OS/2 default 16-color palette",


    "MICROSOFT_WINDOWS_20":
        "Microsoft Windows default 20-color palette.In 256-color modes,"
        " there are four additional standard Windows colors, twenty system reserved colors"
        " in total;[1][2] thus the system leaves 236 palette indexes free for applications "
        "to use. The system color entries inside a 256-color palette table are the first ten"
        " plus the last ten. In any case, the additional system colors do not seem to add a"
        " sharp color richness: they are only some intermediate shades of grayish colors.",

    "MICROSOFT_WINDOWS_PAINT": "Microsoft paint color palette",
    "MONO_PHOSPHOR_AMBER"    : "MONOCHROME 2 amber colors",
    "MONO_PHOSPHOR_LTAMBER"  : "MONOCHROME 2 amber colors",
    "MONO_PHOSPHOR_GREEN1"   : "MONOCHROME 2 green colors",
    "MONO_PHOSPHOR_GREEN2"   : "MONOCHROME 2 green colors",
    "MONO_PHOSPHOR_GREEN3"   : "MONOCHROME 2 green colors",
    "AAP64"                  : "64 colors palette by Adigun Polack",
    "APOLLO"                 : "46 colors palette by AdamCYounis",
    "FUNKYFUTURE"            : "8 colors palette Created by Shamaboy",
    "VINIK24"                : "24 colors palette Created by Vinik",
    "TWILIOQUEST76"          : "76 colors palette Created by Kerrie Lake",
    "IRIDESCENTCRYSTAL"      : "Created by LostInIndigo",
    "AAPSPLENDOR128"         : "128 colors Created by Adigun A. Polack",
    "LOSPEC500"              : "https://lospec.com/palette-list/lospec500 - Collaboration",
    "FAMICUBE"               : "Created by Arne as part of his Famicube Project.",
    "SILVER"                 : "Created by Okee"
}


_TELETEXT_NORMALIZED = array([
    [ 0., 0., 0. ],
    [ 0., 0., 255.0/255.0 ],
    [ 255.0/255.0, 0.0, 0.0 ],
    [ 255.0/255.0, 0.0, 255.0/255.0 ],
    [ 0., 255.0/255.0, 0.0 ],
    [ 0.0, 255.0/255.0, 255.0/255.0 ],
    [ 255.0/255.0, 255.0/255.0, 0.0 ],
    [ 255.0/255.0, 255.0/255.0, 255.0/255.0]
], dtype=float32)
TELETEXT =_TELETEXT_NORMALIZED * <float>255.0

BBC_MICRO = TELETEXT

_CGA_MODE4_PAL1_NORMALIZED_LOW = array([
    [ 0., 0., 0. ],
    [ 0., 0.66666, 0.6666 ],
    [ 0.66666, 0., 0.6666 ],
    [ 0.66666, 0.6666, 0.66666 ]
], dtype=float32)
CGA_MODE4_PAL1_LOW =_CGA_MODE4_PAL1_NORMALIZED_LOW * <float>255.0

_CGA_MODE4_PAL1_NORMALIZED_HIGH = array([
    [ 0., 0., 0. ],
    [ 85.0/255.0, 255.0/255.0, 255.0/255.0 ],
    [ 255.0/255.0, 85.0/255.0, 255.0/255.0 ],
    [ 255.0/255.0, 255.0/255.0, 255.0/255.0 ]
], dtype=float32)
CGA_MODE4_PAL1_HIGH =_CGA_MODE4_PAL1_NORMALIZED_HIGH * <float>255.0


_CGA_MODE4_PAL2_NORMALIZED_LOW = array([
    [ 0., 0., 0. ],
    [ 0.0, 170.0/255.0, 0.0 ],
    [ 170.0/255.0, 0.0, 0.0 ],
    [ 170.0/255.0, 85.0/255.0, 0.0 ]
], dtype=float32)
CGA_MODE4_PAL2_LOW =_CGA_MODE4_PAL2_NORMALIZED_LOW * <float>255.0

_CGA_MODE4_PAL2_NORMALIZED_HIGH = array([
    [ 0., 0., 0. ],
    [ 85.0/255.0, 255.0/255.0, 85.0/255.0],
    [ 255.0/255.0, 85.0/255.0, 85.0/255.0 ],
    [ 255.0/255.0, 255.0/255.0, 85.0/255.0 ]
], dtype=float32)
CGA_MODE4_PAL2_HIGH =_CGA_MODE4_PAL2_NORMALIZED_HIGH * <float>255.0


_CGA_MODE5_NORMALIZED_LOW = array([
    [ 0., 0., 0. ],
    [ 0.0/255.0, 170.0/255.0, 170./255.0 ],
    [ 170.0/255.0, 0.0, 0.0 ],
    [ 170.0/255.0, 170.0/255.0, 170.0/255.0 ]
], dtype=float32)
CGA_MODE5_LOW =_CGA_MODE5_NORMALIZED_LOW * <float>255.0

_CGA_MODE5_NORMALIZED_HIGH = array([
    [ 0., 0., 0. ],
    [ 85.0/255.0, 255.0/255.0, 255.0/255.0],
    [ 255.0/255.0, 85.0/255.0, 85.0/255.0 ],
    [ 255.0/255.0, 255.0/255.0, 255.0/255.0 ]
], dtype=float32)
CGA_MODE5_HIGH =_CGA_MODE5_NORMALIZED_HIGH * <float>255.0


_ZX_SPECTRUM_NORMALIZED_LOW = array([
     [ 0., 0., 0. ] ,
     [ 0., 0.0, 192.0/255.0 ] ,
     [ 192.0/255.0, 0.0, 0.0 ] ,
     [ 192.0/255.0, 0.0, 192.0/255.0 ] ,
     [ 0., 192.0/255.0, 0.0 ],
     [ 0., 192.0/255.0, 192.0/255.0 ],
     [ 192.0/255.0, 192.0/255.0, 0.0 ],
     [ 192.0/255.0, 192.0/255.0, 192.0/255.0 ]
], dtype=float32)
ZX_SPECTRUM_LOW =_ZX_SPECTRUM_NORMALIZED_LOW * <float>255.0


_ZX_SPECTRUM_NORMALIZED_HIGH = array([
     [ 0., 0., 0. ] ,
     [ 0., 0.0, 255.0/255.0 ] ,
     [ 255.0/255.0, 0.0, 0.0 ] ,
     [ 255.0/255.0, 0.0, 255.0/255.0 ] ,
     [ 0., 255.0/255.0, 0.0 ],
     [ 0., 255.0/255.0, 255.0/255.0 ],
     [ 255.0/255.0, 255.0/255.0, 0.0 ],
     [ 255.0/255.0, 255.0/255.0, 255.0/255.0 ]
], dtype=float32)
ZX_SPECTRUM_HIGH =_ZX_SPECTRUM_NORMALIZED_HIGH * <float>255.0


_APPLE_II_LOW_NORMALIZED = array([
    [ 0., 0., 0. ],
    [ 108.0/255.0, 41.0/255.0, 64.0/255.0 ],
    [ 64.0/255.0, 53.0/255.0, 120.0/255.0 ],
    [ 217.0/255.0, 60.0/255.0, 240.0/255.0 ],
    [ 19.0/255.0, 87.0/255.0, 64.0/255.0 ],
    [ 128.0/255.0, 128.0/255.0, 128.0/255.0],
    [ 38.0/255.0, 151.0/255.0, 240.0/255.0 ],
    [ 191.0/255.0, 180.0/255.0, 248.0/255.0]
], dtype=float32)
APPLE_II_LOW =_APPLE_II_LOW_NORMALIZED * <float>255.0

_APPLE_II_HIGH_NORMALIZED = array([
    [ 64.0/255.0, 75.0/255.0, 7.0/255.0 ],
    [ 217.0/255.0, 104.0/255.0, 15.0/255.0 ],
    [ 128.0/255.0, 128.0/255.0, 128.0/255.0 ],
    [ 236.0/255.0, 168.0/255.0, 191.0/255.0 ],
    [ 38.0/255.0, 195.0/255.0, 15.0/255.0],
    [ 191.0/255.0, 202.0/255.0, 135.0/255.0],
    [ 147.0/255.0, 214.0/255.0, 191.0/255.0 ],
    [ 255.0/255.0, 255.0/255.0, 255.0/255.0]
], dtype=float32)
APPLE_II_HIGH =_APPLE_II_HIGH_NORMALIZED * <float>255.0

_APPLE_II_NORMALIZED = array([
    [ 0., 0., 0. ],
    [ 108.0/255.0, 41.0/255.0, 64.0/255.0 ],
    [ 64.0/255.0, 53.0/255.0, 120.0/255.0 ],
    [ 217.0/255.0, 60.0/255.0, 240.0/255.0 ],
    [ 19.0/255.0, 87.0/255.0, 64.0/255.0 ],
    [ 128.0/255.0, 128.0/255.0, 128.0/255.0],
    [ 38.0/255.0, 151.0/255.0, 240.0/255.0 ],
    [ 191.0/255.0, 180.0/255.0, 248.0/255.0],
    [ 64.0/255.0, 75.0/255.0, 7.0/255.0 ],
    [ 217.0/255.0, 104.0/255.0, 15.0/255.0 ],
    [ 236.0/255.0, 168.0/255.0, 191.0/255.0 ],
    [ 38.0/255.0, 195.0/255.0, 15.0/255.0],
    [ 191.0/255.0, 202.0/255.0, 135.0/255.0],
    [ 147.0/255.0, 214.0/255.0, 191.0/255.0 ],
    [ 255.0/255.0, 255.0/255.0, 255.0/255.0]
], dtype=float32)
APPLE_II =_APPLE_II_NORMALIZED * <float>255.0


_COMMODORE_64_NORMALIZED = array([
    [ 0., 0., 0. ],
    [ 255.0/255.0, 255.0/255.0, 255.0/255.0 ],
    [ 136.0/255.0, 0.0, 0.0],
    [ 170.0/255.0, 255.0/255.0, 238.0/255.0 ],
    [ 204.0/255.0, 68.0/255.0, 204.0/255.0],
    [ 0.0, 204.0/255.0, 85.0/255.0 ],
    [ 0.0, 0.0, 170.0/255.0 ],
    [ 238.0/255.0, 238.0/255.0, 119.0/255.0 ],
    [ 221.0/255.0, 136.0/255.0, 85.0/255.0],
    [ 102.0/255.0, 68.0/255.0, 0.0],
    [ 255.0/255.0, 119.0/255.0, 119.0/255.0 ],
    [ 51.0/255.0, 51.0/255.0, 51.0/255.0 ],
    [ 119.0/255.0, 119.0/255.0, 119.0/255.0 ],
    [ 170.0/255.0, 255.0/255.0, 102.0/255.0 ],
    [ 0.0, 136.0/255.0, 255.0/255.0 ],
    [ 187.0/255.0, 187.0/255.0, 187.0/255.0 ]
], dtype=float32)
COMMODORE_64 =_COMMODORE_64_NORMALIZED * <float>255.0


_AMSTRAD_CPC_NORMALIZED = array(
    [[0, 0, 0],
    [0, 0, 128.0/255.0],
    [0, 0, 255/255.0],
    [128/255.0, 0, 0],
    [128/255.0, 0, 128/255.0],
    [128/255.0, 0, 255/255.0],
    [255/255.0, 0, 0],
    [255/255.0, 0, 128/255.0],
    [255/255.0, 0, 255/255.0],
    [0, 128/255.0, 0],
    [0, 128/255.0, 128/255.0],
    [0, 128/255.0, 255/255.0],
    [128/255.0, 128/255.0, 0],
    [128/255.0, 128/255.0, 128/255.0],
    [128/255.0, 128/255.0, 255/255.0],
    [255/255.0, 128/255.0, 0],
    [255/255.0, 128/255.0, 128/255.0],
    [255/255.0, 128/255.0, 255/255.0],
    [0, 255/255.0, 0],
    [0, 255/255.0, 128/255.0],
    [0, 255/255.0, 255/255.0],
    [128/255.0, 255/255.0, 0],
    [128/255.0, 255/255.0, 128/255.0],
    [128/255.0, 255/255.0, 255/255.0],
    [255/255.0, 255/255.0, 0],
    [255/255.0, 255/255.0, 128/255.0],
    [255/255.0, 255/255.0, 255/255.0]], dtype=float32)

AMSTRAD_CPC =_AMSTRAD_CPC_NORMALIZED * <float>255.0


_MSX_NORMALIZED = array([
    [ 0., 0., 0. ],
    [ 1.0/255.0, 1.0/255.0, 1.0/255.0 ],
    [ 64/255.0, 184/255.0, 73/255.0 ],
    [ 116/255.0, 208/255.0, 125/255.0 ],
    [ 89/255.0, 85/255.0, 224/255.0 ],
    [ 128/255.0, 118/255.0, 241/255.0],
    [ 185/255.0, 94/255.0, 81/255.0],
    [  101/255.0, 219/255.0, 239/255.0],
    [  219/255.0, 101/255.0, 89/255.0],
    [ 255/255.0, 137/255.0, 125/255.0],
    [  204/255.0, 195/255.0, 94/255.0],
    [  222/255.0, 208/255.0, 135/255.0],
    [  58/255.0, 162/255.0, 65/255.0],
    [  183/255.0, 102/255.0, 181/255.0],
    [ 204/255.0, 204/255.0, 204/255.0],
    [ 255.0/255.0, 255.0/255.0, 255.0/255.0 ]
], dtype=float32)
MSX =_MSX_NORMALIZED * <float>255.0



_TO7_NORMALIZED = array([
    [ 0., 0., 0. ],
    [ 0.0/255.0, 0.0/255.0, 255.0/255.0 ],
    [ 255.0/255.0, 0.0/255.0, 0.0/255.0 ],
    [ 255.0/255.0, 0.0/255.0, 255.0/255.0 ],
    [ 0.0/255.0, 255.0/255.0, 0.0/255.0 ],
    [ 0.0/255.0, 255.0/255.0, 255.0/255.0],
    [ 255.0/255.0, 255.0/255.0, 0.0/255.0],
    [  255.0/255.0, 255.0/255.0, 255.0/255.0],
    [  221.0/255.0, 119.0/255.0, 119.0/255.0],
    [ 239.0/255.0, 187.0/255.0, 0.0/255.0],
    [  221.0/255.0, 221.0/255.0, 119.0/255.0],
    [  119.0/255.0, 221.0/255.0, 119.0/255.0],
    [  187.0/255.0, 255.0/255.0, 255.0/255.0],
    [  119.0/255.0, 119.0/255.0, 221.0/255.0],
    [ 221.0/255.0, 119.0/255.0, 239.0/255.0],
    [ 187.0/255.0, 187.0/255.0, 187.0/255.0 ]
], dtype=float32)
TO7 =_TO7_NORMALIZED * <float>255.0

_PICO_8_NORMALIZED = array([
    [ 0., 0., 0. ],
    [ 29.0/255.0, 43.0/255.0, 83.0/255.0 ],
    [ 126.0/255.0, 37.0/255.0, 83.0/255.0],
    [ 0.0, 135.0/255.0, 81.0/255.0],
    [ 171.0/255.0, 82.0/255.0, 54.0/255.0],
    [ 95/255.0, 87/255.0, 79/255.0],
    [  194/255.0, 195/255.0, 199/255.0],
    [  255/255.0, 241/255.0, 232/255.0],
    [  255/255.0, 0/255.0, 77/255.0],
    [  255/255.0, 163/255.0, 0/255.0],
    [  255/255.0, 236/255.0, 39/255.0],
    [  0/255.0, 228/255.0, 54/255.0],
    [  41/255.0, 173/255.0, 255/255.0],
    [  131/255.0, 118/255.0, 156/255.0],
    [  255/255.0, 119/255.0, 168/255.0],
    [  255/255.0, 204/255.0, 170/255.0]
], dtype=float32)
PICO_8 =_PICO_8_NORMALIZED * <float>255.0


_PICO_8_CUSTOM_NORMALIZED = array([
    [ 41/255.0, 24/255.0, 20/255.0 ],
    [ 17/255.0, 29/255.0, 53/255.0 ],
    [ 66/255.0, 33/255.0, 54/255.0],
    [ 18/255.0, 83/255.0, 89/255.0],
    [ 116/255.0, 47/255.0, 41/255.0],
    [ 73/255.0, 51/255.0, 59/255.0],
    [  162/255.0, 136/255.0, 121/255.0],
    [  243/255.0, 239/255.0, 125/255.0],
    [  190/255.0, 18/255.0, 80/255.0],
    [  255/255.0, 108/255.0, 36/255.0],
    [  168/255.0, 231/255.0, 46/255.0],
    [  0/255.0, 181/255.0, 67/255.0],
    [  6/255.0, 90/255.0, 181/255.0],
    [  117/255.0, 70/255.0, 101/255.0],
    [  255/255.0, 110/255.0, 89/255.0],
    [  255/255.0, 157/255.0, 129/255.0]
], dtype=float32)
PICO_8_CUSTOM =_PICO_8_CUSTOM_NORMALIZED * <float>255.0



_MICROSOFT_WINDOWS_16_NORMALIZED = array([
    [ 0., 0., 0. ],
    [ 0.50196078, 0., 0. ],
    [ 0., 0.50196078, 0. ],
    [ 0.50196078, 0.50196078, 0. ],
    [ 0., 0., 0.50196078 ],
    [ 0.50196078, 0., 0.50196078 ],
    [ 0., 0.50196078, 0.50196078 ],
    [ 0.75294118, 0.75294118, 0.75294118 ],
    [ 0.50196078, 0.50196078, 0.50196078 ],
    [ 1., 0., 0. ],
    [ 0., 1., 0. ],
    [ 1., 1., 0. ],
    [ 0., 0., 1. ],
    [ 1., 0., 1. ],
    [ 0., 1., 1. ],
    [ 1., 1., 1. ]
], dtype=float32)
MICROSOFT_WINDOWS_16 =_MICROSOFT_WINDOWS_16_NORMALIZED * <float>255.0

_MICROSOFT_WINDOWS_20_NORMALIZED = array([
    [ 0., 0., 0. ],
    [ 0.50196078, 0., 0. ],
    [ 0., 0.50196078, 0. ],
    [ 0.50196078, 0.50196078, 0. ],
    [ 0., 0., 0.50196078 ],
    [ 0.50196078, 0., 0.50196078 ],
    [ 0., 0.50196078, 0.50196078 ],
    [ 0.75294118, 0.75294118, 0.75294118 ],
    [ 0.75294118, 0.8627451, 0.75294118 ],
    [ 0.65098039, 0.79215686, 0.94117647 ],
    [ 1., 0.98431373, 0.94117647 ],
    [ 0.62745098, 0.62745098, 0.64313725 ],
    [ 0.50196078, 0.50196078, 0.50196078 ],
    [ 1., 0., 0. ],
    [ 0., 1., 0. ],
    [ 1., 1., 0. ],
    [ 0., 0., 1. ],
    [ 1., 0., 1. ],
    [ 0., 1., 1. ],
    [ 1., 1., 1. ]
], dtype=float32)
MICROSOFT_WINDOWS_20 =_MICROSOFT_WINDOWS_20_NORMALIZED * <float>255.0

_MICROSOFT_WINDOWS_PAINT_NORMALIZED = array([
    [ 0., 0., 0. ],
    [ 1., 1., 1. ],
    [ 0.48235294, 0.48235294, 0.48235294 ],
    [ 0.74117647, 0.74117647, 0.74117647 ],
    [ 0.48235294, 0.04705882, 0.00784314 ],
    [ 1., 0.14509804, 0. ],
    [ 0.48235294, 0.48235294, 0.00392157 ],
    [ 1., 0.98431373, 0.00392157 ],
    [ 0., 0.48235294, 0.00784314 ],
    [ 0.00784314, 0.97647059, 0.00392157 ],
    [ 0., 0.48235294, 0.47843137 ],
    [ 0.00784314, 0.99215686, 0.99607843 ],
    [ 0.00392157, 0.0745098, 0.47843137 ],
    [ 0.01568627, 0.19607843, 1. ],
    [ 0.48235294, 0.09803922, 0.47843137 ],
    [ 1., 0.25098039, 0.99607843 ],
    [ 0.47843137, 0.22352941, 0.00392157 ],
    [ 1., 0.47843137, 0.22352941 ],
    [ 0.48235294, 0.48235294, 0.21960784 ],
    [ 1., 0.98823529, 0.47843137 ],
    [ 0.00784314, 0.22352941, 0.22352941 ],
    [ 0.01176471, 0.98039216, 0.48235294 ],
    [ 0., 0.48235294, 1. ],
    [ 1., 0.17254902, 0.48235294 ]
], dtype=float32)
MICROSOFT_WINDOWS_PAINT =_MICROSOFT_WINDOWS_PAINT_NORMALIZED * <float>255.0

# https://superuser.com/questions/361297/what-colour-is-t
# he-dark-green-on-old-fashioned-green-screen-computer-displays/1206781#1206781
_MONO_PHOSPHOR_AMBER_NORMALIZED = array([
    [ 0.15686275, 0.15686275, 0.15686275 ],
    [ 1., 0.69019608, 0. ]
], dtype=float32)
MONO_PHOSPHOR_AMBER =_MONO_PHOSPHOR_AMBER_NORMALIZED * <float>255.0

_MONO_PHOSPHOR_LTAMBER_NORMALIZED = array([
    [ 0.15686275, 0.15686275, 0.15686275 ],
    [ 1., 0.8, 0. ]
], dtype=float32)
MONO_PHOSPHOR_LTAMBER =_MONO_PHOSPHOR_LTAMBER_NORMALIZED * <float>255.0

_MONO_PHOSPHOR_GREEN1_NORMALIZED = array([
    [ 0.15686275, 0.15686275, 0.15686275 ],
    [ 0.2, 1., 0. ]
], dtype=float32)
MONO_PHOSPHOR_GREEN1 =_MONO_PHOSPHOR_GREEN1_NORMALIZED * <float>255.0

_MONO_PHOSPHOR_GREEN2_NORMALIZED = array([
    [ 0.15686275, 0.15686275, 0.15686275 ],
    [ 0, 1., 0.2 ]
], dtype=float32)
MONO_PHOSPHOR_GREEN2 =_MONO_PHOSPHOR_GREEN2_NORMALIZED * <float>255.0

_MONO_PHOSPHOR_GREEN3_NORMALIZED = array([
    [ 0.15686275, 0.15686275, 0.15686275 ],
    [ 0, 1., 0.4 ]
], dtype=float32)
MONO_PHOSPHOR_GREEN3 =_MONO_PHOSPHOR_GREEN3_NORMALIZED * <float>255.0

# Created by Adigun A. Polack
# https://lospec.com/palette-list/aap-64
_AAP64_NORMALIZED = array([
    [0.023529411764705882, 0.023529411764705882, 0.03137254901960784],
    [0.0784313725490196, 0.06274509803921569, 0.07450980392156863],
    [0.23137254901960785, 0.09019607843137255, 0.1450980392156863],
    [0.45098039215686275, 0.09019607843137255, 0.17647058823529413],
    [0.7058823529411765, 0.12549019607843137, 0.16470588235294117],
    [0.8745098039215686, 0.24313725490196078, 0.13725490196078433],
    [0.9803921568627451, 0.41568627450980394, 0.0392156862745098],
    [0.9764705882352941, 0.6392156862745098, 0.10588235294117647],
    [1.0, 0.8352941176470589, 0.2549019607843137],
    [1.0, 0.9882352941176471, 0.25098039215686274],
    [0.8392156862745098, 0.9490196078431372, 0.39215686274509803],
    [0.611764705882353, 0.8588235294117647, 0.2627450980392157],
    [0.34901960784313724, 0.7568627450980392, 0.20784313725490197],
    [0.0784313725490196, 0.6274509803921569, 0.1803921568627451],
    [0.10196078431372549, 0.47843137254901963, 0.24313725490196078],
    [0.1411764705882353, 0.3215686274509804, 0.23137254901960785],
    [0.07058823529411765, 0.12549019607843137, 0.12549019607843137],
    [0.0784313725490196, 0.20392156862745098, 0.39215686274509803],
    [0.1568627450980392, 0.3607843137254902, 0.7686274509803922],
    [0.1411764705882353, 0.6235294117647059, 0.8705882352941177],
    [0.12549019607843137, 0.8392156862745098, 0.7803921568627451],
    [0.6509803921568628, 0.9882352941176471, 0.8588235294117647],
    [1.0, 1.0, 1.0],
    [0.996078431372549, 0.9529411764705882, 0.7529411764705882],
    [0.9803921568627451, 0.8392156862745098, 0.7215686274509804],
    [0.9607843137254902, 0.6274509803921569, 0.592156862745098],
    [0.9098039215686274, 0.41568627450980394, 0.45098039215686275],
    [0.7372549019607844, 0.2901960784313726, 0.6078431372549019],
    [0.4745098039215686, 0.22745098039215686, 0.5019607843137255],
    [0.25098039215686274, 0.2, 0.3254901960784314],
    [0.1411764705882353, 0.13333333333333333, 0.20392156862745098],
    [0.13333333333333333, 0.10980392156862745, 0.10196078431372549],
    [0.19607843137254902, 0.16862745098039217, 0.1568627450980392],
    [0.44313725490196076, 0.2549019607843137, 0.23137254901960785],
    [0.7333333333333333, 0.4588235294117647, 0.2784313725490196],
    [0.8588235294117647, 0.6431372549019608, 0.38823529411764707],
    [0.9568627450980393, 0.8235294117647058, 0.611764705882353],
    [0.8549019607843137, 0.8784313725490196, 0.9176470588235294],
    [0.7019607843137254, 0.7254901960784313, 0.8196078431372549],
    [0.5450980392156862, 0.5764705882352941, 0.6862745098039216],
    [0.42745098039215684, 0.4588235294117647, 0.5529411764705883],
    [0.2901960784313726, 0.32941176470588235, 0.3843137254901961],
    [0.2, 0.2235294117647059, 0.2549019607843137],
    [0.25882352941176473, 0.1411764705882353, 0.2],
    [0.3568627450980392, 0.19215686274509805, 0.2196078431372549],
    [0.5568627450980392, 0.3215686274509804, 0.3215686274509804],
    [0.7294117647058823, 0.4588235294117647, 0.41568627450980394],
    [0.9137254901960784, 0.7098039215686275, 0.6392156862745098],
    [0.8901960784313725, 0.9019607843137255, 1.0],
    [0.7254901960784313, 0.7490196078431373, 0.984313725490196],
    [0.5176470588235295, 0.6078431372549019, 0.8941176470588236],
    [0.34509803921568627, 0.5529411764705883, 0.7450980392156863],
    [0.2784313725490196, 0.49019607843137253, 0.5215686274509804],
    [0.13725490196078433, 0.403921568627451, 0.3058823529411765],
    [0.19607843137254902, 0.5176470588235295, 0.39215686274509803],
    [0.36470588235294116, 0.6862745098039216, 0.5529411764705883],
    [0.5725490196078431, 0.8627450980392157, 0.7294117647058823],
    [0.803921568627451, 0.9686274509803922, 0.8862745098039215],
    [0.8941176470588236, 0.8235294117647058, 0.6666666666666666],
    [0.7803921568627451, 0.6901960784313725, 0.5450980392156862],
    [0.6274509803921569, 0.5254901960784314, 0.3843137254901961],
    [0.4745098039215686, 0.403921568627451, 0.3333333333333333],
    [0.35294117647058826, 0.3058823529411765, 0.26666666666666666],
    [0.25882352941176473, 0.2235294117647059, 0.20392156862745098]
], dtype=float32)
AAP64 =_AAP64_NORMALIZED * <float>255.0

# https://lospec.com/palette-list/apollo
# Created by AdamCYounis
_APOLLO_NORMALIZED = array([
[0.09019607843137255, 0.12549019607843137, 0.2196078431372549],
[0.1450980392156863, 0.22745098039215686, 0.3686274509803922],
[0.23529411764705882, 0.3686274509803922, 0.5450980392156862],
[0.30980392156862746, 0.5607843137254902, 0.7294117647058823],
[0.45098039215686275, 0.7450980392156863, 0.8274509803921568],
[0.6431372549019608, 0.8666666666666667, 0.8588235294117647],
[0.09803921568627451, 0.2, 0.17647058823529413],
[0.1450980392156863, 0.33725490196078434, 0.1803921568627451],
[0.27450980392156865, 0.5098039215686274, 0.19607843137254902],
[0.4588235294117647, 0.6549019607843137, 0.2627450980392157],
[0.6588235294117647, 0.792156862745098, 0.34509803921568627],
[0.8156862745098039, 0.8549019607843137, 0.5686274509803921],
[0.30196078431372547, 0.16862745098039217, 0.19607843137254902],
[0.47843137254901963, 0.2823529411764706, 0.2549019607843137],
[0.6784313725490196, 0.4666666666666667, 0.3411764705882353],
[0.7529411764705882, 0.5803921568627451, 0.45098039215686275],
[0.8431372549019608, 0.7098039215686275, 0.5803921568627451],
[0.9058823529411765, 0.8352941176470589, 0.7019607843137254],
[0.20392156862745098, 0.10980392156862745, 0.15294117647058825],
[0.3764705882352941, 0.17254901960784313, 0.17254901960784313],
[0.5333333333333333, 0.29411764705882354, 0.16862745098039217],
[0.7450980392156863, 0.4666666666666667, 0.16862745098039217],
[0.8705882352941177, 0.6196078431372549, 0.2549019607843137],
[0.9098039215686274, 0.7568627450980392, 0.4392156862745098],
[0.1411764705882353, 0.08235294117647059, 0.15294117647058825],
[0.2549019607843137, 0.11372549019607843, 0.19215686274509805],
[0.4588235294117647, 0.1411764705882353, 0.2196078431372549],
[0.6470588235294118, 0.18823529411764706, 0.18823529411764706],
[0.8117647058823529, 0.3411764705882353, 0.23529411764705882],
[0.8549019607843137, 0.5254901960784314, 0.24313725490196078],
[0.11764705882352941, 0.11372549019607843, 0.2235294117647059],
[0.25098039215686274, 0.15294117647058825, 0.3176470588235294],
[0.47843137254901963, 0.21176470588235294, 0.4823529411764706],
[0.6352941176470588, 0.24313725490196078, 0.5490196078431373],
[0.7764705882352941, 0.3176470588235294, 0.592156862745098],
[0.8745098039215686, 0.5176470588235295, 0.6470588235294118],
[0.03529411764705882, 0.0392156862745098, 0.0784313725490196],
[0.06274509803921569, 0.0784313725490196, 0.12156862745098039],
[0.08235294117647059, 0.11372549019607843, 0.1568627450980392],
[0.12549019607843137, 0.1803921568627451, 0.21568627450980393],
[0.2235294117647059, 0.2901960784313726, 0.3137254901960784],
[0.3411764705882353, 0.4470588235294118, 0.4666666666666667],
[0.5058823529411764, 0.592156862745098, 0.5882352941176471],
[0.6588235294117647, 0.7098039215686275, 0.6980392156862745],
[0.7803921568627451, 0.8117647058823529, 0.8],
[0.9215686274509803, 0.9294117647058824, 0.9137254901960784]
], dtype=float32)
APOLLO =_APOLLO_NORMALIZED * <float>255.0

#https://lospec.com/palette-list/funkyfuture-8
# Created by Shamaboy
_FUNKYFUTURE_NORMALIZED = array([
[0.16862745098039217,0.058823529411764705,0.32941176470588235],
[0.6705882352941176,0.12156862745098039,0.396078431372549],
[1.0,0.30980392156862746,0.4117647058823529],
[1.0,0.9686274509803922,0.9725490196078431],
[1.0,0.5058823529411764,0.25882352941176473],
[1.0,0.8549019607843137,0.27058823529411763],
[0.2,0.40784313725490196,0.8627450980392157],
[0.28627450980392155,0.9058823529411765,0.9254901960784314]
], dtype=float32)
FUNKYFUTURE =_FUNKYFUTURE_NORMALIZED * <float>255.0

# https://lospec.com/palette-list/vinik24
# Created by Vinik
_VINIK24_NORMALIZED = array([
[0.0,0.0,0.0],
[0.43529411764705883,0.403921568627451,0.4627450980392157],
[0.6039215686274509,0.6039215686274509,0.592156862745098],
[0.7725490196078432,0.8,0.7215686274509804],
[0.5450980392156862,0.3333333333333333,0.5019607843137255],
[0.7647058823529411,0.5333333333333333,0.5647058823529412],
[0.6470588235294118,0.5764705882352941,0.6470588235294118],
[0.4,0.3764705882352941,0.5725490196078431],
[0.6039215686274509,0.30980392156862746,0.3137254901960784],
[0.7607843137254902,0.5529411764705883,0.4588235294117647],
[0.48627450980392156,0.6313725490196078,0.7529411764705882],
[0.2549019607843137,0.41568627450980394,0.6392156862745098],
[0.5529411764705883,0.3843137254901961,0.40784313725490196],
[0.7450980392156863,0.5843137254901961,0.3607843137254902],
[0.40784313725490196,0.6745098039215687,0.6627450980392157],
[0.2196078431372549,0.4392156862745098,0.5019607843137255],
[0.43137254901960786,0.4117647058823529,0.3843137254901961],
[0.5764705882352941,0.6313725490196078,0.403921568627451],
[0.43137254901960786,0.6666666666666666,0.47058823529411764],
[0.3333333333333333,0.4392156862745098,0.39215686274509803],
[0.615686274509804,0.6235294117647059,0.4980392156862745],
[0.49411764705882355,0.6196078431372549,0.6],
[0.36470588235294116,0.40784313725490196,0.4470588235294118],
[0.2627450980392157,0.20392156862745098,0.3333333333333333]
], dtype=float32)
VINIK24 =_VINIK24_NORMALIZED * <float>255.0

# https://lospec.com/palette-list/twilioquest-76
# Created by Kerrie Lake
_TWILIOQUEST76_NORMALIZED = array([
[1.0,1.0,1.0],
[0.9176470588235294,0.9176470588235294,0.9098039215686274],
[0.807843137254902,0.792156862745098,0.788235294117647],
[0.6705882352941176,0.6862745098039216,0.7254901960784313],
[0.6313725490196078,0.5333333333333333,0.592156862745098],
[0.4588235294117647,0.3843137254901961,0.4627450980392157],
[0.36470588235294116,0.27450980392156865,0.3764705882352941],
[0.2980392156862745,0.19607843137254902,0.3137254901960784],
[0.2627450980392157,0.14901960784313725,0.2549019607843137],
[0.1568627450980392,0.09803921568627451,0.1843137254901961],
[0.984313725490196,0.4588235294117647,0.4588235294117647],
[0.984313725490196,0.23137254901960785,0.39215686274509803],
[0.7843137254901961,0.19215686274509805,0.3411764705882353],
[0.5568627450980392,0.21568627450980393,0.3607843137254902],
[0.30980392156862746,0.13725490196078433,0.3176470588235294],
[0.20784313725490197,0.08235294117647059,0.26666666666666666],
[0.9686274509803922,0.2901960784313726,0.3254901960784314],
[0.9490196078431372,0.1843137254901961,0.27450980392156865],
[0.7372549019607844,0.08627450980392157,0.25882352941176473],
[0.9882352941176471,0.7725490196078432,0.2235294117647059],
[0.9725490196078431,0.4823529411764706,0.10588235294117647],
[0.9725490196078431,0.25098039215686274,0.10588235294117647],
[0.7411764705882353,0.15294117647058825,0.03529411764705882],
[0.48627450980392156,0.07058823529411765,0.16862745098039217],
[1.0,0.8784313725490196,0.5450980392156862],
[0.9803921568627451,0.7529411764705882,0.35294117647058826],
[0.9215686274509803,0.5607843137254902,0.2823529411764706],
[0.8196078431372549,0.4549019607843137,0.2549019607843137],
[0.7803921568627451,0.3215686274509804,0.2235294117647059],
[0.6941176470588235,0.1607843137254902,0.20784313725490197],
[0.9921568627450981,0.7411764705882353,0.5607843137254902],
[0.9411764705882353,0.5333333333333333,0.4196078431372549],
[0.8274509803921568,0.40784313725490196,0.3254901960784314],
[0.6823529411764706,0.27058823529411763,0.2901960784313726],
[0.5490196078431373,0.19215686274509805,0.19607843137254902],
[0.32941176470588235,0.13725490196078433,0.13725490196078433],
[0.6588235294117647,0.34509803921568627,0.2823529411764706],
[0.5137254901960784,0.25098039215686274,0.2980392156862745],
[0.403921568627451,0.19215686274509805,0.29411764705882354],
[0.24705882352941178,0.13725490196078433,0.13725490196078433],
[0.8313725490196079,0.5843137254901961,0.4666666666666667],
[0.6235294117647059,0.4392156862745098,0.35294117647058826],
[0.5176470588235295,0.3411764705882353,0.3137254901960784],
[0.38823529411764707,0.23137254901960785,0.24705882352941178],
[0.4823529411764706,0.8431372549019608,0.6627450980392157],
[0.3215686274509804,0.6980392156862745,0.5058823529411764],
[0.0784313725490196,0.5215686274509804,0.40784313725490196],
[0.0784313725490196,0.403921568627451,0.33725490196078434],
[0.13333333333333333,0.2784313725490196,0.2980392156862745],
[0.06274509803921569,0.1843137254901961,0.20392156862745098],
[0.9215686274509803,1.0,0.5450980392156862],
[0.7019607843137254,0.8901960784313725,0.38823529411764707],
[0.2980392156862745,0.7411764705882353,0.33725490196078434],
[0.1843137254901961,0.5294117647058824,0.20784313725490197],
[0.043137254901960784,0.34901960784313724,0.19215686274509805],
[0.592156862745098,0.7490196078431373,0.43137254901960786],
[0.5372549019607843,0.6235294117647059,0.4],
[0.3803921568627451,0.5215686274509804,0.35294117647058826],
[0.2980392156862745,0.3764705882352941,0.3176470588235294],
[0.45098039215686275,0.8745098039215686,0.9490196078431372],
[0.16470588235294117,0.7333333333333333,0.8156862745098039],
[0.19215686274509805,0.36470588235294116,0.803921568627451],
[0.2784313725490196,0.16470588235294117,0.611764705882353],
[0.6274509803921569,0.8470588235294118,0.8431372549019608],
[0.49019607843137253,0.7450980392156863,0.9803921568627451],
[0.4,0.5607843137254902,0.6862745098039216],
[0.34509803921568627,0.36470588235294116,0.5058823529411764],
[0.27058823529411763,0.21176470588235294,0.36470588235294116],
[0.9647058823529412,0.7294117647058823,0.996078431372549],
[0.8352941176470589,0.6235294117647059,0.9568627450980393],
[0.6901960784313725,0.4392156862745098,0.9215686274509803],
[0.48627450980392156,0.23529411764705882,0.8823529411764706],
[0.8588235294117647,0.8117647058823529,0.6941176470588235],
[0.6627450980392157,0.6431372549019608,0.5529411764705883],
[0.4823529411764706,0.5137254901960784,0.5098039215686274],
[0.37254901960784315,0.37254901960784315,0.43137254901960786]
], dtype=float32)
TWILIOQUEST76 =_TWILIOQUEST76_NORMALIZED * <float>255.0



# https://lospec.com/palette-list/iridescent-crystal
# Created by LostInIndigo
_IRIDESCENTCRYSTAL_NORMALIZED = array([
[0.984313725490196,0.48627450980392156,0.5254901960784314],
[0.984313725490196,0.5568627450980392,0.5764705882352941],
[0.9882352941176471,0.6313725490196078,0.6274509803921569],
[0.9921568627450981,0.7058823529411765,0.6823529411764706],
[0.996078431372549,0.7803921568627451,0.7333333333333333],
[1.0,0.8549019607843137,0.788235294117647],
[0.8156862745098039,0.396078431372549,0.28627450980392155],
[0.8470588235294118,0.4980392156862745,0.36470588235294116],
[0.8823529411764706,0.6078431372549019,0.44313725490196076],
[0.9176470588235294,0.7058823529411765,0.5254901960784314],
[0.9529411764705882,0.807843137254902,0.6039215686274509],
[0.9882352941176471,0.9137254901960784,0.6862745098039216],
[0.5450980392156862,0.9882352941176471,0.9333333333333333],
[0.4392156862745098,0.8196078431372549,0.788235294117647],
[0.3333333333333333,0.6470588235294118,0.6392156862745098],
[0.2235294117647059,0.4745098039215686,0.49411764705882355],
[0.11764705882352941,0.30196078431372547,0.34509803921568627],
[0.00784313725490196,0.12941176470588237,0.19607843137254902],
[0.1568627450980392,0.027450980392156862,0.13333333333333333],
[0.29411764705882354,0.17254901960784313,0.3058823529411765],
[0.42745098039215684,0.3137254901960784,0.47843137254901963],
[0.5647058823529412,0.4549019607843137,0.6470588235294118],
[0.6980392156862745,0.596078431372549,0.8196078431372549],
[0.8313725490196079,0.7372549019607844,0.9882352941176471],
[0.8823529411764706,0.6666666666666666,0.8352941176470589],
[0.9019607843137255,0.615686274509804,0.8627450980392157],
[0.9215686274509803,0.5647058823529412,0.8901960784313725],
[0.9411764705882353,0.5137254901960784,0.9215686274509803],
[0.7647058823529411,0.4392156862745098,0.8117647058823529],
[0.5882352941176471,0.36470588235294116,0.7019607843137254],
[0.4117647058823529,0.2901960784313726,0.592156862745098],
[0.23529411764705882,0.21568627450980393,0.4823529411764706],
[0.0196078431372549,0.16862745098039217,0.49411764705882355],
[0.08235294117647059,0.23921568627450981,0.5607843137254902],
[0.14901960784313725,0.3137254901960784,0.6313725490196078],
[0.21568627450980393,0.38823529411764707,0.7019607843137254],
[0.2823529411764706,0.4627450980392157,0.7725490196078432],
[0.34901960784313724,0.5372549019607843,0.8431372549019608],
[0.41568627450980394,0.611764705882353,0.9137254901960784],
[0.4823529411764706,0.6862745098039216,0.984313725490196],
[0.6588235294117647,0.7098039215686275,0.984313725490196],
[0.6509803921568628,0.6352941176470588,0.8745098039215686],
[0.6431372549019608,0.5568627450980392,0.7607843137254902],
[0.6352941176470588,0.47843137254901963,0.6509803921568628],
[0.6274509803921569,0.4,0.5372549019607843],
[0.7294117647058823,0.5294117647058824,0.6549019607843137],
[0.8313725490196079,0.6627450980392157,0.7725490196078432],
[0.9372549019607843,0.796078431372549,0.8901960784313725]
], dtype=float32)
IRIDESCENTCRYSTAL =_IRIDESCENTCRYSTAL_NORMALIZED * <float>255.0


# https://lospec.com/palette-list/aap-splendor128
# Created by Adigun A. Polack
_AAPSPLENDOR128_NORMALIZED = array([
[0.0196078431372549,0.01568627450980392,0.011764705882352941],
[0.054901960784313725,0.047058823529411764,0.047058823529411764],
[0.17647058823529413,0.10588235294117647,0.11764705882352941],
[0.3803921568627451,0.15294117647058825,0.12941176470588237],
[0.7254901960784313,0.27058823529411763,0.11372549019607843],
[0.9450980392156862,0.39215686274509803,0.12156862745098039],
[0.9882352941176471,0.6470588235294118,0.4392156862745098],
[1.0,0.8784313725490196,0.7176470588235294],
[1.0,1.0,1.0],
[1.0,0.9411764705882353,0.5372549019607843],
[0.9725490196078431,0.7725490196078432,0.22745098039215686],
[0.9098039215686274,0.5411764705882353,0.21176470588235294],
[0.6901960784313725,0.3568627450980392,0.17254901960784313],
[0.403921568627451,0.2235294117647059,0.19215686274509805],
[0.15294117647058825,0.12156862745098039,0.10588235294117647],
[0.2980392156862745,0.23921568627450981,0.1803921568627451],
[0.5215686274509804,0.37254901960784315,0.2235294117647059],
[0.8274509803921568,0.592156862745098,0.2549019607843137],
[0.9725490196078431,0.9647058823529412,0.26666666666666666],
[0.8352941176470589,0.8627450980392157,0.11372549019607843],
[0.6784313725490196,0.7215686274509804,0.20392156862745098],
[0.4980392156862745,0.5568627450980392,0.26666666666666666],
[0.34509803921568627,0.38823529411764707,0.20784313725490197],
[0.2,0.23529411764705882,0.1411764705882353],
[0.09411764705882353,0.10980392156862745,0.09803921568627451],
[0.1607843137254902,0.24705882352941178,0.12941176470588237],
[0.2784313725490196,0.4470588235294118,0.2196078431372549],
[0.3803921568627451,0.6470588235294118,0.24705882352941178],
[0.5607843137254902,0.8156862745098039,0.19607843137254902],
[0.7686274509803922,0.9450980392156862,0.1607843137254902],
[0.8156862745098039,1.0,0.9176470588235294],
[0.592156862745098,0.9294117647058824,0.792156862745098],
[0.34901960784313724,0.8117647058823529,0.5764705882352941],
[0.25882352941176473,0.6431372549019608,0.34901960784313724],
[0.23921568627450981,0.43529411764705883,0.2627450980392157],
[0.15294117647058825,0.2549019607843137,0.17647058823529413],
[0.0784313725490196,0.07058823529411765,0.11372549019607843],
[0.10588235294117647,0.1411764705882353,0.2784313725490196],
[0.16862745098039217,0.3058823529411765,0.5843137254901961],
[0.15294117647058825,0.5372549019607843,0.803921568627451],
[0.25882352941176473,0.7490196078431373,0.9098039215686274],
[0.45098039215686275,0.9372549019607843,0.9098039215686274],
[0.9450980392156862,0.9490196078431372,1.0],
[0.788235294117647,0.8313725490196079,0.9921568627450981],
[0.5411764705882353,0.6313725490196078,0.9647058823529412],
[0.27058823529411763,0.4470588235294118,0.8901960784313725],
[0.28627450980392155,0.2549019607843137,0.5098039215686274],
[0.47058823529411764,0.39215686274509803,0.7764705882352941],
[0.611764705882353,0.5450980392156862,0.8588235294117647],
[0.807843137254902,0.6666666666666666,0.9294117647058824],
[0.9803921568627451,0.8392156862745098,1.0],
[0.9333333333333333,0.7098039215686275,0.611764705882353],
[0.8313725490196079,0.5019607843137255,0.7333333333333333],
[0.5647058823529412,0.3215686274509804,0.7372549019607844],
[0.09019607843137255,0.08235294117647059,0.08627450980392157],
[0.21568627450980393,0.2,0.20392156862745098],
[0.4117647058823529,0.3568627450980392,0.34901960784313724],
[0.6980392156862745,0.5450980392156862,0.47058823529411764],
[0.8862745098039215,0.6980392156862745,0.49411764705882355],
[0.9647058823529412,0.8470588235294118,0.5882352941176471],
[0.9882352941176471,0.9686274509803922,0.7450980392156863],
[0.9254901960784314,0.9215686274509803,0.9058823529411765],
[0.796078431372549,0.7764705882352941,0.7568627450980392],
[0.6509803921568628,0.6196078431372549,0.6039215686274509],
[0.5019607843137255,0.4823529411764706,0.47843137254901963],
[0.34901960784313724,0.3411764705882353,0.3411764705882353],
[0.19607843137254902,0.19607843137254902,0.19607843137254902],
[0.30980392156862746,0.20392156862745098,0.1843137254901961],
[0.5490196078431373,0.3568627450980392,0.24313725490196078],
[0.7764705882352941,0.5215686274509804,0.33725490196078434],
[0.8392156862745098,0.6588235294117647,0.3176470588235294],
[0.7058823529411765,0.4588235294117647,0.2196078431372549],
[0.4470588235294118,0.29411764705882354,0.17254901960784313],
[0.27058823529411763,0.16470588235294117,0.10588235294117647],
[0.3803921568627451,0.40784313725490196,0.22745098039215686],
[0.5764705882352941,0.5803921568627451,0.27450980392156865],
[0.7764705882352941,0.7215686274509804,0.34509803921568627],
[0.9372549019607843,0.8666666666666667,0.5686274509803921],
[0.7098039215686275,0.9058823529411765,0.796078431372549],
[0.5254901960784314,0.7764705882352941,0.6039215686274509],
[0.36470588235294116,0.6078431372549019,0.4745098039215686],
[0.2823529411764706,0.40784313725490196,0.34901960784313724],
[0.17254901960784313,0.23137254901960785,0.2235294117647059],
[0.09019607843137255,0.09411764705882353,0.09803921568627451],
[0.17254901960784313,0.20392156862745098,0.2196078431372549],
[0.27450980392156865,0.32941176470588235,0.33725490196078434],
[0.39215686274509803,0.5294117647058824,0.5490196078431373],
[0.5411764705882353,0.7686274509803922,0.7647058823529411],
[0.6862745098039216,0.9137254901960784,0.8745098039215686],
[0.8627450980392157,0.9176470588235294,0.9333333333333333],
[0.7215686274509804,0.8,0.8470588235294118],
[0.5333333333333333,0.6392156862745098,0.7372549019607844],
[0.3686274509803922,0.44313725490196076,0.5568627450980392],
[0.2823529411764706,0.3215686274509804,0.3843137254901961],
[0.1568627450980392,0.17254901960784313,0.23529411764705882],
[0.27450980392156865,0.2784313725490196,0.3843137254901961],
[0.4117647058823529,0.4,0.5098039215686274],
[0.6039215686274509,0.592156862745098,0.7254901960784313],
[0.7725490196078432,0.7803921568627451,0.8666666666666667],
[0.9019607843137255,0.9058823529411765,0.9411764705882353],
[0.9333333333333333,0.9019607843137255,0.9176470588235294],
[0.8901960784313725,0.803921568627451,0.8745098039215686],
[0.7490196078431373,0.6470588235294118,0.788235294117647],
[0.5294117647058824,0.45098039215686275,0.5607843137254902],
[0.33725490196078434,0.30980392156862746,0.3568627450980392],
[0.19607843137254902,0.1843137254901961,0.20784313725490197],
[0.21176470588235294,0.1568627450980392,0.16862745098039217],
[0.396078431372549,0.28627450980392155,0.33725490196078434],
[0.5882352941176471,0.40784313725490196,0.5333333333333333],
[0.7529411764705882,0.5647058823529412,0.6627450980392157],
[0.8313725490196079,0.7215686274509804,0.7215686274509804],
[0.9176470588235294,0.8784313725490196,0.8666666666666667],
[0.9450980392156862,0.9215686274509803,0.8588235294117647],
[0.8666666666666667,0.807843137254902,0.7490196078431373],
[0.7411764705882353,0.6431372549019608,0.6],
[0.5333333333333333,0.43137254901960786,0.41568627450980394],
[0.34901960784313724,0.30196078431372547,0.30196078431372547],
[0.2,0.15294117647058825,0.16470588235294117],
[0.6980392156862745,0.5803921568627451,0.4627450980392157],
[0.8823529411764706,0.7490196078431373,0.5372549019607843],
[0.9725490196078431,0.8901960784313725,0.596078431372549],
[1.0,0.9137254901960784,0.8901960784313725],
[0.9921568627450981,0.788235294117647,0.788235294117647],
[0.9647058823529412,0.6352941176470588,0.6588235294117647],
[0.8862745098039215,0.4470588235294118,0.5215686274509804],
[0.6980392156862745,0.3215686274509804,0.4],
[0.39215686274509803,0.21176470588235294,0.29411764705882354],
[0.16470588235294117,0.11764705882352941,0.13725490196078433]
], dtype=float32)
AAPSPLENDOR128 =_AAPSPLENDOR128_NORMALIZED * <float>255.0




# https://lospec.com/palette-list/lospec500
# collaboration
_LOSPEC500_NORMALIZED = array([
[0.06274509803921569,0.07058823529411765,0.10980392156862745],
[0.17254901960784313,0.11764705882352941,0.19215686274509805],
[0.4196078431372549,0.14901960784313725,0.2627450980392157],
[0.6745098039215687,0.1568627450980392,0.2784313725490196],
[0.9254901960784314,0.15294117647058825,0.24705882352941178],
[0.5803921568627451,0.28627450980392155,0.22745098039215686],
[0.8705882352941177,0.36470588235294116,0.22745098039215686],
[0.9137254901960784,0.5215686274509804,0.21568627450980393],
[0.9529411764705882,0.6588235294117647,0.2],
[0.30196078431372547,0.20784313725490197,0.2],
[0.43137254901960786,0.2980392156862745,0.18823529411764706],
[0.6352941176470588,0.42745098039215684,0.24705882352941178],
[0.807843137254902,0.5725490196078431,0.2823529411764706],
[0.8549019607843137,0.6941176470588235,0.38823529411764707],
[0.9098039215686274,0.8235294117647058,0.5098039215686274],
[0.9686274509803922,0.9529411764705882,0.7176470588235294],
[0.11764705882352941,0.25098039215686274,0.26666666666666666],
[0.0,0.396078431372549,0.32941176470588235],
[0.14901960784313725,0.5215686274509804,0.2980392156862745],
[0.35294117647058826,0.7098039215686275,0.3215686274509804],
[0.615686274509804,0.9019607843137255,0.3058823529411765],
[0.0,0.5450980392156862,0.5450980392156862],
[0.3843137254901961,0.6431372549019608,0.4666666666666667],
[0.6509803921568628,0.796078431372549,0.5882352941176471],
[0.8274509803921568,0.9333333333333333,0.8274509803921568],
[0.24313725490196078,0.23137254901960785,0.396078431372549],
[0.2196078431372549,0.34901960784313724,0.7019607843137254],
[0.2,0.5333333333333333,0.8705882352941177],
[0.21176470588235294,0.7725490196078432,0.9568627450980393],
[0.42745098039215684,0.9176470588235294,0.8392156862745098],
[0.3686274509803922,0.3568627450980392,0.5490196078431373],
[0.5490196078431373,0.47058823529411764,0.6470588235294118],
[0.6901960784313725,0.6549019607843137,0.7215686274509804],
[0.8705882352941177,0.807843137254902,0.9294117647058824],
[0.6039215686274509,0.30196078431372547,0.4627450980392157],
[0.7843137254901961,0.47058823529411764,0.6862745098039216],
[0.8,0.6,1.0],
[0.9803921568627451,0.43137254901960786,0.4745098039215686],
[1.0,0.6352941176470588,0.6745098039215687],
[1.0,0.8196078431372549,0.8352941176470589],
[0.9647058823529412,0.9098039215686274,0.8784313725490196],
[1.0,1.0,1.0]
], dtype=float32)
LOSPEC500 =_LOSPEC500_NORMALIZED * <float>255.0





# https://lospec.com/palette-list/famicube
# Created by Arne as part of his Famicube Project.
_FAMICUBE_NORMALIZED = array([
[0.0,0.0,0.0],
[0.8784313725490196,0.23529411764705882,0.1568627450980392],
[1.0,1.0,1.0],
[0.8431372549019608,0.8431372549019608,0.8431372549019608],
[0.6588235294117647,0.6588235294117647,0.6588235294117647],
[0.4823529411764706,0.4823529411764706,0.4823529411764706],
[0.20392156862745098,0.20392156862745098,0.20392156862745098],
[0.08235294117647059,0.08235294117647059,0.08235294117647059],
[0.050980392156862744,0.12549019607843137,0.18823529411764706],
[0.2549019607843137,0.36470588235294116,0.4],
[0.44313725490196076,0.6509803921568628,0.6313725490196078],
[0.7411764705882353,1.0,0.792156862745098],
[0.1450980392156863,0.8862745098039215,0.803921568627451],
[0.0392156862745098,0.596078431372549,0.6745098039215687],
[0.0,0.3215686274509804,0.5019607843137255],
[0.0,0.3764705882352941,0.29411764705882354],
[0.12549019607843137,0.7098039215686275,0.3843137254901961],
[0.34509803921568627,0.8274509803921568,0.19607843137254902],
[0.07450980392156863,0.615686274509804,0.03137254901960784],
[0.0,0.3058823529411765,0.0],
[0.09019607843137255,0.1568627450980392,0.03137254901960784],
[0.21568627450980393,0.42745098039215684,0.011764705882352941],
[0.41568627450980394,0.7058823529411765,0.09019607843137255],
[0.5490196078431373,0.8392156862745098,0.07058823529411765],
[0.7450980392156863,0.9215686274509803,0.44313725490196076],
[0.9333333333333333,1.0,0.6627450980392157],
[0.7137254901960784,0.7568627450980392,0.12941176470588237],
[0.5764705882352941,0.592156862745098,0.09019607843137255],
[0.8,0.5607843137254902,0.08235294117647059],
[1.0,0.7333333333333333,0.19215686274509805],
[1.0,0.9058823529411765,0.21568627450980393],
[0.9647058823529412,0.5607843137254902,0.21568627450980393],
[0.6784313725490196,0.3058823529411765,0.10196078431372549],
[0.13725490196078433,0.09019607843137255,0.07058823529411765],
[0.3607843137254902,0.23529411764705882,0.050980392156862744],
[0.6823529411764706,0.4235294117647059,0.21568627450980393],
[0.7725490196078432,0.592156862745098,0.5098039215686274],
[0.8862745098039215,0.8431372549019608,0.7098039215686275],
[0.30980392156862746,0.08235294117647059,0.027450980392156862],
[0.5098039215686274,0.23529411764705882,0.23921568627450981],
[0.8549019607843137,0.396078431372549,0.3686274509803922],
[0.8823529411764706,0.5098039215686274,0.5372549019607843],
[0.9607843137254902,0.7176470588235294,0.5176470588235295],
[1.0,0.9137254901960784,0.7725490196078432],
[1.0,0.5098039215686274,0.807843137254902],
[0.8117647058823529,0.23529411764705882,0.44313725490196076],
[0.5294117647058824,0.08627450980392157,0.27450980392156865],
[0.6392156862745098,0.1568627450980392,0.7019607843137254],
[0.8,0.4117647058823529,0.8941176470588236],
[0.8352941176470589,0.611764705882353,0.9882352941176471],
[0.996078431372549,0.788235294117647,0.9294117647058824],
[0.8862745098039215,0.788235294117647,1.0],
[0.6509803921568628,0.4588235294117647,0.996078431372549],
[0.41568627450980394,0.19215686274509805,0.792156862745098],
[0.35294117647058826,0.09803921568627451,0.5686274509803921],
[0.12941176470588237,0.08627450980392157,0.25098039215686274],
[0.23921568627450981,0.20392156862745098,0.6470588235294118],
[0.3843137254901961,0.39215686274509803,0.8627450980392157],
[0.6078431372549019,0.6274509803921569,0.9372549019607843],
[0.596078431372549,0.8627450980392157,1.0],
[0.3568627450980392,0.6588235294117647,1.0],
[0.0392156862745098,0.5372549019607843,1.0],
[0.00784313725490196,0.2901960784313726,0.792156862745098],
[0.0,0.09019607843137255,0.49019607843137253]
], dtype=float32)
FAMICUBE =_FAMICUBE_NORMALIZED * <float>255.0


# https://lospec.com/palette-list/smooth-polished-silver
_SILVER_NORMALIZED = array([
[0.0,0.0,0.0],
[0.1568627450980392,0.12941176470588237,0.12156862745098039],
[0.2901960784313726,0.2235294117647059,0.23921568627450981],
[0.403921568627451,0.34509803921568627,0.2980392156862745],
[0.6901960784313725,0.5725490196078431,0.6549019607843137],
[0.9490196078431372,0.8392156862745098,0.8862745098039215],
[1.0,1.0,1.0]
], dtype=float32)
SILVER =_SILVER_NORMALIZED * <float>255.0




@cython.optimize.unpack_method_calls(True)
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
@cython.optimize.use_switch(True)
cpdef void palette_change(
        object image_surface,
        const unsigned char[:, ::1] color_palette,
):
    """
    Replace the colors of a Pygame surface with the closest colors from a
    specified palette.

    The surface is modified in place. Each pixel is compared against every
    palette entry using the squared Euclidean distance in RGB space. The
    closest palette color replaces the original pixel while preserving the
    alpha channel.

    Parameters
    ----------
    image_surface : pygame.Surface
        Surface whose pixels will be modified in place. The surface must
        expose a writable BGRA pixel buffer.
    color_palette : unsigned char[:, ::1]
        Palette of shape ``(N, 3)`` containing RGB colors as unsigned
        8-bit values in the range ``[0, 255]``. Each row represents a
        palette color as ``(R, G, B)``.

    Raises
    ------
    TypeError
        If ``image_surface`` is not a ``pygame.Surface``.
    ValueError
        If the surface buffer cannot be accessed or is incompatible.
    """

    # Validate that the input object is a Pygame Surface.
    if not isinstance(image_surface, Surface):
        raise TypeError(
            f"'image_surface' must be a pygame.Surface, "
            f"not {type(image_surface).__name__}."
        )

    cdef:
        # Writable view of the surface pixel buffer (BGRA layout).
        unsigned char[::1] rgb_array
        unsigned short int bytesize = image_surface.get_bytesize()


    # Obtain direct access to the surface pixel buffer.
    try:
        rgb_array = image_surface.get_buffer()

    except (pygame.error, ValueError):
        raise ValueError(
            "Failed to obtain a writable pixel buffer from 'image_surface'. "
            "Ensure it is a valid pygame.Surface with a compatible pixel format."
        )

    # Total number of bytes in the pixel buffer.
    cdef Py_ssize_t dst_length = len(rgb_array)

    # Replace each pixel with the nearest color from the palette.
    palette_change_c(dst_length, rgb_array, color_palette, bytesize)




@cython.optimize.unpack_method_calls(True)
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
@cython.optimize.use_switch(True)
@cython.cfunc
cdef inline void palette_change_c(
        const Py_ssize_t length,
        unsigned char[::1] rgb_array,
        const unsigned char[:, ::1] color_palette,
        const unsigned short int bytesize
        ) nogil:
    """
    Replace each pixel in a BGRA image with the closest color from a
    predefined palette.

    The function performs nearest-neighbor color quantization in RGB space.
    Each pixel is compared with every palette color using the squared
    Euclidean distance

        d² = (R - Rp)² + (G - Gp)² + (B - Bp)²

    where ``(R, G, B)`` is the pixel color and ``(Rp, Gp, Bp)`` is a palette
    color. The palette color with the smallest distance replaces the
    original pixel. The alpha channel is preserved.

    Parameters
    ----------
    length : Py_ssize_t
        Total number of bytes in ``rgb_array``. The buffer must contain
        ``bytesize`` bytes per pixel (typically 4 for BGRA).
    rgb_array : unsigned char[::1]
        Writable contiguous image buffer in BGRA format. Modified in place.
    color_palette : unsigned char[:, ::1]
        Palette of shape ``(N, 3)`` containing RGB colors as unsigned
        8-bit values. Each row is ``(R, G, B)``.
    bytesize : unsigned short int
        Number of bytes per pixel. For BGRA images this is typically 4.

    Notes
    -----
    - Uses nearest-neighbor color quantization in RGB space.
    - Squared Euclidean distance is used to avoid the cost of ``sqrt()``,
      since only relative distances are required.
    - The alpha channel is preserved.
    - Pixels are processed independently, making the algorithm suitable
      for parallel execution.
    """

    cdef:
        Py_ssize_t i, k
        const unsigned char *p2
        unsigned int min_v
        unsigned int index
        int dr, dg, db
        unsigned int d

        unsigned char *pix
        Py_ssize_t size = length // bytesize      # Number of BGRA pixels.
        Py_ssize_t pal_size = color_palette.shape[0]

    # Process each pixel independently.
    for i in prange(size, schedule=SCHEDULE, num_threads=THREADS):

        # Pointer to the current BGRA pixel.
        pix = &rgb_array[i * bytesize]

        # Initialize the minimum distance with the largest possible value.
        min_v = 0xffffffff
        index = 0

        # Find the nearest palette color.
        for k in range(pal_size):

            # Palette colors are stored as RGB.
            p2 = &color_palette[k, 0]

            # Compare the pixel and palette colors in RGB space.
            # The surface stores pixels as BGRA, so the red and blue
            # components are accessed accordingly.
            dr = <int>pix[2] - <int>p2[0]   # Red
            dg = <int>pix[1] - <int>p2[1]   # Green
            db = <int>pix[0] - <int>p2[2]   # Blue

            # Squared Euclidean distance:
            # d² = (ΔR)² + (ΔG)² + (ΔB)²
            d = <unsigned int>(dr * dr + dg * dg + db * db)

            if d < min_v:
                min_v = d
                index = k

        # Replace the pixel with the nearest palette color.
        # The palette is RGB whereas the surface is BGRA, so the red
        # and blue components are swapped during the copy.
        p2 = &color_palette[index, 0]
        pix[0] = p2[2]   # Blue
        pix[1] = p2[1]   # Green
        pix[2] = p2[0]   # Red


@cython.optimize.unpack_method_calls(True)
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
@cython.optimize.use_switch(True)
cpdef void palette_quantize_cielab(
    object image_surface,
    const unsigned char[:, ::1] color_palette,
):
    """
    Quantize the colors of a Pygame surface using the nearest colors from
    a predefined RGB palette in the CIE L*a*b* color space.

    The surface is modified in place. Each pixel is converted from sRGB to
    CIELAB and compared with every palette color. The palette is converted
    to CIELAB once before processing begins. The nearest palette color is
    selected using the squared CIE76 distance

        d² = (ΔL*)² + (Δa*)² + (Δb*)²

    The selected palette color replaces the original pixel while the alpha
    channel, when present, is preserved.

    Parameters
    ----------
    image_surface : pygame.Surface
        Pygame surface to quantize.

        Supported pixel formats are

        - 24-bit BGR
        - 32-bit BGRA

        The surface is modified in place.

    color_palette : unsigned char[:, ::1]
        Palette of shape ``(N, 3)`` containing 8-bit RGB colors.

        Each row contains one color::

            [R, G, B]

    Raises
    ------
    TypeError
        If ``image_surface`` is not a ``pygame.Surface``.

    ValueError
        If the palette is empty, the surface pixel format is unsupported,
        or a writable pixel buffer cannot be obtained.

    Notes
    -----
    - The palette is converted to CIE L*a*b* once before processing.
    - Pixel comparison is performed in perceptual CIELAB space rather
      than RGB space.
    - The operation is performed in place.
    - Pixel processing is internally parallelized using ``prange``.
    """

    # ------------------------------------------------------------------
    # Validate the input object.
    #
    # Direct access to the underlying pixel buffer requires a genuine
    # pygame.Surface instance.
    # ------------------------------------------------------------------
    if not isinstance(image_surface, Surface):
        raise TypeError(
            f"'image_surface' must be a pygame.Surface, "
            f"not {type(image_surface).__name__}."
        )

    cdef:
        # Writable view of the surface pixel buffer (BGR/BGRA).
        unsigned char[::1] rgb_array

        # Bytes per pixel.
        unsigned short int bytesize = image_surface.get_bytesize()

        # Number of palette colors.
        unsigned int pal_size = color_palette.shape[0]

        unsigned int i

    # Validate the palette.
    if pal_size <= 0:
        raise ValueError("Palette must contain at least one color.")

    # Only 24-bit (BGR) and 32-bit (BGRA) surfaces are supported.
    if bytesize not in (3, 4):
        raise ValueError(
            "Unsupported pixel size: bytesize must be "
            "3 (BGR) or 4 (BGRA)."
        )

    # Allocate a temporary palette matching the surface pixel stride.
    #
    # For 32-bit surfaces an unused alpha component is appended so the
    # palette and image share the same memory layout.
    cdef unsigned char[:, ::1] adj_color_palette = numpy.empty(
        (pal_size, 4),
        dtype=uint8,
        order='C'
    )

    if bytesize == 4:

        # Copy the RGB palette and initialize the alpha channel.
        # The alpha component is ignored by the quantizer.
        for i in range(pal_size):
            adj_color_palette[i, 0] = color_palette[i, 0]
            adj_color_palette[i, 1] = color_palette[i, 1]
            adj_color_palette[i, 2] = color_palette[i, 2]
            adj_color_palette[i, 3] = 255

    # Obtain a writable view of the surface pixel buffer.
    # No pixel copy is created.
    try:
        rgb_array = image_surface.get_buffer()

    except (pygame.error, ValueError):
        raise ValueError(
            "Failed to obtain a writable pixel buffer from "
            "'image_surface'. Ensure it is a valid pygame.Surface "
            "with a compatible pixel format."
        )

    # Total size of the pixel buffer in bytes.
    cdef Py_ssize_t dst_length = len(rgb_array)


    # Quantize the image using nearest-neighbor search in CIELAB space.
    palette_quantize_cielab_c(
        dst_length,
        rgb_array,
        color_palette if bytesize == 3 else adj_color_palette,
        bytesize
    )





@cython.optimize.unpack_method_calls(True)
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
@cython.optimize.use_switch(True)
@cython.cfunc
cdef inline void rgb_to_lab(
        float * red,
        float * green,
        float * blue
) nogil:
    """
    Convert an sRGB color triplet to CIE L*a*b*.

    Parameters
    ----------
    red : float*
        Pointer to the red channel value.
        Input range: [0, 255].
        Output range: L* component [0, 100].

    green : float*
        Pointer to the green channel value.
        Input range: [0, 255].
        Output range: a* component approximately [-128, 127].

    blue : float*
        Pointer to the blue channel value.
        Input range: [0, 255].
        Output range: b* component approximately [-128, 127].

    Notes
    -----
    The conversion follows the standard sRGB -> XYZ -> CIELAB pipeline:

        8-bit sRGB
            |
            v
        normalized sRGB [0,1]
            |
            v
        linear RGB
            |
            v
        XYZ tristimulus values (D65 illuminant)
            |
            v
        CIE L*a*b*

    The input values are modified in place:

        red   -> L*
        green -> a*
        blue  -> b*

    The XYZ conversion uses the D65 reference white:

        Xn = 0.95047
        Yn = 1.00000
        Zn = 1.08883

    This function is declared ``nogil`` and performs no Python operations.
    """

    cdef:
        # XYZ tristimulus values.
        double X, Y, Z

        # Linear RGB values.
        double r, g, b

        # Intermediate values for the XYZ -> Lab transform.
        double fx, fy, fz

        # Temporary variable used during piecewise conversion.
        double t


    # ------------------------------------------------------------------
    # Step 1:
    # Convert 8-bit RGB values to normalized sRGB values.
    #
    # Input:
    #     R,G,B in [0,255]
    #
    # Output:
    #     r,g,b in [0,1]
    # ------------------------------------------------------------------
    r = red[ 0 ] * ONE_255
    g = green[ 0 ] * ONE_255
    b = blue[ 0 ] * ONE_255

    # ------------------------------------------------------------------
    # Step 2:
    # Convert nonlinear sRGB values to linear RGB.
    #
    # The sRGB transfer function is piecewise:
    #
    #     C / 12.92                         if C <= 0.04045
    #
    #     ((C + 0.055) / 1.055)^2.4         otherwise
    #
    # Linear RGB is required before applying the RGB -> XYZ matrix.
    # ------------------------------------------------------------------
    if r <= 0.04045:
        r /= 12.92
    else:
        r = pow((r + 0.055) / 1.055, 2.4)

    if g <= 0.04045:
        g /= 12.92
    else:
        g = pow((g + 0.055) / 1.055, 2.4)

    if b <= 0.04045:
        b /= 12.92
    else:
        b = pow((b + 0.055) / 1.055, 2.4)

    # ------------------------------------------------------------------
    # Step 3:
    # Convert linear RGB to XYZ tristimulus values.
    #
    # Matrix coefficients correspond to:
    #
    #     sRGB primaries
    #     D65 white point
    #
    # XYZ values are normalized relative to the reference white below.
    # ------------------------------------------------------------------
    X = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    Y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    Z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041

    # ------------------------------------------------------------------
    # Step 4:
    # Normalize XYZ by the D65 reference white.
    #
    # This produces the normalized values used by the CIELAB transform.
    # ------------------------------------------------------------------
    X /= 0.95047
    Y /= 1.00000
    Z /= 1.08883

    # ------------------------------------------------------------------
    # Step 5:
    # Convert XYZ to the nonlinear Lab helper functions:
    #
    #     f(t) = cbrt(t)                       if t > epsilon
    #
    #     f(t) = 7.787*t + 16/116              otherwise
    #
    # where:
    #
    #     epsilon = 0.008856
    #
    # ------------------------------------------------------------------
    t = X
    if t > 0.008856:
        fx = pow(t, 1.0 / 3.0)
    else:
        fx = 7.787 * t + 16.0 / 116.0

    t = Y
    if t > 0.008856:
        fy = pow(t, 1.0 / 3.0)
    else:
        fy = 7.787 * t + 16.0 / 116.0

    t = Z
    if t > 0.008856:
        fz = pow(t, 1.0 / 3.0)
    else:
        fz = 7.787 * t + 16.0 / 116.0

    # ------------------------------------------------------------------
    # Step 6:
    # Compute final CIELAB components.
    #
    #     L* = 116*f(Y) - 16
    #
    #     a* = 500*(f(X) - f(Y))
    #
    #     b* = 200*(f(Y) - f(Z))
    #
    # Store results back into the input memory:
    #
    #     red   -> L*
    #     green -> a*
    #     blue  -> b*
    # ------------------------------------------------------------------
    red[ 0 ] = <float> (116.0 * fy - 16.0)
    green[ 0 ] = <float> (500.0 * (fx - fy))
    blue[ 0 ] = <float> (200.0 * (fy - fz))



@cython.optimize.unpack_method_calls(True)
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
@cython.optimize.use_switch(True)
@cython.cfunc
cdef inline void palette_to_cielab(
    const unsigned char *color_palette,
    const Py_ssize_t palette_size,
    float *lab_palette,
    const unsigned short int bytesize
) nogil:
    """
    Convert a palette of 8-bit RGB colors from sRGB to CIE L*a*b*.

    Each palette entry is converted once from sRGB to CIELAB and stored
    in a preallocated floating-point buffer. The converted palette can
    then be reused for efficient nearest-neighbor searches in CIELAB
    space.

    Parameters
    ----------
    color_palette : const unsigned char*
        Pointer to a contiguous palette buffer.

        Each palette entry occupies ``bytesize`` bytes. The first three
        bytes must contain the RGB components::

            [R, G, B]

        Any remaining bytes (for example an alpha channel) are ignored.

    palette_size : Py_ssize_t
        Number of colors in the palette.

    lab_palette : float*
        Pointer to a preallocated output buffer containing at least
        ``palette_size * bytesize`` floating-point values.

        The converted colors are stored as consecutive CIELAB triplets::

            [L*, a*, b*, ...]

        using the same stride (``bytesize``) as the input palette.

    bytesize : unsigned short int
        Number of bytes per palette entry. Typically 3 (RGB) or
        4 (RGBA/BGRA).

    Notes
    -----
    - Conversion follows the standard color-space pipeline::

          sRGB → Linear RGB → XYZ (D65) → CIE L*a*b*

    - The input palette is not modified.
    - No dynamic memory allocation is performed.
    - The function is ``nogil`` and is thread-safe provided that
      different threads write to distinct regions of ``lab_palette``.
    """

    cdef:
        # Temporary color components.
        # Initially store RGB values and are overwritten with the
        # corresponding CIELAB components by rgb_to_lab().
        float r, g, b

        # Pointer to the current palette entry.
        const unsigned char *p

        # Palette index.
        Py_ssize_t k


    # Convert each palette color from sRGB to CIELAB.
    #
    # Input:
    #
    #     [R, G, B]
    #
    # Output:
    #
    #     [L*, a*, b*]
    #
    for k in range(palette_size):

        # Pointer to the current palette entry.
        p = color_palette + bytesize * k

        # Load the RGB components.
        r = p[0]
        g = p[1]
        b = p[2]

        # Convert RGB to CIELAB in place.
        rgb_to_lab(&r, &g, &b)

        # Store the converted CIELAB components.
        lab_palette[bytesize * k + 0] = r
        lab_palette[bytesize * k + 1] = g
        lab_palette[bytesize * k + 2] = b



@cython.optimize.unpack_method_calls(True)
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
@cython.optimize.use_switch(True)
@cython.cfunc
cdef inline void palette_quantize_cielab_c(
    const Py_ssize_t length,
    unsigned char[::1] rgb_array,
    const unsigned char[:, ::1] color_palette,
    const unsigned short int bytesize
)nogil:
    """
    Quantize the colors of an image using the nearest colors from a
    predefined RGB palette in the CIE L*a*b* color space.
    
    Each pixel is converted from sRGB to CIELAB and compared with every
    palette color. The palette is converted to CIELAB once before image
    processing begins. The nearest palette color is selected using the
    squared CIE76 distance
    
        d² = (ΔL*)² + (Δa*)² + (Δb*)²
    
    The selected palette color replaces the original pixel while the alpha
    channel, when present, is preserved.
    
    Parameters
    ----------
    length : Py_ssize_t
        Total number of bytes in ``rgb_array``.
    
        The number of pixels is computed as::
    
            length // bytesize
    
    rgb_array : unsigned char[::1]
        Writable contiguous image buffer.
    
        Pixels are stored as
    
        - ``bytesize == 3`` : ``[B, G, R]``
        - ``bytesize == 4`` : ``[B, G, R, A]``
    
        The buffer is modified in place. Only the color channels are
        replaced.
    
    color_palette : unsigned char[:, ::1]
        Palette of shape ``(N, 3)`` containing 8-bit RGB colors.
    
    bytesize : unsigned short int
        Number of bytes per pixel.
    
        Supported values are
    
        - 3 : BGR
        - 4 : BGRA
    
    Notes
    -----
    - The RGB palette is converted to CIE L*a*b* once and stored in a
      temporary contiguous buffer.
    - Each image pixel is converted independently to CIELAB.
    - Nearest-neighbor search uses the squared CIE76 distance, avoiding
      the cost of computing a square root.
    - Pixels are processed independently and are therefore suitable for
      parallel execution with ``prange``.
    - When ``bytesize == 4``, the alpha channel is preserved.
    """


    cdef:
        # Pixel and palette indices.
        Py_ssize_t i, k

        # Pointer to the first component (L*) of the current Lab palette color.
        const float *p2

        # Pointer to the current RGB palette color.
        const unsigned char *p3

        # Current best distance and palette index.
        float min_v
        unsigned int index

        # Lab distance components.
        float dL, da, db
        float d

        # Temporary Lab pixel values.
        #
        # Before conversion:
        #     L -> R
        #     a -> G
        #     b -> B
        #
        # After rgb_to_lab():
        #     L -> L*
        #     a -> a*
        #     b -> b*
        float L, a, b

        # Pointer to current BGRA pixel.
        unsigned char *pix

        # Number of pixels in the image and number of palette colors.
        Py_ssize_t size = length // bytesize
        Py_ssize_t pal_size = color_palette.shape[0]


    # ------------------------------------------------------------------
    # Convert the RGB palette to CIELAB.
    #
    # The palette is converted only once because every image pixel will be
    # compared against these same colors.
    #
    # Input:
    #
    #     color_palette:
    #         [R,G,B]
    #
    # Output:
    #
    #     lab_palette:
    #         [L*,a*,b*]
    # ------------------------------------------------------------------
    # cdef float[:, ::1] lab_palette = empty(
    #     (pal_size, 3),
    #     dtype=float32,
    #     order='C'
    # )

    cdef float *lab_palette = NULL

    try:
        lab_palette = <float *> malloc(pal_size * bytesize * sizeof(float))

        # Allocation failed: insufficient memory for the temporary CIELAB palette.
        if lab_palette == NULL:
            with gil:
                raise MemoryError()

        palette_to_cielab(
            &color_palette[0, 0],
            pal_size,
            lab_palette,
            bytesize
        )


        # ------------------------------------------------------------------
        # Process pixels in parallel.
        #
        # Each pixel is independent:
        #
        #     BGRA
        #       |
        #       v
        #     RGB
        #       |
        #       v
        #     CIELAB
        #       |
        #       v
        #     nearest Lab palette color
        #       |
        #       v
        #     RGB replacement
        #
        # ------------------------------------------------------------------


        for i in prange(
            size,
            schedule=SCHEDULE,
            num_threads=THREADS
        ):

            # Pointer to current BGRA pixel.
            pix = &rgb_array[i * bytesize]


            # ----------------------------------------------------------
            # Initialize nearest-neighbor search.
            # ----------------------------------------------------------
            min_v = FLT_MAX
            index = 0


            # ----------------------------------------------------------
            # Convert BGRA pixel to RGB.
            #
            # Surface layout:
            #
            #     pix[0] = Blue
            #     pix[1] = Green
            #     pix[2] = Red
            #
            # rgb_to_lab() expects:
            #
            #     Red, Green, Blue
            #
            # so the channels are reordered here.
            # ----------------------------------------------------------
            L = pix[2]
            a = pix[1]
            b = pix[0]


            # Convert pixel RGB to CIELAB.
            rgb_to_lab(&L, &a, &b)


            # ----------------------------------------------------------
            # Find closest palette color in Lab space.
            # ----------------------------------------------------------
            for k in range(pal_size):

                # Pointer to Lab palette entry:
                #
                #     [L*, a*, b*]
                #
                p2 = &lab_palette[ k * bytesize ]


                # Compute squared CIE76 distance.
                dL = L - p2[0]
                da = a - p2[1]
                db = b - p2[2]

                d = dL*dL + da*da + db*db


                # Keep closest palette entry.
                if d < min_v:
                    min_v = d
                    index = k


            # ----------------------------------------------------------
            # Write selected RGB palette color back to the BGRA surface.
            #
            # Palette layout:
            #
            #     [R,G,B]
            #
            # Surface layout:
            #
            #     [B,G,R,A]
            #
            # Alpha (pix[3]) is intentionally untouched.
            # ----------------------------------------------------------
            p3 = &color_palette[index, 0]

            pix[0] = p3[2]   # Blue
            pix[1] = p3[1]   # Green
            pix[2] = p3[0]   # Red
    finally:
        # Release the temporary CIELAB palette buffer.
        free(lab_palette)





@cython.optimize.unpack_method_calls(True)
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
@cython.optimize.use_switch(True)
cpdef inline np.ndarray[np.uint8_t, ndim=1] make_palette(
    const int palette_size,
    const float hue_scale,
    const float saturation,
    const float lightness_scale
):
    """
    Generate an RGB palette from the HSL color space.

    This function creates a palette containing ``palette_size`` RGB colors by
    sampling the HSL color space and converting each HSL color to RGB. The hue
    component is multiplied by ``hue_scale``, while the saturation is fixed to
    ``saturation`` and the lightness is scaled by ``lightness_scale``.

    The implementation is a lightweight Python wrapper around the underlying
    Cython/C routine ``make_palette_c()``, returning the result as a NumPy
    array without copying the data.

    Parameters
    ----------
    palette_size : int
        Number of colors to generate.

    hue_scale : float
        Scaling factor applied to the hue component. Larger values produce
        more hue cycles across the palette.

    saturation : float
        Saturation value in the range ``[0.0, 255.0]``. Values outside the
        valid range are handled by the underlying implementation.

    lightness_scale : float
        Scaling factor applied to the lightness component.

    Returns
    -------
    numpy.ndarray
        A one-dimensional NumPy array containing packed RGB color values.

    Examples
    --------
    Generate a standard 256-color palette::

        palette = make_palette(256, 6.0, 255.0, 2.0)

    Generate a palette with fewer hue repetitions::

        palette = make_palette(256, 4.0, 255.0, 2.0)

    Notes
    -----
    - This function does not copy the palette data; it returns a NumPy view
      over the memory produced by ``make_palette_c()``.
    - The palette is intended for fast lookup in rendering, visualization,
      image processing, or procedural graphics applications.
    """

    # Generate the palette using the optimized C implementation and expose
    # the result as a NumPy array without copying the underlying buffer.
    return asarray(
        make_palette_c(
            palette_size,
            hue_scale,
            saturation,
            lightness_scale
        ),
        copy=False
    )




@cython.optimize.unpack_method_calls(True)
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
@cython.optimize.use_switch(True)
@cython.cfunc
cdef inline unsigned int[::1] make_palette_c(
    const int palette_size,
    const float hue_scale,
    const float saturation,
    const float lightness_scale
):
    """
    Generate a palette of packed RGB colors from evenly spaced HSL values.

    The palette is constructed by increasing the hue and lightness
    linearly while keeping the saturation constant. Each HSL color is
    converted to RGB and packed into a 32-bit integer.

    Parameters
    ----------
    palette_size : int
        Number of colors to generate. Must be greater than zero.

    hue_scale : float
        Hue increment, in degrees, between successive palette entries.

    saturation : float
        Saturation applied to every palette color. Values greater than
        255 are clamped.

    lightness_scale : float
        Lightness increment between successive palette entries. Values
        greater than 255 are clamped.

    Returns
    -------
    unsigned int[::1]
        One-dimensional array containing packed 32-bit RGB colors.
    """

    # ------------------------------------------------------------------
    # Validate the requested palette size.
    # ------------------------------------------------------------------
    if palette_size <= 0:
        raise ValueError(
            "Argument palette_size should be > 0, got %s" % palette_size
        )

    cdef:
        # Output palette of packed RGB colors.
        unsigned int[::1] palette = empty(palette_size, uint32)

        # Palette index.
        Py_ssize_t i

        # Current HSL components.
        float h, s, l

        # Temporary RGB color.
        rgb rgb_

    # ------------------------------------------------------------------
    # Clamp the saturation once since it is constant for all palette
    # entries.
    # ------------------------------------------------------------------
    with nogil:

        s = min(saturation, <float>255.0)

        # --------------------------------------------------------------
        # Generate one palette color per iteration.
        # --------------------------------------------------------------
        for i in range(palette_size):

            # Compute the HSL components for the current palette entry.
            h = <float>i * hue_scale
            l = min(<float>i * lightness_scale, <float>255.0)

            # Convert the HSL color to RGB.
            rgb_ = struct_hsl_to_rgb(
                h * <float>ONE_360,
                s * <float>ONE_255,
                l * <float>ONE_255
            )

            # Pack the RGB components into a 32-bit integer.
            palette[i] = rgb_to_int_c(
                <unsigned int>(rgb_.r * <float>255.0),
                <unsigned int>(rgb_.g * <float>255.0),
                <unsigned int>(rgb_.b * <float>255.0)
            )

    return palette




@cython.optimize.unpack_method_calls(True)
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
@cython.optimize.use_switch(True)
cpdef object create_surface_from_palette(
    const unsigned int[::1] palette_c,
    const Py_ssize_t width,
    const Py_ssize_t height
):
    """
    Create a Pygame surface from a packed RGB palette.

    Each element of ``palette_c`` is interpreted as a packed 32-bit RGB
    color. The palette is first unpacked into a one-pixel-wide RGB image,
    then scaled to the requested dimensions using Pygame's
    ``smoothscale()``.

    Parameters
    ----------
    palette_c : unsigned int[::1]
        One-dimensional contiguous array of packed 32-bit RGB colors.

    width : Py_ssize_t
        Width of the output surface in pixels.

        Must be greater than zero.

    height : Py_ssize_t
        Height of the output surface in pixels.

        Must be greater than zero.

    Returns
    -------
    pygame.Surface
        Surface containing the palette colors arranged as a vertical
        gradient and scaled to ``(width, height)``.

    Raises
    ------
    ValueError
        If ``palette_c`` is empty or ``width`` or ``height`` is less
        than or equal to zero.

    RuntimeError
        If the Pygame surface cannot be created.

    Notes
    -----
    - Each packed RGB value is unpacked into separate 8-bit red,
      green, and blue components.
    - Color unpacking is performed without holding the Python Global
      Interpreter Lock (GIL).
    - The output surface is generated by scaling a one-pixel-wide RGB
      image using ``pygame.transform.smoothscale``.
    """

    # Validate the output dimensions.
    if width <= 0:
        raise ValueError(
            f"width must be greater than zero (got {width})."
        )

    if height <= 0:
        raise ValueError(
            f"height must be greater than zero (got {height})."
        )

    cdef:
        # Palette index.
        Py_ssize_t i

        # Number of colors in the palette.
        Py_ssize_t pal_size = len(palette_c)

        # Temporary RGB components.
        unsigned char r, g, b

        # Pointer to the current output pixel.
        unsigned char *pix

    # Validate the palette.
    if pal_size <= 0:
        raise ValueError(
            f"Palette must contain at least one color (got {pal_size})."
        )

    # Allocate a one-pixel-wide RGB image.
    #
    # Layout:
    #
    #     palette_array[i, 0] = [R, G, B]
    #
    cdef unsigned char[:, :, ::1] palette_array = empty(
        (pal_size, 1, 3),
        dtype=uint8
    )

    # Unpack each packed RGB color into 8-bit RGB components.
    with nogil:

        for i in range(pal_size):

            # Pointer to the destination pixel.
            pix = &palette_array[i, 0, 0]

            # Extract the RGB components.
            r, g, b = int_to_rgb_c(palette_c[i])

            # Store the unpacked color.
            pix[0] = r
            pix[1] = g
            pix[2] = b

    # Create a Pygame surface and scale it to the requested size.
    line = make_surface(asarray(palette_array, copy=False))
    return smoothscale(line, (width, height))

