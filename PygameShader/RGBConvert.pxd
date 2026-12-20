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
                 GNU GENERAL PUBLIC LICENSE
                       Version 3, 29 June 2007

 Copyright (C) 2007 Free Software Foundation, Inc. <https://fsf.org/>
 Everyone is permitted to copy and distribute verbatim copies
 of this license document, but changing it is not allowed.

Copyright Yoann Berenguer
"""

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ImportWarning)

cdef extern from 'Include/Shaderlib.c':

    packed struct yiq:
        float y;
        float i;
        float q;

    packed struct rgb:
        float r
        float g
        float b

    packed struct hsv:
        float h;
        float s;
        float v;

    packed struct hsl:
        float h
        float s
        float l


    yiq rgb_to_yiq(const float r, const float g, const float b)noexcept nogil;
    rgb yiq_to_rgb(const float y, const float i, const float q)noexcept nogil;

    hsl struct_rgb_to_hsl(const float r, const float g, const float b)noexcept nogil;
    rgb struct_hsl_to_rgb(const float h, const float s, const float l)noexcept nogil;

    rgb struct_hsv_to_rgb(const float h, const float s, const float v)noexcept nogil;
    hsv struct_rgb_to_hsv(const float r, const float g, const float b)noexcept nogil;


cpdef (float, float, float) rgb_2_yiq(
    const unsigned char r, 
    const unsigned char g, 
    const unsigned char b
    )noexcept nogil

cpdef (unsigned char, unsigned char, unsigned char) yiq_2_rgb(
    const float y, 
    const float i, 
    const float q
    )noexcept nogil

cpdef void RGB_TO_YIQ_inplace(object image_surface,
    bint include_y = *,
    bint include_i = *,
    bint include_q = *
    ) except *

cdef void RGB_TO_YIQ_inplace_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    unsigned char [:, :, :] rgb_array,
    bint luma = *,
    bint in_phase = *,
    bint quadrature = *
) noexcept nogil


cpdef (unsigned char, unsigned char, unsigned char) hsl_to_rgb_pixel(
        const float h,
        const float s,
        const float l
)noexcept nogil

cpdef (float, float, float) rgb_pixel_to_hsl(
        const unsigned char r,
        const unsigned char g,
        const unsigned char b
)noexcept nogil

cpdef (unsigned char, unsigned char, unsigned char) hsv_to_rgb_pixel(
        const float h,
        const float s,
        const float v
)noexcept nogil

cpdef (float, float, float) rgb_pixel_to_hsv(
        const unsigned char r,
        const unsigned char g,
        const unsigned char b
)noexcept nogil