# cython: binding=False, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True,
# profile=False, initializedcheck=False
# cython: optimize.use_switch=True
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


    packed struct hsv:
        float h;
        float s;
        float v;

    packed struct hsl:
        float h
        float s
        float l

    packed struct rgb:
        float r
        float g
        float b

    packed struct rgb_color_int:
        int r;
        int g;
        int b;
    float randRangeFloat(const float lower, const float upper)nogil
    void init_clock()nogil



cdef void fire_surface24_c_border(
        const int width,
        const int height,
        const float factor,
        const unsigned int [::1] palette,
        float [:, ::1] fire,
        const int intensity,
        const unsigned int low,
        const unsigned int high,
        unsigned char [:, :, ::1] destination,
        const float perturbation
)

cpdef fire_sub(
    const int width,
    const int height,
    const float factor,
    const unsigned int [::1] palette,
    float [:, ::1] fire,
    unsigned int intensity,
    unsigned int low,
    unsigned int high,
    unsigned char [:, :, ::1] destination,
    const float perturbation
)

cdef void fire_surface24_c(
    const int width,
    const int height,
    const float factor,
    const unsigned int [::1] palette,
    float [:, ::1] fire,
    const unsigned int intensity,
    const unsigned int low,
    const unsigned int high,
    unsigned char [:, :, ::1] destination,
    const float perturbation
)nogil



cpdef fire_effect(
    const ssize_t width_,
    const ssize_t height_,
    const float factor_,
    unsigned int [::1] palette_,
    float [:, ::1] fire_,
    unsigned short int reduce_factor_ = *,
    unsigned short int fire_intensity_= *,
    bint smooth_                      = *,
    bint bloom_                       = *,
    bint fast_bloom_                  = *,
    unsigned char bpf_threshold_      = *,
    unsigned int low_                 = *,
    unsigned int high_                = *,
    bint brightness_                  = *,
    float brightness_intensity_       = *,
    object surface_                   = *,
    bint adjust_palette_              = *,
    tuple hsl_                        = *,
    bint transpose_                   = *,
    bint border_                      = *,
    bint blur_                        = *,
    float perturbation                = *
    )

cdef object fire_effect_c(
    const ssize_t width_,
    const ssize_t height_,
    const float factor_,
    unsigned int [::1] palette_,
    float [:, ::1] fire_,
    unsigned short int reduce_factor_,
    const unsigned short int fire_intensity_,
    const bint smooth_,
    const bint bloom_,
    const bint fast_bloom_,
    const unsigned char bpf_threshold_,
    unsigned int low_,
    unsigned int high_,
    const bint brightness_,
    const float brightness_intensity_,
    object surface_,
    const bint adjust_palette_,
    tuple hsl_,
    const bint transpose_,
    const bint border_,
    const bint blur_,
    const float perturbation
)

cpdef cloud_effect(
    const Py_ssize_t width_,
    const Py_ssize_t height_,
    const float factor_,
    unsigned int [::1] palette_,
    float [:, ::1] cloud_,

    # OPTIONAL PARAMETERS
    unsigned char reduce_factor_        = *,
    unsigned short int cloud_intensity_ = *,
    bint smooth_                        = *,
    bint bloom_                         = *,
    bint fast_bloom_                    = *,
    unsigned char bpf_threshold_        = *,
    ssize_t low_                        = *,
    ssize_t high_                       = *,
    bint brightness_                    = *,
    float brightness_intensity_         = *,
    object surface_                     = *,
    bint transpose_                     = *,
    bint blur_                          = *
)

cdef cloud_surface24_c(
    const Py_ssize_t width,
    const Py_ssize_t height,
    const float factor,
    const unsigned int [::1] palette,
    float [:, ::1] cloud_,
    unsigned char [:, :, ::1] out,
    unsigned short int intensity = *,
    ssize_t low                  = *,
    ssize_t high                 = *
)


cdef cloud_effect_c(
    const Py_ssize_t width_,
    const Py_ssize_t height_,
    const float factor_,
    const unsigned int [::1] palette_,
    float [:, ::1] cloud_,

    # OPTIONAL
    unsigned char reduce_factor_        = *,
    unsigned short int cloud_intensity_ = *,
    bint smooth_                        = *,
    bint bloom_                         = *,
    bint fast_bloom_                    = *,
    unsigned char bpf_threshold_        = *,
    ssize_t low_                        = *,
    ssize_t high_                       = *,
    bint brightness_                    = *,
    float brightness_intensity_         = *,
    object surface_                     = *,
    bint transpose_                     = *,
    bint blur_                          = *
    )