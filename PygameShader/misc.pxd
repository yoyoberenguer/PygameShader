# cython: binding=False, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True,
# profile=False, initializedcheck=False, exceptval(check=False)
# cython: optimize.use_switch=True
# cython: warn.maybe_uninitialized=False
# cython: warn.unused=False
# cython: warn.unused_result=False
# cython: warn.unused_arg=False
# cython: language_level=3
# encoding: utf-8

"""
                 GNU GENERAL PUBLIC LICENSE
                       Version 3, 29 June 2007

 Copyright (C) 2007 Free Software Foundation, Inc. <https://fsf.org/>
 Everyone is permitted to copy and distribute verbatim copies
 of this license document, but changing it is not allowed.

Copyright Yoann Berenguer
"""



cdef extern from 'Include/Shaderlib.c':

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

    packed struct s_min:
        float value;
        unsigned int index;

    hsl struct_rgb_to_hsl(const float r, const float g, const float b)nogil;
    rgb struct_hsl_to_rgb(const float h, const float s, const float l)nogil;

    rgb struct_hsv_to_rgb(const float h, const float s, const float v)nogil;
    hsv struct_rgb_to_hsv(const float r, const float g, const float b)nogil;

    rgb_color_int wavelength_to_rgb(int wavelength, float gamma)nogil;
    rgb_color_int wavelength_to_rgb_custom(int wavelength, int arr[ ], float gamma)nogil;

    float randRangeFloat(float lower, float upper)nogil;
    float randRangeFloatFast(float lower, float upper)nogil;
    void seed_rng_tls(int seed)nogil;
    int randRangeTLS(int lower, int upper)nogil;

    int randRange(int lower, int upper)nogil;
    float min_f(const float arr[], unsigned int n)nogil;
    s_min minf_struct(float arr[], unsigned int n)nogil;
    unsigned int min_index(float arr[], unsigned int n)nogil;



cimport numpy as np
np.import_array()
from libc.stdint cimport uint32_t, uint8_t

ctypedef rgb rgb_


cpdef object swap_channels_rgb(image_surface, channel_order)
cpdef object swap_channels_rgba(image_surface, channel_order)


cpdef np.ndarray[np.uint8_t, ndim=1] create_line_gradient_rgb(
    const int length,
    tuple color_start = *,
    tuple color_end   = *
)
cdef void create_line_gradient_rgb_c(
    unsigned char *p1,
    const int length,
    tuple color_start,
    tuple color_end
)

cpdef np.ndarray[np.uint8_t, ndim=1] create_line_gradient_rgba(
    const int length,
    tuple color_start = *,
    tuple color_end   = *
)
cdef void create_line_gradient_rgba_c(
    unsigned char *p1,
    const int length,
    tuple color_start,
    tuple color_end
)


cpdef object horizontal_rgb_gradient(
    const int w,
    const int h,
    tuple color_start=*,
    tuple color_end=*,
    bint convert = *,
    object rgb_buffer = *
)
cdef object horizontal_rgb_gradient_c(
    const int w,
    const int h,
    tuple color_start,
    tuple color_end,
    bint convert,
    unsigned char [::1] rgb_gradient
)


cpdef object horizontal_rgba_gradient(
    const int w,
    const int h,
    tuple color_start=*,
    tuple color_end=*,
    bint convert = *,
    surf = *
)
cdef object horizontal_rgba_gradient_c(
    const int w,
    const int h,
    tuple color_start,
    tuple color_end,
    bint convert,
    unsigned char [::1] rgba_gradient
)


cpdef object radial_gradient(
        const int w,
        const int h,
        float offset_x              = *,
        float offset_y              = *,
        tuple color_start           = *,
        tuple color_end             = *,
        object precomputed_gradient = *,  # Renamed from gradient_array_
        float scale_factor          = *,  # Renamed from factor_
        unsigned short int threads  = *
)


cpdef object radial_gradient_rgba(
        const int w,
        const int h,
        float offset_x              = *,
        float offset_y              = *,
        tuple color_start           = *,
        tuple color_end             = *,
        object precomputed_gradient = *,
        float scale_factor          = *,
        unsigned short int threads  = *
)

cpdef object quadrant_radial_gradient(
        const int w,
        const int h,
        tuple color_start           = *,
        tuple color_end             = *,
        object gradient_lut         = *,
        float scale_factor          = *,
        unsigned short int threads  = *
)

cpdef object quadrant_radial_gradient_alpha(
        const int w,
        const int h,
        tuple color_start          = *,
        tuple color_end            = *,
        object gradient_lut        = *,
        float scale_factor         = *,
        unsigned short int threads = *
)

cdef float squared_hsv_distance(const hsv hsv_1, const hsv hsv_2)nogil
cdef float squared_hsl_distance(const hsl hsl_1, const hsl hsl_2)nogil

cdef (unsigned char, unsigned char, unsigned char) closest_hsv_color(
        const rgb target_color,
        const float [:, ::1] color_palette,
        const Py_ssize_t palette_size
)

cdef (unsigned char, unsigned char, unsigned char) closest_hsl_color (
        const rgb target_color,
        const float [:, :] color_palette,
        const Py_ssize_t palette_size
)


cdef rgb closest_color_rgb(
        const rgb rgb_colors,
        float [:, ::1] palette_rgb,
)nogil

cdef rgb closest_color_lab(
        const rgb rgb_colors,
        float[:, ::1] palette_rgb,   # original RGB palette
        float[:, ::1] palette_lab    # precomputed Lab palette
) nogil


cdef rgb use_palette(
        rgb colors,
        float [:, :] palette_,
        Py_ssize_t w
)nogil




cpdef object scroll_surface(
    surface,
    const short int dx,
    const short int dy,
)
cdef object scroll_surface_c(
    surface,
    const short int dx,
    const short int dy,
    const Py_ssize_t h,
    const Py_ssize_t w
)

cpdef unsigned char[::1] scroll_buffer(
    unsigned char[::1] src_buffer,
    const short int dx,
    const short int dy,
    const Py_ssize_t h,
    const Py_ssize_t w,
    const short int byte_size
)

cdef unsigned char[::1] scroll_buffer_c(
    unsigned char[::1] src_buffer,
    const short int dx,
    const short int dy,
    const Py_ssize_t h,
    const Py_ssize_t w,
    const short int byte_size
)

cpdef void scroll_inplace(
    surface,
    const short int dx,
    const short int dy
)
cdef void scroll_inplace_c(
    surface,
    const short int dx,
    const short int dy
)

cpdef void roll3d_inplace(
    unsigned char [:, :, :] rgb_array,
    const short int dx,
    const short int dy,
    bint format_32 = *
)
cdef void roll3d_inplace_c(
    unsigned char [:, :, :] rgb_array,
    const short int dx,
    const short int dy,
    bint format_32 = *
)

cpdef void roll2d_inplace(
    unsigned char [:, :] alpha_array,
    const short int dx,
    const short int dy
    )
cdef void roll2d_inplace_c(
    unsigned char [:, :] alpha_array,
    const short int dx,
    const short int dy
    )


cpdef uint32_t rgb_to_int(
    const uint8_t red,
    const uint8_t green,
    const uint8_t blue) nogil


cdef uint32_t rgb_to_int_c(
    const uint8_t red,
    const uint8_t green,
    const uint8_t blue) nogil




cpdef (unsigned char, unsigned char, unsigned char) int_to_rgb(const unsigned int n)nogil
cdef (unsigned char, unsigned char, unsigned char) int_to_rgb_c(const unsigned int n)nogil

cpdef float _randf(const float lower, const float upper)nogil
cdef float _randf_c(const float lower, const float upper)nogil
cpdef void seed_rng(unsigned int seed) nogil
cpdef float randRangeFFast(const float lower, const float upper) nogil
cpdef int randRangeTLSFast(int lower, int upper) nogil

cpdef int _randi(const int lower, const int upper)nogil
cdef int _randi_c(const int lower, const int upper)nogil


cpdef unsigned char[::1] combine_rgba_buffers(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const unsigned char [::1] bgr_buffer,
    const unsigned char [::1] alpha_channel,
    unsigned char [::1] output_rgba_buffer,
    bint transpose_output=*)

cpdef float [:, :] normalize_2d(const unsigned char [:, :] array2d)
cdef float [:, :] normalize_2d_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    float [:, :] normalized_array,
    const unsigned char [:, :] array2d
)nogil

cpdef object render_visible_spectrum(const int width, const int height, float gamma=*)
cdef object render_visible_spectrum_c(const int width, const int height, float gamma=*)


cdef bint get_image_format(surface_)
cdef bint is_type_memoryview(object object_)
cdef bint is_uint8(rgb_array)
cdef bint is_float64(rgb_array)
cdef bint is_int32(rgb_array)

cpdef void bubble_sort(unsigned char [::1] nums, const unsigned int size)nogil
#
# cpdef void insertion_sort(unsigned char [::1] nums, const unsigned int size)nogil
#
# cpdef int partition_cython(unsigned char [::1] nums, const unsigned int low, const unsigned int high) nogil
#
# cpdef void _quick_sort(unsigned char [::1] items, unsigned int low, unsigned int high)nogil
#
# cpdef void heapify(unsigned char [::1] nums, const unsigned int heap_size, unsigned int root_index) nogil
#
# cpdef void heap_sort(unsigned char [::1] nums, const unsigned int n)nogil
