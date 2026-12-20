# cython: binding=False, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True,
# profile=False, initializedcheck=False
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


from libc.stdint cimport uintptr_t
from libc.stdio cimport printf
from libc.stddef cimport ptrdiff_t

cimport numpy as np
np.import_array()

cdef extern from 'Include/Shaderlib.c':

    packed struct im_stats:
        float red_mean;
        float red_std_dev;
        float green_mean;
        float green_std_dev;
        float blue_mean;
        float blue_std_dev;

    packed struct im_stats_with_alpha:
        float red_mean;
        float red_std_dev;
        float green_mean;
        float green_std_dev;
        float blue_mean;
        float blue_std_dev;
        float alpha_mean;
        float alpha_std_dev;

    packed struct lab:
        float l;
        float a;
        float b;

    packed struct xyz:
        float x;
        float y;
        float z;

    packed struct rgb:
        float r
        float g
        float b



cpdef bint is_contiguous(
    object surface,
    bint show=*
)

cdef bint is_contiguous_c(
    object surface,
    bint show=*
)


# New version 1.0.11
cpdef np.ndarray[np.uint8_t, ndim=3] remove_alpha(
    object rgba
)


cdef unsigned char[:, :, :] remove_alpha_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const unsigned char[:, :, :] rgba_array,
    unsigned char[:, :, ::1] rgb_array
)nogil



cpdef np.ndarray[np.uint8_t, ndim=3] resize_array(
    object rgb_array,
    const Py_ssize_t w2,
    const Py_ssize_t h2,
    bint has_alpha = *
)

cdef unsigned char [:, :, ::1] resize_array_c(
    const unsigned char [:, :, :] rgb_array,
    unsigned char [:, :, ::1] new_array,
    const Py_ssize_t w,
    const Py_ssize_t h,
    const Py_ssize_t w2,
    const Py_ssize_t h2,
    const unsigned char bytesize,
    bint has_alpha = *
)nogil

cpdef unsigned char[::1] resize1d(
    object bgr_array,
    const Py_ssize_t w,
    const Py_ssize_t h,
    const Py_ssize_t w2,
    const Py_ssize_t h2,
    const unsigned char bytesize,
    bint has_alpha=*
)


cdef unsigned char[::1] resize1d_c(
    const unsigned char[::1] src_array,
    const Py_ssize_t w,
    const Py_ssize_t h,
    const Py_ssize_t w2,
    const Py_ssize_t h2,
    const unsigned char bytesize,
    bint has_alpha=*
)

cpdef unsigned char[:, :, :] compose_rgba(
    object rgb,
    object alpha,
    bint transpose=*
)

cdef unsigned char[:, :, :] compose_rgba_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const unsigned char[:, :, :] rgb_array,
    const unsigned char[:, :] alpha_array,
    unsigned char [:, :, ::1] rgba_array,
    bint transpose=*
)nogil



cpdef alpha_to_surface(
    object alpha,
    object tmp_array=*,
    bint invert=*
)

cdef unsigned int index3d_to_1d(
    const Py_ssize_t x,
    const Py_ssize_t y,
    const Py_ssize_t z,
    const Py_ssize_t width,
    const unsigned char bytesize
)nogil


cdef void index1d_to_3d(
        const unsigned int index,
        const unsigned int width,
        const unsigned short int bytesize,
        int *px,
        int *py,
        int *pz
) nogil


#
# cdef unsigned int vmap_buffer_c(
#     const unsigned int index,
#     const unsigned int width,
#     const unsigned int height,
#     const unsigned short int depth
# )nogil



cpdef np.ndarray[np.uint8_t, ndim=1] bufferize(
    object rgb_array,
    object buffer= *
)

# New version 1.0.11
cdef unsigned char[::1] bufferize_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const Py_ssize_t bytesize,
    const unsigned char[:, :, ::1] rgb_array,
    unsigned char [::1] tmp_array
)nogil


# New version 1.0.11
cpdef unsigned char [:, :, :] unbufferize(
    const unsigned char[::1] c_buffer,
    const Py_ssize_t width,
    const Py_ssize_t height,
    const Py_ssize_t bytesize
)



# New version 1.0.11
cpdef void transpose_image_buffer(
    const Py_ssize_t width,
    const Py_ssize_t height,
    unsigned short bytesize,
    const unsigned char [::1] c_buffer,
    unsigned char [::1] t_buffer)

# New version 1.0.11
cdef void transpose_image_buffer_c(
    const Py_ssize_t width,
    const Py_ssize_t height,
    unsigned short bytesize,
    const unsigned char[::1] src_buffer,
    unsigned char[::1] dst_buffer
    ) nogil




# New version 1.0.11
cpdef np.ndarray[np.uint8_t, ndim=1] transpose_bgra_buffer(
    const Py_ssize_t width,
    const Py_ssize_t height,
    const unsigned char[::1] src_buffer,
    unsigned char[::1] dst_buffer,
)

cdef inline void transpose_bgra_buffer_c(
    const Py_ssize_t width,
    const Py_ssize_t height,
    const unsigned char[::1] src_buffer,
    unsigned char[::1] dst_buffer
)nogil

cpdef void binary_mask(
    unsigned char [:, :] mask_alpha
)nogil


cpdef object channels_to_surface32(
    const unsigned char[:, :] red_channel,
    const unsigned char[:, :] green_channel,
    const unsigned char[:, :] blue_channel,
    const unsigned char[:, :] alpha_channel,
    object output_rgba_buffer=*
)

cdef void channels_to_surface32_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const unsigned char[:, :] red_channel,
    const unsigned char[:, :] green_channel,
    const unsigned char[:, :] blue_channel,
    const unsigned char[:, :] alpha_channel,
    unsigned char[:, :, ::1] dst_buffer
)nogil


cpdef object channels_to_surface24(
    const unsigned char[:, :] red_channel,
    const unsigned char[:, :] green_channel,
    const unsigned char[:, :] blue_channel,
    object output_rgb_buffer=*
)

cdef inline void channels_to_surface24_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const unsigned char[:, :] red_channel,
    const unsigned char[:, :] green_channel,
    const unsigned char[:, :] blue_channel,
    unsigned char[:, :, ::1] dst_buffer
)nogil



cpdef object compare_png32bit(
    object surface1,
    object surface2,
    unsigned char threshold = *
)


cpdef np.ndarray[np.uint8_t, ndim=3] unmapping_array(
    const unsigned long [:, :] mapped_array,
    tmp_array = *,
    bint has_alpha = *
)

cdef inline void unmapping_array_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const unsigned long [:, :] mapped_array,
    unsigned char [:, :, ::1] unmapped_array,
    const bint has_alpha
)nogil


cpdef np.ndarray[np.uint32_t, ndim=2] mapping_array(
    const unsigned char [:, :, :] unmapped_array,
    tmp_array = *,
    bint has_alpha = *
)

cdef inline void mapping_array_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const unsigned char [:, :, :] unmapped_array,
    unsigned long [:, ::1] mapped_array,
    const bint has_alpha
)nogil



cpdef void blend_pixel_mapped_arrays(
    unsigned int [:, :] target_pixels,
    const unsigned int [:, :] blend_pixels,
    unsigned char special_flags = *)

cdef void blend_pixel_mapped_arrays_c(
    unsigned int [:, :] target_pixels,
    const unsigned int [:, :] blend_pixels,
    unsigned char special_flags = *
    )nogil


cpdef tuple get_rgb_channel_means(
    object array3d
)

cdef tuple get_rgb_channel_means_c(
    object array3d
)

cpdef im_stats_with_alpha analyze_image_channels (
    object image_array
)


