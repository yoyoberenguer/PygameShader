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



cpdef unsigned char [:, :, ::1] get_sprite(
    const unsigned char [:, :, ::1] src_array,
    const unsigned int start_x,
    const unsigned int start_y,
    unsigned char [:, :, ::1] dst_array,
    const unsigned char bytesize
)



cdef inline void get_sprite_c(
    const unsigned char [:, :, ::1] src_array,
    const unsigned int start_x,
    const unsigned int start_y,
    const unsigned int block_width,
    const unsigned int block_height,
    unsigned char [:, :, ::1] block,
    const unsigned char bytesize
) nogil



cpdef tuple burst_surface(
    object surface_,
    tuple block_size_,
    bint force_convert = *,
    bint has_alpha = *,
    bint verbose = *
)

cdef bint is_power_of_two(
    const unsigned int n
) nogil



cpdef void burst_effect(
    object image_,
    list vertex_array_,
    const unsigned int block_size_,
    unsigned int x_ = *,
    unsigned int y_ = *,
    int max_angle_ = *,
    bint force_convert = *,
    bint has_alpha = *,
    bint verbose = *
)


cdef void burst_effect_c(
    image_,
    list vertex_array_,
    const unsigned int block_size_,
    const unsigned int x_,
    const unsigned int y_,
    const int max_angle_,
    const bint force_convert,
    const bint has_alpha,
    const bint verbose
)


cpdef void rebuild_from_frame(
    object screen_,
    const unsigned int current_frame_,
    const unsigned int start_frame_,
    list sprite_array_,
    unsigned char blend_ = *
)

cdef void rebuild_from_frame_c(
    object screen_,
    const unsigned int current_frame_,
    const unsigned int start_frame_,
    list sprite_array_,
    unsigned char blend_ = *
)










# cdef void display_burst_c(object screen_, list vertex_array_, unsigned char blend_=*)
#

#
# cdef void burst_into_memory_c(
#         unsigned int n_,
#         object sg_,
#         object screenrect,
#         bint warn_ = *,
#         bint auto_n_ = *
# )
#
# cdef void rebuild_from_memory_c(object screen_, list vertex_array_, unsigned char blend_=*)
#
# """
# << ---------------------------------- EXPERIMENTAL ------------------------------------------ >>
# Using pygame _sdl library
# """
#

cpdef void burst_image_sdl(
    object render_,
    object image_,
    object group_,
    const unsigned int block_size_,
    const ssize_t x_,
    const ssize_t y_,
    int max_angle_ = *
)


cdef void burst_image_sdl_c(
    object render_,
    object image_,
    object group_,
    const unsigned int block_size_,
    const ssize_t x_,
    const ssize_t y_,
    int max_angle_=*
)


cpdef void rebuild_burst_sdl2(
    object render_,
    object screenrect_,
    const ssize_t current_frame_,
    const ssize_t start_frame,
    object group_,
    unsigned char blend_ = *
)

cdef void rebuild_burst_sdl2_c(
    object render_,
    object screenrect_,
    const ssize_t current_frame_,
    const ssize_t start_frame,
    object group_,
    unsigned char blend_ = *
)

#
#
# cdef void db_experimental_c(
#         object screenrect_,
#         object render_,
#         object group_,
#         bint clean_ = *,
#         unsigned char blend_=*)
#
#

#
# cdef void rfm_experimental_c(
#         object screenrect_,
#         object render_,
#         object group_,
#         unsigned char blend_=*
# )
#
# cpdef void build_surface_inplace(
#         object surface_,
#         object group_,
#         unsigned int block_width,
#         unsigned int block_height
# )
#
#
# cpdef void build_surface_inplace_fast(
#         object surface_,
#         object group_,
#         unsigned int block_width,
#         unsigned int block_height
# )