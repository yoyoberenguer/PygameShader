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
cimport numpy as np
np.import_array()

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ImportWarning)

cpdef void blit_s(destination, image, tuple position=*)

# EQU TO BLEND_RGB_ADD
cpdef void blend_add_surface(image1, image2)
cdef void blend_add_surface_c(image1, image2)


cpdef void blend_add_array(
    unsigned char[:, :, :] dst_array,
    const unsigned char[:, :, :] src_array
)
cdef void blend_add_array_c(
    unsigned char [:, :, :] dst_array,
    const unsigned char [:, :, :] src_array,
    const Py_ssize_t w,
    const Py_ssize_t h
)nogil


cpdef void blend_add_bgra_inplace(
    unsigned char [::1] bgra_array1,
    const unsigned char [::1] bgra_array2,
    bint format_32 = *
    )
cdef void blend_add_bgra_inplace_c(
    unsigned char [::1] bgra_array1,
    const unsigned char [::1] bgra_array2,
    bint format_32 = *
    )



# BLEND_RGB_ADD FOR ALPHA (INPLACE)
cpdef void blend_add_alpha(
    unsigned char [:, :] alpha_array1,
    const unsigned char [:, :] alpha_array2
    )
cdef void blend_add_alpha_c(
    unsigned char [:, :] alpha_array1,
    const unsigned char [:, :] alpha_array2
    )



# EQU BLEND_RGB_SUB
cpdef void blend_sub_surface(image1, image2)
cpdef void blend_sub_array(
    const Py_ssize_t w,
    const Py_ssize_t h,
    unsigned char [:, :, :] rgb_array1,
    const unsigned char [:, :, :] rgb_array2
    )
cdef void blend_sub_array_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    unsigned char [:, :, :] rgb_array1,
    const unsigned char [:, :, :] rgb_array2
    )

cpdef void blend_sub_bgra_inplace(
    unsigned char [::1] bgra_array1,
    const unsigned char [::1] bgra_array2,
    bint format_32 = *
    )
cdef void blend_sub_bgra_inplace_c(
    unsigned char [::1] bgra_array1,
    const unsigned char [::1] bgra_array2,
    bint format_32 = *
    )



# BLEND_RGB_MIN
cpdef void blend_min_surface(image1, image2)
cpdef void blend_min_array(
    const Py_ssize_t w,
    const Py_ssize_t h,
    unsigned char [:, :, :] rgb_array1,
    const unsigned char [:, :, :] rgb_array2
    )
cdef void blend_min_array_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    unsigned char [:, :, :] rgb_array1,
    const unsigned char [:, :, :] rgb_array2
    )


cpdef void blend_min_bgra_inplace(
    unsigned char [::1] bgra_array1,
    const unsigned char [::1] bgra_array2,
    bint format_32 = *
    )
cdef void blend_min_bgra_inplace_c(
    unsigned char [::1] bgra_array1,
    const unsigned char [::1] bgra_array2,
    bint format_32 = *
    )




# BLEND_RGB_MAX
cpdef void blend_max_surface(image1, image2)
cpdef void blend_max_array(
    const Py_ssize_t w,
    const Py_ssize_t h,
    unsigned char [:, :, :] rgb_array1,
    const unsigned char [:, :, :] rgb_array2
    )
cdef void blend_max_array_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    unsigned char [:, :, :] rgb_array1,
    const unsigned char [:, :, :] rgb_array2
    )
cpdef void blend_max_bgra_inplace(
    unsigned char [::1] bgra_array1,
    const unsigned char [::1] bgra_array2,
    bint format_32 = *
)
cdef void blend_max_bgra_inplace_c(
    unsigned char [::1] bgra_array1,
    const unsigned char [::1] bgra_array2,
    bint format_32 = *
    )


cpdef void blend_max_alpha(
    unsigned char [:, :] alpha1_array,
    unsigned char [:, :] alpha2_array
    )

cdef void blend_max_alpha_c(
    unsigned char [:, :] alpha1_array,
    unsigned char [:, :] alpha2_array
    )


cpdef void blend_min_alpha(
    unsigned char [:, :] alpha1_array,
    unsigned char [:, :] alpha2_array
    )

cdef void blend_min_alpha_c(
    unsigned char [:, :] alpha1_array,
    unsigned char [:, :] alpha2_array
    )