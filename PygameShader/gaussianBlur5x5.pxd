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

cimport numpy as np
np.import_array()

cdef extern from 'Include/Shaderlib.c':
    cdef struct xyz:
        int x;
        int y;
        int z;

cpdef void blur(
    object surface_,
    unsigned char npass=*
)

cpdef void blur3d(
    unsigned char [:, :, :] rgb_array,
    unsigned char npass=*
)

# New version 1.0.11
cpdef void blur1d(
    unsigned char [::1] bgr_array,
    const unsigned int width,
    const unsigned int height,
    unsigned int npass=*,
    bint format_32=*
)
# New version 1.0.11
cpdef unsigned char [::1] blur1d_cp(
        const unsigned char [::1] bgr_array,
        const unsigned int width,
        const unsigned int height,
        unsigned int npass=*,
        bint format_32=*)


# New version 1.0.11
cdef void blur4bloom_c(
    object surface_,
    unsigned char npass=*,
    object tmp_array=*
)
# New version 1.0.11

cdef void blur3d_c(
    unsigned char [:, :, :] rgb_array,
    unsigned char npass=*
)nogil

cdef void blur1d_c(
        unsigned char [::1] bgr_array,
        unsigned char [::1] temp,
        const unsigned int width,
        const unsigned int height,
        int npass=*,
        bint format_32=*
)nogil


# New version 1.0.11
cdef unsigned char [::1] blur1d_cp_c(
        const unsigned char [::1] bgr_array,
        const unsigned int width,
        const unsigned int height,
        unsigned int npass=*,
        bint format_32=*)
# New version 1.0.11


cpdef blur3d_cp(unsigned char [:, :, :]rgb_array)
cdef unsigned char [:, :, :] blur3d_cp_c(unsigned char [:, :, :] rgb_array)

# Gauss filtering for Canny
cpdef object gaussian_blur24(surface_, unsigned int n = *)
cpdef object gaussian_blur32(surface_, unsigned int n = *)

cpdef object canny3d(unsigned char [:, :, :] rgb_array,
              unsigned char threshold = *,
              unsigned char low = *,
              unsigned char high = *
              )
cdef object canny3d_c(unsigned char [:, :, :] rgb_array,
               unsigned char threshold = *,
               unsigned char low = *,
               unsigned char high = *
               )

cpdef canny1d(
        unsigned char [::1] bgr_array,
        unsigned int width,
        unsigned int height,
        bint format_32=*,
        unsigned char threshold = *
)

cdef canny1d_c(
        unsigned char [::1] bgr_array,
        unsigned int width,
        unsigned int height,
        bint format_32=*,
        unsigned char threshold = *
)