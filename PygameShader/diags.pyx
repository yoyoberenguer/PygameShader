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

 Copyright (C) 2007 Free Software Foundation, Inc. <https://fsf.org>
 Everyone is permitted to copy and distribute verbatim copies
 of this license document, but changing it is not allowed.

Copyright Yoann Berenguer
"""

import numpy

from libc.stdint cimport uintptr_t, uint32_t
from libc.stdio cimport printf
from libc.stddef cimport size_t
import cython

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
cpdef inline void diagnostics3d(
    const unsigned char[:, :, :] view3d,
    bint show=True,
    bint analyze_colors=False
):
    """
    Diagnose the memory layout and color characteristics of a 3D uint8
    NumPy/Cython memoryview.

    The diagnostic analyses:

    - Array dimensions
    - Number of elements
    - Logical memory size
    - Raw data address
    - Minimum and maximum physical addresses
    - Inclusive maximum byte address
    - Exclusive end address
    - Address span
    - Address-space overhead
    - Address-space efficiency
    - Strides
    - Stride direction
    - Zero/negative strides
    - C/F contiguity
    - RGB/RGBA layout
    - Expected C-contiguous strides
    - Fastest/middle/slowest axes
    - Recommended traversal order
    - Traversal analysis
    - Cache friendliness
    - Possible memory aliasing
    - Memory alignment
    - SIMD suitability
    - AVX2 suitability
    - Address verification
    - NumPy flags
    - Exact number of unique RGB colors
    - Exact number of unique RGBA colors
    - Color diversity

    Parameters
    ----------
    view3d : const unsigned char[:, :, :]
        Three-dimensional uint8 memoryview.

        Typical image layouts:

            RGB  : (height, width, 3)
            RGBA : (height, width, 4)

    show : bint, default=False
        Print the diagnostic report.

    analyze_colors : bint, default=False
        Calculate the exact number of unique RGB/RGBA colors.

        This is intentionally separate from `show` because unique-color
        analysis is considerably more expensive than stride analysis.

    Returns
    -------
    bint
        True if the array is C-contiguous, otherwise False.

    Notes
    -----
    `logical_bytes` is:

        height * width * channels * itemsize

    `address_span` is:

        maximum_physical_address -
        minimum_physical_address + 1

    For a normal C-contiguous image:

        logical_bytes == address_span

    For a strided view, address_span can be larger because of gaps.

    `address_span` is NOT the size of the underlying NumPy allocation.

    For broadcasted/overlapping arrays, address_span is also not the
    number of unique physical bytes touched.

    Unique colors are represented internally as packed uint32 values:

        RGB:

            0x00BBGGRR

        RGBA:

            0xAABBGGRR
    """

    cdef:
        Py_ssize_t height = view3d.shape[0]
        Py_ssize_t width = view3d.shape[1]
        Py_ssize_t channels = view3d.shape[2]

        Py_ssize_t stride_y = view3d.strides[0]
        Py_ssize_t stride_x = view3d.strides[1]
        Py_ssize_t stride_z = view3d.strides[2]

        Py_ssize_t expected_y
        Py_ssize_t expected_x
        Py_ssize_t expected_z

        Py_ssize_t offset_y
        Py_ssize_t offset_x
        Py_ssize_t offset_z

        Py_ssize_t min_offset = 0
        Py_ssize_t max_offset = 0

        # --------------------------------------------------------
        # Traversal analysis
        # --------------------------------------------------------

        Py_ssize_t fastest_axis = 0
        Py_ssize_t middle_axis = 0
        Py_ssize_t slowest_axis = 0

        Py_ssize_t fastest_stride = 0
        Py_ssize_t middle_stride = 0
        Py_ssize_t slowest_stride = 0

        Py_ssize_t abs_y
        Py_ssize_t abs_x
        Py_ssize_t abs_z

        Py_ssize_t remaining_axis = 0

        # --------------------------------------------------------
        # Address verification
        # --------------------------------------------------------

        uintptr_t expected_address = 0
        uintptr_t actual_address = 0

        const unsigned char* start_ptr = NULL
        const unsigned char* last_ptr = NULL

        uintptr_t base_address = 0
        uintptr_t min_address = 0
        uintptr_t max_address = 0
        uintptr_t exclusive_end_address = 0

        size_t element_count = 0
        size_t logical_bytes = 0
        size_t address_span = 0
        size_t address_overhead = 0

        size_t alignment16 = 0
        size_t alignment32 = 0
        size_t alignment64 = 0

        double address_efficiency = 0.0

        bint is_c_contiguous = False
        bint is_f_contiguous = False

        bint negative_stride = False
        bint zero_stride = False
        bint possible_aliasing = False

        bint rgb_layout = False
        bint rgba_layout = False

        bint channel_contiguous = False
        bint pixel_contiguous = False
        bint row_contiguous = False

        bint unit_inner_stride = False
        bint simd_suitable = False
        bint avx2_suitable = False

        bint aligned_16 = False
        bint aligned_32 = False
        bint aligned_64 = False

        bint stride_match = False
        bint address_verification_ok = True

        # --------------------------------------------------------
        # Traversal / cache analysis
        # --------------------------------------------------------

        bint cache_friendly = False

        # --------------------------------------------------------
        # Color analysis
        # --------------------------------------------------------

        size_t total_pixels = 0

        size_t unique_rgb_colors = 0
        size_t unique_rgba_colors = 0

        size_t unique_rgb_capacity = 0
        size_t unique_rgba_capacity = 0

        double rgb_color_diversity = 0.0
        double rgba_color_diversity = 0.0

        uint32_t color_key = 0

        unsigned char r
        unsigned char g
        unsigned char b
        unsigned char a

        object np_array
        object np_flags

        object rgb_keys
        object rgba_keys

        object rgb_unique
        object rgba_unique

    # ============================================================
    # BASIC DIMENSIONS
    # ============================================================

    if height < 0 or width < 0 or channels < 0:
        raise ValueError(
            "Array dimensions cannot be negative."
        )

    element_count = <size_t>height * <size_t>width * <size_t>channels
    logical_bytes = element_count * sizeof(unsigned char)
    total_pixels = <size_t>height * <size_t>width


    # ============================================================
    # EXPECTED C-CONTIGUOUS STRIDES
    # ============================================================

    expected_z = 1
    expected_x = channels
    expected_y = width * channels

    stride_match = stride_y == expected_y and stride_x == expected_x and stride_z == expected_z

    # ============================================================
    # CONTIGUITY
    # ============================================================

    is_c_contiguous = stride_z == 1 and stride_x == channels and stride_y == width * channels
    is_f_contiguous = stride_y == 1 and stride_x == height and stride_z == height * width

    # ============================================================
    # STRIDE CHARACTERISTICS
    # ============================================================

    negative_stride = stride_y < 0 or stride_x < 0 or stride_z < 0
    zero_stride = stride_y == 0 or stride_x == 0 or stride_z == 0

    # Zero stride means multiple logical indices can point to the
    # same physical memory.
    possible_aliasing = zero_stride

    # ============================================================
    # IMAGE LAYOUT
    # ============================================================

    rgb_layout = channels == 3
    rgba_layout = channels == 4

    channel_contiguous = stride_z == 1

    pixel_contiguous = stride_z == 1 and stride_x == channels
    row_contiguous = stride_z == 1 and stride_x == channels and stride_y == width * channels

    # ============================================================
    # MEMORY ADDRESS ANALYSIS
    # ============================================================

    if (
        height > 0 and
        width > 0 and
        channels > 0
    ):

        start_ptr = &view3d[0, 0, 0]

        base_address = <uintptr_t>start_ptr

        offset_y = (height - 1) * stride_y
        offset_x = (width - 1) * stride_x
        offset_z = (channels - 1) * stride_z
        # --------------------------------------------------------
        # Minimum offset
        # --------------------------------------------------------

        if offset_y < 0:
            min_offset += offset_y

        if offset_x < 0:
            min_offset += offset_x

        if offset_z < 0:
            min_offset += offset_z

        # --------------------------------------------------------
        # Maximum offset
        # --------------------------------------------------------

        if offset_y > 0:
            max_offset += offset_y

        if offset_x > 0:
            max_offset += offset_x

        if offset_z > 0:
            max_offset += offset_z

        # --------------------------------------------------------
        # Minimum physical address
        # --------------------------------------------------------

        if min_offset < 0:
            min_address = base_address - <uintptr_t>(-min_offset)
        else:
            min_address = base_address + <uintptr_t>min_offset

        # --------------------------------------------------------
        # Maximum physical byte address
        # --------------------------------------------------------

        if max_offset < 0:
            max_address = base_address - <uintptr_t>(-max_offset) + sizeof(unsigned char) - 1
        else:
            max_address = base_address + <uintptr_t>max_offset + sizeof(unsigned char) - 1

        address_span = <size_t>(max_address - min_address) + 1

        # One-past-last-byte address.
        exclusive_end_address = max_address + 1

        # --------------------------------------------------------
        # Address-space overhead
        # --------------------------------------------------------

        if address_span >= logical_bytes:
            address_overhead = address_span - logical_bytes
        else:
            # This normally indicates overlapping/broadcasted
            # logical elements.
            address_overhead = 0
            possible_aliasing = True

        if address_span > 0:
            address_efficiency = <double>logical_bytes / <double>address_span * 100.0

        last_ptr = &view3d[
            height - 1,
            width - 1,
            channels - 1
        ]

    # ============================================================
    # ALIGNMENT
    # ============================================================

    if base_address != 0:
        alignment16 = <size_t>(base_address & 15)
        alignment32 = <size_t>(base_address & 31)
        alignment64 = <size_t>(base_address & 63)
        aligned_16 = alignment16 == 0
        aligned_32 = alignment32 == 0
        aligned_64 = alignment64 == 0

    # ============================================================
    # ABSOLUTE STRIDES
    # ============================================================

    if stride_y < 0:
        abs_y = -stride_y
    else:
        abs_y = stride_y

    if stride_x < 0:
        abs_x = -stride_x
    else:
        abs_x = stride_x

    if stride_z < 0:
        abs_z = -stride_z
    else:
        abs_z = stride_z

    # ============================================================
    # FASTEST / MIDDLE / SLOWEST AXIS
    # ============================================================
    #
    # The smallest absolute byte stride is the fastest axis.
    #
    # The largest absolute byte stride is the slowest axis.
    #
    # The remaining axis is the middle axis.
    #
    # This directly determines the most cache-friendly traversal:
    #
    #     OUTER  -> SLOWEST
    #     MIDDLE -> MIDDLE
    #     INNER  -> FASTEST
    #
    # Example:
    #
    #     strides = (7680, 4, 1)
    #
    #     Y = 7680 B
    #     X = 4 B
    #     C = 1 B
    #
    #     OUTER  = Y
    #     MIDDLE = X
    #     INNER  = C
    #
    # ============================================================

    fastest_axis = 0
    fastest_stride = abs_y

    if abs_x < fastest_stride:

        fastest_axis = 1
        fastest_stride = abs_x

    if abs_z < fastest_stride:

        fastest_axis = 2
        fastest_stride = abs_z

    slowest_axis = 0
    slowest_stride = abs_y

    if abs_x > slowest_stride:

        slowest_axis = 1
        slowest_stride = abs_x

    if abs_z > slowest_stride:

        slowest_axis = 2
        slowest_stride = abs_z

    # ------------------------------------------------------------
    # Determine the remaining / middle axis.
    # ------------------------------------------------------------

    middle_axis = 0

    if fastest_axis != 0 and slowest_axis != 0:
        middle_axis = 0
    elif fastest_axis != 1 and slowest_axis != 1:
        middle_axis = 1
    else:
        middle_axis = 2

    if middle_axis == 0:
        middle_stride = abs_y
    elif middle_axis == 1:
        middle_stride = abs_x
    else:
        middle_stride = abs_z

    # ============================================================
    # SIMD / AVX2 ANALYSIS
    # ============================================================

    unit_inner_stride = fastest_stride == 1
    simd_suitable = unit_inner_stride and not possible_aliasing
    avx2_suitable = unit_inner_stride and not negative_stride and not possible_aliasing

    # ============================================================
    # CACHE FRIENDLINESS
    # ============================================================
    #
    # A traversal is considered cache-friendly when:
    #
    #   1. The innermost axis has unit byte stride.
    #   2. There are no zero strides.
    #   3. There are no negative strides.
    #   4. There is no known aliasing.
    #
    # For uint8 arrays, a unit stride means each successive inner
    # iteration accesses the next physical byte.
    #
    # ============================================================

    cache_friendly = (
        fastest_stride == 1 and
        not negative_stride and
        not zero_stride and
        not possible_aliasing
    )

    # ============================================================
    # EXACT UNIQUE COLOR ANALYSIS
    # ============================================================

    cdef size_t color_index = 0
    cdef Py_ssize_t y
    cdef Py_ssize_t x

    if analyze_colors and height > 0 and width > 0 and (channels == 3 or channels == 4):

        try:

            np_array = numpy.asarray(view3d)

            # ----------------------------------------------------
            # RGB
            # ----------------------------------------------------

            rgb_keys = numpy.empty(
                total_pixels,
                dtype=numpy.uint32
            )

            for y in range(height):

                for x in range(width):

                    r = view3d[y, x, 0]
                    g = view3d[y, x, 1]
                    b = view3d[y, x, 2]

                    color_key = <uint32_t>r | (<uint32_t>g << 8) | (<uint32_t>b << 16)

                    rgb_keys[color_index] = color_key

                    color_index += 1

            rgb_unique = numpy.unique(rgb_keys)

            unique_rgb_colors = (<size_t>rgb_unique.shape[0])

            if total_pixels > 0:

                rgb_color_diversity = <double>unique_rgb_colors / <double>total_pixels * 100.0

            # ----------------------------------------------------
            # RGBA
            # ----------------------------------------------------

            if channels == 4:

                rgba_keys = numpy.empty(total_pixels, dtype=numpy.uint32)

                color_index = 0

                for y in range(height):

                    for x in range(width):

                        r = view3d[y, x, 0]
                        g = view3d[y, x, 1]
                        b = view3d[y, x, 2]
                        a = view3d[y, x, 3]

                        color_key = <uint32_t>r | (<uint32_t>g << 8) | (<uint32_t>b << 16) | (<uint32_t>a << 24)

                        rgba_keys[color_index] = color_key

                        color_index += 1

                rgba_unique = numpy.unique(rgba_keys)

                unique_rgba_colors = (<size_t>rgba_unique.shape[0])

                if total_pixels > 0:

                    rgba_color_diversity = <double>unique_rgba_colors / <double>total_pixels * 100.0

        except Exception:

            if show:
                printf(b"\nUnique color analysis failed.\n")

    # ============================================================
    # ADDRESS VERIFICATION
    # ============================================================

    if height > 0 and width > 0 and channels > 0:
        # --------------------------------------------------------
        # [0,0,0]
        # --------------------------------------------------------
        if <uintptr_t>&view3d[0, 0, 0] != base_address:
            address_verification_ok = False
        # --------------------------------------------------------
        # Last channel
        # --------------------------------------------------------
        if channels > 1:
            if stride_z >= 0:
                expected_address = base_address + <uintptr_t>((channels - 1) * stride_z)
            else:
                expected_address = base_address - <uintptr_t>(-((channels - 1) * stride_z))
            actual_address = <uintptr_t>&view3d[0, 0, channels - 1]
            if actual_address != expected_address:
                address_verification_ok = False

        # --------------------------------------------------------
        # Last pixel
        # --------------------------------------------------------

        if width > 1:
            if stride_x >= 0:
                expected_address = base_address + <uintptr_t>((width - 1) * stride_x)
            else:
                expected_address = base_address - <uintptr_t>(-((width - 1) * stride_x))
            actual_address = <uintptr_t>&view3d[0, width - 1, 0]
            if actual_address != expected_address:
                address_verification_ok = False

        # --------------------------------------------------------
        # Last row
        # --------------------------------------------------------

        if height > 1:
            if stride_y >= 0:
                expected_address = base_address + <uintptr_t>((height - 1) * stride_y)
            else:
                expected_address = base_address - <uintptr_t>(-((height - 1) * stride_y))
            actual_address = <uintptr_t>&view3d[height - 1, 0, 0]
            if actual_address != expected_address:
                address_verification_ok = False
    # ============================================================
    # DISPLAY
    # ============================================================

    if show:
        printf(b"\033[1;36m"
               b"============================================================\n"
               b"                 ARRAY MEMORY DIAGNOSTIC\n"
               b"============================================================\n"
               b"\033[0m")

        # --------------------------------------------------------
        # BASIC
        # --------------------------------------------------------

        printf(b"\033[1;33m"
               b"\n[BASIC INFORMATION]\n"
               b"\033[0m")

        printf(b"Shape                 : (%zd, %zd, %zd)\n",
               height,
               width,
               channels)

        printf(b"Dtype                 : uint8\n")
        printf(
            b"Item size             : %zu byte\n",
            sizeof(unsigned char)
        )

        printf(b"\033[1;33mArray dimensions:\033[0m\n")

        printf(b"shape                 : (%zd, %zd, %zd)\n",
               height, width, channels)

        printf(b"array order           : (height, width, channels)\n")

        printf(b"rows / columns        : (%zd, %zd)\n",
               height, width)

        printf(b"columns / rows        : (%zd, %zd)\n",
               width, height)

        printf(b"image order           : (rows, columns, channels)\n")

        printf(b"pixels                : %zd\n", element_count)


        printf(b"Logical data          : %zu bytes\n", logical_bytes)
        printf(b"Logical data          : %.3f KiB\n", <double>logical_bytes / 1024.0)
        printf(b"Logical data          : %.6f MiB\n", <double>logical_bytes / (1024.0 * 1024.0))
        # --------------------------------------------------------
        # STRIDES
        # --------------------------------------------------------

        printf(b"\033[1;33m"
               b"\n[STRIDES]\n"
               b"\033[0m")

        printf(b"stride[0]             : %zd bytes\n", stride_y)
        printf(b"stride[1]             : %zd bytes\n", stride_x)
        printf(b"stride[2]             : %zd bytes\n", stride_z)
        printf(b"\nExpected C strides   : (%zd, %zd, %zd)\n",
               expected_y,
               expected_x,
               expected_z)
        printf(b"Actual strides        : (%zd, %zd, %zd)\n",
               stride_y,
               stride_x,
               stride_z)
        printf(b"Stride match          : %s\n", b"YES" if stride_match else b"NO")

        # --------------------------------------------------------
        # MEMORY ADDRESSES
        # --------------------------------------------------------

        printf(b"\033[1;33m"
               b"\n[MEMORY ADDRESSES]\n"
               b"\033[0m")

        if base_address != 0:
            printf(b"Base / [0,0,0]       : 0x%016zx\n", <size_t>base_address)
            printf(b"Minimum address       : 0x%016zx\n", <size_t>min_address)
            printf(b"Maximum byte address  : 0x%016zx\n", <size_t>max_address)
            printf(b"Exclusive end         : 0x%016zx\n", <size_t>exclusive_end_address)
            printf(b"Address span          : %zu bytes\n", address_span)
            printf(b"Address span          : %.3f KiB\n", <double>address_span / 1024.0)
            printf(b"Address span          : %.6f MiB\n", <double>address_span / (1024.0 * 1024.0))
            printf(b"Address overhead      : %zu bytes\n", address_overhead)
            printf(b"Address efficiency    : %.4f %%\n", address_efficiency)
            printf(b"\nAddress equation:\n"
                   b"exclusive_end - minimum_address = %zu bytes\n",
                   <size_t>(exclusive_end_address - min_address))
        else:
            printf(b"Array is empty; no data address.\n")

        # --------------------------------------------------------
        # STRIDE DIRECTION
        # --------------------------------------------------------

        printf(b"\033[1;33m"
               b"\n[STRIDE DIRECTION]\n"
               b"\033[0m")

        printf(b"Negative stride      : %s\n", b"YES" if negative_stride else b"NO")
        printf(b"Zero stride          : %s\n", b"YES" if zero_stride else b"NO")
        printf(b"Possible aliasing    : %s\n", b"YES" if possible_aliasing else b"NO")

        printf(b"Axis 0 direction     : %s\n",
               b"reverse" if stride_y < 0 else b"zero" if stride_y == 0 else b"forward")

        printf(b"Axis 1 direction     : %s\n",
               b"reverse" if stride_x < 0 else b"zero" if stride_x == 0 else b"forward")

        printf(b"Axis 2 direction     : %s\n",
               b"reverse" if stride_z < 0 else b"zero" if stride_z == 0 else b"forward")

        # --------------------------------------------------------
        # IMAGE
        # --------------------------------------------------------

        printf(b"\033[1;33m"
               b"\n[IMAGE LAYOUT]\n"
               b"\033[0m")

        if rgb_layout:
            printf(b"Pixel format         : RGB\n")
            printf(b"Bytes per pixel      : 3\n")
        elif rgba_layout:
            printf(b"Pixel format         : RGBA\n")
            printf(b"Bytes per pixel      : 4\n")
        else:
            printf(b"Pixel format         : %zd channels\n", channels)

        printf(b"Channel contiguous   : %s\n", b"YES" if channel_contiguous else b"NO")
        printf(b"Pixel contiguous     : %s\n", b"YES" if pixel_contiguous else b"NO")
        printf(b"Row contiguous       : %s\n", b"YES" if row_contiguous else b"NO")
        # --------------------------------------------------------
        # COLOR ANALYSIS
        # --------------------------------------------------------

        if analyze_colors:
            printf(b"\033[1;33m"
                   b"\n[COLOR ANALYSIS]\n"
                   b"\033[0m")
            if channels == 3 or channels == 4:
                printf(b"Total pixels         : %zu\n", total_pixels)
                printf(b"Unique RGB colors    : %zu\n", unique_rgb_colors)
                printf(b"RGB color diversity  : %.6f %%\n", rgb_color_diversity)
                if channels == 4:
                    printf(b"Unique RGBA colors   : %zu\n", unique_rgba_colors)
                    printf(b"RGBA color diversity : %.6f %%\n", rgba_color_diversity)
                    if unique_rgba_colors > unique_rgb_colors:
                        printf(b"Alpha color impact   : YES\n")
                    else:
                        printf(b"Alpha color impact   : NO\n")
            else:
                printf(b"Unique colors        : "
                       b"RGB/RGBA image required\n")
        # --------------------------------------------------------
        # CONTIGUITY
        # --------------------------------------------------------

        printf(b"\033[1;33m"
               b"\n[CONTIGUITY]\n"
               b"\033[0m")

        printf(b"C-contiguous         : %s\n", b"YES" if is_c_contiguous else b"NO")
        printf(b"F-contiguous         : %s\n", b"YES" if is_f_contiguous else b"NO")

        # --------------------------------------------------------
        # CACHE
        # --------------------------------------------------------

        printf(b"\033[1;33m"
               b"\n[CACHE / MEMORY ACCESS]\n"
               b"\033[0m")

        printf(b"Fastest axis         : %zd\n", fastest_axis)
        printf(b"Fastest abs stride   : %zd bytes\n", fastest_stride)
        printf(b"Middle axis          : %zd\n", middle_axis)
        printf(b"Middle abs stride    : %zd bytes\n", middle_stride)
        printf(b"Slowest axis         : %zd\n", slowest_axis)
        printf(b"Slowest abs stride   : %zd bytes\n", slowest_stride)
        printf(b"Unit-stride access   : %s\n", b"YES" if unit_inner_stride else b"NO")
        printf(b"Cache-friendly       : %s\n", b"YES" if cache_friendly else b"NO")
        # ========================================================
        # TRAVERSAL ANALYSIS
        # ========================================================

        printf(b"\n"
               b"+------------------------------------------------------\n"
               b"                  TRAVERSAL ANALYSIS                  \n"
               b"+------------------------------------------------------\n")

        printf(b" Shape        : (%zd, %zd, %zd)                       \n",
               height,
               width,
               channels)

        printf(b" Strides      : (%zd, %zd, %zd) bytes                \n",
               stride_y,
               stride_x,
               stride_z)

        printf(b"                                                      \n"
               b" FASTEST AXIS                                         \n")

        if fastest_axis == 0:
            printf(b"   Y (axis 0) : stride = %zd B                      \n",
                   fastest_stride)
        elif fastest_axis == 1:
            printf(b"   X (axis 1) : stride = %zd B                      \n",
                   fastest_stride)
        else:
            printf(b"   C (axis 2) : stride = %zd B                      \n",
                   fastest_stride)

        printf(b"                                                      \n"
               b" RECOMMENDED TRAVERSAL                                \n"
               b"                                                      \n")

        if slowest_axis == 0 and middle_axis == 1 and fastest_axis == 2:
            printf(b"   Y ---------> X ---------> C                       \n")
            printf(b"   |             |             |                     \n")
            printf(b"   |             |             +-- stride = %-5zd B  \n",
                   stride_z)
            printf(b"   |             +---------------- stride = %-5zd B  \n",
                   stride_x)
            printf(b"   +--------------------------- stride = %-5zd B  \n",
                   stride_y)
        else:
            printf(b"   OUTER -----> MIDDLE -----> INNER                  \n")
            printf(b"   axis %zd        axis %zd        axis %zd                    \n",
                   slowest_axis,
                   middle_axis,
                   fastest_axis)
            printf(b"                                                      \n")
            printf(b"   OUTER  axis %zd : stride = %-8zd B                \n",
                   slowest_axis,
                   slowest_stride)
            printf(b"   MIDDLE axis %zd : stride = %-8zd B                \n",
                   middle_axis,
                   middle_stride)
            printf(b"   INNER  axis %zd : stride = %-8zd B                \n",
                   fastest_axis,
                   fastest_stride)

        printf(b"                                                      \n")

        if fastest_axis == 0:
            printf(b"   INNER LOOP  : Y                                    \n")
        elif fastest_axis == 1:
            printf(b"   INNER LOOP  : X                                    \n")
        else:
            printf(b"   INNER LOOP  : C                                    \n")

        if middle_axis == 0:
            printf(b"   MIDDLE LOOP : Y                                    \n")
        elif middle_axis == 1:
            printf(b"   MIDDLE LOOP : X                                    \n")
        else:
            printf(b"   MIDDLE LOOP : C                                    \n")

        if slowest_axis == 0:
            printf(b"   OUTER LOOP  : Y                                    \n")
        elif slowest_axis == 1:
            printf(b"   OUTER LOOP  : X                                    \n")
        else:
            printf(b"   OUTER LOOP  : C                                    \n")

        printf(b"                                                      \n")
        printf(b"   Cache-friendly: %s                                \n",
               b"YES" if cache_friendly else b"NO")

        printf(b"+------------------------------------------------------\n")


        # --------------------------------------------------------
        # ALIGNMENT
        # --------------------------------------------------------

        printf(b"\033[1;33m"
               b"\n[MEMORY ALIGNMENT]\n"
               b"\033[0m")

        if base_address != 0:
            printf(b"16-byte aligned      : %s\n", b"YES" if aligned_16 else b"NO")
            printf(b"32-byte aligned      : %s\n", b"YES" if aligned_32 else b"NO")
            printf(b"64-byte aligned      : %s\n", b"YES" if aligned_64 else b"NO")
            printf(b"Address mod 16       : %zu\n", alignment16)
            printf(b"Address mod 32       : %zu\n", alignment32)
            printf(b"Address mod 64       : %zu\n", alignment64)
        # --------------------------------------------------------
        # SIMD / AVX2
        # --------------------------------------------------------

        printf(b"\033[1;33m"
               b"\n[SIMD / AVX2 ANALYSIS]\n"
               b"\033[0m")

        printf(b"SIMD suitable        : %s\n", b"YES" if simd_suitable else b"NO")
        printf(b"AVX2 suitable        : %s\n", b"YES" if avx2_suitable else b"NO")
        printf(b"Unit inner stride    : %s\n", b"YES" if unit_inner_stride else b"NO")

        if channels == 3:
            printf(b"RGB SIMD note        : "
                   b"3-byte pixels require shuffle/unpack logic\n")
        elif channels == 4:
            printf(b"RGBA SIMD note       : "
                   b"4-byte pixels map naturally to 32-bit lanes\n")

        # --------------------------------------------------------
        # ADDRESS VERIFICATION
        # --------------------------------------------------------

        printf(b"\033[1;33m"
               b"\n[ADDRESS VERIFICATION]\n"
               b"\033[0m")

        printf(b"Stride formula       : %s\n",
               b"VALID" if address_verification_ok else b"FAILED")

        if base_address != 0:
            printf(b"[0,0,0]              : 0x%016zx\n", <size_t>base_address)

            if channels > 1:
                printf(b"[0,0,%zd]             : 0x%016zx\n",
                       channels - 1,
                       <size_t><uintptr_t>&view3d[0, 0, channels - 1])

            if width > 1:
                printf(b"[0,%zd,0]             : 0x%016zx\n",
                       width - 1,
                       <size_t><uintptr_t>&view3d[0, width - 1, 0])

            if height > 1:
                printf(b"[%zd,0,0]             : 0x%016zx\n",
                       height - 1,
                       <size_t><uintptr_t>&view3d[height - 1, 0, 0])

            printf(b"[last,last,last]     : 0x%016zx\n",
                   <size_t><uintptr_t>last_ptr)
        # --------------------------------------------------------
        # NUMPY FLAGS
        # --------------------------------------------------------

        try:
            np_array = numpy.asarray(view3d)
            np_flags = np_array.flags
            printf(b"\033[1;33m"
                   b"\n[NUMPY FLAGS]\n"
                   b"\033[0m")
            printf(b"C_CONTIGUOUS         : %s\n", b"YES" if np_flags.c_contiguous else b"NO")
            printf(b"F_CONTIGUOUS         : %s\n", b"YES" if np_flags.f_contiguous else b"NO")
            printf(b"ALIGNED              : %s\n", b"YES" if np_flags.aligned else b"NO")
            printf(b"WRITEABLE            : %s\n", b"YES" if np_flags.writeable else b"NO")
            printf(b"OWNDATA              : %s\n", b"YES" if np_flags.owndata else b"NO")
        except Exception:
            printf(b"\nNumPy flags          : unavailable\n")
        # --------------------------------------------------------
        # PERFORMANCE VERDICT
        # --------------------------------------------------------

        printf(b"\033[1;33m"
               b"\n[PERFORMANCE VERDICT]\n"
               b"\033[0m")

        if is_c_contiguous:
            printf(b"Layout               : EXCELLENT\n")
            printf(b"Recommendation       : DIRECT PROCESSING\n")
            printf(b"Cache locality       : EXCELLENT\n")
        elif unit_inner_stride and not negative_stride:
            printf(b"Layout               : GOOD STRIDED\n")
            printf(b"Recommendation       : DIRECT PROCESSING\n")
            printf(b"Cache locality       : GOOD\n")
        elif possible_aliasing:
            printf(b"Layout               : ALIASED / BROADCASTED\n")
            printf(b"Recommendation       : USE WITH CAUTION\n")
        elif negative_stride:
            printf(b"Layout               : NEGATIVE STRIDE\n")
            printf(b"Recommendation       : CONSIDER CONTIGUOUS COPY\n")
        else:
            printf(b"Layout               : GENERIC STRIDED\n")
            printf(b"Recommendation       : CONSIDER CONTIGUOUS COPY\n")
        # --------------------------------------------------------
        # FINAL SUMMARY
        # --------------------------------------------------------

        printf(b"\033[1;36m"
               b"\n============================================================\n"
               b"                         SUMMARY\n"
               b"============================================================\n"
               b"\033[0m")

        printf(b"Logical bytes        : %zu\n", logical_bytes)
        printf(b"Address span         : %zu\n", address_span)
        printf(b"Address overhead     : %zu\n", address_overhead)
        printf(b"Address efficiency   : %.4f %%\n", address_efficiency)
        printf(b"C-contiguous         : %s\n", b"YES" if is_c_contiguous else b"NO")
        printf(b"Negative stride      : %s\n", b"YES" if negative_stride else b"NO")
        printf(b"Possible aliasing    : %s\n", b"YES" if possible_aliasing else b"NO")
        printf(b"Fastest axis         : %zd\n", fastest_axis)
        printf(b"Middle axis          : %zd\n", middle_axis)
        printf(b"Slowest axis         : %zd\n", slowest_axis)
        printf(b"Cache-friendly       : %s\n", b"YES" if cache_friendly else b"NO")
        printf(b"SIMD suitable        : %s\n", b"YES" if simd_suitable else b"NO")
        printf(b"AVX2 suitable        : %s\n", b"YES" if avx2_suitable else b"NO")

        if analyze_colors:
            printf(b"Unique RGB colors    : %zu\n", unique_rgb_colors)
            if channels == 4:
                printf(b"Unique RGBA colors   : %zu\n", unique_rgba_colors)

        printf(b"Address verification : %s\n",
               b"OK" if address_verification_ok else b"FAILED")

        printf(b"\033[1;36m"
               b"============================================================\n"
               b"\033[0m\n")

