# cython: binding=False, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True,
# profile=False, initializedcheck=False, exceptval(check=False)
# cython: optimize.use_switch=True
# cython: warn.maybe_uninitialized=False
# cython: warn.unused=False
# cython: warn.unused_result=False
# cython: warn.unused_arg=False
# cython: language_level=3
# cython: write_stub_file=True
# cython: profile=True
# encoding: utf-8

"""
                 GNU GENERAL PUBLIC LICENSE
                       Version 3, 29 June 2007

 Copyright (C) 2007 Free Software Foundation, Inc. <https://fsf.org/>
 Everyone is permitted to copy and distribute verbatim copies
 of this license document, but changing it is not allowed.

Copyright Yoann Berenguer
"""

try:
    cimport cython
    from cython.parallel cimport prange

except ImportError:
    raise ImportError("\n<cython> library is missing on your system."
          "\nTry: \n   C:\\pip install cython on a window command prompt.")


try:
    cimport cython
    from cython.parallel cimport prange
    from cpython cimport PyObject_CallFunctionObjArgs, PyObject, \
        PyList_SetSlice, PyObject_HasAttr, PyObject_IsInstance, \
        PyObject_CallMethod, PyObject_CallObject


except ImportError:
    raise ImportError("\n<cython> library is missing on your system."
          "\nTry: \n   C:\\pip install cython on a window command prompt.")

import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"

try:
    import pygame
    from pygame import Rect
    from pygame.math import Vector2
    from pygame import Rect, BLEND_RGB_ADD, HWACCEL
    from pygame import Surface, SRCALPHA, mask, RLEACCEL
    from pygame.transform import rotate, scale, smoothscale
    from pygame.surfarray import array3d, pixels3d, array_alpha, pixels_alpha, \
        make_surface
    from pygame.image import frombuffer

except ImportError:
    raise ImportError("\n<Pygame> library is missing on your system."
          "\nTry: \n   C:\\pip install pygame on a window command prompt.")


# NUMPY IS REQUIRED
try:
    import numpy
    from numpy import ndarray, zeros, empty, uint8, int32, float64, \
        float32, dstack, full, ones, asarray, ascontiguousarray, full_like,\
        add, putmask, int16, arange, repeat, newaxis
except ImportError:
    raise ImportError("\n<numpy> library is missing on your system."
          "\nTry: \n   C:\\pip install numpy on a window command prompt.")

from PygameShader.shader cimport hsv, rgb, struct_rgb_to_hsv
from PygameShader.misc cimport is_type_memoryview
from PygameShader.misc cimport get_image_format, is_uint8, is_float64, is_int32
from libc.math cimport roundf as round_c, fmodf
from libc.math cimport floorf  as floor_c, sqrtf as sqrt, powf as pow, roundf as round_f
from libc.math cimport fabsf as abs_c
from libc.stdlib cimport malloc, free
from libc.stdio cimport printf
from libc.string cimport memcpy, memset, memcmp


cimport numpy as np
np.import_array()

DEF SCHEDULE = 'static'
from PygameShader.config import OPENMP, THREAD_NUMBER, __VERSION__

cdef int THREADS = 1

if OPENMP:
     THREADS = THREAD_NUMBER

cdef float c_1_255 = <float>1.0/<float>255.0


"""
REF 

http://www.brucelindbloom.com/
http://www.differencebetween.net/technology/difference-between-rgb-and-srgb/
https://en.wikipedia.org/wiki/SRGB#The_reverse_transformation
http://www.brucelindbloom.com/index.html?Eqn_XYZ_to_RGB.html
https://craftofcoding.files.wordpress.com/2018/08/pracn6_whitebal.pdf
https://craftofcoding.files.wordpress.com/2018/08/pracn6_whitebal.pdf
"""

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
@cython.inline
@cython.final
cpdef bint is_contiguous(
    object surface,
    bint show = False
):
    """
    Determine whether a Pygame surface has contiguous pixel memory.

    A surface is considered contiguous when each row of pixels is stored
    without padding. In memory terms, the row pitch (in bytes) must match
    exactly:

        width * bytes_per_pixel

    Parameters
    ----------
    surface : pygame.Surface
        The Pygame surface to check.

    show : bool, optional
        If True, display the surface memory information used by the
        contiguity check. Defaults to False.

    Returns
    -------
    bool
        True if the surface pixel memory is contiguous, False otherwise.

    Raises
    ------
    TypeError
        If `surface` is not a `pygame.Surface`.

    Notes
    -----
    The actual memory-layout check is performed by `is_contiguous_c()`.
    """

    # Validate the input type before passing the surface to the
    # lower-level Cython implementation.
    if not isinstance(surface, pygame.Surface):
        raise TypeError(
            f"Invalid surface type: expected pygame.Surface, "
            f"got {type(surface).__name__}."
        )

    # Perform the actual pixel-memory contiguity check.
    return is_contiguous_c(surface, show)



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
@cython.inline
@cython.final
cdef bint is_contiguous_c(
        object surface,
        bint show=False
):
    """
    Determine whether a surface has contiguous pixel memory.

    A surface is considered contiguous when each row of pixels is stored
    without padding. This is the case when the surface pitch, in bytes,
    matches exactly the number of bytes occupied by one row:

        pitch == width * bytes_per_pixel

    Parameters
    ----------
    surface : pygame.Surface
        The surface to inspect. The object must provide the following
        Pygame surface methods:

            - get_pitch()
            - get_width()
            - get_bytesize()

    show : bool, optional
        If True, print the surface memory layout using C-level `printf`.
        Defaults to False.

    Returns
    -------
    bint
        True if the surface memory is contiguous, False otherwise.

    Notes
    -----
    No type validation is performed by this low-level helper. The caller
    is responsible for providing a valid Pygame surface.

    The pitch may be larger than `width * bytes_per_pixel` when each row
    contains padding bytes. A surface is considered contiguous only when
    this padding is absent.

    C-level `printf` is used for diagnostic output to avoid Python-level
    I/O overhead. However, the calls to `surface.get_*()` are Python
    method calls and therefore require the GIL.
    """

    cdef:
        Py_ssize_t pitch
        Py_ssize_t width, height
        Py_ssize_t expected_stride
        Py_ssize_t padding
        unsigned char bytesize
        bint contiguous
        bint has_per_pixel_alpha
        bint is_locked


    # Retrieve the surface memory layout.
    # These Python method calls require the GIL.
    pitch = surface.get_pitch()
    width = surface.get_width()
    height = surface.get_height()
    bytesize = surface.get_bytesize()
    has_per_pixel_alpha = surface.get_flags() & pygame.SRCALPHA
    is_locked = surface.get_locked()

    # Calculate the number of bytes occupied by one row without padding.
    expected_stride = width * bytesize

    # Any difference between the actual pitch and the expected stride
    # represents padding at the end of each row.
    padding = pitch - expected_stride

    # The surface is contiguous when no padding is present.
    contiguous = (padding == 0)

    if show:
        printf(b"\033[1;33mSurface memory layout:\033[0m\n")

        printf(b"  \033[1;37mwidth            \033[0m: %zd\n", width)
        printf(b"  \033[1;37mheight           \033[0m: %zd\n", height)
        printf(b"  \033[1;37mbytes per pixel  \033[0m: %d\n", bytesize)

        printf(
            b"  \033[1;37mhas transparency \033[0m: \033[1;%dm%s\033[0m\n",
            32 if has_per_pixel_alpha else 31,
            b"True" if has_per_pixel_alpha else b"False"
        )

        printf(b"  \033[1;37mpitch (stride)   \033[0m: %zd\n", pitch)
        printf(b"  \033[1;37mexpected stride  \033[0m: %zd\n", expected_stride)
        printf(b"  \033[1;37mpadding          \033[0m: %zd\n", padding)

        printf(
            b"  \033[1;37mcontiguous       \033[0m: \033[1;%dm%s\033[0m\n",
            32 if contiguous else 31,
            b"True" if contiguous else b"False"
        )

    return contiguous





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
@cython.inline
@cython.final
cpdef inline np.ndarray[np.uint8_t, ndim=3] remove_alpha(
    object rgba
):
    """
    Remove the alpha channel from a 32-bit RGBA/BGRA image.

    The function converts a 4-channel uint8 image into a 3-channel
    uint8 image by copying the first three channels of every pixel and
    discarding the fourth channel (alpha).

    The input image is expected to use the ``(w, h, 4)`` layout, where
    the last dimension contains the four color components. The output
    buffer uses the ``(h, w, 3)`` layout and is allocated as a
    C-contiguous NumPy array.

    This function is intended for high-performance image processing
    where the alpha channel is no longer required. The actual pixel
    conversion is performed by ``remove_alpha_c()``, which operates
    directly on typed Cython memoryviews to minimize Python overhead.

    Parameters
    ----------
    rgba : object
        A uint8-compatible 3-dimensional buffer containing an RGBA or
        BGRA image with shape ``(w, h, 4)``. The fourth channel is
        discarded.

    Returns
    -------
    numpy.ndarray
        A C-contiguous uint8 array containing the first three channels
        of the input image, with shape ``(h, w, 3)``.

    Raises
    ------
    ValueError
        If ``rgba`` cannot be converted to a 3-dimensional uint8
        memoryview, if it does not contain exactly four channels, or
        if the input buffer is empty.

    Notes
    -----
    The conversion is not zero-copy because the source contains
    four bytes per pixel while the destination contains only three.
    Therefore, the RGB components must be copied into a newly
    allocated buffer.
    """

    cdef:
        # Typed memoryview providing direct access to the input pixels.
        const unsigned char[:, :, :] rgba_array

        # Number of channels in the input image.
        unsigned char bytesize

        # Image dimensions.
        Py_ssize_t w, h

    # Convert the Python object to a typed uint8 memoryview.
    # This also validates that the supplied object exposes a compatible
    # 3-dimensional buffer.
    try:
        rgba_array = rgba
    except (TypeError, ValueError):
        raise ValueError(
            "rgba must be a 3-dimensional uint8 array "
            "with shape (height, width, 4)."
        )

    # Validate that the input contains exactly four channels.
    bytesize = rgba_array.shape[2]

    if bytesize != 4:
        raise ValueError(
            "rgba must have exactly 4 channels (RGBA)."
        )

    # Reject an empty input buffer before allocating the destination.
    if rgba_array.size == 0:
        raise ValueError("Input rgba_array is empty.")

    # The input uses the (width, height, channels) layout.
    w = rgba_array.shape[0]
    h = rgba_array.shape[1]

    # Allocate a C-contiguous RGB destination buffer.
    #
    # The output is intentionally (h, w, 3), which is the layout
    # expected by pygame.image.frombuffer() when constructing an
    # RGB surface from the resulting buffer.
    cdef unsigned char[:, :, ::1] rgb_array = \
        numpy.empty(
            (h, w, 3),
            order='C',
            dtype=numpy.uint8
        )

    # Remove the fourth channel and return the resulting NumPy array.
    #
    # copy=False avoids an unnecessary additional copy because
    # remove_alpha_c() already writes directly into rgb_array.
    return numpy.array(
        remove_alpha_c(
            w,
            h,
            rgba_array,
            rgb_array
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
@cython.inline
@cython.final
cdef inline unsigned char[:, :, :] remove_alpha_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const unsigned char[:, :, :] rgba_array,
    unsigned char[:, :, ::1] rgb_array
)nogil:
    """
    Remove the alpha channel from a 32-bit RGBA/BGRA image.

    This low-level Cython function copies the first three channels
    (RGB/BGR) of every pixel from a 4-channel uint8 input buffer and
    discards the fourth channel (alpha).

    The input buffer uses the ``(w, h, 4)`` layout, while the output
    buffer uses the ``(h, w, 3)`` layout. The output is written directly
    into the supplied C-contiguous ``rgb_array`` buffer.

    The function is designed for high-performance image-processing
    pipelines. It avoids Python-level pixel operations and performs
    the RGB extraction using a 3-byte ``memcpy`` for each pixel.
    The outer image rows are processed in parallel with ``prange``.

    Parameters
    ----------
    w : Py_ssize_t
        Width of the input image in pixels.

    h : Py_ssize_t
        Height of the input image in pixels.

    rgba_array : const unsigned char[:, :, :]
        Input uint8 image buffer with shape ``(w, h, 4)``.
        The first three channels are copied and the fourth channel
        (alpha) is discarded.

    rgb_array : unsigned char[:, :, ::1]
        Pre-allocated C-contiguous output buffer with shape
        ``(h, w, 3)``. The RGB data is written directly into this
        buffer.

    Returns
    -------
    unsigned char[:, :, :]
        The supplied ``rgb_array`` buffer containing the converted
        3-channel image.

    Notes
    -----
    - The operation is not zero-copy because the input contains
      four bytes per pixel while the output contains only three.
    - A single ``memcpy`` for the complete image is not possible
      because the source and destination pixel sizes differ (4 → 3).
    - A 3-byte ``memcpy`` is therefore performed for each pixel.
    - The fourth input byte (alpha) is intentionally skipped.
    - The source is indexed as ``rgba_array[i, j, 0]`` because the
      input layout is ``(w, h, 4)``.
    - The destination is indexed as ``rgb_array[j, i, 0]`` because
      the output layout is ``(h, w, 3)``.
    - The function performs no Python operations inside the processing
      loop and can execute the pixel conversion without the GIL.
    - ``prange`` parallelizes the outer image dimension.

    Example
    -------
    The function is normally called through the Python-facing
    ``RemoveAlpha()`` wrapper:

    .. code-block:: python

        rgb_array = RemoveAlpha(rgba_array)

        surface = pygame.image.frombuffer(
            rgb_array,
            (w, h),
            "RGB"
        )
    """

    cdef:
        # Pixel coordinates.
        Py_ssize_t i, j

    # Process the image without the Python GIL.
    #
    # Each iteration handles one complete pixel. Only the first
    # three bytes (RGB/BGR) are copied; the fourth byte (alpha)
    # is deliberately omitted.

    for j in prange(
        h,
        schedule=SCHEDULE,
        num_threads=THREADS
    ):
        for i in range(w):

            # Copy the three color components from the source
            # pixel into the destination pixel.
            #
            # Source:
            #     rgba_array[i, j, 0:3]
            #
            # Destination:
            #     rgb_array[j, i, 0:3]
            #
            # A 3-byte memcpy is used because the source pixel
            # occupies 4 bytes and the destination pixel occupies
            # only 3 bytes.
            memcpy(
                &rgb_array[j, i, 0],
                &rgba_array[i, j, 0],
                3
            )

    # Return the destination memoryview containing the RGB image.
    return rgb_array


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
@cython.inline
@cython.final
cpdef np.ndarray[np.uint8_t, ndim=3] resize_array(
    object rgb_array,
    const Py_ssize_t w2,
    const Py_ssize_t h2,
    bint has_alpha=False
):
    """
    Resize a 3D RGB/RGBA image array using nearest-neighbor interpolation.

    The input array is expected to have the shape ``(w, h, 3)`` for RGB
    data or ``(w, h, 4)`` for RGBA data. The returned NumPy array has the
    shape ``(h2, w2, bytesize)``.

    When ``rgb_array`` is obtained from Pygame ``pixels3d()`` or
    ``array3d()``, only RGB color components are available. These functions
    expose the RGB pixel data but do not carry the surface alpha channel
    (transparency). Consequently, a surface with transparency will still
    provide an array with three color components::

        (w, h, 3)

    In this case, only the RGB values are processed and the alpha/transparency
    information is not available to this function.

    If the input array contains four components::

        (w, h, 4)

    it is treated as RGBA data and the fourth component can be copied when
    ``has_alpha`` is True.

    Parameters
    ----------
    rgb_array : object
        A 3D uint8 array containing RGB or RGBA image data. The expected
        layout is ``(w, h, 3)`` or ``(w, h, 4)``.
    w2 : Py_ssize_t
        Width of the resized image in pixels.
    h2 : Py_ssize_t
        Height of the resized image in pixels.
    has_alpha : bint
        If True, the fourth channel is copied for RGBA input. This parameter
        has no effect when the input contains only three channels.

    Returns
    -------
    numpy.ndarray
        A C-contiguous uint8 array with shape ``(h2, w2, bytesize)``.

    Raises
    ------
    ValueError
        If the input cannot be interpreted as a compatible 3D uint8 array,
        if the number of channels is not 3 or 4, or if any image dimension
        is less than 1.
    """

    cdef:
        Py_ssize_t w
        Py_ssize_t h
        unsigned char bytesize
        unsigned char[:, :, :] src_array

    # Convert the Python object to a 3D uint8 memoryview.
    #
    # The source does not need to be contiguous because the low-level kernel
    # uses the source array strides directly.
    try:
        src_array = rgb_array

    except ValueError as e:
        raise ValueError(
            f"\n{e}\nExpected shape (w, h, 3|4), got incompatible input."
        )

    # Retrieve the source dimensions.
    #
    # Pygame's pixels3d()/array3d() convention is (width, height, channels),
    # so dimension 0 is the image width and dimension 1 is the image height.
    w = src_array.shape[0]
    h = src_array.shape[1]
    bytesize = src_array.shape[2]

    # Only RGB and RGBA images are supported.
    if bytesize != 3 and bytesize != 4:
        raise ValueError(
            "bytesize must be 3 (RGB) or 4 (RGBA)"
        )

    # Validate the source dimensions.
    if w < 1 or h < 1:
        raise ValueError(
            "Arguments w and h must be > 0."
        )

    # Validate the requested destination dimensions.
    if w2 < 1 or h2 < 1:
        raise ValueError(
            "Arguments w2 and h2 must be > 0."
        )

    # Allocate a C-contiguous destination array.
    #
    # The destination uses the conventional image layout:
    #
    #     (height, width, channels)
    #
    # Therefore its shape is (h2, w2, bytesize).
    cdef unsigned char[:, :, ::1] new_array = numpy.empty(
        (h2, w2, bytesize),
        order='C',
        dtype=numpy.uint8
    )

    # Call the optimized nearest-neighbor resize kernel.
    #
    # The source uses (w, h, channels), while the destination uses
    # (h2, w2, channels). The kernel handles the different layouts and
    # source strides explicitly.
    return numpy.asarray(
        resize_array_c(
            src_array,
            new_array,
            w,
            h,
            w2,
            h2,
            bytesize,
            has_alpha
        )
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
cdef inline unsigned char[:, :, ::1] resize_array_c(
    const unsigned char[:, :, :] rgb_array,
    unsigned char[:, :, ::1] new_array,
    const Py_ssize_t w,
    const Py_ssize_t h,
    const Py_ssize_t w2,
    const Py_ssize_t h2,
    const unsigned char bytesize,
    bint has_alpha=False
) nogil:
    """
    Resize a 3D RGB/RGBA image array using nearest-neighbor interpolation.

    The source array uses the layout ``(w, h, bytesize)`` while the
    destination array uses the layout ``(h2, w2, bytesize)``.

    The source array may have arbitrary strides. Source X, Y, and channel
    strides are cached and used for direct pointer arithmetic to avoid
    repeated multidimensional memoryview indexing in the inner loop.

    The destination channel dimension is contiguous, as guaranteed by
    ``unsigned char[:, :, ::1]``.

    ``bytesize`` must be ``3`` for RGB or ``4`` for RGBA.

    Parameters
    ----------
    rgb_array : const unsigned char[:, :, :]
        Source image with shape ``(w, h, bytesize)``.
    new_array : unsigned char[:, :, ::1]
        Destination image with shape ``(h2, w2, bytesize)``.
    w : Py_ssize_t
        Source image width.
    h : Py_ssize_t
        Source image height.
    w2 : Py_ssize_t
        Destination image width.
    h2 : Py_ssize_t
        Destination image height.
    bytesize : unsigned char
        Number of bytes per pixel: ``3`` for RGB or ``4`` for RGBA.
    has_alpha : bint
        If True, copy the fourth channel.

    Returns
    -------
    unsigned char[:, :, ::1]
        The resized destination image.
    """

    cdef:
        # Scaling factors used for nearest-neighbor coordinate mapping.
        float fx = <float>w / <float>w2
        float fy = <float>h / <float>h2

        Py_ssize_t x
        Py_ssize_t y
        Py_ssize_t xx
        Py_ssize_t yy

        # Source strides are expressed in bytes.
        #
        # rgb_array has shape:
        #
        #     (w, h, bytesize)
        #
        # Therefore:
        #
        # stride_x -> dimension 0
        # stride_y -> dimension 1
        # stride_c -> dimension 2
        Py_ssize_t src_stride_x = rgb_array.strides[0]
        Py_ssize_t src_stride_y = rgb_array.strides[1]
        Py_ssize_t src_stride_c = rgb_array.strides[2]

        # Destination strides are expressed in bytes.
        #
        # new_array has shape:
        #
        #     (h2, w2, bytesize)
        #
        # Therefore:
        #
        # stride_y -> dimension 0
        # stride_x -> dimension 1
        Py_ssize_t dst_stride_y = new_array.strides[0]
        Py_ssize_t dst_stride_x = new_array.strides[1]

        # Base pointers to the first pixel of each array.
        const unsigned char *src_base = &rgb_array[0, 0, 0]
        unsigned char *dst_base = &new_array[0, 0, 0]

        # Pointers to the current source and destination pixels.
        const unsigned char *src
        unsigned char *dst

    # Process destination columns in parallel.
    #
    # Every destination column is independent, so there are no data
    # dependencies between OpenMP iterations.
    for x in prange(
        w2,
        schedule=SCHEDULE,
        num_threads=THREADS
    ):
        # Map destination X coordinate to source X coordinate.
        xx = <Py_ssize_t>(x * fx)

        for y in range(h2):

            # Map destination Y coordinate to source Y coordinate.
            yy = <Py_ssize_t>(y * fy)

            # Source layout is (w, h, bytesize):
            #
            #     [x, y, channel]
            #
            # Use the actual source strides so that non-contiguous source
            # arrays are handled correctly.
            src = (
                src_base
                + xx * src_stride_x
                + yy * src_stride_y
            )

            # Destination layout is (h2, w2, bytesize):
            #
            #     [y, x, channel]
            #
            # The channel dimension is contiguous.
            dst = (
                dst_base
                + y * dst_stride_y
                + x * dst_stride_x
            )

            # Copy RGB channels.
            dst[0] = src[0]
            dst[1] = src[src_stride_c]
            dst[2] = src[2 * src_stride_c]

            # Copy alpha channel when requested.
            if has_alpha:
                dst[3] = src[3 * src_stride_c]

    return new_array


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
cpdef unsigned char[::1] resize1d(
    object bgr_array,
    const Py_ssize_t w,
    const Py_ssize_t h,
    const Py_ssize_t w2,
    const Py_ssize_t h2,
    const unsigned char bytesize,
    bint has_alpha=False
):
    """
    Resize a 1D packed RGB/RGBA image buffer using nearest-neighbor
    interpolation.

    This public wrapper validates the input buffer, pixel format, image
    dimensions, and buffer size before calling the optimized Cython kernel
    ``resize1d_c``.

    The input buffer must be a contiguous 1D uint8 array containing packed
    RGB or RGBA pixel data.

    Parameters
    ----------
    bgr_array : object
        Contiguous 1D uint8 buffer containing the source image pixels.
    w : Py_ssize_t
        Width of the source image in pixels.
    h : Py_ssize_t
        Height of the source image in pixels.
    w2 : Py_ssize_t
        Width of the resized image in pixels.
    h2 : Py_ssize_t
        Height of the resized image in pixels.
    bytesize : unsigned char
        Number of bytes per pixel. Must be ``3`` for RGB or ``4`` for RGBA.
    has_alpha : bint
        Indicates whether the image contains an alpha channel. The value is
        passed to the internal resize kernel; ``bytesize`` determines the
        actual number of bytes copied per pixel.

    Returns
    -------
    unsigned char[::1]
        A newly allocated contiguous 1D uint8 buffer containing the resized
        RGB/RGBA image.

    Raises
    ------
    ValueError
        If the input buffer is not a compatible contiguous 1D uint8 buffer,
        ``bytesize`` is not ``3`` or ``4``, any image dimension is less than
        ``1``, or the input buffer is too small for the specified image
        dimensions and pixel format.
    """

    cdef:
        unsigned char[::1] src_array

    # Convert the Python object to a contiguous 1D uint8 memoryview.
    #
    # A ValueError is raised by Cython when the supplied object cannot satisfy
    # the required memoryview format or contiguity constraints.
    try:
        src_array = bgr_array
    except ValueError as e:
        raise ValueError(
            f"\n{e}\nExpected a contiguous 1D uint8 buffer."
        )

    # Only packed RGB (3 bytes/pixel) and RGBA (4 bytes/pixel) are supported.
    if bytesize != 3 and bytesize != 4:
        raise ValueError(
            "bytesize must be 3 (RGB) or 4 (RGBA)."
        )

    # Validate the dimensions of the source image.
    if w < 1 or h < 1:
        raise ValueError(
            "Arguments w and h must be > 0."
        )

    # Validate the dimensions of the destination image.
    if w2 < 1 or h2 < 1:
        raise ValueError(
            "Arguments w2 and h2 must be > 0."
        )

    # Ensure that the supplied buffer contains enough bytes for the complete
    # source image described by w, h, and bytesize.
    if src_array.shape[0] < w * h * bytesize:
        raise ValueError(
            "Input buffer is smaller than w * h * bytesize."
        )

    # Call the optimized nearest-neighbor resize kernel.
    return resize1d_c(
        src_array,
        w,
        h,
        w2,
        h2,
        bytesize,
        has_alpha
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
cdef inline unsigned char[::1] resize1d_c(
    const unsigned char[::1] src_array,
    const Py_ssize_t w,
    const Py_ssize_t h,
    const Py_ssize_t w2,
    const Py_ssize_t h2,
    const unsigned char bytesize,
    bint has_alpha=False
):
    """
    Resize a 1D RGB/RGBA image buffer using nearest-neighbor interpolation.

    The source and destination images are stored as contiguous 1D unsigned
    8-bit buffers. Pixels are packed sequentially in row-major order::

        RGB:   [R, G, B] [R, G, B] [R, G, B] ...
        RGBA:  [R, G, B, A] [R, G, B, A] [R, G, B, A] ...

    Nearest-neighbor sampling selects one source pixel for each destination
    pixel. The horizontal source offsets are precomputed once in ``xmap``
    as byte offsets, avoiding repeated floating-point coordinate calculations
    inside the main resize loops.

    The vertical source coordinate is calculated once per destination row.
    Each destination row is independent, allowing large images to be resized
    in parallel with OpenMP ``prange``.

    For smaller images, a regular ``range`` loop is used because OpenMP
    thread scheduling overhead can exceed the cost of the resize itself.

    ``bytesize`` determines the pixel format:

    * ``3`` -> RGB
    * ``4`` -> RGBA

    The source buffer is never modified. A newly allocated destination
    buffer containing ``w2 * h2 * bytesize`` bytes is returned.

    Parameters
    ----------
    src_array : const unsigned char[::1]
        Contiguous source image buffer.
    w : Py_ssize_t
        Source image width in pixels.
    h : Py_ssize_t
        Source image height in pixels.
    w2 : Py_ssize_t
        Destination image width in pixels.
    h2 : Py_ssize_t
        Destination image height in pixels.
    bytesize : unsigned char
        Number of bytes per pixel. Must be ``3`` for RGB or ``4`` for RGBA.
    has_alpha : bint
        Reserved for API compatibility. The pixel format is determined by
        ``bytesize``.

    Returns
    -------
    unsigned char[::1]
        Contiguous 1D uint8 buffer containing the resized image.
    """

    cdef:
        Py_ssize_t x
        Py_ssize_t y
        Py_ssize_t sy
        Py_ssize_t src_index
        Py_ssize_t dst_index
        Py_ssize_t src_row
        Py_ssize_t dst_row

        # Horizontal and vertical scaling factors.
        float fx = <float>w / <float>w2
        float fy = <float>h / <float>h2

        # Source byte offset corresponding to each destination X coordinate.
        #
        # Using byte offsets here avoids calculating:
        #
        #     <Py_ssize_t>(x * fx) * bytesize
        #
        # repeatedly inside the resize loop.
        Py_ssize_t[::1] xmap = numpy.empty(
            w2,
            dtype=numpy.intp
        )

        # Allocate the contiguous destination image buffer.
        unsigned char[::1] dst_array = numpy.empty(
            w2 * h2 * bytesize,
            dtype=numpy.uint8
        )

    # Precompute the horizontal source byte offsets.
    #
    # Each destination X coordinate is mapped to the corresponding source
    # pixel using nearest-neighbor sampling. The resulting source pixel
    # position is converted directly to a byte offset.
    for x in range(w2):
        xmap[x] = <Py_ssize_t>(x * fx) * bytesize

    with nogil:

        # For small images, avoid OpenMP overhead. A normal C loop is often
        # faster when there are relatively few destination pixels.
        if w * h2 < 262144:

            for y in range(h2):

                # Map the destination row to its corresponding source row.
                sy = <Py_ssize_t>(y * fy)

                # Calculate the beginning of the source and destination rows.
                src_row = sy * w * bytesize
                dst_row = y * w2 * bytesize

                if bytesize == 3:

                    # RGB: copy exactly three bytes per pixel.
                    for x in range(w2):

                        # Horizontal source offset was precomputed in xmap.
                        src_index = src_row + xmap[x]

                        # Three bytes per destination pixel.
                        dst_index = dst_row + x * 3

                        memcpy(
                            &dst_array[dst_index],
                            &src_array[src_index],
                            3
                        )

                else:

                    # RGBA: copy exactly four bytes per pixel.
                    for x in range(w2):

                        # Horizontal source offset was precomputed in xmap.
                        src_index = src_row + xmap[x]

                        # Four bytes per destination pixel.
                        # x << 2 is equivalent to x * 4.
                        dst_index = dst_row + (x << 2)

                        memcpy(
                            &dst_array[dst_index],
                            &src_array[src_index],
                            4
                        )

        else:

            # Large images benefit from parallel processing because each
            # destination row is completely independent of the others.
            for y in prange(
                h2,
                schedule=SCHEDULE,
                num_threads=THREADS
            ):

                # Map the destination row to its corresponding source row.
                sy = <Py_ssize_t>(y * fy)

                # Calculate the beginning of the source and destination rows.
                src_row = sy * w * bytesize
                dst_row = y * w2 * bytesize

                if bytesize == 3:

                    # RGB: copy three bytes for every destination pixel.
                    for x in range(w2):

                        # Precomputed source byte offset.
                        src_index = src_row + xmap[x]

                        # Destination RGB byte offset.
                        dst_index = dst_row + x * 3

                        memcpy(
                            &dst_array[dst_index],
                            &src_array[src_index],
                            3
                        )

                else:

                    # RGBA: copy four bytes for every destination pixel.
                    for x in range(w2):

                        # Precomputed source byte offset.
                        src_index = src_row + xmap[x]

                        # Destination RGBA byte offset.
                        dst_index = dst_row + (x << 2)

                        memcpy(
                            &dst_array[dst_index],
                            &src_array[src_index],
                            4
                        )

    return dst_array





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
@cython.inline
@cython.final
cpdef unsigned char[:, :, :] compose_rgba(
    object rgb,
    object alpha,
    bint transpose=True
):
    """
    Combine an RGB array with a separate alpha channel into an RGBA array.

    This is the Python-facing wrapper around ``compose_rgba_c``. It performs
    the required input validation and allocates the destination RGBA buffer
    before delegating the pixel composition to the optimized Cython kernel.

    The RGB and alpha inputs must have matching spatial dimensions:

        RGB   -> (w, h, 3)
        Alpha -> (w, h)
        RGBA  -> (w, h, 4)

    When ``transpose`` is enabled, the spatial dimensions of the destination
    are swapped:

        RGB   -> (w, h, 3)
        Alpha -> (w, h)
        RGBA  -> (h, w, 4)

    The low-level ``compose_rgba_c`` function accesses the RGB input using
    memoryview strides, so the RGB source does not need to be contiguous.

    Parameters
    ----------
    rgb : (w, h, 3) uint8 array-like
        Source RGB pixel data. The array must be three-dimensional and its
        last dimension must contain exactly three unsigned 8-bit components
        in RGB order.

    alpha : (w, h) uint8 array-like
        Source alpha channel. The spatial dimensions must match those of
        ``rgb``.

    transpose : bool, default=True
        Controls the spatial layout of the output.

        ``True``
            Return an RGBA array with shape ``(h, w, 4)``.

        ``False``
            Return an RGBA array with shape ``(w, h, 4)``.

    Returns
    -------
    unsigned char[:, :, :]
        RGBA memoryview containing the RGB components from ``rgb`` and the
        corresponding alpha component from ``alpha``.

    Raises
    ------
    TypeError
        If ``rgb`` or ``alpha`` cannot be converted to the required
        ``unsigned char`` Cython memoryview.

    ValueError
        If the spatial dimensions of ``rgb`` and ``alpha`` do not match.

    Notes
    -----
    - Input validation is performed in this wrapper to keep
      ``compose_rgba_c`` focused on the pixel-processing operation.
    - The output buffer is allocated once and populated directly by the
      optimized Cython implementation.
    - No intermediate RGB or alpha buffer is created.
    - The RGB source may be non-contiguous because ``compose_rgba_c`` uses
      its memoryview strides for channel access.
    - The destination RGBA array has a contiguous last dimension.
    - The resulting memoryview can be passed directly to graphics APIs
      expecting an RGBA byte buffer.

    Examples
    --------
    A typical Pygame use case is:

        rgba = compose_rgba(rgb, alpha)
        surface = pygame.image.frombuffer(
            rgba,
            (width, height),
            "RGBA"
        )
    """

    cdef:
        # Typed read-only memoryviews used by the Cython implementation.
        const unsigned char[:, :, :] rgb_array
        const unsigned char[:, :] alpha_array

        # Contiguous RGBA destination buffer.
        unsigned char[:, :, ::1] rgba_array

        # Spatial dimensions of the RGB and alpha inputs.
        Py_ssize_t w1, h1
        Py_ssize_t w2, h2

    # Convert the RGB input to the expected typed memoryview.
    #
    # The conversion also validates that the input is compatible with
    # an unsigned 8-bit, three-dimensional array.
    try:
        rgb_array = rgb
    except Exception as exc:
        raise TypeError(
            "Unable to assign the RGB input to rgb_array."
        ) from exc

    # Convert the alpha input to the expected typed memoryview.
    #
    # The conversion validates that the input is compatible with
    # an unsigned 8-bit, two-dimensional array.
    try:
        alpha_array = alpha
    except Exception as exc:
        raise TypeError(
            "Unable to assign the alpha input to alpha_array."
        ) from exc

    # Retrieve the spatial dimensions of the RGB input.
    w1 = rgb_array.shape[0]
    h1 = rgb_array.shape[1]

    # Retrieve the spatial dimensions of the alpha input.
    w2 = alpha_array.shape[0]
    h2 = alpha_array.shape[1]

    # The RGB and alpha arrays must describe the same image dimensions.
    if w1 != w2 or h1 != h2:
        raise ValueError(
            f"Shape mismatch: rgb_array ({w1}, {h1}) "
            f"vs alpha_array ({w2}, {h2})"
        )

    # Allocate the RGBA destination buffer.
    #
    # The spatial dimensions are reversed when transpose=True.
    # The last dimension is always four bytes: R, G, B and A.
    if transpose:
        rgba_array = empty(
            (h1, w1, 4),
            order="C",
            dtype=numpy.uint8
        )
    else:
        rgba_array = empty(
            (w1, h1, 4),
            order="C",
            dtype=numpy.uint8
        )

    # Delegate the actual pixel composition to the optimized Cython kernel.
    #
    # compose_rgba_c() performs direct pointer-based RGB access and uses
    # the source memoryview strides, allowing non-contiguous RGB input.
    return compose_rgba_c(
        w1,
        h1,
        rgb_array,
        alpha_array,
        rgba_array,
        transpose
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
@cython.inline
@cython.final
cdef unsigned char[:, :, :] compose_rgba_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const unsigned char[:, :, :] rgb_array,
    const unsigned char[:, :] alpha_array,
    unsigned char[:, :, ::1] rgba_array,
    bint transpose=True
) nogil:
    """
    Compose an RGBA image from separate RGB and alpha arrays.

    The RGB and alpha components are merged into ``rgba_array`` without
    allocating an intermediate image. The RGB input is accessed directly
    through its memory address and memoryview strides, allowing the input
    array to have arbitrary spatial memory layouts.

    The three RGB components are copied using the channel stride rather
    than assuming that the RGB array is tightly packed. This allows
    ``rgb_array`` to be non-contiguous while still providing direct
    pointer-based access to each channel.

    Parameters
    ----------
    w : Py_ssize_t
        Image width in pixels.

    h : Py_ssize_t
        Image height in pixels.

    rgb_array : const unsigned char[:, :, :]
        Source RGB image with shape ``(w, h, 3)``.

        The first two dimensions may have arbitrary byte strides. The
        third dimension contains the RGB components and its stride is
        used to locate the individual colour channels.

    alpha_array : const unsigned char[:, :]
        Source alpha image with shape ``(w, h)``.

    rgba_array : unsigned char[:, :, ::1]
        Destination RGBA image. The last dimension is contiguous and
        contains four components in the order R, G, B, A.

    transpose : bint, optional
        Controls the spatial layout of the destination image.

        ``True``
            Write pixels as ``rgba_array[y, x, :]``, producing an output
            layout of ``(h, w, 4)``.

        ``False``
            Write pixels as ``rgba_array[x, y, :]``, producing an output
            layout of ``(w, h, 4)``.

    Returns
    -------
    unsigned char[:, :, :]
        The populated ``rgba_array`` containing the merged RGBA image.

    Notes
    -----
    - The operation is performed entirely in place on ``rgba_array``.
    - No temporary RGB or alpha buffers are allocated.
    - The GIL is released during the operation.
    - OpenMP ``prange`` is used to parallelize the outer image dimension.
    - RGB memoryview strides are used to support non-contiguous input data.
    - ``rgb_stride2`` is measured in bytes because the array elements are
      ``unsigned char``.
    - ``rgb_stride2 << 1`` is equivalent to ``2 * rgb_stride2`` and locates
      the blue component from the beginning of the RGB pixel.
    """

    cdef:
        # Pixel coordinates.
        Py_ssize_t i, j

        # Byte strides for each dimension of the RGB input.
        Py_ssize_t rgb_stride0 = rgb_array.strides[0]
        Py_ssize_t rgb_stride1 = rgb_array.strides[1]
        Py_ssize_t rgb_stride2 = rgb_array.strides[2]

        # Pointer to the current RGB pixel.
        const unsigned char *rgb_ptr

        # Pointer to the current RGBA destination pixel.
        unsigned char *dst_ptr

        # Pointer to the first RGB byte.
        const unsigned char *rgb_base = &rgb_array[0, 0, 0]

    # Transpose the spatial dimensions:
    # source  -> rgb_array[x, y]
    # output  -> rgba_array[y, x]
    if transpose:
        for i in prange(w, schedule=SCHEDULE, num_threads=THREADS):
            for j in range(h):

                # Calculate the address of the current RGB pixel.
                #
                # The address is calculated explicitly from the base
                # pointer and the byte stride of each array dimension.
                rgb_ptr = (
                    rgb_base
                    + i * rgb_stride0
                    + j * rgb_stride1
                )

                # Get the address of the destination RGBA pixel.
                dst_ptr = &rgba_array[j, i, 0]

                # Copy the RGB components using the channel stride.
                dst_ptr[0] = rgb_ptr[0]
                dst_ptr[1] = rgb_ptr[rgb_stride2]
                dst_ptr[2] = rgb_ptr[rgb_stride2 << 1]

                # Append the corresponding alpha component.
                dst_ptr[3] = alpha_array[i, j]

    # Preserve the original spatial dimensions:
    # source  -> rgb_array[x, y]
    # output  -> rgba_array[x, y]
    else:
        for j in prange(h, schedule=SCHEDULE, num_threads=THREADS):
            for i in range(w):

                # Calculate the address of the current RGB pixel.
                rgb_ptr = (
                    rgb_base
                    + i * rgb_stride0
                    + j * rgb_stride1
                )

                # Get the address of the destination RGBA pixel.
                dst_ptr = &rgba_array[i, j, 0]

                # Copy the RGB components using the channel stride.
                dst_ptr[0] = rgb_ptr[0]
                dst_ptr[1] = rgb_ptr[rgb_stride2]
                dst_ptr[2] = rgb_ptr[rgb_stride2 << 1]

                # Append the corresponding alpha component.
                dst_ptr[3] = alpha_array[i, j]

    # Return the populated destination memoryview.
    return rgba_array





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
@cython.inline
@cython.final
cpdef alpha_to_surface(
    object alpha,
    object tmp_array=None,
    bint invert=False
):
    """
    Convert a 2D grayscale/alpha array into an RGB surface buffer.

    Each value from the input alpha array is replicated across the
    three RGB channels, producing a grayscale RGB or black and white
    image. The function can optionally invert the input values before
    writing them to the RGB buffer.

    The input uses ``(w, h)`` ordering, where the first axis represents
    the x-coordinate (width) and the second axis represents the
    y-coordinate (height). The output buffer uses ``(h, w, 3)`` ordering
    so that pixels are stored as C-contiguous rows:

        alpha_array[i, j] -> new_array[j, i, 0:3]

    This layout is suitable for passing the resulting buffer to
    ``pygame.image.frombuffer()``.

    Parameters
    ----------
    alpha : object
        A 2-dimensional uint8-compatible buffer containing grayscale
        or alpha values with shape ``(w, h)``.

        Values are expected to be in the range 0..255, where 0
        represents minimum intensity/visibility and 255 represents
        maximum intensity/visibility.

    tmp_array : object, optional
        Optional preallocated output buffer.

        The buffer must:
        - be a 3-dimensional uint8-compatible array;
        - have shape ``(h, w, 3)``;
        - use C-contiguous storage.

        Providing a preallocated buffer avoids allocating a new RGB
        array for every call and can improve performance in rendering
        loops.

    invert : bool, default=False
        If ``True``, invert every input value using ``255 - value``
        before replicating it to the RGB channels.

    Returns
    -------
    Surface-like object
        An RGB buffer created with ``frombuffer()`` using the
        dimensions ``(w, h)`` and the ``RGB`` pixel format.

    Raises
    ------
    ValueError
        If ``alpha`` cannot be converted to a 2-dimensional uint8
        memoryview, if ``tmp_array`` cannot be converted to a suitable
        memoryview, or if the output dimensions do not match the
        dimensions of the input.

    Notes
    -----
    The input and output use different axis orders:

        alpha_array[i, j]
            -> new_array[j, i, :]

    The output is therefore organized as:

        new_array[y, x, RGB]

    The implementation avoids Python operations inside the pixel
    processing loop. ``prange`` parallelizes the rows and ``memset()``
    writes the same grayscale value to all three RGB channels.

    For an inverted image, the operation is equivalent to:

        output = 255 - alpha

    Typical uses include:

    - visualizing an alpha/mask buffer;
    - converting a grayscale mask to an RGB surface;
    - generating texture overlays;
    - previewing transparency regions;
    - preparing image data for rendering pipelines.
    - creating and visualizing binary or grayscale masks;
    """

    # The input alpha array uses (w, h) ordering:
    #
    #     alpha_array[x, y]
    #
    # The output buffer uses (h, w, 3) ordering:
    #
    #     new_array[y, x, RGB]
    #
    # This allows the output to be written sequentially by rows in
    # C-contiguous memory.
    cdef:
        Py_ssize_t w
        Py_ssize_t h
        Py_ssize_t w1
        Py_ssize_t h1
        const unsigned char[:, :] alpha_array
        unsigned char[:, :, ::1] new_array

    # Convert the input object to a typed 2D uint8 memoryview.
    #
    # Using a typed memoryview allows direct access to the pixel data
    # from Cython without Python-level indexing overhead.
    try:
        alpha_array = alpha
    except (TypeError, ValueError):
        raise ValueError(
            "alpha must be a 2-dimensional uint8 array."
        )

    # Retrieve the input dimensions.
    w = alpha_array.shape[0]
    h = alpha_array.shape[1]

    # Reject an empty input buffer.
    if w == 0 or h == 0:
        raise ValueError(
            "Input alpha array is empty."
        )

    # Use the supplied output buffer when available.
    #
    # Otherwise allocate a new C-contiguous RGB buffer with the
    # required (h, w, 3) layout.
    try:
        new_array = (
            numpy.empty(
                (h, w, 3),
                order='C',
                dtype=numpy.uint8
            )
            if tmp_array is None
            else tmp_array
        )
    except (TypeError, ValueError):
        raise ValueError(
            "tmp_array must be a 3-dimensional uint8 array."
        )

    # Retrieve the dimensions of the output buffer.
    h1 = new_array.shape[0]
    w1 = new_array.shape[1]

    # The output must match the input dimensions.
    #
    # Note that the expected output order is (h, w, 3), not
    # (w, h, 3).
    if w != w1 or h != h1:
        raise ValueError(
            "Shape mismatch:\n"
            "  alpha shape is (w=%d, h=%d)\n"
            "  tmp_array must be (h, w, 3) = (%d, %d, 3)\n"
            "  but got (%d, %d, ...)\n"
            "NOTE: tmp_array must be (h, w, 3), NOT (w, h, 3)"
            % (w, h, h, w, h1, w1)
        )

    cdef:
        # Pixel coordinates.
        Py_ssize_t i
        Py_ssize_t j

        # Current grayscale/alpha value.
        unsigned char pixel

        # Inverted grayscale value.
        unsigned char inv_pixel

        # Pointer to the first byte of the destination RGB pixel.
        unsigned char *p2

    # Process the image without the Python GIL.
    #
    # Each row is handled independently, allowing prange to distribute
    # rows between worker threads.
    with nogil:
        for j in prange(
            h,
            schedule=SCHEDULE,
            num_threads=THREADS
        ):
            for i in range(w):

                # Read the grayscale/alpha value from the input.
                #
                # Input layout:
                #     alpha_array[x, y]
                pixel = alpha_array[i, j]

                # Get a pointer to the first byte of the destination
                # RGB triplet.
                #
                # Output layout:
                #     new_array[y, x, RGB]
                p2 = &new_array[j, i, 0]

                if not invert:
                    # Replicate the grayscale value across R, G and B.
                    #
                    # Equivalent to:
                    #
                    #     p2[0] = pixel
                    #     p2[1] = pixel
                    #     p2[2] = pixel
                    #
                    # memset() writes the same byte three times.
                    memset(
                        p2,
                        pixel,
                        3
                    )

                    continue

                # Invert the grayscale value.
                #
                # XOR with 0xFF is equivalent to:
                #
                #     255 - pixel
                #
                # for an unsigned 8-bit value.
                inv_pixel = pixel ^ 0xff

                # Write the inverted value to R, G and B.
                memset(
                    p2,
                    inv_pixel,
                    3
                )

    # Wrap the C-contiguous RGB buffer as an RGB surface.
    #
    # frombuffer() avoids another pixel-data copy and uses the existing
    # new_array memory directly.
    return frombuffer(
        new_array,
        (w, h),
        'RGB'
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
@cython.inline
@cython.final
cdef inline unsigned int index3d_to_1d(
    const Py_ssize_t x,
    const Py_ssize_t y,
    const Py_ssize_t z,
    const Py_ssize_t width,
    const unsigned char bytesize
)nogil:
    """
    Convert a 3D image coordinate ``(x, y, z)`` into a 1D buffer index.
    
    The function assumes a C-contiguous, row-major image layout where
    pixels are stored sequentially from left to right and rows are
    stored from top to bottom. Each pixel contains ``bytesize`` channels.
    
    The index is calculated as::
    
        index = (y * width + x) * bytesize + z
    
    where ``y * width + x`` identifies the pixel and ``z`` selects
    the channel within that pixel.
    
    Parameters
    ----------
    x : unsigned int
        Horizontal pixel coordinate (column), in the range
        ``0 <= x < width``.
    
    y : unsigned int
        Vertical pixel coordinate (row).
    
    z : unsigned int
        Channel index within the pixel.
    
        Examples:
    
        - ``0`` = red for RGB/RGBA
        - ``1`` = green
        - ``2`` = blue
        - ``3`` = alpha for RGBA
    
    width : unsigned int
        Number of pixels in each row of the image.
    
    bytesize : unsigned char
        Number of bytes/channels stored per pixel.
    
        Typical values are:
    
        - ``3`` for RGB
        - ``4`` for RGBA
    
    Returns
    -------
    unsigned int
        The zero-based 1D offset corresponding to ``(x, y, z)`` in
        the flattened C-contiguous image buffer.
    
    Notes
    -----
    This function does not perform bounds checking. The caller is
    responsible for ensuring that:
    
    - ``x < width``
    - ``z < bytesize``
    - the calculated index fits within an ``unsigned int``.
    
    The function is intended for low-level Cython code where avoiding
    Python overhead is important. It is safe to call without the GIL.
    
    
    | Formula           | Shape     | Meaning      |                     |
    | ----------------- | --------- | ------------ |                     |
    | `i*h*b + j*b + k` | `(w,h,b)` | `arr[i,j,k]` | (i * h + j) * b + k |  no equivalent
    | `j*w*b + i*b + k` | `(h,w,b)` | `arr[j,i,k]` | (j * w + i) * b + k | i*s0 + j*s1 + k*s2

    
    Examples
    --------
    For an RGB image with ``width = 4`` and ``bytesize = 3``::
    
        index = index3d_to_1d(1, 2, 0, 4, 3)
    
    The calculation is::
    
        (2 * 4 + 1) * 3 + 0 = 27
    
    Therefore, ``array[2, 1, 0]`` corresponds to buffer index ``27``.
    """

    # Convert the 2D pixel coordinate (x, y) into a linear pixel
    # position. Each row contains ``width`` pixels.
    #
    #     y * width + x
    #
    # Example:
    #
    #     y = 2, x = 1, width = 4
    #     -> 2 * 4 + 1 = 9
    #
    # Multiply the pixel position by ``bytesize`` to obtain the
    # byte offset of the first channel of that pixel.
    #
    # Finally, add ``z`` to select the requested channel.
    #
    #     (y * width + x) * bytesize + z

    return <unsigned int>(
            (y * width + x) * bytesize + z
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
@cython.inline
@cython.final
cdef inline void index1d_to_3d(
        const unsigned int index,
        const unsigned int width,
        const unsigned short int bytesize,
        int *px,
        int *py,
        int *pz
)nogil:

    """
    Convert a flattened C-order 1D index to 3D coordinates.
    
    The flattened buffer is assumed to represent an array with shape
    ``(height, width, bytesize)`` and C-contiguous (row-major) layout.
    
    Parameters
    ----------
    index : unsigned int
        Flattened 1D buffer index.
    
    width : unsigned int
        Width of the array, i.e. number of columns per row.
    
    bytesize : unsigned short int
        Number of channels per pixel, e.g. 3 for RGB or 4 for RGBA.
    
    px : int*
        Output pointer for the x-coordinate (column).
    
    py : int*
        Output pointer for the y-coordinate (row).
    
    pz : int*
        Output pointer for the z-coordinate (channel).
    
    Notes
    -----
    The inverse mapping is:
    
        index = (y * width + x) * bytesize + z
    
    Therefore:
    
        ix = index // bytesize
        y  = ix // width
        x  = ix % width
        z  = index % bytesize
    """

    # Remove the channel component to obtain the pixel index.
    cdef unsigned int ix = index // bytesize

    # Recover the row and column.
    py[0] = ix // width
    px[0] = ix - py[0] * width

    # Recover the channel.
    pz[0] = index - ix * bytesize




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
cpdef inline np.ndarray[np.uint8_t, ndim=1] bufferize(
    object rgb,
    object buffer=None
):
    """
    Flatten a 3D uint8 RGB image into a 1D C-contiguous buffer.

    The ``rgb`` input must be a NumPy array with shape
    ``(height, width, channels)`` and dtype ``uint8``.

    For optimal performance, ``rgb`` should already be C-contiguous.
    If the input is not contiguous, ``numpy.ascontiguousarray()`` creates
    a contiguous copy before processing, which introduces additional
    memory allocation and copying overhead.

    The destination buffer is filled in H x W x C order::

        source: (y, x, channel)
        output: y * (width * channels) + x * channels + channel

    A preallocated buffer can optionally be supplied through ``buffer``
    to avoid allocating a new destination buffer.

    Parameters
    ----------
    rgb : numpy.ndarray
        3D uint8 NumPy array with shape
        ``(height, width, channels)``.

        For optimal performance, the array should be C-contiguous.
        Non-contiguous arrays are automatically converted to a contiguous
        array before processing.

    buffer : unsigned char[::1], optional
        Optional preallocated 1D C-contiguous uint8 buffer. Its size must
        be at least ``height * width * channels`` bytes.

    Returns
    -------
    numpy.ndarray
        1D uint8 C-contiguous array containing the flattened image data.
        The returned array shares the memory of the destination buffer
        and does not require an additional copy.
    """

    cdef:
        Py_ssize_t h, w
        Py_ssize_t bytesize
        unsigned char[::1] tmp_array
        const unsigned char[:, :, ::1] rgb_array

    # Ensure that the input is a NumPy array.
    # A NumPy array is required because the underlying Cython function
    # operates directly on a typed memoryview.
    if not isinstance(rgb, numpy.ndarray):
        raise TypeError(
            f"rgb must be a NumPy array (numpy.ndarray), "
            f"got {type(rgb).__name__}."
        )

    try:
        # Ensure that the source array is C-contiguous.
        #
        # If rgb is already contiguous, this normally returns the same
        # array without copying. Otherwise, a contiguous copy is created.
        #
        # Keeping rgb contiguous is recommended for optimal performance
        # because it avoids this additional copy.
        if not rgb.flags['C_CONTIGUOUS']:
            rgb_array = numpy.ascontiguousarray(rgb)
        else:
            rgb_array = rgb

    except Exception as e:
        # Report failures occurring while converting the input array
        # to a C-contiguous representation.
        raise RuntimeError(
            "Failed to make rgb C-contiguous."
        ) from e

    # Retrieve the dimensions of the source image.
    h = rgb_array.shape[0]
    w = rgb_array.shape[1]
    bytesize = rgb_array.shape[2]

    try:
        # Reuse the supplied destination buffer when available.
        #
        # Otherwise, allocate a new C-contiguous uint8 buffer large
        # enough to contain the complete image.
        tmp_array = (
            buffer
            if buffer is not None
            else numpy.empty(
                w * h * bytesize,
                dtype=numpy.uint8,
                order='C'
            )
        )

    except Exception as e:
        # Report failures occurring while creating or converting the
        # destination buffer.
        raise RuntimeError(
            "Failed to allocate the image buffer."
        ) from e

    # Flatten the image into the destination buffer.
    #
    # rgb_array is C-contiguous at this point, and bufferize_c() copies
    # each pixel directly into its corresponding position in tmp_array.
    bufferize_c(
        w,
        h,
        bytesize,
        rgb_array,
        tmp_array
    )

    # Expose the destination memory as a NumPy array without copying.
    return numpy.asarray(
        tmp_array,
        copy=False,
        dtype=numpy.uint8,
        order='C'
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
cdef inline unsigned char[::1] bufferize_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const Py_ssize_t bytesize,
    const unsigned char[:, :, ::1] rgb_array,
    unsigned char[::1] tmp_array
) nogil:
    """
    Flatten a 3D uint8 image array into a 1D C-contiguous buffer.

    The source array has the logical shape ``(height, width, channels)``.
    The last dimension is required to be contiguous (``::1``), while the
    first two dimensions may have arbitrary strides.

    Each pixel is copied as a contiguous block of ``bytesize`` bytes.
    The resulting buffer is laid out in row-major H x W x C order::

        source: (y, x, channel)
        output: y * (w * bytesize) + x * bytesize + channel

    Parameters
    ----------
    w : Py_ssize_t
        Image width in pixels.

    h : Py_ssize_t
        Image height in pixels.

    bytesize : Py_ssize_t
        Number of bytes per pixel.

    rgb_array : unsigned char[:, :, ::1]
        3D uint8 source array with logical shape
        ``(height, width, channels)``. The channel dimension must be
        contiguous, while the height and width dimensions may be
        non-contiguous.

    tmp_array : unsigned char[::1]
        Preallocated 1D C-contiguous destination buffer. Its size must
        be at least ``w * h * bytesize`` bytes.

    Returns
    -------
    unsigned char[::1]
        Flattened C-contiguous image buffer in H x W x C order.
    """

    cdef:
        Py_ssize_t i, j
        Py_ssize_t row = h * bytesize
        Py_ssize_t i3

    # Process each image row independently.
    # Each iteration writes to a distinct region of the destination
    # buffer, allowing rows to be processed safely in parallel.
    for i in prange(
        h,
        schedule=SCHEDULE,
        num_threads=THREADS
    ):
        # Offset of the current row in the flattened destination buffer.
        i3 = i * bytesize

        for j in range(w):
            # Copy the contiguous channel data of one pixel.
            #
            # Because the last dimension of rgb_array is declared
            # ``::1``, the ``bytesize`` bytes starting at channel 0
            # are contiguous in memory.
            memcpy(
              &tmp_array[j * row + i3],
              &rgb_array[i, j, 0],
              bytesize
            )

    return tmp_array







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
cpdef inline unsigned char[:, :, :] unbufferize(
    const unsigned char[::1] c_buffer,
    const Py_ssize_t width,
    const Py_ssize_t height,
    const Py_ssize_t bytesize
):
    """
    Convert a 1D contiguous image buffer into a 3D C-contiguous array.

    The input buffer is interpreted as an image with shape
    ``(height, width, bytesize)`` and is expected to be laid out in
    row-major H x W x C order::

        [row 0][row 1][row 2] ... [row height - 1]

    Each row contains ``width * bytesize`` consecutive bytes.

    The function allocates a C-contiguous 3D NumPy array and reconstructs
    the image by copying each complete row with ``memcpy()``. This avoids
    element-wise copying and provides efficient buffer reconstruction.

    Parameters
    ----------
    c_buffer : const unsigned char[::1]
        1D C-contiguous buffer containing the image data.

        The buffer size must be exactly::

            height * width * bytesize

        bytes.

    width : Py_ssize_t
        Number of pixels per row. Must be at least 1.

    height : Py_ssize_t
        Number of rows in the image. Must be at least 1.

    bytesize : Py_ssize_t
        Number of bytes per pixel. Supported values are:

        - ``3`` for RGB
        - ``4`` for RGBA

    Returns
    -------
    unsigned char[:, :, :]
        C-contiguous 3D uint8 array with shape
        ``(height, width, bytesize)``.

    Raises
    ------
    ValueError
        If ``width`` or ``height`` is less than 1, ``bytesize`` is not
        3 or 4, or the input buffer size does not match the specified
        image dimensions.

    Notes
    -----
    - The input buffer must be contiguous (``::1``).
    - The output array is always C-contiguous.
    - Each image row is copied using a single ``memcpy()`` operation.
    - The copy operation runs without the GIL.
    - Rows are processed independently using ``prange``.
    - RGB and RGBA images are supported.
    """

    # Validate the image width.
    if width < 1:
        raise ValueError(
            "width must be at least 1."
        )

    # Validate the image height.
    if height < 1:
        raise ValueError(
            "height must be at least 1."
        )

    # Only RGB and RGBA pixel formats are supported.
    if bytesize not in (3, 4):
        raise ValueError(
            "bytesize must be 3 (RGB) or 4 (RGBA)."
        )

    cdef:
        # Total number of bytes available in the input buffer.
        Py_ssize_t length = c_buffer.shape[0]

        # Number of bytes occupied by one complete image row.
        Py_ssize_t row_stride = width * bytesize

        Py_ssize_t y

    # Validate the buffer size before accessing its memory.
    #
    # The input must contain exactly one complete buffer for the
    # requested image dimensions.
    if length != height * row_stride:
        raise ValueError(
            "Buffer size does not match the specified image dimensions."
        )

    # Allocate the destination image as a C-contiguous NumPy array.
    #
    # Shape:
    #
    #     (height, width, bytesize)
    #
    # Memory layout:
    #
    #     [row 0][row 1]...[row height - 1]
    cdef unsigned char[:, :, ::1] pixel_array = \
        numpy.empty(
            (height, width, bytesize),
            order='C',
            dtype=numpy.uint8
        )

    # Copy each image row independently.
    #
    # Both c_buffer and pixel_array are contiguous, so an entire row
    # can be copied with a single memcpy() operation.
    #
    # Each prange iteration operates on a different destination row,
    # making the iterations independent and safe to execute in parallel.
    with nogil:
        for y in prange(
            height,
            schedule=SCHEDULE,
            num_threads=THREADS
        ):
            # Copy one complete row from the input buffer to the
            # corresponding row in the output image.
            memcpy(
                &pixel_array[y, 0, 0],
                &c_buffer[y * row_stride],
                row_stride
            )

    return pixel_array






#
# cdef inline void flip_bgr_buffer_c(
#     const Py_ssize_t width,
#     const Py_ssize_t height,
#     const unsigned char[::1] buffer,
#     unsigned char[::1] flipped_buffer
# ) nogil:
#     """
#     Perform vertical flipping of a BGR image buffer.
#
#     This function flips a BGR image **vertically** (not transposing) by rearranging
#     the pixel data from the input `buffer` into `flipped_buffer`.
#
#     Example Input/Output:
#     ---------------------
#     Input buffer (4x3 pixels):
#         buffer = [BGR1, BGR2, BGR3, BGR4, BGR5, BGR6, BGR7, BGR8, BGR9, BGR10, BGR11, BGR12]
#         Represented as:
#             [BGR1,  BGR2,  BGR3,  BGR4]
#             [BGR5,  BGR6,  BGR7,  BGR8]
#             [BGR9,  BGR10, BGR11, BGR12]
#
#     After flipping:
#         flipped_buffer = [BGR9, BGR10, BGR11, BGR12, BGR5, BGR6, BGR7, BGR8, BGR1, BGR2, BGR3, BGR4]
#         Represented as:
#             [BGR9,  BGR10, BGR11, BGR12]
#             [BGR5,  BGR6,  BGR7,  BGR8]
#             [BGR1,  BGR2,  BGR3,  BGR4]
#
#     Parameters
#     ----------
#     width : Py_ssize_t
#         The width of the image in pixels.
#
#     height : Py_ssize_t
#         The height of the image in pixels.
#
#     buffer : memoryview (unsigned char[::1])
#         The input 1D buffer containing BGR pixel data. The buffer size must be
#         `width * height * 3` to accommodate all pixels in the image.
#
#     flipped_buffer : memoryview (unsigned char[::1])
#         The output 1D buffer to store the vertically flipped BGR data. The size
#         must also be `width * height * 3`.
#
#     Notes
#     -----
#     - This function performs a **vertical flip** (not a transpose).
#     - The function is **parallelized** using OpenMP for performance.
#     - Ensure `flipped_buffer` is allocated properly before calling this function.
#     """
#
#     cdef:
#         Py_ssize_t row, src_offset, dst_offset
#         const Py_ssize_t row_size = width * 3  # Number of bytes per row
#
#     # Perform vertical flipping using OpenMP parallelization
#     for row in prange(height, schedule="static", nogil=True):
#         src_offset = row * row_size
#         dst_offset = (height - 1 - row) * row_size
#
#         # Use memcpy for fast row copying
#         memcpy(&flipped_buffer[dst_offset], &buffer[src_offset], row_size)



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
@cython.inline
@cython.final
cpdef inline void transpose_image_buffer(
    const Py_ssize_t width,
    const Py_ssize_t height,
    const unsigned short bytesize,
    const unsigned char[::1] c_buffer,
    unsigned char[::1] t_buffer
):
    """
    Transpose a flat interleaved image buffer.

    The input buffer represents an image stored in row-major order with
    interleaved pixel components:

        input[row, col] =
            (row * width + col) * bytesize

    The output buffer contains the transposed image, where the input
    dimensions H x W become W x H:

        output[col, row] = input[row, col]

    The buffer size remains unchanged because the total number of pixels
    and bytes per pixel are unchanged:

        width * height * bytesize

    Parameters
    ----------
    width : Py_ssize_t
        Number of columns in the input image.

    height : Py_ssize_t
        Number of rows in the input image.

    bytesize : unsigned short
        Number of bytes per pixel. For example:

        - 3 for RGB/BGR
        - 4 for RGBA/BGRA

    c_buffer : const unsigned char[::1]
        C-contiguous 1D input buffer containing the image data in
        row-major order. The expected size is:

            width * height * bytesize

    t_buffer : unsigned char[::1]
        C-contiguous 1D output buffer that receives the transposed
        image. The required size is:

            width * height * bytesize

    Returns
    -------
    None
        The transposed image is written directly into `t_buffer`.

    Raises
    ------
    ValueError
        If `width` or `height` is less than 1.

    ValueError
        If `c_buffer` does not contain exactly
        `width * height * bytesize` bytes.

    ValueError
        If `t_buffer` does not contain exactly
        `width * height * bytesize` bytes.

    Notes
    -----
    - Both buffers are required to be 1D and C-contiguous.
    - The typed memoryviews enforce the `unsigned char` element type
      and contiguous last dimension (`::1`).
    - Input and output buffers must be correctly allocated by the caller.
    - The actual transpose is delegated to `transpose_image_buffer_c()`.
    - The low-level routine performs the transpose without the GIL and
      uses parallel execution for performance.
    """

    cdef:
        # Total number of bytes required for the image.
        Py_ssize_t size = width * height * bytesize

        # Actual input and output buffer sizes.
        Py_ssize_t c_buffer_size
        Py_ssize_t t_buffer_size

    # Validate image dimensions.
    if width < 1:
        raise ValueError(
            f"Argument 'width' must be greater than 0. Received: {width}."
        )

    if height < 1:
        raise ValueError(
            f"Argument 'height' must be greater than 0. Received: {height}."
        )

    # Read the actual number of bytes available in each buffer.
    c_buffer_size = c_buffer.shape[0]
    t_buffer_size = t_buffer.shape[0]

    # Validate the input buffer size.
    if c_buffer_size != size:
        raise ValueError(
            f"Argument 'c_buffer' size must match "
            f"width * height * bytesize. "
            f"Expected: {size}, Received: {c_buffer_size}."
        )

    # Validate the output buffer size.
    if t_buffer_size != size:
        raise ValueError(
            f"Argument 't_buffer' size must match "
            f"width * height * bytesize. "
            f"Expected: {size}, Received: {t_buffer_size}."
        )

    # Perform the actual transpose using the optimized low-level routine.
    #
    # c_buffer:
    #     H x W x C
    #
    # becomes:
    #
    #     W x H x C
    #
    # The result is written directly into t_buffer.
    transpose_image_buffer_c(
        width,
        height,
        bytesize,
        c_buffer,
        t_buffer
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
cdef inline void transpose_image_buffer_c(
    const Py_ssize_t width,
    const Py_ssize_t height,
    const unsigned short bytesize,
    const unsigned char[::1] src_buffer,
    unsigned char[::1] dst_buffer
) nogil:
    """
    Low-level parallel transpose of a flat interleaved image buffer.

    This function performs the actual transpose without safety checks.
    It assumes all inputs are valid and correctly sized.

    The transformation performed is:
        dst[col, row] = src[row, col]

    Memory layout:
        src index = (row * width  + col) * bytesize
        dst index = (col * height + row) * bytesize

    Parameters
    ----------
    width : Py_ssize_t
        Width of the source image in pixels.
    height : Py_ssize_t
        Height of the source image in pixels.
    bytesize : unsigned short
        Number of bytes per pixel.
    src_buffer : const unsigned char[::1]
        Flat C-contiguous source image buffer.
    dst_buffer : unsigned char[::1]
        Flat C-contiguous destination buffer.

    Notes
    -----
    - Designed for performance: runs without the GIL and uses prange.
    - Copies complete pixel blocks using memcpy.
    - Works with any interleaved pixel format, such as RGB, BGR,
      RGBA, or BGRA.
    - The destination buffer must be sized for width * height * bytesize
      bytes.
    """

    cdef:
        Py_ssize_t row
        Py_ssize_t col
        Py_ssize_t src_row_offset
        Py_ssize_t src_index
        Py_ssize_t dst_index
        Py_ssize_t dst_col_stride
        size_t pixel_size = bytesize * sizeof(unsigned char)

    # Number of bytes between two vertically adjacent pixels
    # in the destination image.
    dst_col_stride = height * bytesize

    # Process source rows in parallel.
    for row in prange(
        height,
        schedule=SCHEDULE,
        num_threads=THREADS
    ):
        # Base byte offset of the current source row.
        src_row_offset = row * width * bytesize

        for col in range(width):

            # Source pixel:
            #
            #   src[row, col]
            #
            # = row * width * bytesize
            # + col * bytesize
            src_index = src_row_offset + col * bytesize

            # Destination pixel:
            #
            #   dst[col, row]
            #
            # = col * height * bytesize
            # + row * bytesize
            dst_index = col * dst_col_stride + row * bytesize

            # Copy the complete pixel.
            memcpy(
                &dst_buffer[dst_index],
                &src_buffer[src_index],
                pixel_size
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
cpdef np.ndarray[np.uint8_t, ndim=1] transpose_bgra_buffer(
    const Py_ssize_t width,
    const Py_ssize_t height,
    const unsigned char[::1] src_buffer,
    unsigned char[::1] dst_buffer,
):
    """
    Transpose a BGRA image stored as a 1D byte buffer.

    The function treats `src_buffer` as a 2D image of BGRA pixels with
    dimensions `(height, width)`, while keeping the four BGRA channels
    together. The spatial dimensions are exchanged so that:

        dst[y, x] = src[x, y]

    This is equivalent to:

        src.reshape(height, width, 4).transpose(1, 0, 2)

    The BGRA channel order is preserved; only the row and column
    coordinates are exchanged.

    Example
    -------
    For a 3x3 image containing BGRA pixels:

        Input:
            [A, B, C]
            [D, E, F]
            [G, H, I]

        Output:
            [A, D, G]
            [B, E, H]
            [C, F, I]

    Each element above represents one complete BGRA pixel.

    Parameters
    ----------
    width : Py_ssize_t
        Width of the input image in pixels.

    height : Py_ssize_t
        Height of the input image in pixels.

    src_buffer : memoryview (unsigned char[::1])
        1D read-only input buffer containing BGRA pixel data in row-major
        order. Its size must be `width * height * 4` bytes.

    dst_buffer : memoryview (unsigned char[::1])
        1D writable output buffer receiving the transposed BGRA data.
        Its size must be `width * height * 4` bytes.

    Returns
    -------
    numpy.ndarray[np.uint8_t, ndim=1]
        A 1D NumPy array containing the transposed BGRA pixel data.

    Raises
    ------
    ValueError
        If `width` or `height` is less than or equal to zero.

        If `src_buffer` does not contain exactly
        `width * height * 4` elements.

        If `dst_buffer` does not contain exactly
        `width * height * 4` elements.

    Notes
    -----
    The transpose is performed directly between 1D BGRA buffers without
    creating an intermediate 3D NumPy array.

    The operation is parallelized over the image rows using OpenMP
    `prange`. Each iteration writes to a distinct region of `dst_buffer`,
    allowing the operation to execute safely without synchronization.

    Each BGRA pixel consists of four consecutive bytes:

        [B, G, R, A]

    The four bytes are copied together using `memcpy`.

    """

    # Validate image dimensions before calculating the buffer size.
    if width < 1:
        raise ValueError(
            f"Argument 'width' must be greater than 0. Received: {width}"
        )

    if height < 1:
        raise ValueError(
            f"Argument 'height' must be greater than 0. Received: {height}"
        )

    cdef:
        # BGRA contains four bytes per pixel.
        unsigned char bytesize = 4

        # Total number of bytes required for the image.
        Py_ssize_t size = width * height * bytesize

    # The source buffer must contain exactly one BGRA value for
    # every pixel in the image.
    if src_buffer.shape[0] != size:
        raise ValueError(
            f"Argument 'src_buffer' must contain {size} elements, "
            f"but contains {src_buffer.shape[0]}."
        )

    # The destination buffer must have enough space for the
    # complete transposed image.
    if dst_buffer.shape[0] != size:
        raise ValueError(
            f"Argument 'dst_buffer' must contain {size} elements, "
            f"but contains {dst_buffer.shape[0]}."
        )

    # Transpose the image directly from the source buffer into
    # the destination buffer.
    transpose_bgra_buffer_c(
        width,
        height,
        src_buffer,
        dst_buffer
    )

    # Expose the destination memoryview as a NumPy array without
    # copying the underlying data.
    return numpy.asarray(
        dst_buffer,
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
cdef inline void transpose_bgra_buffer_c(
    const Py_ssize_t width,
    const Py_ssize_t height,
    const unsigned char[::1] src_buffer,
    unsigned char[::1] dst_buffer
)nogil:

    cdef:
        Py_ssize_t i, j
        Py_ssize_t index, v

        # Four bytes are required for each BGRA pixel.
        Py_ssize_t h4 = height << 2

        # Offset of the current destination row in pixels.
        Py_ssize_t iw

    # Process each source row independently.
    #
    # For a source image of shape (height, width, 4):
    #
    #     src[i, j] -> dst[j, i]
    #
    # The row dimension is used for parallelization because each
    # iteration writes to a distinct region of the destination.
    for i in prange(
        height,
        schedule=SCHEDULE,
        num_threads=THREADS
    ):

        # Base pixel offset of row `i` in the destination.
        iw = i * width

        for j in range(width):

            # Source:
            #
            #     src[j, i]
            #
            # The source is conceptually laid out as
            # (width, height, 4), hence `j` selects the outer
            # dimension and `i` selects the inner dimension.
            #
            # << 2 multiplies the pixel index by 4 bytes.
            index = (i << 2) + (h4 * j)

            # Destination:
            #
            #     dst[i, j]
            #
            # Convert the 2D pixel coordinate to a 1D BGRA
            # byte offset.
            v = (j << 2) + (iw << 2)

            # Copy the complete BGRA pixel without processing
            # the individual B, G, R and A channels.
            memcpy(
                &dst_buffer[v],
                &src_buffer[index],
                4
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
cpdef void binary_mask(
    unsigned char[:, :] mask_alpha
) nogil:
    """
    Convert an alpha mask to a binary mask in-place.

    Each element of `mask_alpha` is thresholded according to its
    value:

        0       -> 0
        > 0     -> 255

    The input buffer is modified directly. No additional buffer is
    allocated and the function does not return the modified array.

    Parameters
    ----------
    mask_alpha : unsigned char[:, :]
        2D unsigned 8-bit alpha mask to convert in-place.

    Notes
    -----
    The conversion is performed in parallel over the second dimension
    using OpenMP `prange`.

    Each non-zero alpha value is converted to 255, producing a binary
    mask containing only 0 and 255 values.
    """

    cdef:
        Py_ssize_t i, j
        Py_ssize_t w
        Py_ssize_t h
        unsigned char *pix

    # Retrieve the dimensions of the input mask.
    w = mask_alpha.shape[0]
    h = mask_alpha.shape[1]

    # Process the mask rows in parallel.
    #
    # Each row is independent, so the pixels can be modified safely
    # without synchronization between threads.
    for j in prange(
        h,
        schedule=SCHEDULE,
        num_threads=THREADS
    ):
        for i in range(w):

            # Get a pointer to the current alpha value.
            pix = &mask_alpha[i, j]

            # Threshold the alpha value:
            #   0    -> 0
            #   > 0  -> 255
            if pix[0] > 0:
                pix[0] = 255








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
cpdef object channels_to_surface32(
    const unsigned char[:, :] red_channel,
    const unsigned char[:, :] green_channel,
    const unsigned char[:, :] blue_channel,
    const unsigned char[:, :] alpha_channel,
    object output_rgba_buffer=None
):
    """
    Create a 32-bit RGBA Pygame surface from separate image channels.

    The function combines four 2D uint8 channel arrays representing the
    red, green, blue, and alpha components into a single RGBA buffer.
    The resulting buffer is then wrapped directly in a Pygame surface.

    The input channels use `(width, height)` indexing, while the
    destination RGBA buffer uses `(height, width, 4)` layout:

        RGBA[y, x] = [R[x, y], G[x, y], B[x, y], A[x, y]]

    Channel values are copied without modification and remain in
    RGBA order in the destination buffer.

    Parameters
    ----------
    red_channel : unsigned char[:, :]
        2D uint8 red channel with shape `(width, height)`.

    green_channel : unsigned char[:, :]
        2D uint8 green channel with shape `(width, height)`.

    blue_channel : unsigned char[:, :]
        2D uint8 blue channel with shape `(width, height)`.

    alpha_channel : unsigned char[:, :]
        2D uint8 alpha channel with shape `(width, height)`.
        A value of 0 represents fully transparent pixels and 255
        represents fully opaque pixels.

    output_rgba_buffer : numpy.ndarray or memoryview, optional
        Pre-allocated writable uint8 RGBA buffer with shape
        `(height, width, 4)`.

        If `None`, a new RGBA buffer is allocated.

        Providing a reusable buffer can avoid repeated memory
        allocations when processing multiple images.

    Returns
    -------
    pygame.Surface
        A Pygame surface containing the image in RGBA format.

        The surface is created directly from the RGBA buffer using
        `pygame.frombuffer()`.

    Raises
    ------
    ValueError
        If the input channels do not have identical dimensions.

        If `output_rgba_buffer` does not have shape
        `(height, width, 4)`.

        If the RGBA buffer cannot be initialized.

    TypeError
        If an input channel is not compatible with a 2D uint8
        memoryview.

        If `output_rgba_buffer` is not contiguous.

    Notes
    -----
    The four input channels must describe the same image and therefore
    must have identical `(width, height)` dimensions.

    The channel data is combined by the low-level
    `channels_to_surface32_c()` routine.

    The low-level operation is performed in-place on the destination
    RGBA buffer and is parallelized over the image height using
    OpenMP.

    When a pre-allocated RGBA buffer is supplied, it can be reused
    between calls to reduce allocation overhead.

    `pygame.frombuffer()` can use the existing RGBA buffer directly,
    avoiding an additional pixel-data copy where supported.

    Example
    -------
    Extract the four channels from a Pygame surface and rebuild an
    RGBA surface:

        red = pygame.surfarray.pixels_red(surface)
        green = pygame.surfarray.pixels_green(surface)
        blue = pygame.surfarray.pixels_blue(surface)
        alpha = pygame.surfarray.pixels_alpha(surface)

        rgba_surface = channels_to_surface32(
            red,
            green,
            blue,
            alpha
        )

        rgba_surface = rgba_surface.convert_alpha()
    """

    cdef:
        Py_ssize_t w, h

        # Four bytes are required for each RGBA pixel.
        unsigned char bytesize = 4

    try:
        # Input channel arrays use (width, height) indexing.
        w = red_channel.shape[0]
        h = red_channel.shape[1]

        # All four channels must describe exactly the same image.
        if (
            green_channel.shape[0] != w
            or blue_channel.shape[0] != w
            or alpha_channel.shape[0] != w
            or green_channel.shape[1] != h
            or blue_channel.shape[1] != h
            or alpha_channel.shape[1] != h
        ):
            raise ValueError(
                f"All input channels (R, G, B, A) must have the "
                f"same dimensions. "
                f"R={red_channel.shape}, "
                f"G={green_channel.shape}, "
                f"B={blue_channel.shape}, "
                f"A={alpha_channel.shape}."
            )

    except AttributeError:
        # A channel that cannot provide the expected memoryview
        # interface is not a valid 2D uint8 input.
        raise TypeError(
            "All input arrays or memoryviews must be "
            "2D NumPy arrays of type uint8."
        )

    cdef unsigned char[:, :, ::1] rgba_array

    try:
        # Reuse the supplied RGBA buffer when available.
        # Otherwise allocate a new contiguous uint8 buffer.
        #
        # Input channels:
        #     (width, height)
        #
        # RGBA destination:
        #     (height, width, 4)
        rgba_array = (
            empty(
                (h, w, bytesize),
                dtype=numpy.uint8
            )
            if output_rgba_buffer is None
            else output_rgba_buffer
        )

    except Exception as e:
        raise ValueError(
            f"Failed to initialize the temporary RGBA buffer: {e}"
        )

    cdef Py_ssize_t height, width
    cdef unsigned char bytesize_

    # Retrieve the actual dimensions of the destination buffer.
    height = rgba_array.shape[0]
    width = rgba_array.shape[1]
    bytesize_ = rgba_array.shape[2]

    # Ensure that the destination contains exactly one RGBA pixel
    # for every pixel in the input image.
    if (
        height != h
        or width != w
        or bytesize_ != bytesize
    ):
        raise ValueError(
            f"output_rgba_buffer must have the shape "
            f"({h}, {w}, {bytesize}), "
            f"got ({height}, {width}, {bytesize_})."
        )

    # A contiguous destination buffer is required because the
    # low-level routine writes directly to its underlying memory.
    if output_rgba_buffer is not None:
        if not output_rgba_buffer.flags['C_CONTIGUOUS']:
            raise TypeError(
                "Argument 'output_rgba_buffer' is not contiguous."
            )

    # Combine the four separate channels into the RGBA buffer.
    #
    # Input:
    #     R[x, y], G[x, y], B[x, y], A[x, y]
    #
    # Output:
    #     RGBA[y, x] = [R, G, B, A]
    channels_to_surface32_c(
        w,
        h,
        red_channel,
        green_channel,
        blue_channel,
        alpha_channel,
        rgba_array
    )

    # Wrap the existing RGBA buffer in a Pygame surface.
    #
    # frombuffer() can use the existing pixel memory directly,
    # avoiding an additional pixel-data copy.
    return frombuffer(
        rgba_array,
        (w, h),
        'RGBA'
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
cdef inline void channels_to_surface32_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const unsigned char[:, :] red_channel,
    const unsigned char[:, :] green_channel,
    const unsigned char[:, :] blue_channel,
    const unsigned char[:, :] alpha_channel,
    unsigned char[:, :, ::1] dst_buffer
)nogil:
    """
    Combine separate R, G, B, and A channels into an RGBA buffer.

    The input channels use `(width, height)` indexing, while the
    destination buffer uses `(height, width, 4)` layout.

    For each pixel `(i, j)`, the four channel values are copied to
    the corresponding RGBA pixel:

        dst_buffer[j, i] = [
            red_channel[i, j],
            green_channel[i, j],
            blue_channel[i, j],
            alpha_channel[i, j]
        ]

    Each destination pixel therefore occupies four consecutive bytes:

        [R, G, B, A]

    Parameters
    ----------
    w : Py_ssize_t
        Image width in pixels.

    h : Py_ssize_t
        Image height in pixels.

    red_channel : unsigned char[:, :]
        2D uint8 red channel with shape `(w, h)`.

    green_channel : unsigned char[:, :]
        2D uint8 green channel with shape `(w, h)`.

    blue_channel : unsigned char[:, :]
        2D uint8 blue channel with shape `(w, h)`.

    alpha_channel : unsigned char[:, :]
        2D uint8 alpha channel with shape `(w, h)`.

    dst_buffer : unsigned char[:, :, ::1]
        Writable RGBA destination buffer with shape `(h, w, 4)`.
        The last dimension must be contiguous.

    Notes
    -----
    The operation writes directly into `dst_buffer`; no destination
    buffer is allocated by this function.

    Processing is parallelized over the image height using OpenMP
    `prange`. Each iteration processes an independent destination
    row, so no synchronization is required between iterations.

    The input channels are read through their memoryview strides,
    allowing non-contiguous channel arrays to be used.

    No intermediate channel arrays are created.
    """

    cdef:
        unsigned char *dst
        Py_ssize_t i, j

    # Process each image row independently.
    #
    # The destination uses (height, width, channels) indexing,
    # so `j` represents the row and `i` represents the column.
    for j in prange(
        h,
        schedule=SCHEDULE,
        num_threads=THREADS
    ):

        # Process every pixel in the current row.
        for i in range(w):

            # Get the address of the first byte of the destination
            # RGBA pixel at position (j, i).
            dst = &dst_buffer[j, i, 0]

            # Combine the four separate channel values into one
            # consecutive RGBA pixel.
            #
            # Input:
            #     channel[i, j]
            #
            # Output:
            #     dst_buffer[j, i, 0:4]
            dst[0] = red_channel[i, j]    # Red
            dst[1] = green_channel[i, j]  # Green
            dst[2] = blue_channel[i, j]  # Blue
            dst[3] = alpha_channel[i, j]  # Alpha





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
cpdef object channels_to_surface24(
    const unsigned char[:, :] red_channel,
    const unsigned char[:, :] green_channel,
    const unsigned char[:, :] blue_channel,
    object output_rgb_buffer=None
):
    """
    Create a 24-bit RGB Pygame surface from separate color channels.

    The function combines three 2D uint8 channel arrays representing
    the red, green, and blue components of an image into a single
    RGB buffer. The resulting buffer is then wrapped directly in a
    Pygame surface.

    The input channels use `(width, height)` indexing, while the
    destination RGB buffer uses `(height, width, 3)` layout:

        RGB[y, x] = [R[x, y], G[x, y], B[x, y]]

    Channel values are copied without modification and remain in
    RGB order in the destination buffer.

    Parameters
    ----------
    red_channel : unsigned char[:, :]
        2D uint8 red channel with shape `(width, height)`.

    green_channel : unsigned char[:, :]
        2D uint8 green channel with shape `(width, height)`.

    blue_channel : unsigned char[:, :]
        2D uint8 blue channel with shape `(width, height)`.

    output_rgb_buffer : numpy.ndarray or memoryview, optional
        Pre-allocated writable uint8 RGB buffer with shape
        `(height, width, 3)`.

        If `None`, a new RGB buffer is allocated.

        Providing a reusable buffer can avoid repeated memory
        allocations when processing multiple images.

    Returns
    -------
    pygame.Surface
        A Pygame surface containing the image in RGB format.

        The surface is created directly from the RGB buffer using
        `pygame.frombuffer()`.

    Raises
    ------
    ValueError
        If the input channels do not have identical dimensions.

        If `output_rgb_buffer` does not have shape
        `(height, width, 3)`.

        If the RGB buffer cannot be initialized.

    TypeError
        If an input channel is not compatible with a 2D uint8
        memoryview.

        If `output_rgb_buffer` is not contiguous.

    Notes
    -----
    The three input channels must describe the same image and
    therefore must have identical `(width, height)` dimensions.

    The channel data is combined by the low-level
    `channels_to_surface24_c()` routine.

    The low-level operation is performed in-place on the destination
    RGB buffer and is parallelized over the image height using
    OpenMP.

    When a pre-allocated RGB buffer is supplied, it can be reused
    between calls to reduce allocation overhead.

    `pygame.frombuffer()` can use the existing RGB buffer directly,
    avoiding an additional pixel-data copy where supported.

    Example
    -------
    Extract the three channels from a Pygame surface and rebuild
    an RGB surface:

        red = pygame.surfarray.pixels_red(surface)
        green = pygame.surfarray.pixels_green(surface)
        blue = pygame.surfarray.pixels_blue(surface)

        rgb_surface = channels_to_surface24(
            red,
            green,
            blue
        )
    """

    cdef:
        Py_ssize_t w, h

        # Three bytes are required for each RGB pixel.
        unsigned char bytesize = 3

    try:
        # Input channel arrays use (width, height) indexing.
        w = red_channel.shape[0]
        h = red_channel.shape[1]

        # All three channels must describe exactly the same image.
        if (
            green_channel.shape[0] != w
            or blue_channel.shape[0] != w
            or green_channel.shape[1] != h
            or blue_channel.shape[1] != h
        ):
            raise ValueError(
                f"All input channels (R, G, B) must have the "
                f"same dimensions. "
                f"R={red_channel.shape}, "
                f"G={green_channel.shape}, "
                f"B={blue_channel.shape}."
            )

    except AttributeError:
        # A channel that cannot provide the expected memoryview
        # interface is not a valid 2D uint8 input.
        raise TypeError(
            "All input arrays or memoryviews must be "
            "2D NumPy arrays of type uint8."
        )

    cdef unsigned char[:, :, ::1] rgb_array

    try:
        # Reuse the supplied RGB buffer when available.
        # Otherwise allocate a new contiguous uint8 buffer.
        #
        # Input channels:
        #     (width, height)
        #
        # RGB destination:
        #     (height, width, 3)
        rgb_array = (
            empty(
                (h, w, bytesize),
                dtype=numpy.uint8
            )
            if output_rgb_buffer is None
            else output_rgb_buffer
        )

    except Exception as e:
        raise ValueError(
            f"Failed to initialize the temporary RGB buffer: {e}"
        )

    cdef Py_ssize_t height, width
    cdef unsigned char bytesize_

    # Retrieve the actual dimensions of the destination buffer.
    height = rgb_array.shape[0]
    width = rgb_array.shape[1]
    bytesize_ = rgb_array.shape[2]

    # Ensure that the destination contains exactly one RGB pixel
    # for every pixel in the input image.
    if (
        height != h
        or width != w
        or bytesize_ != bytesize
    ):
        raise ValueError(
            f"output_rgb_buffer must have the shape "
            f"({h}, {w}, {bytesize}), "
            f"got ({height}, {width}, {bytesize_})."
        )

    # A contiguous destination buffer is required because the
    # low-level routine writes directly to its underlying memory.
    if output_rgb_buffer is not None:
        if not output_rgb_buffer.flags['C_CONTIGUOUS']:
            raise TypeError(
                "Argument 'output_rgb_buffer' is not contiguous."
            )

    # Combine the three separate channels into the RGB buffer.
    #
    # Input:
    #     R[x, y], G[x, y], B[x, y]
    #
    # Output:
    #     RGB[y, x] = [R, G, B]
    channels_to_surface24_c(
        w,
        h,
        red_channel,
        green_channel,
        blue_channel,
        rgb_array
    )

    # Wrap the existing RGB buffer in a Pygame surface.
    #
    # frombuffer() can use the existing pixel memory directly,
    # avoiding an additional pixel-data copy.
    return frombuffer(
        rgb_array,
        (w, h),
        'RGB'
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
cdef inline void channels_to_surface24_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const unsigned char[:, :] red_channel,
    const unsigned char[:, :] green_channel,
    const unsigned char[:, :] blue_channel,
    unsigned char[:, :, ::1] dst_buffer
)nogil:
    """
    Combine separate R, G, and B channels into an RGB buffer.

    The input channels use `(width, height)` indexing, while the
    destination buffer uses `(height, width, 3)` layout.

    For each pixel `(i, j)`, the three channel values are copied to
    the corresponding RGB pixel:

        dst_buffer[j, i] = [
            red_channel[i, j],
            green_channel[i, j],
            blue_channel[i, j]
        ]

    Each destination pixel occupies three consecutive bytes:

        [R, G, B]

    Parameters
    ----------
    w : Py_ssize_t
        Image width in pixels.

    h : Py_ssize_t
        Image height in pixels.

    red_channel : unsigned char[:, :]
        2D uint8 red channel with shape `(w, h)`.

    green_channel : unsigned char[:, :]
        2D uint8 green channel with shape `(w, h)`.

    blue_channel : unsigned char[:, :]
        2D uint8 blue channel with shape `(w, h)`.

    dst_buffer : unsigned char[:, :, ::1]
        Writable RGB destination buffer with shape `(h, w, 3)`.
        The last dimension must be contiguous.

    Notes
    -----
    The operation writes directly into `dst_buffer`; no destination
    buffer is allocated by this function.

    Processing is parallelized over the image height using OpenMP
    `prange`. Each iteration processes an independent destination
    row, so no synchronization is required between iterations.

    The input channels are read through their memoryview strides,
    allowing non-contiguous channel arrays to be used.

    No intermediate channel arrays are created.
    """

    cdef:
        unsigned char *dst
        Py_ssize_t i, j

    # Process each image row independently.
    #
    # The destination uses (height, width, channels) indexing,
    # so `j` represents the row and `i` represents the column.
    for j in prange(
        h,
        schedule=SCHEDULE,
        num_threads=THREADS
    ):

        # Process every pixel in the current row.
        for i in range(w):

            # Get the address of the first byte of the destination
            # RGB pixel at position (j, i).
            dst = &dst_buffer[j, i, 0]

            # Combine the three separate channel values into one
            # consecutive RGB pixel.
            #
            # Input:
            #     channel[i, j]
            #
            # Output:
            #     dst_buffer[j, i, 0:3]
            dst[0] = red_channel[i, j]    # Red
            dst[1] = green_channel[i, j]  # Green
            dst[2] = blue_channel[i, j]   # Blue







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
cpdef object compare_png32bit(
    object surface1,
    object surface2,
    unsigned char threshold = 0
):
    """
    Compare two 24-bit or 32-bit Pygame surfaces and return a surface
    containing only pixels whose channel difference exceeds ``threshold``.

    The comparison is performed directly on the raw pixel buffers of
    the two Pygame surfaces.

    For each pixel, the maximum absolute difference between corresponding
    channels is computed:

        delta = max(
            abs(channel1[0] - channel2[0]),
            abs(channel1[1] - channel2[1]),
            abs(channel1[2] - channel2[2]),
            ...
        )

    A pixel is considered different when ``delta > threshold``.
    Pixels whose difference is less than or equal to ``threshold`` are
    cleared to zero in the output.

    A threshold of ``0`` performs an exact byte-for-byte comparison and
    uses ``memcmp()`` for maximum efficiency.

    Threshold range:

        - ``0``   : exact comparison
        - ``1``   : ignore differences of 1 or less
        - ``5``   : ignore small differences up to 5
        - ``10``  : ignore differences up to 10
        - ``25``  : ignore differences up to 25
        - ``255`` : only the maximum possible channel difference is detected

    The function supports:

        - 24-bit surfaces: BGR
        - 32-bit surfaces: BGRA

    Both surfaces must have:

        - The same width and height.
        - The same bytesize (3 or 4 bytes per pixel).
        - The same pitch.
        - Compatible raw buffers returned by ``get_buffer()``.

    The comparison is performed without the Python GIL and uses OpenMP
    parallelism to process pixels concurrently.

    Note:
        This function compares decoded pixel data contained in Pygame
        surfaces. PNG or JPEG compression is therefore irrelevant once
        the images have been loaded into surfaces.

        For 24-bit surfaces, the three bytes are interpreted as BGR.

        For 32-bit surfaces, the four bytes are interpreted as BGRA,
        including the alpha channel in the threshold comparison.

        The output contains the complete pixel from ``surface2`` when
        the pixel exceeds the specified threshold. Otherwise, all
        channels of that pixel are set to zero.

    :param surface1:
        Pygame surface used as the reference image.

    :param surface2:
        Pygame surface whose pixels are compared against ``surface1``.

    :param threshold:
        Maximum allowed per-channel difference before a pixel is
        considered different. Must be between 0 and 255.

    :return:
        A new 24-bit BGR or 32-bit BGRA Pygame surface containing the
        pixels from ``surface2`` whose maximum channel difference
        exceeds ``threshold``. Pixels within the threshold are zeroed.

    :raises TypeError:
        If either argument is not a ``pygame.Surface``.

    :raises ValueError:
        If the threshold is invalid, the surfaces have unsupported
        bytesizes, different dimensions, different bytesizes, different
        pitches, or incompatible raw buffers.
    """

    # Validate the first surface type before accessing its attributes.
    if not isinstance(surface1, pygame.Surface):
        raise TypeError(
            f"surface1 must be a pygame.Surface, "
            f"got {type(surface1).__name__}."
        )

    # Validate the second surface type before accessing its attributes.
    if not isinstance(surface2, pygame.Surface):
        raise TypeError(
            f"surface2 must be a pygame.Surface, "
            f"got {type(surface2).__name__}."
        )

    # Validate the threshold before entering the GIL-free section.
    #
    # ``threshold`` is an unsigned char, so values above 255 cannot
    # normally reach this point from a typed Cython call.
    if threshold > 255:
        raise ValueError(
            f"threshold must be between 0 and 255, got {threshold}."
        )

    cdef:
        Py_ssize_t w, h
        Py_ssize_t size, dst_size
        Py_ssize_t length
        Py_ssize_t i, index
        Py_ssize_t pitch, dst_pitch
        Py_ssize_t dst_w, dst_h

        unsigned char bytesize
        unsigned char dst_bytesize

        const unsigned char[::1] buffer1
        const unsigned char[::1] buffer2
        unsigned char[::1] diffs

        const unsigned char *src
        const unsigned char *cmp
        unsigned char *dst

        unsigned char delta
        unsigned char d

    # ------------------------------------------------------------------
    # Validate surface dimensions and pixel formats.
    # ------------------------------------------------------------------

    # Get the dimensions and pixel size of the reference surface.
    w = surface1.get_width()
    h = surface1.get_height()
    bytesize = surface1.get_bytesize()

    # Only 24-bit and 32-bit surfaces are supported.
    if bytesize not in (3, 4):
        raise ValueError(
            f"surface1 bytesize must be either 3 or 4, got {bytesize}."
        )

    # Get the dimensions and pixel size of the comparison surface.
    dst_w = surface2.get_width()
    dst_h = surface2.get_height()
    dst_bytesize = surface2.get_bytesize()

    # Only 24-bit and 32-bit surfaces are supported.
    if dst_bytesize not in (3, 4):
        raise ValueError(
            f"surface2 bytesize must be either 3 or 4, got {dst_bytesize}."
        )

    # Both surfaces must have identical dimensions.
    if w != dst_w or h != dst_h:
        raise ValueError(
            f"Source and destination dimensions must match. "
            f"Source=({w}, {h}), destination=({dst_w}, {dst_h})."
        )

    # Both surfaces must use the same number of bytes per pixel.
    if bytesize != dst_bytesize:
        raise ValueError(
            f"Source bytesize ({bytesize}) does not match "
            f"destination bytesize ({dst_bytesize})."
        )

    # ------------------------------------------------------------------
    # Obtain raw pixel buffers.
    # ------------------------------------------------------------------

    # Obtain a read-only byte-level view of the first surface.
    try:
        buffer1 = surface1.get_buffer()
    except (ValueError, pygame.error) as e:
        raise ValueError(
            "surface1 is not compatible with pygame.Surface.get_buffer()."
        ) from e

    # Obtain a read-only byte-level view of the second surface.
    try:
        buffer2 = surface2.get_buffer()
    except (ValueError, pygame.error) as e:
        raise ValueError(
            "surface2 is not compatible with pygame.Surface.get_buffer()."
        ) from e

    # Both raw buffers must contain the same number of bytes.
    size = buffer1.shape[0]
    dst_size = buffer2.shape[0]

    if size != dst_size:
        raise ValueError(
            f"Source size ({size}) does not match "
            f"destination size ({dst_size})."
        )

    # Get the number of bytes occupied by each image row.
    pitch = surface1.get_pitch()
    dst_pitch = surface2.get_pitch()

    # The pitch must match because pixels are accessed directly through
    # a single linear buffer.
    if pitch != dst_pitch:
        raise ValueError(
            f"Source pitch ({pitch}) does not match "
            f"destination pitch ({dst_pitch})."
        )

    # ------------------------------------------------------------------
    # Allocate the output buffer.
    # ------------------------------------------------------------------

    # Allocate a zero-initialized output buffer.
    #
    # Pixels that do not exceed the threshold are explicitly cleared
    # below, but zero initialization also guarantees that any unused
    # padding bytes remain zero.
    diffs = empty(
        size,
        dtype=numpy.uint8,
        order='C'
    )

    # ------------------------------------------------------------------
    # Perform the comparison without the Python GIL.
    # ------------------------------------------------------------------

    with nogil:

        # ==============================================================
        # Exact comparison
        #
        # When threshold == 0, no per-channel arithmetic is required.
        # memcmp() provides an efficient byte-for-byte comparison.
        # ==============================================================

        if threshold == 0:

            # ----------------------------------------------------------
            # 24-bit BGR
            # ----------------------------------------------------------
            if bytesize == 3:

                # Three bytes are processed for each pixel.
                length = size // 3

                for i in prange(
                    length,
                    schedule=SCHEDULE,
                    num_threads=THREADS
                ):
                    # Compute the byte offset of the current pixel.
                    index = i * 3

                    # Get pointers to the source, comparison and output
                    # pixels.
                    src = &buffer2[index]
                    cmp = &buffer1[index]
                    dst = &diffs[index]

                    # Compare the complete BGR pixel.
                    if memcmp(src, cmp, 3) != 0:

                        # Copy the pixel from surface2 when different.
                        memcpy(dst, src, 3)

                    else:

                        # Keep identical pixels transparent/zero.
                        memset(dst, 0, 3)

            # ----------------------------------------------------------
            # 32-bit BGRA
            # ----------------------------------------------------------
            else:

                # Four bytes are processed for each pixel.
                length = size >> 2

                for i in prange(
                    length,
                    schedule=SCHEDULE,
                    num_threads=THREADS
                ):
                    # Compute the byte offset of the current pixel.
                    # Multiplication by four is replaced by a bit shift.
                    index = i << 2

                    # Get pointers to the source, comparison and output
                    # pixels.
                    src = &buffer2[index]
                    cmp = &buffer1[index]
                    dst = &diffs[index]

                    # Compare the complete BGRA pixel.
                    if memcmp(src, cmp, 4) != 0:

                        # Copy the pixel from surface2 when different.
                        memcpy(dst, src, 4)

                    else:

                        # Keep identical pixels transparent/zero.
                        memset(dst, 0, 4)

        # ==============================================================
        # Threshold comparison
        #
        # A pixel is considered different when the maximum absolute
        # difference between corresponding channels exceeds threshold.
        # ==============================================================

        else:

            # ----------------------------------------------------------
            # 24-bit BGR
            # ----------------------------------------------------------
            if bytesize == 3:

                # Three bytes are processed for each pixel.
                length = size // 3

                for i in prange(
                    length,
                    schedule=SCHEDULE,
                    num_threads=THREADS
                ):
                    # Compute the byte offset of the current pixel.
                    index = i * 3

                    # Get pointers to the source, comparison and output
                    # pixels.
                    src = &buffer2[index]
                    cmp = &buffer1[index]
                    dst = &diffs[index]

                    # Compute the absolute difference of the blue channel.
                    if src[0] > cmp[0]:
                        delta = src[0] - cmp[0]
                    else:
                        delta = cmp[0] - src[0]

                    # Compute the absolute difference of the green channel.
                    if src[1] > cmp[1]:
                        d = src[1] - cmp[1]
                    else:
                        d = cmp[1] - src[1]

                    # Keep the largest channel difference.
                    if d > delta:
                        delta = d

                    # Compute the absolute difference of the red channel.
                    if src[2] > cmp[2]:
                        d = src[2] - cmp[2]
                    else:
                        d = cmp[2] - src[2]

                    # Keep the largest channel difference.
                    if d > delta:
                        delta = d

                    # Copy the complete pixel when the difference
                    # exceeds the requested threshold.
                    if delta > threshold:
                        memcpy(dst, src, 3)

                    else:
                        # Ignore pixels within the threshold.
                        memset(dst, 0, 3)

            # ----------------------------------------------------------
            # 32-bit BGRA
            # ----------------------------------------------------------
            else:

                # Four bytes are processed for each pixel.
                length = size >> 2

                for i in prange(
                    length,
                    schedule=SCHEDULE,
                    num_threads=THREADS
                ):
                    # Compute the byte offset of the current pixel.
                    # Multiplication by four is replaced by a bit shift.
                    index = i << 2

                    # Get pointers to the source, comparison and output
                    # pixels.
                    src = &buffer2[index]
                    cmp = &buffer1[index]
                    dst = &diffs[index]

                    # Compute the absolute difference of the blue channel.
                    if src[0] > cmp[0]:
                        delta = src[0] - cmp[0]
                    else:
                        delta = cmp[0] - src[0]

                    # Green channel.
                    if src[1] > cmp[1]:
                        d = src[1] - cmp[1]
                    else:
                        d = cmp[1] - src[1]

                    if d > delta:
                        delta = d

                    # Red channel.
                    if src[2] > cmp[2]:
                        d = src[2] - cmp[2]
                    else:
                        d = cmp[2] - src[2]

                    if d > delta:
                        delta = d

                    # Alpha channel.
                    if src[3] > cmp[3]:
                        d = src[3] - cmp[3]
                    else:
                        d = cmp[3] - src[3]

                    if d > delta:
                        delta = d

                    # Copy the complete BGRA pixel when the maximum
                    # channel difference exceeds the threshold.
                    if delta > threshold:
                        memcpy(dst, src, 4)

                    else:
                        # Ignore pixels within the threshold.
                        memset(dst, 0, 4)

    # ------------------------------------------------------------------
    # Create a Pygame surface directly from the output buffer.
    # ------------------------------------------------------------------

    # The format must match the byte ordering used by the raw buffers.
    return frombuffer(
        diffs,
        (w, h),
        'BGRA' if bytesize == 4 else 'BGR'
    )


# TODO: Add support for 8-bit and 16-bit unmapping.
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
cpdef np.ndarray[np.uint8_t, ndim=3] unmapping_array(
    const unsigned long[:, :] mapped_array,
    tmp_array = None,
    bint has_alpha = False
):
    """
    Convert a 2D array shape (w, h) of mapped pixel values obtained from `pixels2d()`
    into a 32-bit RGBA image.
    
    Only compatible with arrays representing 32-bit images.
    
    Pixels from a 24-bit Surface cannot be referenced using `pixels2d()`.
    All other Surface bit depths, including 8-bit, 16-bit, and 32-bit
    formats, can be referenced.
    
    A 24-bit Surface cannot be mapped to a 2D array. Therefore, when the
    mapped array represents a 32-bit image, each mapped pixel contains
    the complete RGBA pixel information.
    
    Parameters
    ----------
    mapped_array : const unsigned long[:, :]
        2D array containing mapped/packed pixel values. The array is
        indexed as (width, height).

    tmp_array : numpy.ndarray, optional
        Optional preallocated destination array.

        The array must have shape (height, width, 4), dtype uint8,
        and C-contiguous memory. The output image is always represented
        using 4 bytes per pixel (32-bit), with channels ordered as RGBA.

        If None, a new (height, width, 4) uint8 array is allocated.

    has_alpha : bint, default=False
        Indicates whether the mapped pixel values contain valid alpha
        information that should be preserved in the output image.
    
        If True, the alpha component is extracted from each mapped
        pixel value and copied to the output image.
    
        If False, the alpha component is considered invalid or unused,
        and the output alpha channel is set to 255 (fully opaque).

    Returns
    -------
    numpy.ndarray
        A 32-bit RGBA uint8 image with shape (height, width, 4).
        The channel order is [R, G, B, A].

    Raises
    ------
    ValueError
        If the temporary array cannot be created, if the destination
        array does not contain exactly 4 channels, or if its dimensions
        do not match the dimensions of `mapped_array`.

    Notes
    -----
    The dimensions of `mapped_array` are interpreted as
    (width, height), while the output NumPy image uses the
    (height, width, channels) layout required by the fast
    Pygame `frombuffer()` conversion path.
    
    The width and height are intentionally transposed in the
    output array to match the memory layout expected by
    `frombuffer()`. This allows the image buffer to be converted
    to a Pygame Surface directly, avoiding the slower
    `make_surface()` conversion. 

    The output image always contains 4 bytes per pixel. When
    `has_alpha` is False, the alpha channel is set to 255 for every
    pixel.
    """

    cdef:
        Py_ssize_t w, h
        unsigned char[:, :, ::1] unmapped_array

    # Get the dimensions of the mapped array.
    #
    # mapped_array uses (width, height), while the output image uses
    # the NumPy convention (height, width, channels).
    w = mapped_array.shape[0]
    h = mapped_array.shape[1]

    # Allocate a 32-bit RGBA destination array when no temporary
    # array has been provided.
    try:
        unmapped_array = (
            numpy.empty(
                (h, w, 4),
                dtype=numpy.uint8,
                order='C'
            )
            if tmp_array is None
            else tmp_array
        )

    except Exception as e:
        raise ValueError(
            f"Cannot create tmp array: {e}"
        ) from e

    cdef:
        Py_ssize_t un_w, un_h
        unsigned char un_bytesize

    # Get the dimensions and number of bytes per pixel of the
    # destination array.
    un_w = unmapped_array.shape[0]
    un_h = unmapped_array.shape[1]
    un_bytesize = unmapped_array.shape[2]

    # The output must always be a 32-bit image:
    #     4 channels × 8 bits = 32 bits per pixel.
    #
    # Channel order:
    #     [R, G, B, A]
    if un_bytesize != 4:
        raise ValueError(
            f"Unsupported bytesize: expected 4 bytes per pixel, "
            f"got {un_bytesize}."
        )

    # Validate that the destination dimensions match the mapped array.
    #
    # mapped_array:
    #     (width, height)
    #
    # unmapped_array:
    #     (height, width, 4)
    if un_w != h or un_h != w:
        raise ValueError(
            f"Array dimensions do not match: expected ({h}, {w}), "
            f"got ({un_w}, {un_h})."
        )

    # Convert each mapped pixel into its individual RGBA components.
    unmapping_array_c(
        w,
        h,
        mapped_array,
        unmapped_array,
        has_alpha
    )

    # Return the 32-bit RGBA image as a NumPy array.
    return numpy.asarray(
        unmapped_array,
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
cdef inline void unmapping_array_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const unsigned long[:, :] mapped_array,
    unsigned char[:, :, ::1] unmapped_array,
    const bint has_alpha
)nogil:
    """
    Convert mapped pixel values into a 32-bit RGBA image.

    Parameters
    ----------
    w : Py_ssize_t
        Width of the image in pixels.

    h : Py_ssize_t
        Height of the image in pixels.

    mapped_array : const unsigned long[:, :]
        2D array containing packed pixel values. The array is indexed
        as (x, y).

        The expected 32-bit mapped pixel layout is:

            0xAARRGGBB

        where each channel occupies 8 bits.

    unmapped_array : unsigned char[:, :, ::1]
        Destination 32-bit RGBA image using the layout:

            (height, width, 4)

        with channels ordered as:

            [R, G, B, A]

        The last dimension must be C-contiguous.

    has_alpha : bint
        Indicates whether the mapped pixel values contain an alpha
        channel.

        If True, the alpha value is extracted from bits 24-31.

        If False, the alpha value is set to 255 (fully opaque).

    Notes
    -----
    The mapped array uses (x, y) indexing, while the destination
    array uses the NumPy (y, x, channel) layout.

    The mapped value is decomposed as:

        0xAARRGGBB

        A = bits 24-31
        R = bits 16-23
        G = bits  8-15
        B = bits  0-7

    The function operates without the Python GIL and parallelizes
    image rows using OpenMP through `prange`.
    """

    cdef:
        Py_ssize_t i, j
        unsigned int mv
        unsigned char* dst

    # Process image rows in parallel.
    for j in prange(
        h,
        schedule=SCHEDULE,
        num_threads=THREADS
    ):


        # Process each pixel in the current row.
        for i in range(w):

            # Read the packed 32-bit mapped pixel value.
            mv = mapped_array[i, j]

            # Get a pointer to the first byte of the destination
            # pixel (R channel).
            dst = &unmapped_array[j, i, 0]

            # Extract the alpha channel from bits 24-31.
            # If the mapped format has no alpha, use 255 (opaque).
            dst[3] = ((mv >> 24) & 0xFF) if has_alpha else 255

            # Extract the red channel from bits 16-23.
            dst[0] = (mv >> 16) & 0xFF

            # Extract the green channel from bits 8-15.
            dst[1] = (mv >> 8) & 0xFF

            # Extract the blue channel from bits 0-7.
            dst[2] = mv & 0xFF



# TODO: Add support for 8-bit and 16-bit unmapping.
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
cpdef np.ndarray[np.uint32_t, ndim=2] mapping_array(
    const unsigned char[:, :, :] unmapped_array,
    tmp_array = None,
    bint has_alpha = False
):
    """
    Convert a 24-bit RGB or 32-bit RGBA image into a 2D array of
    32-bit mapped pixel values.

    Only compatible with arrays representing 32-bit images.
    
    Parameters
    ----------
    unmapped_array : const unsigned char[:, :, :]
        Input image array with shape (height, width, channels).
        The number of channels must be either 3 (RGB) or 4 (RGBA).

    tmp_array : numpy.ndarray, optional
        Optional preallocated destination array used to store the
        mapped pixel values.

        The array must have shape (width, height), dtype uint32,
        and C-contiguous memory.

        If None, a new uint32 array with shape (width, height)
        is allocated.

    has_alpha : bint, default=False
        Indicates whether the input image contains meaningful alpha
        information.

        If True, the alpha component is included in the mapped
        pixel value.

        If False, the alpha component is ignored and the mapped
        pixel is considered fully opaque.

    Returns
    -------
    numpy.ndarray
        A 2D uint32 array containing the mapped 32-bit pixel values
        with shape (width, height).

    Raises
    ------
    ValueError
        If the input image does not contain 3 or 4 channels, if
        either image dimension is less than 1, if the mapped array
        dimensions do not match the input image, or if the mapped
        array cannot be created.

    Notes
    -----
    The input image uses the NumPy layout:

        (height, width, channels)

    while the mapped array uses:

        (width, height)

    The output is stored as uint32 values so that each pixel can
    contain the complete 32-bit mapped pixel representation.

    The actual channel layout of the mapped value depends on the
    pixel format used by the mapping operation.
    """

    cdef:
        Py_ssize_t w, h
        unsigned char bytesize
        unsigned long[:, ::1] mapped_array
        Py_ssize_t m_w, m_h

    # Get the input image dimensions and number of channels.
    #
    # The input image follows the NumPy convention:
    #     (height, width, channels)
    h = unmapped_array.shape[0]
    w = unmapped_array.shape[1]
    bytesize = unmapped_array.shape[2]

    # Validate the number of channels.
    #
    # 3 channels = RGB
    # 4 channels = RGBA / 32-bit image
    if bytesize not in (3, 4):
        raise ValueError(
            f"Unsupported bytesize: expected 3 or 4 bytes per pixel, "
            f"got {bytesize}."
        )

    # Validate that the image dimensions are positive.
    if w < 1 or h < 1:
        raise ValueError(
            f"Invalid image dimensions: width and height must be "
            f"greater than 0, got ({w}, {h})."
        )

    try:
        # Allocate the 2D uint32 destination array when no temporary
        # array is provided.
        #
        # The mapped array intentionally uses (width, height) rather
        # than (height, width) to match the layout expected by the
        # corresponding Pygame pixel mapping operation.
        mapped_array = (
            numpy.empty(
                (w, h),
                dtype=numpy.uint32
            )
            if tmp_array is None
            else tmp_array
        )

    except Exception as e:
        raise ValueError(
            f"Cannot create mapped array: {e}"
        ) from e

    # Get the dimensions of the mapped destination array.
    m_w = mapped_array.shape[0]
    m_h = mapped_array.shape[1]

    # Validate that the mapped array dimensions match the input image.
    #
    # Input image:
    #     (height, width, channels)
    #
    # Mapped array:
    #     (width, height)
    if m_w != w or m_h != h:
        raise ValueError(
            f"Mapped array dimensions do not match: "
            f"expected ({w}, {h}), got ({m_w}, {m_h})."
        )

    # Convert the RGB/RGBA image into 32-bit mapped pixel values.
    mapping_array_c(
        w,
        h,
        unmapped_array,
        mapped_array,
        has_alpha
    )

    # Return the mapped uint32 array without creating an unnecessary
    # copy of the destination buffer.
    return numpy.asarray(
        mapped_array,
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
cdef inline void mapping_array_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const unsigned char [:, :, :] unmapped_array,
    unsigned long [:, ::1] mapped_array,
    const bint has_alpha
)nogil:


    cdef:
        Py_ssize_t i, j

        const unsigned char *r
        const unsigned char *g
        const unsigned char *b
        const unsigned char *a

    if has_alpha:
        for i in prange(w, schedule = SCHEDULE, num_threads = THREADS):

            for j in range(h):


                r = &unmapped_array[ j, i, 0 ]
                g = &unmapped_array[ j, i, 1 ]
                b = &unmapped_array[ j, i, 2 ]
                a = &unmapped_array[ j, i, 3 ]
                mapped_array[ i, j ] = (a[0] << 24) + (r[0] << 16) + (g[0] << 8) + b[0]

    else:
        for i in prange(w, schedule = SCHEDULE, num_threads = THREADS):

            for j in range(h):


                r = &unmapped_array[ j, i, 0 ]
                g = &unmapped_array[ j, i, 1 ]
                b = &unmapped_array[ j, i, 2 ]

                mapped_array[i, j] = (
                        <unsigned int>0xFF000000
                        | (<unsigned int>r[0] << 16)
                        | (<unsigned int>g[0] << 8)
                        | <unsigned int>b[0]
                )




# todo checks
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cpdef inline void blend_pixel_mapped_arrays(
    unsigned int [:, :] target_pixels,
    const unsigned int [:, :] blend_pixels,
    unsigned char special_flags = 0
):
    """
    Blend two 2D mapped arrays together (compatible with Pygame special flags).

    This function blends `target_pixels` and `blend_pixels` using the specified `special_flags`. 
    The blending operation is performed **in-place**, modifying `target_pixels` directly.

    Parameters
    ----------
    target_pixels : memoryview (unsigned int[:, :])
        A **2D Cython memoryview** (or a NumPy alpha_array converted via `numpy.asarray()`), where each element 
        represents a pixel with mapped RGB values. The blend will be applied directly to this alpha_array 
        (modifying it in-place).

    blend_pixels : memoryview (unsigned int[:, :])
        A **2D Cython memoryview** (or a NumPy alpha_array converted via `numpy.asarray()`), containing the 
        destination alpha_array pixels with mapped RGB values. This alpha_array provides the pixel data to blend 
        into `target_pixels`.

    special_flags : unsigned char, optional (default=0)
        A blending mode flag that determines how `target_pixels` and `blend_pixels` are combined.
        It supports values between `0-5` and is compatible with **Pygame BLEND flags**, such as:
            - `BLEND_RGB_ADD`  (1) → Additive blending
            - `BLEND_RGB_SUB`  (2) → Subtractive blending
            - `BLEND_RGB_MULT` (3) → Multiplicative blending
            - `BLEND_RGB_MIN`  (4) → Minimum value blending
            - `BLEND_RGB_MAX`  (5) → Maximum value blending
        If `special_flags = 0`, no blending is applied.

    Returns
    -------
    void
        The function modifies `target_pixels` in-place, so no value is returned.

    Raises
    ------
    TypeError
        - If `target_pixels` or `blend_pixels` is not a **Cython memoryview** or **NumPy alpha_array**.
    ValueError
        - If `target_pixels` and `blend_pixels` have different shapes.
        - If `special_flags` is outside the valid range `[0-5]`.

    Notes
    -----
    - This function is optimized for performance using Cython (`cpdef inline`).
    - The blending operation is applied directly to `target_pixels`, so ensure you pass a copy if you 
      need to retain the original data.
    - Compatible with Pygame's surface blending operations.

    Contributions
    -------------
    - **Enhancements & Documentation Improvements**: ChatGPT (OpenAI)
      - Added explicit input validation for memoryviews and NumPy arrays.
      - Improved error handling for mismatched shapes and invalid `special_flags` values.
      - Refactored docstring for clarity, readability, and consistency.
    """

    # Ensure inputs are memoryviews or NumPy arrays
    if not (is_type_memoryview(target_pixels) or isinstance(target_pixels, numpy.ndarray)) or \
            not (is_type_memoryview(blend_pixels) or isinstance(blend_pixels, numpy.ndarray)):
        raise TypeError("Both target_pixels and blend_pixels must be memoryviews or NumPy arrays.")

    # Ensure both arrays have the same shape
    if (<object>target_pixels).shape != (<object>blend_pixels).shape:
        raise ValueError(f"target_pixels shape {(<object>target_pixels).shape} "
                         f"does not match blend_pixels shape {(<object>blend_pixels).shape}.")

    # Ensure special_flags is a valid unsigned char (0-5)
    if not (0 <= special_flags <= 5):
        raise ValueError(f"Invalid special_flags value: {special_flags}. Must be between 0 and 5.")

    # Call the Cython function to perform the blending
    blend_pixel_mapped_arrays_c(target_pixels, blend_pixels, special_flags)


# todo checks
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cdef inline void blend_pixel_mapped_arrays_c(
    unsigned int [:, :] target_pixels,
    const unsigned int [:, :] blend_pixels,
    unsigned char special_flags = 0
    )nogil:


    # No exception checks, this is the core function and all the exception checks
    #  are made upon calling this function. If you are calling this function
    #  directly from cython code make sure to provides memoryviewslice and both alpha_array
    #  must be unsigned int with same shapes
    cdef:

        int c1, c2, c3, r1, g1, b1
        unsigned char r, g, b
        int i=0, j=0
        Py_ssize_t w = target_pixels.shape[0]
        Py_ssize_t h = target_pixels.shape[1]
        unsigned int * ind1
        const unsigned int * ind2

    with nogil:
        # BLEND_RGB_ADD
        if special_flags == 1:
            for i in prange(w, schedule=SCHEDULE, num_threads=THREADS):
                for j in range(h):
                    ind1 = &target_pixels[i, j]
                    ind2 = &blend_pixels[i, j]
                    c1 = ((ind1[0] >> 16) & 255) + ((ind2[0] >> 16) & 255)
                    c2 = ((ind1[0] >> 8) & 255) + ((ind2[0] >> 8) & 255)
                    c3 = (ind1[0] & 255) + (ind2[0] & 255)
                    r = c1 if c1 < 255 else 255
                    g = c2 if c2 < 255 else 255
                    b = c3 if c3 < 255 else 255
                    ind1[0] = (r << 16) + (g << 8) + b
        # BLEND_RGB_SUB
        elif special_flags == 2:
            for i in prange(w, schedule=SCHEDULE, num_threads=THREADS):
                for j in range(h):
                    ind1 = &target_pixels[i, j]
                    ind2 = &blend_pixels[i, j]
                    c1 = ((ind1[0] >> 16) & 255) - ((ind2[0] >> 16) & 255)
                    c2 = ((ind1[0] >> 8) & 255) - ((ind2[0] >> 8) & 255)
                    c3 = (ind1[0] & 255) - (ind2[0] & 255)
                    r = c1 if c1 > 0 else 0
                    g = c2 if c2 > 0 else 0
                    b = c3 if c3 > 0 else 0
                    ind1[0] = (r << 16) + (g << 8) + b
        # BLEND_RGB_MULT
        elif special_flags == 3:
            for i in prange(w, schedule=SCHEDULE, num_threads=THREADS):
                for j in range(h):
                    ind1 = &target_pixels[i, j]
                    ind2 = &blend_pixels[i, j]
                    c1 = (((ind1[0] >> 16) & 255) * ((ind2[0] >> 16) & 255)) >> 8
                    c2 = (((ind1[0] >> 8) & 255) * ((ind2[0] >> 8) & 255)) >> 8
                    c3 = ((ind1[0] & 255) * (ind2[0] & 255)) >> 8
                    r = c1 if c1 < 255 else 255
                    g = c2 if c2 < 255 else 255
                    b = c3 if c3 < 255 else 255
                    ind1[0] = (r << 16) + (g << 8) + b

        # BLEND_RGB_MIN
        elif special_flags == 4:
            for i in prange(w, schedule=SCHEDULE, num_threads=THREADS):
                for j in range(h):
                    ind1 = &target_pixels[i, j]
                    ind2 = &blend_pixels[i, j]
                    r1 = ((ind1[0] >> 16) & 255)
                    c1 = ((ind2[0] >> 16) & 255)
                    g1 = ((ind1[0] >> 8) & 255)
                    c2 = ((ind2[0] >> 8) & 255)
                    b1 = (ind1[0] & 255)
                    c3 = (ind2[0] & 255)
                    r1 = r1 if r1 < c1 else c1
                    g1 = g1 if g1 < c2 else c2
                    b1 = b1 if b1 < c3 else c3
                    ind1[0] = (r1 << 16) + (g1 << 8) + b1
        # BLEND_RGB_MAX
        elif special_flags == 5:
            for i in prange(w, schedule=SCHEDULE, num_threads=THREADS):
                for j in range(h):
                    ind1 = &target_pixels[i, j]
                    ind2 = &blend_pixels[i, j]
                    r1 = ((ind1[0] >> 16) & 255)
                    c1 = ((ind2[0] >> 16) & 255)
                    g1 = ((ind1[0] >> 8) & 255)
                    c2 = ((ind2[0] >> 8) & 255)
                    b1 = (ind1[0] & 255)
                    c3 = (ind2[0] & 255)
                    r1 = r1 if r1 > c1 else c1
                    g1 = g1 if g1 > c2 else c2
                    b1 = b1 if b1 > c3 else c3
                    ind1[0] = (r1 << 16) + (g1 << 8) + b1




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
cpdef tuple get_rgb_channel_means(
        object array3d
):
    """
    Compute the mean value of each RGB channel.

    The function calculates the mean pixel value independently for
    the red, green, and blue channels of an RGB image.

    Parameters
    ----------
    array3d : numpy.ndarray
        A 3D NumPy array representing an RGB image with shape
        (height, width, 3).

        The array must use one of the following dtypes:
            - numpy.uint8
            - numpy.float32

        The channel order must be:
            [R, G, B]

    Returns
    -------
    tuple
        A tuple containing:

            (mean_red, mean_green, mean_blue, pixel_count)

        where:

            mean_red
                Mean value of the red channel.

            mean_green
                Mean value of the green channel.

            mean_blue
                Mean value of the blue channel.

            pixel_count
                Total number of pixels in the image
                (height * width).

    Raises
    ------
    ValueError
        If `array3d` is not a NumPy array.

    ValueError
        If `array3d` does not have three dimensions or does not
        contain exactly three channels.

    ValueError
        If the array dtype is not `numpy.uint8` or `numpy.float32`.
    """

    # Ensure the input is a NumPy array.
    if not isinstance(array3d, np.ndarray):
        raise ValueError(
            "Input must be a NumPy ndarray."
        )

    # Validate the array dimensions and ensure that the last
    # dimension contains exactly three RGB channels.
    if array3d.ndim != 3 or array3d.shape[2] != 3:
        raise ValueError(
            f"Input array must have shape (height, width, 3), "
            f"got shape {array3d.shape}."
        )

    # Only uint8 and float32 RGB images are supported.
    if array3d.dtype not in (numpy.uint8, numpy.float32):
        raise ValueError(
            f"Input array must have dtype uint8 or float32, "
            f"got {array3d.dtype}."
        )

    # Compute the mean value of each RGB channel.
    return get_rgb_channel_means_c(array3d)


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
cdef tuple get_rgb_channel_means_c(
    object array3d
):
    """
    Compute the mean value of each RGB(A) channel.

    This Cython function computes the mean pixel value independently
    for the red, green, and blue channels of an RGB or RGBA image.

    The function supports both uint8 and float32 input arrays and
    uses OpenMP parallelization to improve performance on large images.

    This function is intended for use from Cython code.
    For Python-level usage, use `get_rgb_channel_means()` instead.

    Parameters
    ----------
    array3d : numpy.ndarray
        A 3D NumPy array representing an RGB or RGBA image with shape:

            (width, height, 3)
            (width, height, 4)

        The last dimension contains the image channels in the order:

            [R, G, B]
            [R, G, B, A]

        The array must have dtype `uint8` or `float32`.

    Returns
    -------
    tuple
        For an RGB image, returns:

            (mean_red, mean_green, mean_blue, pixel_count)

        For an RGBA image, returns:

            (mean_red, mean_green, mean_blue, mean_alpha, pixel_count)

        The channel means are returned as floats.

        `pixel_count` is the total number of pixels in the image
        (`width * height`).

    Raises
    ------
    ValueError
        If the input array does not have three dimensions, does not
        contain 3 or 4 channels, or does not use dtype `uint8`
        or `float32`.

    Notes
    -----
    The alpha channel is only included in the calculation when the
    input array contains four channels.

    The function releases the Python GIL while processing the image
    and uses OpenMP to parallelize the computation across image rows.
    """

    cdef:
        Py_ssize_t w, h
        unsigned char bytesize

    # Extract the image dimensions and number of channels.
    #
    # The expected layout is:
    #     (width, height, channels)
    w, h, bytesize = (<object>array3d).shape[:3]

    if w < 1:
        raise ValueError(
            f"Invalid width: expected a value greater than 0, got {w}."
        )

    if h < 1:
        raise ValueError(
            f"Invalid height: expected a value greater than 0, got {h}."
        )

    cdef:
        Py_ssize_t i, j
        Py_ssize_t c

        # Accumulators for the RGB(A) channel sums.
        float r = 0.0
        float g = 0.0
        float b = 0.0
        float a = 0.0

        # Memory views for the supported input dtypes.
        #
        # Only one of these views is initialized depending on the
        # dtype of `array3d`.
        const unsigned char[:, :, :] u_array = (
            array3d
            if (<object>array3d).dtype == 'uint8'
            else None
        )

        const float[:, :, :] f_array = (
            array3d
            if (<object>array3d).dtype == 'float32'
            else None
        )

    # Calculate the total number of pixels.
    c = w * h

    # Process float32 images using the float memory view.
    if (<object>array3d).dtype == 'float32':

        # Release the GIL while performing the CPU-intensive
        # channel accumulation.
        with nogil:
            # Parallelize processing by image rows.
            for j in range(h):
                for i in range(w):
                    # Accumulate the RGB channel values.
                    r += f_array[i, j, 0]
                    g += f_array[i, j, 1]
                    b += f_array[i, j, 2]

                    # Accumulate alpha when processing an RGBA image.
                    if bytesize == 4:
                        a += f_array[i, j, 3]

    # Process uint8 images using the unsigned-byte memory view.
    else:

        # Release the GIL while performing the CPU-intensive
        # channel accumulation.
        with nogil:
            # Parallelize processing by image rows.
            for j in range(h
            ):
                for i in range(w):
                    # Accumulate the RGB channel values.
                    r += u_array[i, j, 0]
                    g += u_array[i, j, 1]
                    b += u_array[i, j, 2]

                    # Accumulate alpha when processing an RGBA image.
                    if bytesize == 4:
                        a += u_array[i, j, 3]

    # Compute the reciprocal of the pixel count once.
    # Multiplication by the reciprocal is used instead of performing
    # a division for every channel.
    cdef float inv_c = <float>1.0 / c

    # Return RGB means, and include the alpha mean for RGBA images.
    if bytesize == 4:
        return (
            r * inv_c,
            g * inv_c,
            b * inv_c,
            a * inv_c,
            c
        )

    return (
        r * inv_c,
        g * inv_c,
        b * inv_c,
        c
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
cpdef inline im_stats_with_alpha analyze_image_channels(
    object source_array
):
    """
    Compute normalized mean and population standard deviation for each
    image channel.

    The function analyzes an RGB or RGBA image and computes the mean and
    population standard deviation independently for each channel.

    Supported input dtypes are `uint8` and `float32`. Statistics produced
    from `uint8` images are normalized from the range [0, 255] to
    [0.0, 1.0]. `float32` images are assumed to already contain normalized
    values in the range [0.0, 1.0].

    Parameters
    ----------
    source_array : numpy.ndarray
        A 3-dimensional NumPy array representing an RGB or RGBA image with
        shape:

            (width, height, 3)
            (width, height, 4)

        The last dimension contains the channels in the following order:

            RGB  -> [R, G, B]
            RGBA -> [R, G, B, A]

        Supported dtypes are:

            - `uint8`
            - `float32`

    Returns
    -------
    im_stats_with_alpha
        A structure containing the normalized mean and population standard
        deviation for each channel.

        For RGB images, the alpha statistics are set to 0.0.

        The structure contains:

            red_mean
                Mean value of the red channel.

            red_std_dev
                Population standard deviation of the red channel.

            green_mean
                Mean value of the green channel.

            green_std_dev
                Population standard deviation of the green channel.

            blue_mean
                Mean value of the blue channel.

            blue_std_dev
                Population standard deviation of the blue channel.

            alpha_mean
                Mean value of the alpha channel for RGBA images.
                Set to 0.0 for RGB images.

            alpha_std_dev
                Population standard deviation of the alpha channel for
                RGBA images. Set to 0.0 for RGB images.

        All returned statistics are normalized to [0.0, 1.0].

    Raises
    ------
    TypeError
        If the input dtype is not `uint8` or `float32`.

    ValueError
        If `source_array` does not provide a valid 3-dimensional image
        shape, contains a channel count other than 3 or 4, or has a
        zero-sized dimension.

    ValueError
        If the internal pixel count returned by the channel-mean
        calculation is zero.

    Notes
    -----
    The population standard deviation is calculated as:

        sqrt(sum((x - mean)^2) / pixel_count)

    The alpha channel is processed only for RGBA images.

    The pixel-processing loops execute without the Python GIL.
    """

    cdef:
        Py_ssize_t w
        Py_ssize_t h
        unsigned char num_channels

    # Extract the image dimensions and channel count.
    # Access is protected because invalid Python objects or dimensions
    # can raise exceptions before the explicit validation below.
    try:
        w = source_array.shape[0]
        h = source_array.shape[1]
        num_channels = source_array.shape[2]
        array_type = source_array.dtype

    except (AttributeError, IndexError, TypeError) as e:
        raise ValueError(
            "Invalid source_array: expected a 3-dimensional NumPy array "
            "with shape (width, height, channels). "
            f"Unable to retrieve array shape or dtype: {e}"
        ) from e

    # RGB and RGBA are the only supported image formats.
    if num_channels not in (3, 4):
        raise ValueError(
            f"Invalid number of channels: {num_channels}. "
            "Expected 3 (RGB) or 4 (RGBA)."
        )

    # Reject empty images before entering the statistical calculations.
    if w < 1:
        raise ValueError(
            f"Invalid width: expected a value greater than 0, got {w}."
        )

    if h < 1:
        raise ValueError(
            f"Invalid height: expected a value greater than 0, got {h}."
        )

    # Only uint8 and float32 images are supported.
    if array_type not in ('uint8', 'float32'):
        raise TypeError(
            f"Invalid image array dtype: {array_type}. "
            "Supported dtypes are uint8 and float32."
        )

    cdef:
        # Structure containing the final normalized channel statistics.
        im_stats_with_alpha rgba_stats

        # Number of pixels processed by the channel-mean calculation.
        Py_ssize_t c

        # Image traversal indices.
        Py_ssize_t i, j

        # Channel means.
        float mean_r
        float mean_g
        float mean_b
        float mean_a

        # Accumulated squared deviations from the channel means.
        float dev_r = 0.0
        float dev_g = 0.0
        float dev_b = 0.0
        float dev_a = 0.0

        # Population standard deviations.
        float std_dev_r
        float std_dev_g
        float std_dev_b
        float std_dev_a

        # Typed views used to access the image data without Python-level
        # indexing overhead inside the GIL-free processing loops.
        const unsigned char[:, :, :] uint8_array
        const float[:, :, :] float32_array

    # Bind the uint8 memory view only when the input uses uint8 data.
    # The assignment is performed conditionally so that the incompatible
    # memory-view conversion is never attempted for float32 input.
    try:
        uint8_array = (
            source_array
            if array_type == 'uint8'
            else None
        )
    except Exception as e:
        raise ValueError(
            f"Unable to process the source array as uint8. "
            f"Error: {e}"
        ) from e

    # Bind the float32 memory view only when the input uses float32 data.
    try:
        float32_array = (
            source_array
            if array_type == 'float32'
            else None
        )
    except Exception as e:
        raise ValueError(
            f"Unable to process the source array as float32. "
            f"Error: {e}"
        ) from e

    # Initial pixel count. The channel-mean helper returns the effective
    # count it used, which is subsequently used for normalization.
    c = w * h

    # Calculate the channel means. RGB and RGBA use different return
    # signatures because RGBA images include an alpha channel.
    if num_channels == 3:
        mean_r, mean_g, mean_b, c = get_rgb_channel_means_c(
            source_array
        )
    else:
        mean_r, mean_g, mean_b, mean_a, c = get_rgb_channel_means_c(
            source_array
        )

    # Avoid division by zero when calculating the standard deviations.
    if c < 1:
        raise ValueError(
            "Internal pixel count cannot be zero."
        )

    # The following loops only perform typed numeric operations, allowing
    # the Python GIL to remain released during the image traversal.
    # with nogil:

    if array_type == 'uint8':

        # Accumulate squared deviations for uint8 channel values.
        for i in range(w):

            for j in range(h):

                dev_r += (
                    uint8_array[i, j, 0] - mean_r
                ) * (
                    uint8_array[i, j, 0] - mean_r
                )

                dev_g += (
                    uint8_array[i, j, 1] - mean_g
                ) * (
                    uint8_array[i, j, 1] - mean_g
                )

                dev_b += (
                    uint8_array[i, j, 2] - mean_b
                ) * (
                    uint8_array[i, j, 2] - mean_b
                )

                # Accumulate alpha deviations only for RGBA images.
                if num_channels == 4:
                    dev_a += (
                        uint8_array[i, j, 3] - mean_a
                    ) * (
                        uint8_array[i, j, 3] - mean_a
                    )

    else:

        # Accumulate squared deviations for float32 channel values.
        for i in range(w):

            for j in range(h):

                dev_r += (
                    float32_array[i, j, 0] - mean_r
                ) * (
                    float32_array[i, j, 0] - mean_r
                )

                dev_g += (
                    float32_array[i, j, 1] - mean_g
                ) * (
                    float32_array[i, j, 1] - mean_g
                )

                dev_b += (
                    float32_array[i, j, 2] - mean_b
                ) * (
                    float32_array[i, j, 2] - mean_b
                )

                # Accumulate alpha deviations only for RGBA images.
                if num_channels == 4:
                    dev_a += (
                        float32_array[i, j, 3] - mean_a
                    ) * (
                        float32_array[i, j, 3] - mean_a
                    )

    # Compute the reciprocal once so that each standard-deviation
    # calculation avoids an additional division.
    cdef float inv_c = <float>1.0 / c

    # Population standard deviation:
    # sqrt(sum((x - mean)^2) / pixel_count)
    std_dev_r = sqrt(dev_r * inv_c)
    std_dev_g = sqrt(dev_g * inv_c)
    std_dev_b = sqrt(dev_b * inv_c)

    if num_channels == 4:
        std_dev_a = sqrt(dev_a * inv_c)

    # uint8 values are stored in [0, 255], so convert their statistics
    # to the normalized [0.0, 1.0] range.
    if array_type == 'uint8':

        rgba_stats.red_mean = mean_r * c_1_255
        rgba_stats.red_std_dev = std_dev_r * c_1_255

        rgba_stats.green_mean = mean_g * c_1_255
        rgba_stats.green_std_dev = std_dev_g * c_1_255

        rgba_stats.blue_mean = mean_b * c_1_255
        rgba_stats.blue_std_dev = std_dev_b * c_1_255

        if num_channels == 4:
            rgba_stats.alpha_mean = mean_a * c_1_255
            rgba_stats.alpha_std_dev = std_dev_a * c_1_255
        else:
            # RGB images have no alpha channel.
            rgba_stats.alpha_mean = <float>0.0
            rgba_stats.alpha_std_dev = <float>0.0

    else:

        # float32 input is already expected to contain normalized values.
        rgba_stats.red_mean = mean_r
        rgba_stats.red_std_dev = std_dev_r

        rgba_stats.green_mean = mean_g
        rgba_stats.green_std_dev = std_dev_g

        rgba_stats.blue_mean = mean_b
        rgba_stats.blue_std_dev = std_dev_b

        if num_channels == 4:
            rgba_stats.alpha_mean = mean_a
            rgba_stats.alpha_std_dev = std_dev_a
        else:
            # RGB images have no alpha channel.
            rgba_stats.alpha_mean = <float>0.0
            rgba_stats.alpha_std_dev = <float>0.0

    return rgba_stats
