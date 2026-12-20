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



import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"

# NUMPY IS REQUIRED
import pygame
from pygame import Surface
from pygame.image import frombuffer

try:
    import numpy
    from numpy import ndarray, zeros, empty, uint8, int32, float64, float32, \
        dstack, full, ones, asarray, ascontiguousarray, full_like, add, putmask,\
        int16, arange, repeat, newaxis, sum, divide
except ImportError:
    print("\n<numpy> library is missing on your system."
          "\nTry: \n   C:\\pip install numpy on a window command prompt.")
    raise SystemExit

try:
    cimport cython
    from cython.parallel cimport prange

except ImportError:
    raise ImportError("\n<cython> library is missing on your system."
          "\nTry: \n   C:\\pip install cython on a window command prompt.")

try:
    from cpython cimport PyObject_CallFunctionObjArgs, PyObject, \
            PyList_SetSlice, PyObject_HasAttr, PyObject_IsInstance, \
            PyObject_CallMethod, PyObject_CallObject
except ImportError:
    raise ImportError("\n<cython> library is missing on your system."
          "\nTry: \n   C:\\pip install cython on a window command prompt.")

from PygameShader.config import OPENMP, THREAD_NUMBER
from PygameShader.misc cimport is_uint8
from PygameShader.misc cimport is_type_memoryview

from libc.math cimport sqrtf as sqrt, atan2f as atan2, M_PI
from libc.stdio cimport printf
from libc.string cimport memcpy, memset
from libc.stdlib cimport malloc, free

cdef int THREADS = 1

if OPENMP:
     THREADS = THREAD_NUMBER

DEF SCHEDULE = 'static'

cdef const unsigned char [::1] GAUSS_KERNEL_SEPARABLE_CHAR = numpy.array(
    [1, 4, 6, 4, 1], dtype=numpy.uint8
)


cdef float[::1] GAUSS_KERNEL_SEPARABLE = numpy.array(
    [<float>(1.0/16.0), <float>(4.0/16.0),
     <float>(6.0/16.0), <float>(4.0/16.0), <float>(1.0/16.0)], dtype=numpy.float32)

cdef unsigned int [::1] GAUSS_KERNEL_Q8 = (
    numpy.asarray(GAUSS_KERNEL_SEPARABLE) * <float>256.0).astype(numpy.uint32
    )

# kernel definition
GAUSS_KERNEL_5x5 = numpy.array(
    (
        [ 1.0, 4.0, 6.0, 4.0, 1.0 ],
        [ 4.0, 16.0, 24.0, 16.0, 4.0 ],
        [ 6.0, 24.0, 36.0, 24.0, 6.0 ],
        [ 4.0, 16.0, 24.0, 16.0, 4.0 ],
        [ 1.0, 4.0, 6.0, 4.0, 1.0 ]
    )).astype(dtype = float32, order = 'C')

cdef float[ :, ::1 ] GAUSS_KERNEL = divide(GAUSS_KERNEL_5x5, sum(GAUSS_KERNEL_5x5), dtype = float32)


cdef float [:, :] CANNY_GY = numpy.array(([-1, 0, 1],
                               [-2, 0, 2],
                               [-1, 0, 1]), dtype=float32)
cdef float [:, :] CANNY_GX = numpy.array(([-1, -2, -1],
                               [0, 0, 0],
                               [1, 2, 1]), dtype=float32)

cdef unsigned short GAUSSIAN_KERNEL_1D[5]

GAUSSIAN_KERNEL_1D[0] = 1
GAUSSIAN_KERNEL_1D[1] = 4
GAUSSIAN_KERNEL_1D[2] = 6
GAUSSIAN_KERNEL_1D[3] = 4
GAUSSIAN_KERNEL_1D[4] = 1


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
@cython.final
cpdef inline void blur(
    object surface_,
    unsigned char npass=1
):
    """
    Apply an in-place separable Gaussian blur to a Pygame surface.

    The function applies a 5x5 Gaussian blur using a separable
    convolution. Each blur iteration consists of two 1D passes:

        1. Horizontal convolution.
        2. Vertical convolution.

    The actual image processing is performed by the optimized
    Cython backend ``blur3d_c``.

    Parameters
    ----------
    surface_ : pygame.Surface
        Input and output Pygame surface.

        The surface must provide a compatible 3D RGB pixel view.
        24-bit RGB and 32-bit RGBA surfaces are supported when
        ``get_view('3')`` is available.

        Only the first three channels (R, G, B) are processed.
        If the surface contains an alpha channel, it is left unchanged.

        The surface is modified in place.

    npass : unsigned char, optional
        Number of Gaussian blur iterations to apply.

        Each iteration performs one horizontal and one vertical
        convolution using the fixed 5x5 separable Gaussian kernel.

        A larger value produces a progressively wider and smoother
        blur.

        Must be greater than zero.
        The default value is ``1``.

    Returns
    -------
    void
        The input surface is modified in place.

    Raises
    ------
    TypeError
        Raised if ``surface_`` is not a ``pygame.Surface``.

    ValueError
        Raised if the surface does not provide a compatible 3D RGB
        pixel view.

    Notes
    -----
    The Gaussian kernel used by ``blur3d_c`` is:

        [1, 4, 6, 4, 1] / 16

    The kernel is separable, reducing the computational complexity
    of the 5x5 convolution by performing two 1D convolutions.

    The pixel data is accessed directly through Pygame's ``'3'``
    memory view, avoiding an explicit NumPy pixel-data copy.

    Examples
    --------
    Apply one blur iteration::

        blur(surface)

    Apply three blur iterations::

        blur(surface, 3)
    """

    # ---------------------------------------------------------------
    # Validate the input object before attempting to access its
    # pixel buffer.
    # ---------------------------------------------------------------
    if isinstance(surface_, pygame.Surface):
        pass
    else:
        raise TypeError(
            "\nArgument surface_ must be a pygame.Surface type, got %s "
            % type(surface_)
        )

    # ---------------------------------------------------------------
    # At least one blur iteration is required.
    #
    # A value of zero would cause blur3d_c() to perform no processing.
    # ---------------------------------------------------------------
    if npass == 0:
        raise ValueError(
            "Argument npass must be greater than 0"
        )

    # ---------------------------------------------------------------
    # Declare a 3D uint8 memoryview for the RGB pixel data.
    #
    # The memoryview references the Pygame surface pixel buffer
    # directly, allowing the Cython backend to modify the surface
    # without creating an intermediate image array.
    # ---------------------------------------------------------------
    cdef unsigned char[:, :, :] rgb_array

    # ---------------------------------------------------------------
    # Request a 3D RGB view of the surface.
    #
    # Pygame raises an exception when the surface format cannot
    # provide the requested view.
    # ---------------------------------------------------------------
    try:
        rgb_array = surface_.get_view('3')

    except Exception as e:
        raise ValueError(
            "\nCannot reference source pixels into a 3D array.\n%s"
            % e
        )

    # ---------------------------------------------------------------
    # Apply the separable Gaussian blur in place.
    #
    # blur3d_c() performs the horizontal and vertical convolution
    # passes for each requested iteration.
    # ---------------------------------------------------------------
    blur3d_c(
        rgb_array,
        npass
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
cpdef inline void blur3d(
    unsigned char[:, :, :] rgb_array,
    unsigned char npass=1
):
    """
    Apply an in-place separable 5x5 Gaussian blur to an RGB/RGBA image.

    This function is the Python-exposed wrapper around the optimized
    C-level implementation ``blur3d_c``.

    The blur uses a separable Gaussian kernel, applying two 1D
    convolution passes for each iteration:

        1. Horizontal convolution.
        2. Vertical convolution.

    Using a separable kernel reduces the computational cost compared
    with applying the complete 5x5 kernel directly.

    Parameters
    ----------
    rgb_array : unsigned char[:, :, :]
        Three-dimensional uint8 image buffer with shape
        ``(height, width, channels)``.

        Supported formats are:

            RGB  -> (height, width, 3)
            RGBA -> (height, width, 4)

        Only the first three channels (R, G and B) are processed.
        If a fourth alpha channel is present, it is left unchanged.

        The array is modified in place.

        The memoryview does not require the input array to be
        C-contiguous. The underlying ``blur3d_c`` implementation
        accesses the array according to its memory layout.

    npass : unsigned char, optional
        Number of Gaussian blur iterations to apply.

        Each iteration performs one horizontal and one vertical
        convolution.

        Must be greater than zero.
        The default value is ``1``.

        Because the parameter is an ``unsigned char``, its representable
        range is 0 to 255.

    Returns
    -------
    void
        The input array is modified in place.

    Raises
    ------
    ValueError
        Raised if ``npass`` is zero.

    ValueError
        Raised if the input array does not contain exactly three or
        four channels.

    Notes
    -----
    The Gaussian kernel used by ``blur3d_c`` is:

        [1, 4, 6, 4, 1] / 16

    The kernel is separable, so each blur iteration consists of one
    horizontal and one vertical convolution.

    Only RGB channels are modified. For an RGBA array, the alpha
    channel is preserved.

    The wrapper performs only lightweight validation. The actual
    image processing is delegated to ``blur3d_c``.

    Examples
    --------
    Apply one Gaussian blur iteration::

        blur3d(rgb_array)

    Apply three blur iterations::

        blur3d(rgb_array, 3)

    Apply the blur directly to an RGBA array while preserving alpha::

        blur3d(rgba_array, 2)
    """

    cdef:
        Py_ssize_t width
        Py_ssize_t height
        Py_ssize_t channels

    # ---------------------------------------------------------------
    # Retrieve the dimensions of the input 3D memoryview.
    #
    # The expected layout is:
    #
    #     (height, width, channels)
    #
    # The actual memory layout may be non-contiguous.
    # ---------------------------------------------------------------
    height = rgb_array.shape[0]
    width = rgb_array.shape[1]
    channels = rgb_array.shape[2]

    # ---------------------------------------------------------------
    # Only RGB and RGBA images are supported.
    #
    # The underlying blur implementation processes only the first
    # three channels. A fourth channel, when present, is preserved.
    # ---------------------------------------------------------------
    if channels != 3 and channels != 4:
        raise ValueError(
            "\nIncorrect number of channels. "
            "Only RGB or RGBA formats are supported."
        )

    # ---------------------------------------------------------------
    # At least one blur iteration is required.
    #
    # npass is unsigned, therefore the only invalid value is zero.
    # ---------------------------------------------------------------
    if npass == 0:
        raise ValueError(
            "Argument npass must be greater than 0"
        )

    # ---------------------------------------------------------------
    # Delegate the actual Gaussian convolution to the optimized
    # C-level implementation.
    #
    # blur3d_c() performs the horizontal and vertical convolution
    # passes and modifies rgb_array in place.
    # ---------------------------------------------------------------
    blur3d_c(
        rgb_array,
        npass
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
@cython.final
cpdef void blur1d(
        unsigned char [::1] bgr_array,
        const unsigned int width,
        const unsigned int height,
        unsigned int npass = 1,
        bint format_32 = False
):
    """
    Apply an in-place Gaussian blur to a 1D image buffer (BGR or BGRA).

    This function acts as a **safe Python-level wrapper** around a low-level
    optimized Cython blur implementation (`blur1d_c`). It validates input
    parameters, ensures buffer consistency, allocates a temporary working
    buffer, and then delegates the computation.

    The image is assumed to be stored as a **flat 1D contiguous array**
    representing either:
        - BGR format (3 bytes per pixel), or
        - BGRA format (4 bytes per pixel if `format_32=True`)

    The blur is applied using a separable **Gaussian kernel** in multiple passes.

    Parameters
    ----------
    bgr_array : 1D memoryview (uint8)
        Flat pixel buffer containing image data in BGR or BGRA format.

    width : int
        Image width in pixels.

    height : int
        Image height in pixels.

    npass : int, optional
        Number of blur iterations. If <= 0, defaults to 1.

    format_32 : bool, optional
        If True, treats input as BGRA (4 channels). Otherwise BGR (3 channels).

    Returns
    -------
    None
        The operation is performed in-place.

    Raises
    ------
    ValueError
        If buffer size does not match expected width × height × channels.

    Notes
    -----
    - A temporary buffer is allocated for intermediate results.
    - The function performs strict size validation to prevent memory corruption.
    - Delegates actual computation to `blur1d_c` for performance.
    """

    # Ensure at least one blur pass
    if npass <= 0:
        npass = 1

    cdef:
        Py_ssize_t bytesize = 4 if format_32 else 3
        Py_ssize_t expected = width * height * bytesize
        Py_ssize_t length

    # Safely get buffer length
    try:
        length = len(bgr_array)
    except Exception as e:
        raise ValueError(f"\nArray length is 'undefined'.\n{e}")

    # Validate buffer matches expected image size
    if length != expected:
        raise ValueError(
            f"Invalid buffer size: length={length}, expected={expected} "
            f"(width={width}, height={height}, channels={bytesize})"
        )

    cdef:
        # Temporary buffer used during convolution passes
        unsigned char[::1] temp = numpy.empty_like(bgr_array)

    # Delegate computation to optimized C kernel
    blur1d_c(bgr_array, temp, width, height, npass, format_32)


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
cpdef unsigned char [::1] blur1d_cp(
        const unsigned char [::1] bgr_array,
        const unsigned int width,
        const unsigned int height,
        unsigned int npass = 1,
        bint format_32     = False
):
    """
    Apply a multi-pass Gaussian blur to a flat BGR/BGRA image buffer (copy).

    This function wraps a low-level C implementation and performs validation
    before applying a separable Gaussian blur to a **1D interleaved uint8 buffer**
    representing a 2D image.

    The buffer is interpreted as:
        - BGR  (3 bytes per pixel) if format_32=False
        - BGRA (4 bytes per pixel) if format_32=True

    The blur is applied in multiple passes (horizontal + vertical), increasing
    the blur strength with `npass`.

    The input buffer is not modified; a new blurred buffer is returned.

    Parameters
    ----------
    bgr_array : uint8[::1]
        Flat, contiguous image buffer (interleaved BGR/BGRA).

    width : unsigned int
        Image width in pixels.

    height : unsigned int
        Image height in pixels.

    npass : unsigned int, optional
        Number of blur passes (default: 1). Must be > 0.

    format_32 : bint, optional
        If True, buffer is interpreted as BGRA (4 channels).
        If False, interpreted as BGR (3 channels).

    Returns
    -------
    unsigned char[::1]
        New buffer containing the blurred image data.

    Raises
    ------
    AssertionError
        If npass <= 0.

    ValueError
        If buffer length is invalid or inconsistent with width/height.
    """

    # Ensure a valid number of blur passes
    assert npass > 0, "\nArgument npass must be > 0, got %s " % npass

    cdef:
        Py_ssize_t length = 0
        # Determine number of bytes per pixel (3 = BGR, 4 = BGRA)
        int bytesize = 4 if format_32 else 3

    # Safely retrieve buffer length (supports memoryviews and numpy arrays)
    try:
        length = len(bgr_array)
    except Exception as e:
        raise ValueError("\nArray length is 'undefined'.\n%s " % e)

    cdef bint is_contiguous = bgr_array.is_c_contig()

    # The source RGB view must be C-contiguous because pixel data
    # is accessed directly through pointers inside the processing loop.
    # A non-contiguous buffer would make pointer arithmetic invalid
    # and could lead to incorrect memory access.
    if not is_contiguous:
        raise ValueError(
            "Expected a C-contiguous RGB buffer."
        )

    # Validate buffer size consistency:
    # Expected size = width * height * bytes per pixel
    if width * height * bytesize != length:
        raise ValueError(
            "\nBuffer size mismatch: expected %d, got %d"
            % (width * height * bytesize, length)
        )

    # Delegate to optimized C-level implementation
    return blur1d_cp_c(bgr_array, width, height, npass, format_32)




# @cython.optimize.unpack_method_calls(True)
# @cython.binding(False)
# @cython.boundscheck(False)
# @cython.wraparound(False)
# @cython.nonecheck(False)
# @cython.cdivision(True)
# @cython.profile(False)
# @cython.initializedcheck(False)
# @cython.exceptval(check=False)
# @cython.optimize.use_switch(True)
# @cython.cfunc
# @cython.final
# cdef inline void non_max_suppression(
#          unsigned char [:, :, :] rgb_array,
#          unsigned char [:, ::1] angles):
#
#     """
#     Perform Non-Maximum Suppression (NMS) as part of the Canny edge detection algorithm.
#
#     Non-Maximum Suppression (NMS) refines detected edges by preserving only the most significant
#     gradient magnitudes along the gradient direction, while suppressing weaker neighboring pixels.
#     This step helps in **thinning the edges**, ensuring that detected edges are **sharp and well-defined**.
#
#     ### How It Works:
#     - Each pixel's **gradient magnitude and orientation** is evaluated.
#     - The pixel is compared with its **two neighboring pixels along the gradient direction**.
#     - If the current pixel is not the local maximum, it is suppressed (set to zero).
#
#     ### Parameters:
#     - **rgb_array** (*numpy.ndarray* or *memoryview slice*, `shape=(w, h, 3)`, `dtype=uint8`):
#       - The **grayscale or RGB image** where non-maximum suppression is applied.
#       - The input image should already have **gradient magnitude values** computed.
#     - **angles** (*numpy.ndarray* or *memoryview slice*, `shape=(w, h)`, `dtype=uint8`):
#       - Stores **gradient directions** (angles) for each pixel.
#       - Typically quantized into **four discrete directions** (0°, 45°, 90°, 135°).
#
#     ### Returns:
#     - **void**:
#       - The function operates **in-place**, modifying `rgb_array` directly.
#
#     ### Notes:
#     - This function is a critical step in **Canny edge detection** for refining edges.
#     - It assumes that **gradient magnitudes** are already computed in `rgb_array`.
#     - **Edges are preserved only if they are local maxima** along their gradient direction.
#     - The `angles` array should be in **quantized form** (e.g., 0, 45, 90, 135 degrees).
#     """
#
#
#     cdef Py_ssize_t w, h, bit_size
#     w, h, bit_size = rgb_array.shape[:3]
#
#     cdef:
#         int i, j
#         float angle
#         unsigned char value_to_compare
#
#
#     with nogil:
#
#         for i in prange(0, w - 1, schedule=SCHEDULE, num_threads=THREADS):
#
#             for j in range(1, h - 1):
#
#                 angle = angles[i, j]
#
#                 if (<float>0.0 <= angle < <float>22.5) or (<float>157.5 <= angle <= <float>180.0):
#                     value_to_compare = max(rgb_array[ i, j - 1, 0], rgb_array[ i, j + 1, 0 ])
#
#                 elif <float>22.5 <= angle < <float>67.5:
#                     value_to_compare = max(rgb_array[ i - 1, j - 1, 0 ], rgb_array[ i + 1, j + 1, 0 ])
#
#                 elif <float>67.5 <= angle < <float>112.5:
#                     value_to_compare = max(rgb_array[ i - 1, j, 0 ], rgb_array[ i + 1, j, 0 ])
#
#                 else:
#                     value_to_compare = max(rgb_array[ i + 1, j - 1, 0 ], rgb_array[ i - 1, j + 1, 0 ])
#
#                 if rgb_array[ i, j, 0 ] < value_to_compare:
#                     rgb_array[ i, j, 0 ] = 0
#                     rgb_array[ i, j, 1 ] = 0
#                     rgb_array[ i, j, 2 ] = 0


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
@cython.final
cdef inline void non_max_suppression(
    unsigned char[:, :, ::1] gradient_magnitude,
    unsigned char[:, ::1] angles
):
    """
    Apply Non-Maximum Suppression (NMS) to a gradient magnitude image.
    
    This function is part of the Canny edge detection pipeline and performs
    edge thinning by preserving only local maxima along the quantized gradient
    direction.
    
    Gradient directions are quantized into four discrete orientations:
    
        0 ->   0°   (horizontal)
        1 ->  45°   (diagonal /)
        2 ->  90°   (vertical)
        3 -> 135°   (diagonal \\)
    
    Parameters
    ----------
    gradient_magnitude : uint8[:, :, ::1], shape (H, W, C)
        Gradient magnitude image stored as a 3D contiguous array in row-major order.
        - H = image height
        - W = image width
        - C = number of channels (3 for RGB, 4 for RGBA)
    
        The suppression is performed in-place on the first channel (grayscale intensity),
        with optional zeroing of alpha if present.
    
    angles : uint8[:, ::1], shape (H, W)
        Quantized gradient direction map stored as a 2D contiguous array.
        - Values must be in the range [0, 3]
        - Each value encodes one of the 4 main edge directions:
            0 = 0°, 1 = 45°, 2 = 90°, 3 = 135°
    
    Notes
    -----
    - Operates directly on the input image (in-place modification).
    - Border pixels (1-pixel frame) are ignored for safety.
    - Assumes gradient magnitudes were already computed before calling.
    - Uses row-major traversal (y-first) for better cache locality.
    """

    cdef:
        Py_ssize_t h, w, channels

    h, w, channels = gradient_magnitude.shape[:3]

    cdef:
        int x, y

        unsigned char angle
        unsigned char center

        unsigned char v1
        unsigned char v2

    with nogil:

        for y in prange(1, h - 1, schedule=SCHEDULE, num_threads=THREADS):

            for x in range(1, w - 1):

                angle = angles[y, x]
                center = gradient_magnitude[y, x, 0]

                # 0° -> compare left/right
                if angle == 0:

                    v1 = gradient_magnitude[y, x - 1, 0]
                    v2 = gradient_magnitude[y, x + 1, 0]

                # 45° -> compare diagonal /
                elif angle == 1:

                    v1 = gradient_magnitude[y - 1, x + 1, 0]
                    v2 = gradient_magnitude[y + 1, x - 1, 0]

                # 90° -> compare up/down
                elif angle == 2:

                    v1 = gradient_magnitude[y - 1, x, 0]
                    v2 = gradient_magnitude[y + 1, x, 0]

                # 135° -> compare diagonal \
                else:

                    v1 = gradient_magnitude[y - 1, x - 1, 0]
                    v2 = gradient_magnitude[y + 1, x + 1, 0]

                if center < v1 or center < v2:

                    memset(&gradient_magnitude[y, x, 0], 0, 4 if channels == 4 else 3)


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
@cython.final
cdef inline void double_threshold_hysteresis_inplace(
        unsigned char [:, :, ::1] gradient_magnitude,
        unsigned char low,
        unsigned char high
):
    """
    Apply Canny edge detection hysteresis using in-place double thresholding
    followed by weak-to-strong edge promotion.

    This function performs the final stage of the Canny edge detection pipeline:
    hysteresis thresholding. It classifies pixels into strong, weak, or non-edge
    categories based on gradient magnitude, then suppresses weak edges that are
    not connected to strong edges.

    The operation is performed in-place on a 3-channel 8-bit image.

    Parameters
    ----------
    gradient_magnitude : uint8[:, :, ::1]
        Input image containing gradient magnitudes (typically grayscale replicated
        across 3 channels). The array is modified in-place.

    low : unsigned char
        Lower threshold for weak edge classification.
        Pixels with values below this are discarded.

    high : unsigned char
        Upper threshold for strong edge classification.
        Pixels above this value are considered strong edges.

    Notes
    -----
    - Strong edges are set to 255.
    - Weak edges are set to 50.
    - Non-edges are set to 0.
    - Weak edges are promoted to strong if any 8-connected neighbor is strong.
    - This implementation uses a single-pass neighborhood check (not BFS flood fill).
    """

    cdef:
        unsigned char weak = 50        # temporary weak edge value
        unsigned char strong = 255     # final strong edge value
        Py_ssize_t w, h
        unsigned char bytesize
        int i, j
        unsigned char *p1

    # Extract image dimensions (h, w, channels)
    h, w, bytesize = gradient_magnitude.shape[:3]

    with nogil:

        # -----------------------------
        # 1. Double threshold stage
        # -----------------------------
        for j in prange(0, h, schedule=SCHEDULE, num_threads=THREADS):
            for i in range(0, w):

                # Pointer to pixel (j, i)
                p1 = &gradient_magnitude[j, i, 0]

                # Strong edge
                if p1[0] > high:
                    p1[0] = strong
                    p1[1] = strong
                    p1[2] = strong

                # Weak edge
                elif low < p1[0] <= high:
                    p1[0] = weak
                    p1[1] = weak
                    p1[2] = weak

                # Non-edge
                else:
                    p1[0] = 0
                    p1[1] = 0
                    p1[2] = 0

        # -----------------------------
        # 2. Hysteresis propagation
        # -----------------------------
        for j in prange(1, h - 1, schedule=SCHEDULE, num_threads=THREADS):
            for i in range(1, w - 1):

                # Current pixel
                p1 = &gradient_magnitude[j, i, 0]

                # Only process weak edges
                if p1[0] == weak:

                    # Check 8-connected neighborhood for strong edge
                    if (
                        gradient_magnitude[j + 1, i - 1, 0] == strong or
                        gradient_magnitude[j + 1, i,     0] == strong or
                        gradient_magnitude[j + 1, i + 1, 0] == strong or
                        gradient_magnitude[j,     i - 1, 0] == strong or
                        gradient_magnitude[j,     i + 1, 0] == strong or
                        gradient_magnitude[j - 1, i - 1, 0] == strong or
                        gradient_magnitude[j - 1, i,     0] == strong or
                        gradient_magnitude[j - 1, i + 1, 0] == strong
                    ):
                        # Promote weak edge to strong
                        memset(p1, strong, bytesize)

                    else:
                        # Suppress weak edge
                        memset(p1, 0, bytesize)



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
cpdef object gaussian_blur24(surface_, unsigned int n=1):
    """
    Apply a fast separable Gaussian blur to a 24-bit RGB pygame Surface.

    The blur uses a separable 5-tap Gaussian kernel:

        [1, 4, 6, 4, 1]

    The convolution is performed in two passes:

        1. Horizontal convolution
        2. Vertical convolution

    Applying the filter repeatedly increases the blur radius and smoothness.

    This implementation is optimized for performance using:

        - Integer arithmetic only
        - Separable convolution
        - OpenMP parallelism via prange
        - uint16 intermediate buffers
        - Contiguous memory access
        - Branch-minimized inner loops

    Parameters
    ----------
    surface_ : pygame.Surface
        Input 24-bit RGB pygame Surface.

        The surface:
            - must not use pygame.SRCALPHA
            - must contain 3 channels (RGB)
            - must have dimensions > 0

    n : unsigned int, default=1
        Number of blur passes.

        Increasing this value produces a stronger blur effect.

    Returns
    -------
    pygame.Surface
        A new blurred 24-bit RGB surface.

    Notes
    -----
    Kernel sum:

        1 + 4 + 6 + 4 + 1 = 16

    Since the blur is separable:

        16 * 16 = 256

    Normalization is therefore implemented efficiently using:

        value >> 8

    instead of floating-point division.

    Maximum intermediate value:

        255 * 16 * 16 = 65280

    which safely fits inside uint16 storage.

    The algorithm uses edge clamping for border pixels.
    """

    assert isinstance(surface_, Surface), \
        'Argument image must be a valid Surface, got %s' % type(surface_)

    assert not bool(surface_.get_flags() & pygame.SRCALPHA), \
        (
            '\nInvalid surface format.'
            '\nExpected a 24-bit Surface without per-pixel alpha '
        )

    cdef:
        Py_ssize_t w, h

    w, h = surface_.get_size()

    assert w > 0 and h > 0, \
        'Invalid image dimensions (%s, %s)' % (w, h)

    cdef:
        unsigned char[:, :, ::1] rgb_array

    try:
        # RGBA uint8 view
        rgb_array = numpy.frombuffer(
            surface_.get_buffer(), dtype=numpy.uint8).reshape((h, w, 3))

    except Exception:

        raise ValueError('Expected 24-bit RGB surface.')

    cdef:
        short kernel_half = 2

    cdef:
        unsigned short[:, :, ::1] temp_array = empty(
            (h, w, 3), dtype=numpy.uint16, order='C')
        unsigned char[:, :, ::1] dst_array = empty(
            (h, w, 3), dtype=numpy.uint8, order='C')

    cdef:
        int x, y
        int xx, yy
        int kx, ky
        int i

        unsigned int r, g, b, a
        unsigned short kval

        unsigned char *src
        unsigned char *dst
        unsigned short *tmp

    with nogil:

        # Repeat blur passes
        for i in range(n):

            # Horizontal pass

            for y in prange(h, schedule='static', num_threads=THREADS):

                for x in range(w):

                    r = 0
                    g = 0
                    b = 0

                    for kx in range(-kernel_half, kernel_half + 1):

                        xx = x + kx

                        # Clamp edges
                        if xx < 0:
                            xx = 0
                        elif xx >= w:
                            xx = w - 1

                        kval = GAUSSIAN_KERNEL_1D[kx + kernel_half]

                        src = &rgb_array[y, xx, 0]

                        r = r + src[0] * kval
                        g = g + src[1] * kval
                        b = b + src[2] * kval

                    tmp = &temp_array[y, x, 0]

                    tmp[0] = <unsigned short>r
                    tmp[1] = <unsigned short>g
                    tmp[2] = <unsigned short>b

            # Vertical pass
            for y in prange(h, schedule='static', num_threads=THREADS):

                for x in range(w):

                    r = 0
                    g = 0
                    b = 0

                    for ky in range(-kernel_half, kernel_half + 1):

                        yy = y + ky

                        # Clamp edges
                        if yy < 0:
                            yy = 0
                        elif yy >= h:
                            yy = h - 1

                        kval = GAUSSIAN_KERNEL_1D[ky + kernel_half]

                        tmp = &temp_array[yy, x, 0]

                        r = r + tmp[0] * kval
                        g = g + tmp[1] * kval
                        b = b + tmp[2] * kval

                    r >>= 8
                    g >>= 8
                    b >>= 8

                    # Clamp (mostly unnecessary after normalization,
                    # but kept for safety)

                    if r > 255:
                        r = 255

                    if g > 255:
                        g = 255

                    if b > 255:
                        b = 255

                    dst = &dst_array[y, x, 0]

                    dst[0] = <unsigned char>r
                    dst[1] = <unsigned char>g
                    dst[2] = <unsigned char>b

            # Swap ping-pong buffers
            rgb_array = dst_array

    return frombuffer(rgb_array, (w, h), "BGR")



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
cpdef object gaussian_blur32(surface_, unsigned int n=1):
    """
    Apply a fast separable Gaussian blur to a 32-bit RGBA pygame Surface.

    The blur uses a separable 5-tap Gaussian kernel:

        [1, 4, 6, 4, 1]

    The convolution is performed in two passes:

        1. Horizontal convolution
        2. Vertical convolution

    Applying the filter repeatedly increases the blur radius and smoothness.

    This implementation is optimized for performance using:

        - Integer arithmetic only
        - Separable convolution
        - OpenMP parallelism via prange
        - uint16 intermediate buffers
        - Contiguous memory access
        - RGBA-aligned pixel storage
        - Branch-minimized inner loops

    All four channels are blurred independently:

        - Red
        - Green
        - Blue
        - Alpha

    Parameters
    ----------
    surface_ : pygame.Surface
        Input 32-bit RGBA pygame Surface.

        The surface:
            - must use pygame.SRCALPHA
            - must contain 4 channels (RGBA)
            - must have dimensions > 0

    n : unsigned int, default=1
        Number of blur passes.

        Increasing this value produces a stronger blur effect.

    Returns
    -------
    pygame.Surface
        A new blurred 32-bit RGBA surface.

    Notes
    -----
    Kernel sum:

        1 + 4 + 6 + 4 + 1 = 16

    Since the blur is separable:

        16 * 16 = 256

    Normalization is therefore implemented efficiently using:

        value >> 8

    instead of floating-point division.

    Maximum intermediate value:

        255 * 16 * 16 = 65280

    which safely fits inside uint16 storage.

    The algorithm uses edge clamping for border pixels.

    Because the alpha channel is blurred independently,
    semi-transparent edges may soften during convolution.
    """

    assert isinstance(surface_, Surface), \
        'Argument image must be a valid Surface, got %s' % type(surface_)

    assert bool(surface_.get_flags() & pygame.SRCALPHA), \
        (
            '\nInvalid surface format.'
            '\nExpected a 32-bit Surface with per-pixel alpha '
            '(pygame.SRCALPHA flag enabled).'
        )

    cdef:
        Py_ssize_t w, h

    w, h = surface_.get_size()

    assert w > 0 and h > 0, \
        'Invalid image dimensions (%s, %s)' % (w, h)

    cdef:
        unsigned char[:, :, ::1] rgba_array

    try:
        # RGBA uint8 view
        rgba_array = numpy.frombuffer(
            surface_.get_buffer(), dtype=numpy.uint8).reshape((h, w, 4))

    except Exception:

        raise ValueError('Expected 32-bit RGBA surface.')

    cdef:
        short kernel_half = 2

    cdef:
        unsigned short[:, :, ::1] temp_array = empty(
            (h, w, 4), dtype=numpy.uint16, order='C')
        unsigned char[:, :, ::1] dst_array = empty(
            (h, w, 4), dtype=numpy.uint8, order='C')

    cdef:
        int x, y
        int xx, yy
        int kx, ky
        int i

        unsigned int r, g, b, a
        unsigned short kval

        unsigned char *src
        unsigned char *dst
        unsigned short *tmp

    with nogil:

        # Repeat blur passes
        for i in range(n):

            # Horizontal pass

            for y in prange(h, schedule='static', num_threads=THREADS):

                for x in range(w):

                    r = 0
                    g = 0
                    b = 0
                    a = 0

                    for kx in range(-kernel_half, kernel_half + 1):

                        xx = x + kx

                        # Clamp edges
                        if xx < 0:
                            xx = 0
                        elif xx >= w:
                            xx = w - 1

                        kval = GAUSSIAN_KERNEL_1D[kx + kernel_half]

                        src = &rgba_array[y, xx, 0]

                        r = r + src[0] * kval
                        g = g + src[1] * kval
                        b = b + src[2] * kval
                        a = a + src[3] * kval

                    tmp = &temp_array[y, x, 0]

                    tmp[0] = <unsigned short>r
                    tmp[1] = <unsigned short>g
                    tmp[2] = <unsigned short>b
                    tmp[3] = <unsigned short>a

            # Vertical pass
            for y in prange(h, schedule='static', num_threads=THREADS):

                for x in range(w):

                    r = 0
                    g = 0
                    b = 0
                    a = 0

                    for ky in range(-kernel_half, kernel_half + 1):

                        yy = y + ky

                        # Clamp edges
                        if yy < 0:
                            yy = 0
                        elif yy >= h:
                            yy = h - 1

                        kval = GAUSSIAN_KERNEL_1D[ky + kernel_half]

                        tmp = &temp_array[yy, x, 0]

                        r = r + tmp[0] * kval
                        g = g + tmp[1] * kval
                        b = b + tmp[2] * kval
                        a = a + tmp[3] * kval

                    r >>= 8
                    g >>= 8
                    b >>= 8
                    a >>= 8

                    # Clamp (mostly unnecessary after normalization,
                    # but kept for safety)

                    if r > 255:
                        r = 255

                    if g > 255:
                        g = 255

                    if b > 255:
                        b = 255

                    if a > 255:
                        a = 255

                    dst = &dst_array[y, x, 0]

                    dst[0] = <unsigned char>r
                    dst[1] = <unsigned char>g
                    dst[2] = <unsigned char>b
                    dst[3] = <unsigned char>a

            # Swap ping-pong buffers
            rgba_array = dst_array

    return frombuffer(rgba_array, (w, h), "BGRA")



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
cpdef object canny3d(unsigned char [:, :, :] rgb_array,
              unsigned char threshold = 50,
              unsigned char low = 0,
              unsigned char high = 20
              ):
    """
    Apply Canny edge detection to a 3D image array.
    
    This function implements a full **Canny edge detection pipeline**, which extracts
    edges by detecting strong intensity gradients and refining them through suppression
    and hysteresis. The method follows the classical approach introduced by
    **John F. Canny (1986)**.
    
    The pipeline consists of:
    - Gradient computation (Sobel-like operators)
    - Gradient magnitude estimation
    - Gradient direction quantization
    - Non-maximum suppression (edge thinning)
    - Double threshold classification
    - Edge tracking by hysteresis
    
    Parameters
    ----------
    rgb_array : unsigned char[:, :, :]
        Input image stored as a 3D array or memoryview slice.
        Supported formats:
        - RGB (w, h, 3)
        - RGBA (w, h, 4)
    
        The algorithm operates primarily on the first channel as intensity
        (grayscale assumption).
    
    threshold : unsigned char, default=50
        Pre-threshold applied on gradient magnitude to suppress very weak responses
        before non-maximum suppression and hysteresis.
    
    low : unsigned char, default=0
        Lower bound for hysteresis.
        Pixels with values below this threshold are discarded unless connected
        to strong edges.
    
    high : unsigned char, default=20
        Upper bound for hysteresis.
        Pixels above this threshold are considered strong edges and always preserved.
    
    Returns
    -------
    pygame.Surface
        A surface containing the detected edges as an 8-bit image in RGB or RGBA format.
    
    Raises
    ------
    ValueError
        If the input array does not have shape (w, h, 3) or (w, h, 4),
        or if an unsupported channel format is provided.
    
    Notes
    -----
    - Only RGB and RGBA inputs are supported.
    - The function assumes channel 0 represents intensity (grayscale approximation).
    - Internally delegates computation to a low-level optimized Cython kernel.
    - Edge quality depends heavily on threshold and hysteresis parameters.
    """


    cdef:
        Py_ssize_t w, h
        int bit_size = 0

    try:

        w, h, bit_size = rgb_array.shape[ :3 ]

        # Only RGB(A) array supported (w, h, 3|4)
        if bit_size not in (3, 4):
            raise ValueError(
                '\nIncorrect bit_size, support only RGB(A)')

    except ValueError as e:
        # _memoryviewslice
        if is_type_memoryview(rgb_array):
            print(numpy.array(rgb_array).flags)
        # numpy.array
        else:
            print(rgb_array.flags)

        raise ValueError(
            "\n%s\nExpecting array shape (w, h, n), "
            "RGB(A) got (%s, %s, %s)" % (e, w, h, len(rgb_array[ :3 ])))

    return canny3d_c(rgb_array, threshold, low, high)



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
cdef object canny3d_c(unsigned char [:, :, :] rgb_array,
               unsigned char threshold = 50,
               unsigned char low = 0,
               unsigned char high = 20
               ):
    """
    Perform a full Canny edge detection pass on a 3D image array.

    This function computes image gradients using convolution with Sobel-like
    kernels, calculates gradient magnitude and direction, quantizes angles
    into four discrete bins, then applies non-maximum suppression and
    hysteresis thresholding.

    The output is a grayscale edge image stored as RGB or RGBA depending on
    input format.

    Parameters
    ----------
    rgb_array : uint8[:, :, :]
        Input image array in RGB or RGBA format.

    threshold : unsigned char
        Minimum gradient magnitude required to consider a pixel as an edge.

    low : unsigned char
        Lower bound for hysteresis thresholding.

    high : unsigned char
        Upper bound for hysteresis thresholding.

    Returns
    -------
    numpy.ndarray
        Edge-detected image with same width, height, and channel format.
    """

    cdef:
        Py_ssize_t w, h
        unsigned short int bit_size = 3
        str rgb_format = 'RGB'

    # Extract image dimensions
    w, h, bit_size = rgb_array.shape[:3]

    # Determine output format depending on alpha channel presence
    if bit_size == 4:
        rgb_format = 'RGBA'

    cdef:
        short int kernel_half = 1
        int x, y, xx, yy, kernel_offset_y, kernel_offset_x
        int index_x, index_y
        float gx, gy, angle
        unsigned char c
        float magnitude

        unsigned char [:, :, ::1] output_array = \
            numpy.empty((h, w, bit_size), order='C', dtype=uint8)

        unsigned char[:, ::1] angles = numpy.empty(
            (h, w),
            dtype=uint8,
            order='C'
        )

    with nogil:

        # Iterate over image rows (parallelized)
        for y in prange(0, h, schedule=SCHEDULE, num_threads=THREADS):

            # Iterate over columns
            for x in range(0, w):

                gx = 0
                gy = 0

                # Convolution with 3x3 kernels
                for kernel_offset_y in range(-kernel_half, kernel_half + 1):

                    yy = y + kernel_offset_y

                    # Clamp vertical boundary
                    if yy < 0:
                        yy = 0

                    elif yy >= h:
                        yy = h - 1

                    index_y = kernel_offset_y + kernel_half

                    for kernel_offset_x in range(-kernel_half, kernel_half + 1):

                        xx = x + kernel_offset_x

                        # Clamp horizontal boundary
                        if xx < 0:
                            xx = 0

                        elif xx >= w:
                            xx = w - 1

                        c = rgb_array[xx, yy, 0]

                        # Skip empty pixels for performance
                        if c == 0:
                            continue

                        index_x = kernel_offset_x + kernel_half

                        # Accumulate gradient components
                        gx = gx + c * CANNY_GX[index_x, index_y]
                        gy = gy + c * CANNY_GY[index_x, index_y]

                # Compute gradient magnitude
                magnitude = <float>sqrt(gx * gx + gy * gy)

                # Apply thresholding
                if magnitude < threshold:
                    magnitude = 0

                if magnitude > 255:
                    magnitude = 255

                # Store grayscale magnitude in output image
                output_array[y, x, 0] = <unsigned char>magnitude
                output_array[y, x, 1] = <unsigned char>magnitude
                output_array[y, x, 2] = <unsigned char>magnitude

                # Copy alpha channel if present
                if bit_size == 4:
                    output_array[y, x, 3] = rgb_array[x, y, 3]

                # Compute gradient direction
                angle = <float>atan2(gy, gx)

                # Normalize negative angles
                if angle < 0:
                    angle = angle + <float>M_PI

                # Quantize gradient direction into 4 bins
                # 0: 0 degrees (horizontal)
                # 1: 45 degrees (diagonal)
                # 2: 90 degrees (vertical)
                # 3: 135 degrees (diagonal)
                if angle < <float>0.3926990817 or angle >= <float>2.7488935719:
                    angles[y, x] = 0

                elif angle < <float>1.1780972451:
                    angles[y, x] = 1

                elif angle < <float>1.9634954085:
                    angles[y, x] = 2

                else:
                    angles[y, x] = 3

    # Perform edge refinement steps
    non_max_suppression(output_array, angles)
    double_threshold_hysteresis_inplace(output_array, low, high)

    return frombuffer(output_array, (w, h), rgb_format)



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
cpdef canny1d(
        unsigned char [::1] bgr_array,
        unsigned int width,
        unsigned int height,
        bint format_32=False,
        unsigned char threshold = 70
):
    """
    Apply Canny edge detection to a 1D buffer, NumPy array, or memoryview slice.

    This function processes a **flat (1D) image buffer** representing a **grayscale or color image** 
    and applies the **Canny edge detection algorithm** to highlight edges.

    ### Parameters:
    - **bgr_array** (*numpy.ndarray* or *memoryviewslice*, shape *(w,)*, dtype *uint8*):  
      - **1D buffer containing pixel data** in **BGR(A), BGR, or other formats**.
      
    - **width** (*int*):  
      - **Width of the original image** in pixels.
      
    - **height** (*int*):  
      - **Height of the original image** in pixels.
      
    - **format_32** (*bool*):  
      - `True` for **32-bit** buffers (**BGRA, BGRA**).  
      - `False` for **24-bit** buffers (**BGR, BGR**).
      
    - **threshold** (*int*, default = `70`):  
      - **Gradient magnitude threshold** for edge detection.  
      - Higher values **suppress weaker edges** and reduce noise.

    ### Returns:
    - **pygame.Surface** – A new image with **Canny edge detection applied**.

    ### Notes:
    - **This function supports various pixel formats** (e.g., RGB, BGR, RGBA, BGRA).  
    - **Thresholding affects edge strength**—adjust for optimal results.  
    - Operates **directly on a 1D buffer**, making it **memory-efficient**.  
    """

    # Check that the input array is a valid type
    if not (isinstance(bgr_array, numpy.ndarray) or bgr_array.__class__.__name__ == '_memoryviewslice'):
        raise TypeError("Input bgr_array must be a numpy.ndarray or memoryviewslice.")

    if not is_uint8(bgr_array):
        raise TypeError(
            "\nbgr_array Expecting uint8 (unsigned char) data type got %s" % bgr_array.dtype)

    cdef:
        Py_ssize_t w, h
        int bit_size = 0

    w, h, bit_size = bgr_array.shape[ :3 ]

    # Only BGR(A) array supported (w, h, 3|4)
    if bit_size not in (3, 4):
        raise ValueError(
            '\nIncorrect bit_size, support only BGR or BGR(A)')

    return canny1d_c(bgr_array, width, height, format_32, threshold)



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
cdef canny1d_c(
        unsigned char [::1] rgb_array,
        unsigned int width,
        unsigned int height,
        bint format_32=False,
        unsigned char threshold = 70
):
    """
    Apply Canny edge detection to a 1D buffer, NumPy array, or memoryviewslice.

    This function processes a **flat (1D) image buffer** representing a **grayscale or color image** 
    and applies the **Canny edge detection algorithm** to highlight edges.

    ### Parameters:
    - **rgb_array** (*numpy.ndarray* or *memoryviewslice*, shape *(w,)*, dtype *uint8*):  
      - **1D buffer containing pixel data** in **RGB(A), BGR(A), or other formats**.
      
    - **width** (*unsigned int*):  
      - **Width of the original image** in pixels.
      
    - **height** (*unsigned int*):  
      - **Height of the original image** in pixels.
      
    - **format_32** (*bool*, default = `False`):  
      - `True` for **32-bit** buffers (**RGBA, BGRA**).  
      - `False` for **24-bit** buffers (**RGB, BGR**).
      
    - **threshold** (*unsigned char*, default = `70`):  
      - **Gradient magnitude threshold** for edge detection.  
      - Higher values **suppress weaker edges** and reduce noise.

    ### Returns:
    - **numpy.ndarray** – A new image buffer with **Canny edge detection applied**.

    ### Notes:
    - **Supports various pixel formats** (e.g., RGB, BGR, RGBA, BGRA).  
    - **Thresholding affects edge strength**—adjust for optimal results.  
    - Operates **directly on a 1D buffer**, making it **memory-efficient**.  
    """

    cdef:
        unsigned short int bit_size = 3
        str rgb_format = 'RGB'

    if format_32:
        bit_size = 4
        rgb_format = 'RGBA'

    cdef:
        Py_ssize_t length = 0

    try:
        length = len(rgb_array)

    except Exception as e:
        raise ValueError(
            "\nArray length is 'undefined'.\n%s " % e)

    cdef unsigned char [::1] convolve

    try:
        convolve = numpy.empty((width * height * bit_size), dtype=uint8)

    except Exception as e:
        raise ValueError(
            "\nCannot reference source pixels into a 3d array.\n %s " % e)

    # kernel 5x5 separable
    cdef:
        short int kernel_half = 1
        int x, y, xx, yy
        float gx, gy, magnitude
        char k_offsx, k_offsy
        float kx, ky
        unsigned char cx, cy
        int i


    with nogil:
       # horizontal convolution
        # goes through all RGB values of the buffer and apply the convolution
        for i in prange(0, length, bit_size, schedule=SCHEDULE, num_threads=THREADS):

            gx, gy = 0, 0


            if format_32 and rgb_array[i + 3] == 0:
                convolve[ i     ] = 0
                convolve[ i + 1 ] = 0
                convolve[ i + 2 ] = 0
                continue

            for k_offsx in range(-kernel_half, kernel_half + 1):
                for k_offsy in range(-kernel_half, kernel_half + 1):

                    kx = CANNY_GX[ k_offsx + kernel_half, k_offsy + kernel_half ]
                    xx = i + k_offsx * bit_size
                    if xx < 0 or xx > length:
                        continue

                    cx = rgb_array[ xx ]
                    gx = gx + cx * kx

                    ky = CANNY_GY[ k_offsx + kernel_half, k_offsy + kernel_half ]
                    yy = i + k_offsy * bit_size * width
                    if yy < 0 or yy > length:
                        continue

                    cy = rgb_array[ yy ]

                    gy = gy + cy * ky

            magnitude = <float> sqrt(gx ** 2 + gy ** 2)

            if magnitude < 0 or magnitude < threshold:
                magnitude = <unsigned char>0
            if magnitude > 255:
                magnitude = <unsigned char>255


            convolve[ i     ] = <unsigned char> magnitude
            convolve[ i + 1 ] = <unsigned char> magnitude
            convolve[ i + 2 ] = <unsigned char> magnitude
            if bit_size == 4:
                convolve[ i + 3 ] = rgb_array[i + 3]

    return frombuffer(convolve, (height, width), rgb_format)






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
cdef inline void blur3d_c(
    unsigned char[:, :, :] rgb_array,
    unsigned char npass=1,
) nogil:
    """
    Apply an in-place separable 5x5 Gaussian blur to an RGB/RGBA image.

    The Gaussian kernel is separable into two identical 1D kernels:

        [1, 4, 6, 4, 1] / 16

    Each blur iteration therefore consists of two convolution passes:

        1. Horizontal convolution.
        2. Vertical convolution.

    The convolution uses integer arithmetic exclusively. The kernel
    coefficients are represented by the integer weights
    ``1, 4, 6, 4, 1``. Because the kernel sum is 16, normalization is
    performed using a right shift of four bits instead of floating-point
    division.

    Parameters
    ----------
    rgb_array : unsigned char[:, :, :]
        Input/output uint8 image buffer with shape
        ``(height, width, channels)``.

        The first three channels are processed as R, G and B.
        Additional channels, such as alpha, are left unchanged.

        The input memoryview may be non-contiguous.

    npass : unsigned char, optional
        Number of complete Gaussian blur operations to apply.
        Default is ``1``.

        Each operation consists of one horizontal and one vertical
        convolution.

    Notes
    -----
    For each channel, the weighted sum is calculated as:

        1*p[-2] + 4*p[-1] + 6*p[0] + 4*p[1] + 1*p[2]

    and normalized using:

        sum >> 4

    Since all pixel values and kernel coefficients are non-negative,
    this is equivalent to integer division by 16 with truncation.

    Boundary pixels use edge replication. Coordinates outside the
    valid image range are clamped to the nearest valid coordinate.

    The intermediate horizontal convolution is stored in a temporary
    contiguous uint8 buffer before the vertical convolution is performed.

    The temporary buffer is allocated once and reused for all blur
    iterations.

    The function executes without the GIL and parallelizes the
    horizontal and vertical passes using OpenMP ``prange``.
    """

    cdef:
        # -----------------------------------------------------------
        # Image dimensions.
        # -----------------------------------------------------------
        Py_ssize_t w
        Py_ssize_t h
        Py_ssize_t channels

        # -----------------------------------------------------------
        # Image and convolution indices.
        # -----------------------------------------------------------
        Py_ssize_t x
        Py_ssize_t y
        Py_ssize_t xx
        Py_ssize_t yy
        Py_ssize_t n
        Py_ssize_t kernel_offset
        Py_ssize_t offset

        # Half-width of the 5-element Gaussian kernel.
        short int kernel_half = 2

        # Integer Gaussian kernel coefficient.
        int k

        # Integer RGB convolution accumulators.
        unsigned int r
        unsigned int g
        unsigned int b

        # Pointer to a temporary pixel.
        unsigned char* p1

        # Contiguous temporary image buffer.
        unsigned char* temp

    # ---------------------------------------------------------------
    # Retrieve the dimensions of the input memoryview.
    #
    # Expected layout:
    #
    #     (height, width, channels)
    #
    # The source array may be non-contiguous. Cython's memoryview
    # indexing automatically uses its actual strides.
    # ---------------------------------------------------------------
    h = rgb_array.shape[0]
    w = rgb_array.shape[1]
    channels = rgb_array.shape[2]

    # ---------------------------------------------------------------
    # Allocate a contiguous temporary buffer for the intermediate
    # horizontal convolution.
    #
    # One pixel occupies 'channels' bytes, so the required allocation
    # size is:
    #
    #     height * width * channels
    # ---------------------------------------------------------------
    temp = <unsigned char*>malloc(
        h * w * channels * sizeof(unsigned char)
    )

    # ---------------------------------------------------------------
    # Check whether the memory allocation succeeded.
    #
    # malloc() returns NULL when the requested memory cannot be
    # allocated. Because this function is nogil, reacquire the GIL
    # before raising the Python MemoryError exception.
    # ---------------------------------------------------------------
    if temp == NULL:
        with gil:
            raise MemoryError(
                "Unable to allocate memory for the temporary "
                "blur buffer."
            )

    try:

        # ===========================================================
        # Apply the requested number of complete Gaussian blur passes.
        # ===========================================================
        for n in range(npass):

            # -------------------------------------------------------
            # Horizontal convolution.
            #
            # Apply the kernel:
            #
            #     [1, 4, 6, 4, 1] / 16
            #
            # along the X axis and store the intermediate RGB result
            # in the temporary buffer.
            # -------------------------------------------------------
            for y in prange(
                0,
                h,
                schedule=SCHEDULE,
                num_threads=THREADS
            ):
                for x in range(w):

                    # Reset the RGB accumulators for the current pixel.
                    r = 0
                    g = 0
                    b = 0

                    # Calculate the linear offset of the destination
                    # pixel in the contiguous temporary buffer.
                    offset = (y * w + x) * channels

                    # ------------------------------------------------
                    # Apply the five horizontal kernel coefficients.
                    # ------------------------------------------------
                    for kernel_offset in range(
                        -kernel_half,
                        kernel_half + 1
                    ):

                        # Retrieve the integer kernel coefficient:
                        #
                        #     1, 4, 6, 4, 1
                        #
                        k = GAUSS_KERNEL_SEPARABLE_CHAR[
                            kernel_offset + kernel_half
                        ]

                        # Calculate the neighboring X coordinate.
                        xx = x + kernel_offset

                        # Clamp the X coordinate to the valid image
                        # range. This implements edge replication.
                        if xx < 0:
                            xx = 0
                        elif xx >= w:
                            xx = w - 1

                        # Accumulate the RGB channels using integer
                        # arithmetic.
                        r = r + rgb_array[y, xx, 0] * k
                        g = g + rgb_array[y, xx, 1] * k
                        b = b + rgb_array[y, xx, 2] * k

                    # ------------------------------------------------
                    # Normalize the horizontal convolution.
                    #
                    # The kernel sum is 16, therefore:
                    #
                    #     sum / 16 == sum >> 4
                    #
                    # for the positive integer values used here.
                    # ------------------------------------------------
                    temp[offset] = <unsigned char>(r >> 4)
                    temp[offset + 1] = <unsigned char>(g >> 4)
                    temp[offset + 2] = <unsigned char>(b >> 4)

            # -------------------------------------------------------
            # Vertical convolution.
            #
            # Apply the same Gaussian kernel along the Y axis to the
            # horizontally filtered temporary image.
            #
            # The final result is written directly back to rgb_array.
            # -------------------------------------------------------
            for y in prange(
                0,
                h,
                schedule=SCHEDULE,
                num_threads=THREADS
            ):
                for x in range(w):

                    # Reset the RGB accumulators.
                    r = 0
                    g = 0
                    b = 0

                    # ------------------------------------------------
                    # Apply the five vertical kernel coefficients.
                    # ------------------------------------------------
                    for kernel_offset in range(
                        -kernel_half,
                        kernel_half + 1
                    ):

                        # Retrieve the integer kernel coefficient.
                        k = GAUSS_KERNEL_SEPARABLE_CHAR[
                            kernel_offset + kernel_half
                        ]

                        # Calculate the neighboring Y coordinate.
                        yy = y + kernel_offset

                        # Clamp the Y coordinate to the valid image
                        # range. This implements edge replication.
                        if yy < 0:
                            yy = 0
                        elif yy >= h:
                            yy = h - 1

                        # Calculate the linear offset of the source
                        # pixel in the contiguous temporary buffer.
                        offset = (yy * w + x) * channels

                        # Point to the temporary RGB pixel.
                        p1 = &temp[offset]

                        # Accumulate the RGB channels using integer
                        # arithmetic.
                        r = r + p1[0] * k
                        g = g + p1[1] * k
                        b = b + p1[2] * k

                    # ------------------------------------------------
                    # Normalize the vertical convolution by 16 and
                    # write the final RGB values back to the source
                    # image.
                    #
                    # Cython uses the memoryview's actual strides when
                    # accessing rgb_array, so non-contiguous input is
                    # supported.
                    # ------------------------------------------------
                    rgb_array[y, x, 0] = <unsigned char>(r >> 4)
                    rgb_array[y, x, 1] = <unsigned char>(g >> 4)
                    rgb_array[y, x, 2] = <unsigned char>(b >> 4)

    finally:

        # -----------------------------------------------------------
        # Always release the temporary buffer, including when an
        # exception occurs during processing.
        # -----------------------------------------------------------
        free(temp)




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
cdef inline void blur4bloom_c(
    object surface_,
    unsigned char npass=1,
    object tmp_array=None
):
    """
    Apply a separable 5x5 Gaussian blur to a pygame Surface in-place.

    The blur is implemented as two consecutive one-dimensional
    convolutions:

    1. Horizontal convolution along the x-axis.
    2. Vertical convolution along the y-axis.

    A separable implementation reduces the computational cost of a 5x5
    two-dimensional convolution from 25 kernel operations per pixel to
    10 kernel operations per pixel (5 horizontal + 5 vertical).

    The Gaussian kernel is stored in fixed-point Q8 representation using
    ``GAUSS_KERNEL_Q8``. Kernel coefficients are therefore scaled by 256
    and the accumulated result is normalized using a right shift::

        result = accumulated_value >> 8

    Border pixels are handled using edge replication. When a kernel
    extends outside the Surface boundaries, the nearest valid pixel
    coordinate is used.

    The RGB channels are blurred independently. For 32-bit Surfaces,
    the alpha channel is not modified.

    Pixels with an alpha value of zero are skipped for 32-bit Surfaces.
    Likewise, completely black RGB pixels are ignored during convolution.
    This is useful for bloom processing because transparent and empty
    pixels do not contribute additional energy to the blurred bloom layer.

    The operation modifies ``surface_`` in-place. A temporary C-contiguous
    buffer is used to store the intermediate horizontal convolution before
    the vertical convolution is applied.

    Parameters
    ----------
    surface_ : pygame.Surface
        Surface containing the image to blur.

        The Surface is modified in-place.

        The implementation expects a compatible 24-bit or 32-bit Surface
        exposing a 3D pixel view with the following layout::

            (width, height, channels)

        The first three channels are interpreted as RGB.

    npass : unsigned short int, optional
        Number of complete horizontal + vertical Gaussian blur passes.

        Each pass consists of:

        - one horizontal 5-tap convolution;
        - one vertical 5-tap convolution.

        Increasing ``npass`` produces a progressively wider and smoother
        blur but also increases processing time.

        Default is ``1``.

    tmp_array : object, optional
        Optional temporary C-contiguous uint8 array used for the
        intermediate convolution result.

        When ``None`` is supplied, a temporary NumPy array is allocated
        automatically with shape::

            (width, height, channels)

        and C-contiguous memory layout.

        If supplied, the buffer must:

        - expose a compatible 3D uint8 buffer;
        - be C-contiguous;
        - have the same width and height as ``surface_``;
        - have the same number of channels as the Surface view.

        Reusing a preallocated buffer can avoid repeated memory
        allocations when ``blur4bloom_c()`` is called repeatedly.

    Returns
    -------
    None
        The function modifies ``surface_`` in-place.

    Raises
    ------
    TypeError
        If ``surface_`` is not a ``pygame.Surface``.

    TypeError
        If ``tmp_array`` is supplied but is not a supported array-like
        object.

    ValueError
        If the Surface does not expose a compatible 3D pixel view.

    ValueError
        If ``tmp_array`` is not C-contiguous.

    ValueError
        If ``tmp_array`` does not have the same dimensions or channel
        count as the Surface.

    ValueError
        If the temporary convolution buffer cannot be allocated or
        initialized.

    Notes
    -----
    - The filter uses a 5-tap Gaussian kernel.
    - The two-dimensional Gaussian filter is implemented as two
      separable one-dimensional convolutions.
    - Horizontal convolution writes to the temporary buffer.
    - Vertical convolution reads from the temporary buffer and writes
      the final result back to ``surface_``.
    - ``GAUSS_KERNEL_Q8`` contains fixed-point coefficients scaled by
      256.
    - Border handling uses edge replication.
    - RGB values are accumulated using unsigned integer arithmetic.
    - The alpha channel of 32-bit Surfaces is preserved.
    - Transparent pixels (alpha == 0) do not contribute to the blur.
    - Completely black RGB pixels do not contribute to the convolution.
    - Processing is performed without the Python GIL.
    - The horizontal and vertical passes are parallelized with OpenMP.
    """

    # ------------------------------------------------------------------
    # Validate the input Surface.
    # ------------------------------------------------------------------

    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            "surface_ must be a pygame.Surface, got %s"
            % type(surface_).__name__
        )

    # ------------------------------------------------------------------
    # Obtain a direct 3D view of the Surface pixel data.
    # ------------------------------------------------------------------

    cdef unsigned char[:, :, :] rgb_array

    try:

        # Obtain a direct view of the Surface pixels.
        #
        # Expected layout:
        #
        #     (width, height, channels)
        #
        # No pixel-data copy is performed here.
        rgb_array = surface_.get_view('3')

    except Exception as e:

        raise ValueError(
            "Cannot obtain a 3D pixel view from the surface: %s" % e
        )

    cdef:
        # Surface dimensions and number of channels.
        Py_ssize_t w
        Py_ssize_t h
        unsigned char bytesize

    # Cache the Surface dimensions for use inside the GIL-free loops.
    w = rgb_array.shape[0]
    h = rgb_array.shape[1]

    bytesize = rgb_array.shape[2]

    # Only RGB and RGBA representations are supported.
    if bytesize not in (3, 4):
        raise ValueError(
            "Surface must contain 3 or 4 channels, got %d."
            % bytesize
        )

    # ------------------------------------------------------------------
    # Validate an optional externally supplied temporary buffer.
    # ------------------------------------------------------------------

    cdef unsigned char[:, :, ::1] tmp_view

    if tmp_array is not None:

        # Accept common buffer-compatible array types.
        if not isinstance(
            tmp_array,
            (
                numpy.ndarray,
                memoryview,
                pygame.bufferproxy.BufferProxy
            )
        ):
            raise TypeError(
                "tmp_array must be array-like "
                "(numpy.ndarray, memoryview or BufferProxy), "
                "got %s"
                % type(tmp_array).__name__
            )

        # The convolution code relies on direct contiguous memory access.
        if not tmp_array.flags['C_CONTIGUOUS']:
            raise ValueError(
                "tmp_array must be C-contiguous (order='C') "
                "for fast memory access."
            )

        # Obtain the typed Cython memoryview.
        try:
            tmp_view = tmp_array

        except Exception as e:
            raise ValueError(
                "Cannot obtain a compatible 3D view of tmp_array: %s"
                % e
            )

        # Ensure that the temporary buffer matches the Surface layout.
        if (
            tmp_view.shape[0] != w or
            tmp_view.shape[1] != h or
            tmp_view.shape[2] != bytesize
        ):
            raise ValueError(
                "tmp_array shape mismatch: expected "
                "(%d, %d, %d), got (%d, %d, %d)."
                % (
                    w,
                    h,
                    bytesize,
                    tmp_view.shape[0],
                    tmp_view.shape[1],
                    tmp_view.shape[2]
                )
            )

    # ------------------------------------------------------------------
    # Allocate or reuse the intermediate convolution buffer.
    # ------------------------------------------------------------------

    cdef unsigned char[:, :, ::1] convolve

    try:

        # Allocate a C-contiguous uint8 buffer when the caller did not
        # provide one.
        #
        # The buffer contains the intermediate horizontal convolution.
        convolve = (
            numpy.empty(
                (w, h, bytesize),
                dtype=uint8,
                order='C'
            )
            if tmp_array is None else tmp_array
        )

    except Exception as e:

        raise ValueError(
            "Convolution buffer initialization failed: %s" % e
        )

    # ------------------------------------------------------------------
    # Gaussian convolution parameters.
    # ------------------------------------------------------------------

    cdef:
        # Half-width of the 5-tap Gaussian kernel.
        short int kernel_half = 2

        # Pixel coordinates and loop counters.
        Py_ssize_t x
        Py_ssize_t y
        Py_ssize_t xx
        Py_ssize_t yy
        Py_ssize_t n

        # Accumulated RGB convolution values.
        unsigned int r
        unsigned int g
        unsigned int b

        # Current kernel offset in the range [-2, +2].
        char kernel_offset

        # Individual RGB samples.
        unsigned char red
        unsigned char green
        unsigned char blue

        # Fixed-point Q8 Gaussian coefficient.
        unsigned int k

        # Pointer to the beginning of the current x-column in the
        # temporary buffer.
        unsigned char *conv

        # Pointer to a specific intermediate RGB sample.
        unsigned char *conv_idx

    # ------------------------------------------------------------------
    # Perform the requested number of blur passes.
    # ------------------------------------------------------------------

    with nogil:

        for n in range(npass):

            # ==========================================================
            # Horizontal convolution
            # ==========================================================
            #
            # Each x-column is processed independently and therefore
            # can safely be distributed across OpenMP threads.
            for x in prange(
                0,
                w,
                schedule=SCHEDULE,
                num_threads=THREADS
            ):

                # Pointer to the beginning of column x.
                conv = &convolve[x, 0, 0]

                for y in range(h):

                    # For RGBA surfaces, completely transparent pixels
                    # do not contribute to the bloom blur.
                    if bytesize == 4:

                        if rgb_array[x, y, 3] == 0:
                            continue

                    # Reset the RGB accumulators for the current pixel.
                    r = 0
                    g = 0
                    b = 0

                    # Process the five horizontal kernel samples.
                    for kernel_offset in range(
                        -kernel_half,
                        kernel_half + 1
                    ):

                        # Retrieve the fixed-point Q8 Gaussian weight.
                        k = GAUSS_KERNEL_Q8[
                            kernel_offset + kernel_half
                        ]

                        # Calculate the horizontal source coordinate.
                        xx = x + kernel_offset

                        # Replicate the nearest border pixel.
                        if xx < 0:
                            xx = 0
                        elif xx >= w:
                            xx = w - 1

                        # Read the RGB components from the source Surface.
                        red = rgb_array[xx, y, 0]
                        green = rgb_array[xx, y, 1]
                        blue = rgb_array[xx, y, 2]

                        # Completely black pixels do not contribute to
                        # the bloom convolution.
                        if red + green + blue == 0:
                            continue

                        # Accumulate the weighted RGB components.
                        r = r + red * k
                        g = g + green * k
                        b = b + blue * k

                    # The temporary buffer contains only the RGB result.
                    #
                    # Each kernel coefficient is scaled by 256, so the
                    # accumulated result is normalized by shifting right
                    # by eight bits.
                    conv_idx = conv + y * 3

                    conv_idx[0] = <unsigned char>(r >> 8)
                    conv_idx[1] = <unsigned char>(g >> 8)
                    conv_idx[2] = <unsigned char>(b >> 8)

            # ==========================================================
            # Vertical convolution
            # ==========================================================
            #
            # The intermediate horizontal result is now filtered along
            # the y-axis and written back to the original Surface.
            for x in prange(
                0,
                w,
                schedule=SCHEDULE,
                num_threads=THREADS
            ):

                # Pointer to the beginning of column x in the temporary
                # convolution buffer.
                conv = &convolve[x, 0, 0]

                for y in range(h):

                    # Preserve transparent pixels on RGBA surfaces.
                    if bytesize == 4:

                        if rgb_array[x, y, 3] == 0:
                            continue

                    # Reset the RGB accumulators.
                    r = 0
                    g = 0
                    b = 0

                    # Process the five vertical kernel samples.
                    for kernel_offset in range(
                        -kernel_half,
                        kernel_half + 1
                    ):

                        # Retrieve the fixed-point Q8 Gaussian weight.
                        k = GAUSS_KERNEL_Q8[
                            kernel_offset + kernel_half
                        ]

                        # Calculate the vertical source coordinate.
                        yy = y + kernel_offset

                        # Replicate the nearest border pixel.
                        if yy < 0:
                            yy = 0
                        elif yy >= h:
                            yy = h - 1

                        # Locate the horizontally filtered RGB sample.
                        conv_idx = conv + yy * 3

                        # Read the intermediate RGB values.
                        red = conv_idx[0]
                        green = conv_idx[1]
                        blue = conv_idx[2]

                        # Ignore completely black intermediate pixels.
                        if red + green + blue == 0:
                            continue

                        # Accumulate the weighted RGB components.
                        r = r + red * k
                        g = g + green * k
                        b = b + blue * k

                    # Store the final vertically filtered RGB result
                    # directly into the original Surface.
                    rgb_array[x, y, 0] = <unsigned char>(r >> 8)
                    rgb_array[x, y, 1] = <unsigned char>(g >> 8)
                    rgb_array[x, y, 2] = <unsigned char>(b >> 8)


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
cdef inline void blur1d_c(
        unsigned char [::1] bgr_array,  # Flattened image buffer (BGR or BGRA)
        unsigned char [::1] temp,       # Temporary buffer for intermediate results
        const unsigned int width,       # Image width in pixels
        const unsigned int height,      # Image height in pixels
        int npass = 1,                  # Number of blur passes
        bint format_32 = False          # False: BGR (3 bytes), True: BGRA (4 bytes)
) nogil:
    """
    Perform an in-place separable Gaussian blur on a flattened image buffer.

    This function applies a Gaussian blur to a 1D contiguous memory buffer
    representing a 2D image stored as:

        (height, width, channels)

    flattened into:

        width * height * channels

    where channels is:
        - 3 for BGR
        - 4 for BGRA

    The blur uses a separable Gaussian approximation with kernel:

        [1, 4, 6, 4, 1]

    applied in two passes:
        - horizontal pass (row-wise)
        - vertical pass (column-wise)

    Multiple passes increase blur intensity.

    Parameters
    ----------
    bgr_array : uint8 memoryview (1D)
        Input/output image buffer (modified in-place).

    temp : uint8 memoryview (1D)
        Temporary buffer used during convolution.

    width : int
        Image width in pixels.

    height : int
        Image height in pixels.

    npass : int
        Number of blur iterations.

    format_32 : bool
        If True, image uses BGRA format (4 channels).
        If False, image uses BGR format (3 channels).

    Returns
    -------
    None

    Notes
    -----
    - Uses separable Gaussian approximation of a 5x5 kernel.
    - Requires contiguous memory layout.
    - Edge handling is done by clamping pointer offsets inward.
    - Fully transparent pixels (alpha = 0 in BGRA) are copied unchanged.
    - Designed for maximum performance (nogil, no bounds checking).
    """

    cdef:
        Py_ssize_t length = len(bgr_array)
        float r, g, b
        Py_ssize_t bytesize = 3
        Py_ssize_t i, n
        unsigned char * p1
        const float * p2
        unsigned char * p3


    if format_32:
        bytesize = 4

    cdef Py_ssize_t row = width * bytesize

    with nogil:

        for n in range(npass):

            for i in prange(0, length, bytesize, schedule=SCHEDULE, num_threads=THREADS):

                r, g, b = 0, 0, 0

                p3 = &temp[i]
                p1 = &bgr_array[i]
                p2 = &GAUSS_KERNEL_SEPARABLE[0]

                if format_32 and p1[3] == 0:
                    memcpy(p3, p1, bytesize)
                    continue

                if i < 2 * bytesize:
                    p1 = &bgr_array[2 * bytesize]
                elif i > (length - 2 * bytesize):
                    p1 = &bgr_array[i - 2 * bytesize]

                r = p1[-2 * bytesize] * p2[0] + \
                    p1[-bytesize]     * p2[1] + \
                    p1[0]             * p2[2] + \
                    p1[bytesize]      * p2[3] + \
                    p1[2 * bytesize]  * p2[4]

                g = p1[-2 * bytesize + 1] * p2[0] + \
                    p1[-bytesize + 1]     * p2[1] + \
                    p1[1]                 * p2[2] + \
                    p1[bytesize + 1]      * p2[3] + \
                    p1[2 * bytesize + 1]  * p2[4]

                b = p1[-2 * bytesize + 2] * p2[0] + \
                    p1[-bytesize + 2]     * p2[1] + \
                    p1[2]                 * p2[2] + \
                    p1[bytesize + 2]      * p2[3] + \
                    p1[2 * bytesize + 2]  * p2[4]

                p3[0] = <unsigned char>r
                p3[1] = <unsigned char>g
                p3[2] = <unsigned char>b

            for i in prange(0, length, bytesize, schedule=SCHEDULE, num_threads=THREADS):

                r, g, b = 0, 0, 0

                p1 = &temp[i]
                p2 = &GAUSS_KERNEL_SEPARABLE[0]
                p3 = &bgr_array[i]

                if format_32 and p3[3] == 0:
                    memcpy(p3, p1, bytesize)
                    continue

                if i - 2 * row < 0:
                    p1 = &temp[i + 2 * row]
                elif i > length - 2 * row:
                    p1 = &temp[i - 2 * row]

                r = p1[-2 * row] * p2[0] + \
                    p1[-row]     * p2[1] + \
                    p1[0]        * p2[2] + \
                    p1[row]      * p2[3] + \
                    p1[2 * row]  * p2[4]

                g = p1[-2 * row + 1] * p2[0] + \
                    p1[-row + 1]     * p2[1] + \
                    p1[1]            * p2[2] + \
                    p1[row + 1]      * p2[3] + \
                    p1[2 * row + 1]  * p2[4]

                b = p1[-2 * row + 2] * p2[0] + \
                    p1[-row + 2]     * p2[1] + \
                    p1[2]            * p2[2] + \
                    p1[row + 2]      * p2[3] + \
                    p1[2 * row + 2]  * p2[4]

                p3[0] = <unsigned char>r
                p3[1] = <unsigned char>g
                p3[2] = <unsigned char>b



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
cdef inline unsigned char[::1] blur1d_cp_c(
        const unsigned char[::1] bgr_array,
        const unsigned int width,
        const unsigned int height,
        unsigned int npass = 1,
        bint format_32 = False):

    """
    Apply a separable Gaussian blur to a 1D image buffer (BGR or BGRA).

    This function performs a multi-pass Gaussian blur on a flat pixel buffer
    stored as a 1D memoryview. The buffer is interpreted as either:

        - BGR  (3 bytes per pixel)
        - BGRA (4 bytes per pixel if format_32=True)

    The blur is applied using a separable 5-tap Gaussian kernel in two stages:
    horizontal pass followed by vertical pass.

    The input buffer is NOT modified directly. Two internal buffers are used
    and swapped across passes.

    Returns:
        A new blurred buffer with the same format as input.

    Notes:
        - Assumes tightly packed image (width * channels stride)
        - Alpha channel is preserved but not blurred
        - Edge handling uses simple clamping shifts
    """

    cdef Py_ssize_t length = len(bgr_array)

    cdef unsigned char[::1] temp = numpy.empty(length, order='C', dtype=uint8) 
    memcpy(&temp[ 0 ], &bgr_array[ 0 ], length)
    cdef unsigned char[::1] convolved = numpy.empty(length, order='C', dtype=uint8)

    cdef:
        float r, g, b
        unsigned short int channels = 3
        int i, n
        const unsigned char *p1
        float *p2
        unsigned char *p3
        Py_ssize_t row
        bint is_contiguous = bgr_array.is_c_contig()

    if format_32:
        channels = 4

    # The source RGB view must be C-contiguous because pixel data
    # is accessed directly through pointers inside the processing loop.
    # A non-contiguous buffer would make pointer arithmetic invalid
    # and could lead to incorrect memory access.
    if not is_contiguous:
        raise ValueError(
            "Expected a C-contiguous RGB buffer."
        )
    # if width * height * channels != length:
    #     raise ValueError("Buffer size does not match dimensions")

    row = width * channels
    cdef unsigned short int ch2 = 2 * channels

    with nogil:

        for n in range(npass):

            for i in prange(0, length, channels, schedule=SCHEDULE, num_threads=THREADS):

                r = g = b = <float>0.0

                p2 = &GAUSS_KERNEL_SEPARABLE[0]

                p1 = &temp[i]

                if i < ch2:
                    p1 = &temp[ch2]
                elif i >= length - ch2:
                    p1 = &temp[i - ch2]

                r = (
                    p1[-ch2] * p2[0] +
                    p1[-channels]     * p2[1] +
                    p1[0]             * p2[2] +
                    p1[channels]      * p2[3] +
                    p1[ch2]  * p2[4]
                )

                g = (
                    p1[-ch2 + 1] * p2[0] +
                    p1[-channels + 1]     * p2[1] +
                    p1[1]                 * p2[2] +
                    p1[channels + 1]      * p2[3] +
                    p1[ch2 + 1]  * p2[4]
                )

                b = (
                    p1[-ch2 + 2] * p2[0] +
                    p1[-channels + 2]     * p2[1] +
                    p1[2]                 * p2[2] +
                    p1[channels + 2]      * p2[3] +
                    p1[ch2 + 2]  * p2[4]
                )

                r = 255.0 if r > 255.0 else (0.0 if r < 0.0 else r)
                g = 255.0 if g > 255.0 else (0.0 if g < 0.0 else g)
                b = 255.0 if b > 255.0 else (0.0 if b < 0.0 else b)

                temp[i]     = <unsigned char>r
                temp[i + 1] = <unsigned char>g
                temp[i + 2] = <unsigned char>b


            for i in prange(0, length, channels, schedule=SCHEDULE, num_threads=THREADS):

                r = g = b = <float>0.0

                p2 = &GAUSS_KERNEL_SEPARABLE[0]

                p3 = &temp[i]

                if i - 2 * row < 0:
                    p3 = &temp[i + 2 * row]
                elif i >= length - 2 * row:
                    p3 = &temp[i - 2 * row]

                r = (
                    p3[-2 * row] * p2[0] +
                    p3[-row]     * p2[1] +
                    p3[0]        * p2[2] +
                    p3[row]      * p2[3] +
                    p3[2 * row]  * p2[4]
                )

                g = (
                    p3[-2 * row + 1] * p2[0] +
                    p3[-row + 1]     * p2[1] +
                    p3[1]            * p2[2] +
                    p3[row + 1]      * p2[3] +
                    p3[2 * row + 1]  * p2[4]
                )

                b = (
                    p3[-2 * row + 2] * p2[0] +
                    p3[-row + 2]     * p2[1] +
                    p3[2]            * p2[2] +
                    p3[row + 2]      * p2[3] +
                    p3[2 * row + 2]  * p2[4]
                )

                r = 255.0 if r > 255.0 else (0.0 if r < 0.0 else r)
                g = 255.0 if g > 255.0 else (0.0 if g < 0.0 else g)
                b = 255.0 if b > 255.0 else (0.0 if b < 0.0 else b)

                convolved[ i ]   = <unsigned char>r
                convolved[i + 1] = <unsigned char>g
                convolved[i + 2] = <unsigned char>b

                if format_32:
                    convolved[i + 3] = temp[i + 3]

            memcpy(&temp[0], &convolved[0], length)

    return convolved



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
cpdef blur3d_cp(unsigned char [:, :, :] rgb_array):
    """
    Apply a blur effect to a 3D numpy array or memoryviewslice (returns a copy).

    This function performs a blur operation on a 3D array, such as an image, and returns a **blurred copy**.
    It supports **RGB(A)** or other pixel formats, maintaining the original format in the returned array.

    ### Parameters:
    - **rgb_array** (*numpy.ndarray* or *memoryviewslice*, shape *(w, h, n)*, dtype *uint8*):  
      - **3D array** containing pixel data in **RGB(A)** or any compatible pixel format (e.g., BGRA).  
      - The shape should be **(width, height, channels)** where channels typically represent color
       components (3 for RGB, 4 for RGBA, etc.).

    ### Returns:
    - **numpy.ndarray**: A **new array** (blurred copy) with the same shape and pixel format as `rgb_array`.  
      - The returned array will have the same **width**, **height**, and **pixel format** as the input,
       but with the blur effect applied.

    ### Notes:
    - The function **does not modify** the input array in-place; it returns a **new blurred array**.  
    - The output will preserve the same **color channels** (e.g., RGB or RGBA).
    """

    # Check that the input array is a valid type
    if not (isinstance(rgb_array, numpy.ndarray) or rgb_array.__class__.__name__ == '_memoryviewslice'):
        raise TypeError("Input rgb_array must be a numpy.ndarray or memoryviewslice.")

    if not is_uint8(rgb_array):
        raise TypeError(
            "\nrgb_array Expecting uint8 (unsigned char) data type got %s" % rgb_array.dtype)

    w, h, bit_size = rgb_array.shape[ :3 ]

    # Only RGB(A) array supported (w, h, 3|4)
    if bit_size not in (3, 4):
        raise ValueError('\nIncorrect bit_size, support only RGB(A)')

    return numpy.ndarray(
        shape=(w, h, bit_size),
        buffer=blur3d_cp_c(rgb_array),
        dtype=numpy.uint8,
        order='C'
    )


# todo simplify arrays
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
cdef inline unsigned char [:, :, :] blur3d_cp_c(unsigned char [:, :, :] rgb_array):
    """
    Apply a blur effect to a 3D numpy array or memoryviewslice (returns a copy).

    This function performs a blur operation on a 3D array, such as an image, and returns a **blurred copy**.
    It supports **RGB(A)** or other pixel formats, maintaining the original format in the returned array.

    ### Parameters:
    - **rgb_array** (*numpy.ndarray* or *memoryviewslice*, shape *(w, h, n)*, dtype *uint8*):  
      - **3D array** containing pixel data in **RGB(A)** or any compatible pixel format (e.g., BGRA).  
      - The shape should be **(width, height, channels)** where channels typically represent color
       components (3 for RGB, 4 for RGBA, etc.).

    ### Returns:
    - **numpy.ndarray**: A **new array** (blurred copy) with the same shape and pixel format as `rgb_array`.  
      - The returned array will have the same **width**, **height**, and **pixel format** as the input,
       but with the blur effect applied.

    ### Notes:
    - The function **does not modify** the input array in-place; it returns a **new blurred array**.  
    - The output will preserve the same **color channels** (e.g., RGB or RGBA).
    """


    cdef int w, h, bit_size

    try:
        w, h, bit_size = (<object>rgb_array).shape[:3]

    except (ValueError, pygame.error) as e:
        raise ValueError('\nArray shape not understood.')

    cdef:

        short int kernel_half = 2
        unsigned char [:, :, ::1] convolve = numpy.empty((w, h, bit_size), dtype=uint8)
        unsigned char [:, :, ::1] convolved = numpy.empty((h, w, bit_size), dtype=uint8)
        short int kernel_length = <int>len(GAUSS_KERNEL_SEPARABLE)
        int x, y, xx, yy
        float k, r, g, b
        char kernel_offset
        unsigned char red, green, blue

    with nogil:
        # horizontal convolution
        for y in prange(0, h, schedule=SCHEDULE, num_threads=THREADS):  # range [0..h-1)

            for x in range(0, w):  # range [0..w-1]

                r, g, b = 0, 0, 0

                if bit_size == 4 and rgb_array[x, y, 3 ] == 0:
                    convolve[ x, y, 0 ] = 0
                    convolve[ x, y, 1 ] = 0
                    convolve[ x, y, 2 ] = 0
                    convolve[ x, y, 3 ] = 0
                    continue

                for kernel_offset in range(-kernel_half, kernel_half + 1):

                    k = GAUSS_KERNEL_SEPARABLE[kernel_offset + kernel_half]

                    xx = x + kernel_offset

                    # check boundaries.
                    # Fetch the edge pixel for the convolution
                    if xx < 0:
                        red, green, blue = rgb_array[0, y, 0],\
                        rgb_array[0, y, 1], rgb_array[0, y, 2]

                    elif xx > (w - 1):
                        red, green, blue = rgb_array[w-1, y, 0],\
                        rgb_array[w-1, y, 1], rgb_array[w-1, y, 2]

                    else:
                        red, green, blue = rgb_array[xx, y, 0],\
                            rgb_array[xx, y, 1], rgb_array[xx, y, 2]

                    r = r + red * k
                    g = g + green * k
                    b = b + blue * k

                convolve[x, y, 0] = <unsigned char>r
                convolve[x, y, 1] = <unsigned char>g
                convolve[x, y, 2] = <unsigned char>b
                if bit_size == 4:
                    convolve[x, y, 3] = <unsigned char>rgb_array[x, y, 3]

        # Vertical convolution
        for x in prange(0,  w, schedule=SCHEDULE, num_threads=THREADS):

            for y in range(0, h):

                r, g, b = 0, 0, 0

                if bit_size == 4 and rgb_array[x, y, 3 ] == 0:
                    convolved[ y, x, 0 ] = 0
                    convolved[ y, x, 1 ] = 0
                    convolved[ y, x, 2 ] = 0
                    convolved[ y, x, 3 ] = 0
                    continue

                for kernel_offset in range(-kernel_half, kernel_half + 1):

                    k = GAUSS_KERNEL_SEPARABLE[kernel_offset + kernel_half]
                    yy = y + kernel_offset

                    if yy < 0:
                        red, green, blue = convolve[x, 0, 0],\
                        convolve[x, 0, 1], convolve[x, 0, 2]
                    elif yy > (h -1):
                        red, green, blue = convolve[x, h-1, 0],\
                        convolve[x, h-1, 1], convolve[x, h-1, 2]
                    else:
                        red, green, blue = convolve[x, yy, 0],\
                            convolve[x, yy, 1], convolve[x, yy, 2]

                    r = r + red * k
                    g = g + green * k
                    b = b + blue * k

                convolved[ y, x, 0 ] = <unsigned char> r
                convolved[ y, x, 1 ] = <unsigned char> g
                convolved[ y, x, 2 ] = <unsigned char> b
                if bit_size == 4:
                    convolved[ y, x, 3 ] = <unsigned char> rgb_array[ x, y, 3 ]

    return convolved