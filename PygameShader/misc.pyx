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
        PyObject_CallMethod, PyObject_CallObject, PyTuple_GET_ITEM, PyTuple_Size, \
        PyTuple_Check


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
    from pygame.surfarray import array2d, pixels2d, array3d, pixels3d, array_alpha, pixels_alpha, \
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
from PygameShader.PygameTools cimport is_contiguous_c
from libc.math cimport roundf as round_c, floorf  as floor_c, sqrtf as sqrt, fabsf as abs_c
from libc.stdlib cimport malloc, free
from libc.stdio cimport printf
from libc.string cimport memcpy, memset
from libc.stdint cimport uint32_t, uint8_t

cimport numpy as np
np.import_array()

DEF SCHEDULE = 'static'
from PygameShader.config import OPENMP, THREAD_NUMBER, __VERSION__

cdef int THREADS = 1

if OPENMP:
     THREADS = THREAD_NUMBER


DEF ONE_255      = 1.0/255.0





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
cpdef inline object swap_channels_rgba(image_surface, channel_order):
    """
    Reorder the RGB channels of a 32-bit Pygame surface and return a NumPy array.

    This function performs fast per-pixel channel remapping using Cython memory
    views and parallel loops (nogil). It operates on a flat (1D) buffer for speed.

    Notes
    -----
    - Only 32-bit surfaces with per-pixel alpha (SRCALPHA) are supported.
    - Assumes little-endian pixel format: 0xAABBGGRR.
    - Output includes the alpha channel (RGBA), even though only RGB is remapped.
    - Designed for high-performance swapping; non-contiguous surfaces or 24-bit
      surfaces are rejected.

    Parameters
    ----------
    image_surface : pygame.Surface
        Input surface. Must support:
        - get_size()
        - get_bitsize()
        - get_buffer()
        Must be 32 bits per pixel and have SRCALPHA flag.

    channel_order : str of length 3
        Defines how RGB channels are mapped to output.
        Each character must be one of:
        - 'R', 'G', 'B' → copy that channel
        - '0' → set channel to 0

        Examples:
        - 'RGB' → no change
        - 'BGR' → swap red and blue
        - 'RG0' → zero out blue channel

    Returns
    -------
    numpy.ndarray
        Array of shape (height, width, 4) with dtype uint8 (RGBA).

    Raises
    ------
    TypeError
        If the surface is not 32-bit or not contiguous or missing SRCALPHA.
    ValueError
        If channel_order is invalid.
    """

    # Ensure the input is a Pygame surface
    assert isinstance(image_surface, Surface)

    # Ensure the surface has per-pixel alpha and 32-bit format
    if image_surface.get_bitsize() != 32 or not (image_surface.get_flags() & pygame.SRCALPHA):
        raise TypeError(
            "Surface must be 32-bit with per-pixel alpha (SRCALPHA)"
        )

    # Ensure the surface memory is contiguous
    if not is_contiguous_c(image_surface):
        raise TypeError(
            "Surface buffer is not contiguous; cannot create 1D memory view"
        )

    # Validate channel_order length
    if len(channel_order) != 3:
        raise ValueError("Channel order must have exactly 3 characters")

    cdef int map_r, map_g, map_b
    cdef Py_ssize_t i

    # Map each output channel to an input channel index or -1 for zero
    for i, c in enumerate(channel_order):
        if c == 'R':
            if i == 0: map_r = 0
            elif i == 1: map_g = 0
            else: map_b = 0
        elif c == 'G':
            if i == 0: map_r = 1
            elif i == 1: map_g = 1
            else: map_b = 1
        elif c == 'B':
            if i == 0: map_r = 2
            elif i == 1: map_g = 2
            else: map_b = 2
        elif c == '0':
            if i == 0: map_r = -1
            elif i == 1: map_g = -1
            else: map_b = -1
        else:
            raise ValueError(f"Invalid channel order: {channel_order}")

    # Get surface properties
    cdef Py_ssize_t width, height
    cdef Py_ssize_t byte_size = image_surface.get_bytesize()  # bytes per pixel
    width, height = image_surface.get_size()

    # Load surface buffer
    if image_surface.get_bitsize() != 32:
        raise TypeError("Only 32-bit surfaces are supported")

    raw_data = image_surface.get_buffer()
    buf = numpy.frombuffer(raw_data, dtype=numpy.uint32)  # 1D view of pixels

    cdef Py_ssize_t pixels = buf.size  # total number of pixels

    # Prepare memory views for fast C-level access
    cdef:
        unsigned int[::1] src = buf
        unsigned char[::1] dst = empty(pixels * byte_size, dtype=uint8, order='C')
        unsigned int px
        unsigned char r, g, b, a
        unsigned char *p1

    # Swap channels in parallel without GIL
    with nogil:
        for i in prange(pixels, schedule=SCHEDULE, num_threads=THREADS):
            px = src[i]

            # Extract channels assuming little-endian 0xAABBGGRR
            r = px & 0xFF
            g = (px >> 8) & 0xFF
            b = (px >> 16) & 0xFF
            a = (px >> 24) & 0xFF

            p1 = &dst[ i * byte_size]

            memset(p1 + 3 , a, 1)
            memset(p1, 0 if map_r == -1 else\
                (r if map_r == 0 else (g if map_r == 1 else b)), 1)
            memset(p1 + 1, 0 if map_g == -1 else\
                (r if map_g == 0 else (g if map_g == 1 else b)), 1)
            memset(p1 + 2, 0 if map_b == -1 else\
                (r if map_b == 0 else (g if map_b == 1 else b)), 1)

    # Return as contiguous NumPy array of shape (height, width, 4)
    return frombuffer(dst, (width, height), 'RGBA')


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
cpdef inline object swap_channels_rgb(image_surface, channel_order):
    """
    Swap or nullify the RGB channels of a pygame.Surface based on a specified channel order.

    This function allows you to reorder the color channels (RGB) of a pygame.Surface.
    You can also nullify a channel by specifying '0' in the channel order string.

    Examples of channel_order:
        - 'RGB' → keeps the original order
        - 'R0B' → red and blue retained, green nullified
        - 'BGR' → swap channels to blue, green, red

    Parameters
    ----------
    image_surface : pygame.Surface
        The input surface whose channels will be swapped.
    channel_order : str
        A string of exactly 3 characters: 'R', 'G', 'B', or '0'.
        Each character defines which source channel maps to that position
        in the output (or zero if '0').

    Returns
    -------
    pygame.Surface
        A new 24-bit surface with the swapped channels.

    Raises
    ------
    ValueError
        If channel_order is invalid or surface pixel data cannot be accessed.
    """

    # Ensure the input is a valid pygame.Surface object
    assert isinstance(image_surface, Surface), \
        f"Expecting Surface for argument image_surface got {type(image_surface)}"

    # Validate that channel order string has exactly 3 characters
    if len(channel_order) != 3:
        raise ValueError(
            "Channel order string must have exactly 3 characters. "
            "Choose from: 'RGB', 'RBG', 'GRB', 'GBR', 'BRG', 'BGR', etc."
        )

    # Ensure each character in the string is a valid channel or '0'
    for c in channel_order:
        if c not in ('R', 'G', 'B', '0'):
            raise ValueError(
                f"Invalid channel order string: '{channel_order}'. "
                "Must be composed of 'R', 'G', 'B' or '0' (e.g., 'RGB', 'R0B')."
            )

    # Extract the channel order into separate variables for readability
    red_channel, green_channel, blue_channel = list(channel_order)
    channel_index_map = {'R': 0, 'G': 1, 'B': 2, '0': -1}  # mapping to array indices

    # Get surface dimensions
    cdef Py_ssize_t width, height
    width, height = image_surface.get_size()

    # Attempt to retrieve a 3-channel view of the surface
    try:
        rgb_view = image_surface.get_view('3')  # view of pixels as RGB

    except (pygame.error, ValueError) as e:
        # Raise an error if pixel data cannot be accessed
        raise ValueError(f"Unable to retrieve pixel data from the surface: {e}")

    # Create Cython memory views for source and destination arrays
    cdef:
        unsigned char[:, :, :] rgb_array = rgb_view  # source RGB pixels
        unsigned char[:, :, ::1] swapped_pixel_array = empty((height, width, 3), order='C', dtype=uint8)  # output
        int i, j
        short int red_index, green_index, blue_index
        unsigned char *p1

    # Map channel characters to their corresponding array indices
    red_index = channel_index_map[red_channel]
    green_index = channel_index_map[green_channel]
    blue_index = channel_index_map[blue_channel]

    # Perform the channel swapping operation
    # Use nogil and prange for parallelization across rows
    with nogil:
        for j in prange(height, schedule=SCHEDULE, num_threads=THREADS):
            for i in range(width):
                p1 = &swapped_pixel_array[j, i, 0]  # pointer to destination pixel

                # Set each channel according to the mapping or zero if -1
                p1[0] = 0 if red_index == -1 else rgb_array[i, j, red_index]    # Red
                p1[1] = 0 if green_index == -1 else rgb_array[i, j, green_index]  # Green
                p1[2] = 0 if blue_index == -1 else rgb_array[i, j, blue_index]   # Blue

    # Convert the swapped array back to a pygame.Surface
    return frombuffer(swapped_pixel_array, (width, height), 'RGB')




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
cpdef inline np.ndarray[np.uint8_t, ndim=1] create_line_gradient_rgb(
    const int length,
    tuple color_start = (255, 0, 0),
    tuple color_end   = (0, 255, 0)
):
    """
    Create a 1D RGB linear gradient between two colors.

    This function generates a horizontally interpolated RGB gradient of the
    given length, transitioning smoothly from `color_start` to `color_end`.
    
    The result is returned as a contiguous NumPy array of type `uint8`
    with layout:
    
        [R, G, B, R, G, B, ...]  (length * 3 elements)
    
    Each pixel is stored as three consecutive bytes in RGB order.
    
    Parameters
    ----------
    length : int
        Number of pixels in the gradient.
        Must be greater than 1. A minimum length of 2 is required
        to perform interpolation.
    
    color_start : tuple of 3 integers, optional
        Starting RGB color. Each channel must be in [0, 255].
        Default is (255, 0, 0) (red).
    
    color_end : tuple of 3 integers, optional
        Ending RGB color. Each channel must be in [0, 255].
        Default is (0, 255, 0) (green).
    
    Returns
    -------
    np.ndarray[np.uint8_t, ndim=1]
        C-contiguous NumPy array of dtype uint8 and shape (length * 3,).
        The returned array owns its data and is suitable for direct use
        with low-level image APIs.
    
    Notes
    -----
    - Delegates computation to a low-level Cython kernel for performance.
    - `color_start` and `color_end` are Python tuples and are internally
      unpacked before being passed to the kernel.
    - Uses fixed-point arithmetic to avoid floating-point overhead.
    - Designed for high-performance pixel generation in tight loops.
    
    Raises
    ------
    ValueError
        If `length <= 1` or if color tuples are invalid or out of range.
    
    Examples
    --------
    >>> grad = create_line_gradient_rgb(5, (255, 0, 0), (0, 255, 0))
    >>> grad.shape
    (15,)
    
    >>> surf = pygame.image.frombuffer(grad.tobytes(), (5, 1), "RGB")
    """

    # --- Input validation ---
    if length <= 1:
        raise ValueError("Argument length must be a positive integer greater than 1")

    if not isinstance(color_start, tuple) or len(color_start) != 3:
        raise ValueError(f"color_start must be a tuple of 3, got {color_start}")

    for c in color_start:
        if not (0 <= c <= 255):
            raise ValueError(f"color_start must be in range [0, 255], got {color_start}")

    if not isinstance(color_end, tuple) or len(color_end) != 3:
        raise ValueError(f"color_end must be a tuple of 3, got {color_end}")

    for c in color_end:
        if not (0 <= c <= 255):
            raise ValueError(f"color_end must be in range [0, 255], got {color_end}")

    cdef:
        # Output buffer: flat array [R, G, B, R, G, B, ...]
        unsigned char[::1] rgb_gradient = empty((length * 3), order='C', dtype=uint8)
        unsigned char * p1

    p1 = &rgb_gradient[0]

    create_line_gradient_rgb_c(
        p1,
        length,
        color_start,
        color_end,
    )
    return asarray(rgb_gradient, copy=False)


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
cdef inline void create_line_gradient_rgb_c(
    unsigned char *p1,
    const int length,
    tuple color_start,
    tuple color_end
):
    """
    In-place generation of a 1D RGB linear gradient (low-level kernel).

    This function fills a pre-allocated memory buffer with a linear RGB gradient
    between `color_start` and `color_end`.
    
    Each pixel consists of three consecutive bytes in RGB order:
    
        [R, G, B, R, G, B, ...]
    
    The function is designed for high performance and is intended to be called
    from higher-level Python/Cython wrappers.
    
    Parameters
    ----------
    p1 : unsigned char*
        Pointer to a writable, contiguous buffer of size at least `length * 3`.
    
    length : int
        Number of pixels in the gradient. Must be > 1.
    
    color_start : tuple of 3 integers
        Starting RGB color. Each channel must be in [0, 255].
    
    color_end : tuple of 3 integers
        Ending RGB color. Each channel must be in [0, 255].
    
    Returns
    -------
    void
        The result is written directly into `p1` (in-place).
    
    Notes
    -----
    - Python tuple inputs are unpacked into C scalars before entering the
      `nogil` section.
    - The main interpolation loop executes without the GIL and uses `prange`
      for parallelism.
    - Uses fixed-point arithmetic (16.16 scaling) to avoid floating-point overhead.
    - Signed deltas (`short int`) are used to correctly handle both increasing
      and decreasing gradients without overflow.
    - Each thread writes to independent memory regions, requiring no
      synchronization and ensuring deterministic output.
    - No bounds checking or validation is performed for performance reasons.
    
    Warnings
    --------
    - This is a low-level unsafe function.
    - The caller must guarantee buffer size correctness.
    - Invalid pointers or undersized buffers may cause memory corruption.
    
    Examples
    --------
    >>> buf = np.empty(5 * 3, dtype=np.uint8)
    >>> create_line_gradient_rgb_c(
    ...     <unsigned char*> buf.data,
    ...     5,
    ...     (255, 0, 0),
    ...     (0, 255, 0)
    ... )
    """

    cdef:

        # Starting color components
        unsigned char start_r = color_start[0]
        unsigned char start_g = color_start[1]
        unsigned char start_b = color_start[2]

        # Precompute color deltas (end - start)
        # Use signed type to avoid overflow
        short int r = <unsigned char>color_end[0] - start_r
        short int g = <unsigned char>color_end[1] - start_g
        short int b = <unsigned char>color_end[2] - start_b

        # fixed-point scale (16-bit fractional)
        unsigned int scale = 65536 // (length - 1)
        unsigned int val        # interpolation factor
        int i = 0        # loop index
        unsigned int i3 = 0

    # --- Parallel gradient computation (GIL released) ---
    with nogil:
        for i in prange(length, schedule=SCHEDULE, num_threads=THREADS):
            # Compute normalized position in [0, 1]
            val = i * scale

            i3 = i * 3
            # Linear interpolation per channel
            p1[i3] = <unsigned char>(start_r + ((val * r) >> 16))
            p1[i3 + 1] = <unsigned char>(start_g + ((val * g) >> 16))
            p1[i3 + 2] = <unsigned char>(start_b + ((val * b) >> 16))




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
cpdef inline np.ndarray[np.uint8_t, ndim=1] create_line_gradient_rgba(
    const int length,
    tuple color_start = (255, 0, 0, 255),
    tuple color_end   = (0, 255, 0, 0)
):
    """
    Generate a 1D linear RGBA gradient as a flattened NumPy array.
    
    This function creates a linear RGBA gradient between two colors over
    `length` pixels. The gradient is computed using a Cython-optimized
    core function (`create_line_gradient_rgba_c`) and returned as a
    contiguous 1D NumPy array of type `uint8`.
    
    Each consecutive quadruplet in the array corresponds to a pixel:
    [R, G, B, A].
    
    Parameters
    ----------
    length : int
        Number of pixels in the gradient.
        Must be greater than 1.
    
    color_start : tuple[int, int, int, int], optional
        Starting RGBA color `(R, G, B, A)`.
        Each component must be an integer in [0, 255].
        Default is `(255, 0, 0, 255)` (opaque red).
    
    color_end : tuple[int, int, int, int], optional
        Ending RGBA color `(R, G, B, A)`.
        Each component must be an integer in [0, 255].
        Default is `(0, 255, 0, 0)` (transparent green).
    
    Returns
    -------
    np.ndarray[np.uint8_t, ndim=1]
        Flattened 1D RGBA array of size `(length * 4,)`.
        Each consecutive quadruplet represents one pixel: [R, G, B, A].
    
    Raises
    ------
    ValueError
        If:
            - `length <= 1`
            - `color_start` or `color_end` are not tuples of four integers
            - Any RGBA component is outside the range [0, 255]
    
    Notes
    -----
    - Uses the low-level `create_line_gradient_rgba_c` for computation.
    - Operates without the GIL and may leverage `prange` for parallelism.
    - Linear interpolation formula (per channel):
          value = start + t * (end - start)
      where t ∈ [0, 1] across the horizontal axis.
    - Returns a new contiguous NumPy array; modifying it does not affect
      the internal C buffer.
    - This array can be directly used with `pygame.image.frombuffer`
      to create a surface:
          surf = pygame.image.frombuffer(arr, (length, 1), "RGBA")
    
    Examples
    --------
    >>> grad = create_line_gradient_rgba(5, (255, 0, 0, 255), (0, 255, 0, 0))
    >>> grad
    array([255,   0,   0, 255,
           191,  63,   0, 191,
           127, 127,   0, 127,
            63, 191,   0,  63,
             0, 255,   0,   0], dtype=uint8)
    
    >>> arr = create_line_gradient_rgba(640)
    >>> surf = pygame.image.frombuffer(arr, (640, 1), "RGBA")
    >>> surf = pygame.transform.smoothscale(surf, (640, 480))
    """
    # --- Input validation ---
    if length <= 1:
        raise ValueError("Argument length must be a positive integer greater than 1")

    if not isinstance(color_start, tuple) or len(color_start) != 4:
        raise ValueError(f"color_start must be a tuple of 4, got {color_start}")

    for c in color_start:
        if not (0 <= c <= 255):
            raise ValueError(f"color_start must be in range [0, 255], got {color_start}")

    if not isinstance(color_end, tuple) or len(color_end) != 4:
        raise ValueError(f"color_end must be a tuple of 4, got {color_end}")

    for c in color_end:
        if not (0 <= c <= 255):
            raise ValueError(f"color_end must be in range [0, 255], got {color_end}")

    cdef:
        # Output buffer: flat array [R, G, B, A, R, G, B, A ...]
        unsigned char[::1] rgba_gradient = empty((length * 4), order='C', dtype=uint8)
        unsigned char *p1

    p1 = &rgba_gradient[0]

    create_line_gradient_rgba_c(
        p1,
        length,
        color_start,
        color_end,
        )
    return asarray(rgba_gradient, copy=False)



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
cdef inline void create_line_gradient_rgba_c(
    unsigned char *p1,
    const int length,
    tuple color_start,
    tuple color_end
):
    """
    Low-level 1D RGBA gradient generator (Cython core).

    This function fills a preallocated contiguous buffer with a linear
    RGBA gradient between two colors. The gradient is computed using
    fixed-point arithmetic and written in-place with no additional
    memory allocation.

    It is designed as a minimal, high-performance building block for
    higher-level gradient generation routines.

    Parameters
    ----------
    p1 : unsigned char *p1
        Writable, contiguous 1D buffer of size `length * 4`.

        Memory layout:
            [R, G, B, A, R, G, B, A, ...]

        Requirements:
            - Must be C-contiguous
            - Must not be read-only
            - Must be correctly sized (no bounds checking is performed)

    length : int
        Number of pixels in the gradient.
        Must be greater than 1.

    color_start : tuple[int, int, int, int]
        Starting RGBA color `(R, G, B, A)`.
        Each component must be in the range [0, 255].

    color_end : tuple[int, int, int, int]
        Ending RGBA color `(R, G, B, A)`.
        Each component must be in the range [0, 255].

    Returns
    -------
    None
        The gradient is written directly into `rgba_gradient`.

    Notes
    -----
    - This function operates without the Global Interpreter Lock (GIL)
      and uses `prange` for parallel execution. Actual parallelism depends
      on the Cython/OpenMP configuration.

    - Fixed-point arithmetic (16.16 format) is used for interpolation:
          t = i * (65536 / (length - 1))
          value = start + ((t * delta) >> 16)

      This avoids floating-point operations and improves performance.

    - Color deltas (`r`, `g`, `b`, `a`) are stored as signed integers to
      correctly support both increasing and decreasing gradients.

    - Each loop iteration writes to a distinct memory region, making the
      computation safe for parallel execution.

    - No bounds checking (`boundscheck=False`) or safety validation is
      performed for performance reasons.

    Warnings
    --------
    - This is a low-level function: invalid inputs may result in undefined
      behavior (including memory corruption or segmentation faults).
    - Ensure that `rgba_gradient` has at least `length * 4` bytes before calling.
    - No validation is performed on input tuples or buffer compatibility.

    Examples
    --------
    >>> import numpy as np
    >>> buf = np.empty(5 * 4, dtype=np.uint8)
    >>> create_line_gradient_rgba_c(
    ...     buf,
    ...     5,
    ...     (255, 0, 0, 255),
    ...     (0, 255, 0, 0)
    ... )
    >>> buf
    array([255,   0,   0, 255,
           191,  63,   0, 191,
           127, 127,   0, 127,
            63, 191,   0,  63,
             0, 255,   0,   0], dtype=uint8)
    """

    cdef:

        # Starting color components
        unsigned char start_r = color_start[0]
        unsigned char start_g = color_start[1]
        unsigned char start_b = color_start[2]
        unsigned char start_a = color_start[3]

        # Precompute color deltas (end - start)
        # Use signed type to avoid overflow
        short int r = <unsigned char>color_end[ 0 ] - start_r
        short int g = <unsigned char>color_end[ 1 ] - start_g
        short int b = <unsigned char>color_end[ 2 ] - start_b
        short int a = <unsigned char>color_end[ 3 ] - start_a

        # fixed-point scale (16-bit fractional)
        unsigned int scale = 65536 // (length - 1)
        unsigned int val  # interpolation factor
        int i = 0  # loop index
        unsigned int i4 = 0

    # --- Parallel gradient computation (GIL released) ---
    with nogil:
        for i in prange(length, schedule=SCHEDULE, num_threads=THREADS):
            # Compute normalized position in [0, 1]
            val = i * scale
            i4 = i * 4
            # Linear interpolation per channel
            p1[ i4 ] = <unsigned char>(start_r + ((val * r) >> 16))
            p1[ i4 + 1 ] = <unsigned char>(start_g + ((val * g) >> 16))
            p1[ i4 + 2 ] = <unsigned char>(start_b + ((val * b) >> 16))
            p1[ i4 + 3 ] = <unsigned char>(start_a + ((val * a) >> 16))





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
cpdef object horizontal_rgb_gradient(
    const int w,
    const int h,
    tuple color_start=(255, 0, 0),
    tuple color_end=(0, 255, 0),
    bint convert = False,
    object rgb_buffer = None
):
    """
    Generate a horizontal RGB gradient surface.
    
    This function creates a `pygame.Surface` containing a smooth horizontal
    gradient between two RGB colors. The gradient is computed once for a
    single row and then duplicated vertically for efficiency.
    
    This is a high-level wrapper around a Cython-optimized core function
    (`horizontal_rgb_gradient_c`) that performs the actual computation.
    
    Parameters
    ----------
    w : int
        Width of the gradient surface in pixels.
        Must be greater than 1.
    
    h : int
        Height of the gradient surface in pixels.
        Must be greater than 0.
    
    color_start : tuple[int, int, int], optional
        Starting color in RGB format `(R, G, B)`.
        Each component must be an integer in the range [0, 255].
        Default is `(255, 0, 0)` (red).
    
    color_end : tuple[int, int, int], optional
        Ending color in RGB format `(R, G, B)`.
        Each component must be an integer in the range [0, 255].
        Default is `(0, 255, 0)` (green).
    
    convert : bool, optional
        If True, the resulting surface is converted using
        `Surface.convert()`, producing a copy optimized for fast
        blitting to the current display (no alpha channel).
    
        If False, the surface returned by `pygame.image.frombuffer`
        is used directly. In this case:
            - The surface shares memory with the underlying buffer
            - No additional copy is performed (zero-copy)
            - Modifying the buffer will directly modify the surface
    
    rgb_buffer : buffer-like object, optional
        Optional preallocated buffer used to store the gradient.
    
        Requirements:
            - Must support the buffer protocol (e.g., NumPy array)
            - Must be a contiguous 1D buffer of type uint8
            - Must be writable (not read-only)
            - Must have size `w * h * 3`
    
        If not provided, a new buffer is allocated internally.
    
    Returns
    -------
    pygame.Surface
        A 24-bit RGB surface of size `(w, h)` containing the
        horizontal gradient.
    
    Raises
    ------
    ValueError
        If:
            - `w <= 1` or `h <= 0`
            - `color_start` or `color_end` are not valid RGB tuples
            - Any color component is outside [0, 255]
            - `rgb_buffer` is not compatible or not contiguous
    
    TypeError
        If `rgb_buffer` does not support the buffer protocol.
    
    Notes
    -----
    - Only RGB components are used; no alpha channel is present.
    
    - The gradient is computed once for a single row and then
      duplicated vertically using fast memory copying (`memcpy`),
      making this implementation efficient for large surfaces.
    
    - The underlying computation uses fixed-point arithmetic
      (16-bit fractional precision) to avoid per-pixel floating-point
      operations and improve performance.
    
    - The core implementation runs without the GIL and may use
      parallel execution (`prange`) depending on build configuration.
    
    - When `convert=False`, the returned surface directly references
      the buffer. The buffer must remain alive for the lifetime of
      the surface.
    
    - Reusing `rgb_buffer` across calls can significantly reduce
      memory allocations in performance-critical loops.
    
    Examples
    --------
    >>> surf = horizontal_rgb_gradient(
    ...     400, 200,
    ...     color_start=(255, 0, 0),
    ...     color_end=(0, 0, 255)
    ... )
    
    >>> # Using a reusable NumPy buffer
    >>> import numpy as np
    >>> buf = np.empty((400 * 200 * 3), dtype=np.uint8)
    >>> surf = horizontal_rgb_gradient(400, 200, rgb_buffer=buf)
    
    >>> # Display example
    >>> screen = pygame.display.set_mode((400, 200))
    >>> screen.blit(surf, (0, 0))
    """

    # Ensure width and height are valid
    if w <= 1:
        raise ValueError("Width (w) must be greater than 1.")
    if h <= 0:
        raise ValueError("Height (h) must be a positive integer.")

    # Validate color tuples
    if not isinstance(color_start, tuple) or len(color_start) != 3:
        raise ValueError("color_start must be a tuple of 3 integers (R, G, B) in the range 0-255.")

    if not isinstance(color_end, tuple) or len(color_end) != 3:
        raise ValueError("color_end must be a tuple of 3 integers (R, G, B) in the range 0-255.")

    cdef int channel
    # Ensure each color component is within the valid range (0-255)
    for channel in (*color_start, *color_end):
        if not isinstance(channel, int) or not (0 <= channel <= 255):
            raise ValueError("All RGB values in color_start and color_end must be integers between 0 and 255.")

    cdef unsigned char [::1] rgb_gradient

    if rgb_buffer is not None:
        try:
            rgb_gradient = rgb_buffer
        except:
            raise ValueError("rgb_buffer must be a contiguous 1D buffer.")
    else:
        rgb_gradient = empty((w * h * 3), order='C', dtype=uint8)


    return horizontal_rgb_gradient_c(
        w,
        h,
        color_start,
        color_end,
        convert,
        rgb_gradient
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
@cython.inline
@cython.final
cdef inline object horizontal_rgb_gradient_c(
    const int w,
    const int h,
    tuple color_start,
    tuple color_end,
    bint convert,
    unsigned char [::1] rgb_gradient
):
    """
    Low-level horizontal RGB gradient generator (Cython core).
    
    This function generates a horizontal RGB gradient directly into a
    preallocated contiguous buffer using optimized C-level operations.
    It is designed as the performance-critical backend for a higher-level
    Python wrapper.
    
    The gradient is computed once for a single row using fixed-point linear
    interpolation and then duplicated vertically using fast memory copying
    (`memcpy`).
    
    No Python object allocation occurs inside the main loops.
    
    Parameters
    ----------
    w : int
        Width of the gradient in pixels.
        Must be greater than 1.
    
    h : int
        Height of the gradient in pixels.
        Must be greater than 0.
    
    color_start : tuple[int, int, int]
        Starting RGB color `(R, G, B)`.
        Each component must be in the range [0, 255].
    
    color_end : tuple[int, int, int]
        Ending RGB color `(R, G, B)`.
        Each component must be in the range [0, 255].
    
    convert : bint
        If True, the resulting surface is converted using
        `Surface.convert()`, producing a display-optimized copy
        (no per-pixel alpha).
    
        If False, a surface is created via `pygame.image.frombuffer`
        that directly shares memory with `rgb_gradient` (zero-copy).
    
    rgb_gradient : unsigned char[::1]
        A writable, contiguous 1D buffer of size `w * h * 3`.
    
        Memory layout (row-major):
            [R, G, B, R, G, B, ...] (no alpha channel)
    
        Requirements:
            - Must be C-contiguous
            - Must not be read-only
            - Must be correctly sized (no bounds checking is performed)
    
    Returns
    -------
    pygame.Surface
        A 24-bit RGB surface of size `(w, h)` backed by the provided
        buffer (or a converted copy if `convert=True`).
    
    Notes
    -----
    - This function executes largely without the GIL (`with nogil`) and
      uses `prange` for parallelism. Actual parallel execution depends
      on Cython/OpenMP configuration.
    
    - The algorithm operates in two phases:
        1. A single row (`row_buf`) is computed using interpolation
        2. The row is duplicated across all rows using `memcpy`
    
    - Fixed-point arithmetic (16.16 format) is used:
          t = x * (65536 / (w - 1))
          value = start + ((t * delta) >> 16)
    
      This avoids floating-point operations and improves performance.
    
    - Channel differences (`r`, `g`, `b`) are stored as signed integers
      to correctly support both increasing and decreasing gradients.
    
    - The horizontal loop (`prange`) is safe for parallel execution
      because each iteration writes to a distinct memory region.
    
    - Vertical duplication uses `memcpy`, which is typically faster
      than recomputing each row.
    
    - No alpha channel is used; the resulting surface is strictly RGB.
    
    - When `convert=False`, the returned surface directly references
      `rgb_gradient`. The buffer must remain alive and unchanged in size
      for the lifetime of the surface.
    
    Warnings
    --------
    - This is a low-level function: invalid inputs may result in undefined
      behavior (including segmentation faults).
    - No validation is performed on `rgb_gradient` for performance reasons.
    - Ensure the buffer has at least `w * h * 3` bytes before calling.
    
    Examples
    --------
    >>> import numpy as np
    >>> buf = np.empty((width * height * 3), dtype=np.uint8)
    >>> surf = horizontal_rgb_gradient_c(
    ...     width, height,
    ...     (255, 0, 0),
    ...     (0, 0, 255),
    ...     False,
    ...     buf
    ... )
    >>> type(surf)
    <class 'pygame.Surface'>
    """

    cdef:

        unsigned char r_start = color_start[ 0 ]
        unsigned char g_start = color_start[ 1 ]
        unsigned char b_start = color_start[ 2 ]

        short int r =  <unsigned char>color_end[ 0 ] - r_start
        short int g =  <unsigned char>color_end[ 1 ] - g_start
        short int b =  <unsigned char>color_end[ 2 ] - b_start

        unsigned char *p1
        unsigned int row = w * 3
        unsigned char[::1] row_buf = empty(row, order='C', dtype=uint8)

        int x, y
        unsigned int scale = 65536 // (w - 1)  # fixed-point step
        unsigned int t = 0  # accumulator (fixed-point)

    # build one row
    with nogil:
        for x in prange(w, schedule = SCHEDULE, num_threads = THREADS):
            t = x * scale
            p1 = &row_buf[ x * 3 ]

            # fixed-point interpolation
            p1[ 0 ] = <unsigned char> (r_start + ((t * r) >> 16))
            p1[ 1 ] = <unsigned char> (g_start + ((t * g) >> 16))
            p1[ 2 ] = <unsigned char> (b_start + ((t * b) >> 16))

    # copy it
        for y in prange(h, schedule = SCHEDULE, num_threads = THREADS):
            memcpy(&rgb_gradient[y * row], &row_buf[0], row)

    # Convert the generated gradient buffer to a Pygame surface with alpha support
    return frombuffer(rgb_gradient, (w, h), "RGB").convert() if convert else \
        frombuffer(rgb_gradient, (w, h), "RGB")


@cython.optimize.unpack_method_calls(True)
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check = False)
@cython.optimize.use_switch(True)
@cython.inline
@cython.final
cpdef inline object horizontal_rgba_gradient(
        const int w,
        const int h,
        tuple color_start=(255, 0, 0, 255),
        tuple color_end=(0, 255, 0, 0),
        bint convert = False,
        object surf = None
):
    """
    Generate a horizontal RGBA gradient surface.

    This function creates a `pygame.Surface` containing a smooth horizontal
    gradient between two RGBA colors. The gradient is computed once for a
    single scanline (row) and then duplicated vertically for efficiency.

    Color interpolation is linear from `color_start` (left side) to
    `color_end` (right side) across the width of the surface.

    Parameters
    ----------
    w : int
        Width of the gradient surface in pixels.
        Must be greater than 1 (at least two pixels are required to form a gradient).

    h : int
        Height of the gradient surface in pixels.
        Must be greater than 0.

    color_start : tuple[int, int, int, int], optional
        Starting color in RGBA format `(R, G, B, A)`.
        Each component must be an integer in the range [0, 255].
        Default is `(255, 0, 0, 255)` (fully opaque red).

    color_end : tuple[int, int, int, int], optional
        Ending color in RGBA format `(R, G, B, A)`.
        Each component must be an integer in the range [0, 255].
        Default is `(0, 255, 0, 0)` (fully transparent green).

    convert : bool, optional
        If True, the resulting surface is converted using
        `Surface.convert_alpha()`. This creates a new surface optimized
        for fast blitting with per-pixel alpha on the current display.

        If False, the surface returned by `pygame.image.frombuffer`
        is used directly. In this case:
            - The surface shares memory with the underlying buffer
            - No data copy is performed (zero-copy)
            - Modifying the buffer will directly modify the surface

    surf : pygame.Surface, optional
        Optional existing surface whose buffer will be reused to store
        the gradient data.

        Requirements:
            - Must be a 32-bit surface (RGBA, 4 bytes per pixel)
            - Must be writable
            - Must have sufficient size (w * h * 4 bytes)

        If provided, no new buffer is allocated, allowing memory reuse
        and reducing allocations in performance-critical code.

    Returns
    -------
    pygame.Surface
        A 32-bit RGBA surface of size `(w, h)` containing the generated
        horizontal gradient.

    Raises
    ------
    ValueError
        If:
            - `w <= 1` or `h <= 0`
            - `color_start` or `color_end` are not tuples of 4 integers
            - Any color component is outside the range [0, 255]

    TypeError
        If `surf` does not provide a compatible writable buffer.

    Notes
    -----
    - The gradient is computed once for a single row and then duplicated
      vertically using fast memory copying (e.g., `memcpy`), making this
      implementation highly efficient for large images.

    - The function is designed to run without the Global Interpreter Lock (GIL)
      in its core implementation (`horizontal_rgba_gradient_c`), enabling
      better parallel performance.

    - Fixed-point arithmetic (typically 16-bit fractional precision) is used
      instead of floating-point operations to improve performance and ensure
      deterministic results across platforms.

    - Linear interpolation per channel is computed as:
          value = start + t * (end - start)
      where `t` varies from 0.0 to 1.0 across the width.

    - Alpha is interpolated the same way as RGB, allowing smooth transparency
      gradients (e.g., fade-in / fade-out effects).

    - When `convert=False`, the returned surface is backed directly by the
      buffer. You must ensure the buffer remains alive as long as the surface
      is in use.

    Examples
    --------
    >>> gradient = horizontal_rgba_gradient(
    ...     500, 300,
    ...     (255, 0, 0, 255),
    ...     (0, 255, 0, 255)
    ... )
    >>> type(gradient)
    <class 'pygame.Surface'>

    >>> # Example with transparency gradient
    >>> gradient = horizontal_rgba_gradient(
    ...     400, 200,
    ...     (0, 0, 0, 0),
    ...     (0, 0, 0, 255)
    ... )
    """

    # Ensure width and height are valid
    if w <= 1:
        raise ValueError("Width (w) must be greater than 1.")
    if h <= 0:
        raise ValueError("Height (h) must be a positive integer.")

    # Validate color tuples
    if not isinstance(color_start, tuple) or len(color_start) != 4:
        raise ValueError("color_start must be a tuple of four integers (R, G, B, A) in the range 0-255.")

    if not isinstance(color_end, tuple) or len(color_end) != 4:
        raise ValueError("color_end must be a tuple of four integers (R, G, B, A) in the range 0-255.")

    cdef int channel
    # Ensure each color component is within the valid range (0-255)
    for channel in (*color_start, *color_end):
        if not isinstance(channel, int) or not (0 <= channel <= 255):
            raise ValueError("All RGBA values in color_start and color_end must be integers between 0 and 255.")

    if surf is not None:
        rgba_gradient = surf.get_buffer()
    else:
        rgba_gradient = empty((h * w * 4), order='C', dtype=uint8)


    return horizontal_rgba_gradient_c(
        w,
        h,
        color_start,
        color_end,
        convert,
        rgba_gradient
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
@cython.inline
@cython.final
cdef inline object horizontal_rgba_gradient_c(
    const int w,
    const int h,
    tuple color_start,
    tuple color_end,
    bint convert,
    unsigned char [::1] rgba_gradient
):

    """
    Low-level horizontal RGBA gradient generator (Cython core).
    
    This function builds a horizontal RGBA gradient directly into a
    preallocated contiguous buffer using optimized C-level operations.
    It is intended as the performance-critical backend for
    `horizontal_rgba_gradient`.
    
    The gradient is computed once for a single row using fixed-point
    linear interpolation and then duplicated vertically using fast
    memory copying (`memcpy`).
    
    No Python object allocation occurs inside the main loops.
    
    Parameters
    ----------
    w : int
        Width of the gradient in pixels.
        Must be greater than 1.
    
    h : int
        Height of the gradient in pixels.
        Must be greater than 0.
    
    color_start : tuple[int, int, int, int]
        Starting RGBA color `(R, G, B, A)`.
        Values must be in the range [0, 255].
    
    color_end : tuple[int, int, int, int]
        Ending RGBA color `(R, G, B, A)`.
        Values must be in the range [0, 255].
    
    convert : bint
        If True, the resulting surface is converted using
        `Surface.convert_alpha()`, producing a display-optimized copy.
    
        If False, a surface is created via `pygame.image.frombuffer`
        that directly shares memory with `rgba_gradient` (zero-copy).
    
    rgba_gradient : unsigned char[::1]
        A writable, contiguous 1D buffer of size `w * h * 4`.
    
        Layout:
            [R, G, B, A, R, G, B, A, ...] (row-major order)
    
        Requirements:
            - Must be C-contiguous
            - Must not be read-only
            - Must be correctly sized (no bounds checking is performed)
    
    Returns
    -------
    pygame.Surface
        A 32-bit RGBA surface backed by the provided buffer (or its copy
        if `convert=True`).
    
    Notes
    -----
    - This function runs largely without the GIL (`with nogil`) and uses
      `prange` for parallelism. Threading behavior depends on the Cython
      build configuration and environment variables (e.g., OpenMP).
    
    - The gradient is computed in two phases:
        1. A single row (`row_buf`) is generated using interpolation
        2. The row is duplicated across all rows using `memcpy`
    
    - Fixed-point arithmetic (16.16 format) is used:
          t = x * (65536 / (w - 1))
          value = start + ((t * delta) >> 16)
    
      This avoids floating-point operations and ensures deterministic,
      fast execution.
    
    - Channel deltas are stored as signed 16-bit integers to correctly
      handle both increasing and decreasing gradients.
    
    - No bounds checking (`boundscheck=False`) or wraparound protection
      is performed. Passing an invalid buffer may result in memory
      corruption or crashes.
    
    - The use of `prange` for the horizontal pass is safe because each
      iteration writes to a distinct memory region.
    
    - The vertical duplication uses `memcpy`, which is typically faster
      than recomputing each row.
    
    - When `convert=False`, the returned surface directly references
      `rgba_gradient`. The buffer must remain alive and unchanged in size
      for the lifetime of the surface.
    
    Warnings
    --------
    - This is a low-level function: invalid inputs may lead to undefined
      behavior (including segmentation faults).
    - No validation is performed on `rgba_gradient` for performance reasons.
    - Ensure that `w * h * 4` bytes are available before calling.
    
    Examples
    --------
    >>> import numpy as np
    >>> buf = np.empty((width * height * 4), dtype=np.uint8)
    >>> surf = horizontal_rgba_gradient_c(
    ...     width, height,
    ...     (255, 0, 0, 255),
    ...     (0, 255, 0, 0),
    ...     False,
    ...     buf
    ... )
    >>> type(surf)
    <class 'pygame.Surface'>
    """


    cdef:
        unsigned char r_start = color_start[0]
        unsigned char g_start = color_start[1]
        unsigned char b_start = color_start[2]
        unsigned char a_start = color_start[3]

        # signed deltas
        short int r = <int>color_end[0] - r_start
        short int g = <int>color_end[1] - g_start
        short int b = <int>color_end[2] - b_start
        short int a = <int>color_end[3] - a_start

        unsigned char *p1
        unsigned int row = w * 4
        unsigned char[::1] row_buf = empty(row, order='C', dtype=uint8)

        int x, y

        # --- fixed-point setup (16-bit fractional precision) ---
        unsigned int scale = 65536 // (w - 1)   # step in fixed-point
        unsigned int t = 0                          # accumulator

    # build one row
    with nogil:
        for x in prange(w, schedule = SCHEDULE, num_threads = THREADS):
            t = x * scale
            p1 = &row_buf[ x * 4 ]

            # fixed-point interpolation
            p1[ 0 ] = <unsigned char> (r_start + ((t * r) >> 16))
            p1[ 1 ] = <unsigned char> (g_start + ((t * g) >> 16))
            p1[ 2 ] = <unsigned char> (b_start + ((t * b) >> 16))
            p1[ 3 ] = <unsigned char> (a_start + ((t * a) >> 16))

        # copy it
        for y in prange(h, schedule = SCHEDULE, num_threads = THREADS):
            memcpy(&rgba_gradient[ y * row ], &row_buf[ 0 ], row)

    # --- convert to surface ---
    return frombuffer(rgba_gradient, (w, h), "RGBA").convert_alpha() if convert else \
           frombuffer(rgba_gradient, (w, h), "RGBA")








DEF r_max = 1.0 / 0.707106781 #inverse sqrt(0.5) or 1.0/cos45



@cython.optimize.unpack_method_calls(True)
@cython.binding(True)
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
cpdef inline object radial_gradient(
    const int w,
    const int h,
    float offset_x              = 0.5,
    float offset_y              = 0.5,
    tuple color_start           = (255, 0, 0),
    tuple color_end             = (0, 0, 0),
    object precomputed_gradient = None,
    float scale_factor          = r_max,
    unsigned short int threads  = 8
):
    """
    Generate a radial RGB gradient image using a precomputed 1D gradient.

    This function creates a radial gradient centered at (offset_x, offset_y)
    in normalized coordinates. Each pixel's distance from the center is mapped
    to an index in a 1D gradient array, producing smooth radial color transitions.

    Parameters
    ----------
    w : int
        Width of the output image (must be > 1).
    h : int
        Height of the output image (must be > 1).
    offset_x : float, optional
        Horizontal center offset in normalized coordinates [0, 1].
    offset_y : float, optional
        Vertical center offset in normalized coordinates [0, 1].
    color_start : tuple(int, int, int)
        Starting RGB color of the gradient.
    color_end : tuple(int, int, int)
        Ending RGB color of the gradient.
    precomputed_gradient : 1D array-like (uint8), optional
        Precomputed RGB gradient array of shape (N*3,).
        If None, a gradient is generated internally.
    scale_factor : float
        Scaling factor applied to radial distance.
    threads : int
        Number of threads used for parallel computation.

    Returns
    -------
    pygame.Surface
        A surface containing the generated radial gradient (RGB, 24-bit).

    Raises
    ------
    ValueError
        If inputs are invalid (dimensions, colors, gradient format).
    TypeError
        If precomputed_gradient is not contiguous or of incorrect type.
    """


    if not isinstance(color_start, tuple) or len(color_start) != 3:
        raise ValueError("color_start must be a tuple of four integers (R, G, B) in the range 0-255.")
    if not isinstance(color_end, tuple) or len(color_end) != 3:
        raise ValueError("color_end must be a tuple of four integers (R, G, B) in the range 0-255.")

    cdef int channel
    # Ensure each color component is within [0, 255]
    for channel in (*color_start, *color_end):
        if not isinstance(channel, int) or not (0 <= channel <= 255):
            raise ValueError("All RGB values in color_start and color_end must be integers between 0 and 255.")


    if scale_factor is None or scale_factor <= 0:
        raise ValueError("scale_factor cannot be None and must be > 0.")

    if w <= 1 or h <= 1:
        raise ValueError("Width and height must be > 1.")


    if precomputed_gradient is not None:
        if not is_type_memoryview(precomputed_gradient):
            if isinstance(precomputed_gradient, numpy.ndarray) and not precomputed_gradient.flags['C_CONTIGUOUS']:
                raise TypeError("Argument 'precomputed_gradient' must be contiguous.")

            # Ensure gradient is 1D
            if precomputed_gradient.ndim != 1:
                raise ValueError(
                    f"Argument 'precomputed_gradient' must be a 1D array. Received: "
                    f"{(<object> precomputed_gradient).ndim} dimensions.")

            # Ensure dtype is uint8 (RGB packed)
            if (<object>precomputed_gradient).dtype != numpy.uint8:
                raise ValueError(
                    f"Input array precomputed_gradient must be of type uint8, "
                    f"got {precomputed_gradient.dtype}.")

            # Ensure gradient has valid length
            if (<object>precomputed_gradient).shape[0] <= 1:
                raise ValueError(
                    f"Input array precomputed_gradient array length must be >1, "
                    f"got {precomputed_gradient.shape[0]}.")


    cdef:
        unsigned short int byte_size = 3
        unsigned char[:, :, ::1] rgb_array = empty((h, w, byte_size), order='C', dtype=numpy.uint8)

        # Coordinates in normalized space
        float nx, ny

        # Maximum radius scaling factor
        float r0 = <float>sqrt(
            (w * scale_factor) * (w * scale_factor) +
            (h * scale_factor) * (h * scale_factor)
        )

        int i, j
        unsigned int x

        # Precompute reciprocal dimensions for normalization
        float n1 = <float>1.0 / w
        float n2 = <float>1.0 / h

        # Combine radial scaling constants (avoids repeated multiplications)
        float r0_scaled = r0 * r_max

        # Raw pointers for fast memory access
        unsigned char *p1  # destination pixel pointer
        unsigned char *p2  # source gradient pointer

    cdef:
        unsigned short int THREADS = threads
        unsigned char[::1] gradient_array


    if precomputed_gradient is None:
        precomputed_gradient = create_line_gradient_rgb(
            <int>sqrt(w * w + h * h),
            color_start=color_start,
            color_end=color_end
        )

    gradient_array = precomputed_gradient

    # Maximum valid gradient index
    cdef Py_ssize_t l = len(gradient_array) // byte_size

    with nogil:
        for j in prange(h, schedule=SCHEDULE, num_threads=THREADS):

            # Normalize Y coordinate and apply offset
            ny = (<float> j * n2) - <float> offset_y

            for i in range(w):

                # Normalize X coordinate and apply offset
                nx = (<float> i * n1) - <float> offset_x

                # Compute radial distance and map to gradient index
                x = <int>(<float>sqrt(nx * nx + ny * ny) * r0_scaled)


                # Pointer to destination pixel (RGB)
                p1 = &rgb_array[j, i, 0]

                # If outside gradient range → set pixel to black
                if x >= l:

                    memset(p1, 0, byte_size)
                    continue

                # Pointer to gradient color (3 bytes per color)
                p2 = &gradient_array[x * byte_size]

                # Copy RGB values from gradient to output pixel
                memcpy(p1, p2, byte_size * sizeof(unsigned char))

    return frombuffer(rgb_array, (w, h), "RGB")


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
cpdef inline object radial_gradient_rgba(
        const int w,
        const int h,
        float offset_x              = 0.5,
        float offset_y              = 0.5,
        tuple color_start           = (255, 0, 0, 255),
        tuple color_end             = (0, 0, 0, 0),
        object precomputed_gradient = None,
        float scale_factor          = r_max,
        unsigned short int threads  = 8
):
    """
    Generate a radial RGBA gradient image.

    This function creates a radial gradient centered at (offset_x, offset_y)
    using a 1D precomputed RGBA gradient. Each pixel is assigned a color based
    on its radial distance from the center.

    The gradient is computed in normalized coordinate space, where:
        nx = (i / w) - offset_x
        ny = (j / h) - offset_y

    The distance from the center determines the index into the gradient array.

    Parameters
    ----------
    w : int
        Width of the output image (must be > 1).
    h : int
        Height of the output image (must be > 1).
    offset_x : float, optional
        Horizontal center of the gradient (normalized [0, 1]).
    offset_y : float, optional
        Vertical center of the gradient (normalized [0, 1]).
    color_start : tuple(int, int, int, int)
        Starting RGBA color.
    color_end : tuple(int, int, int, int)
        Ending RGBA color.
    precomputed_gradient : 1D array-like (uint8), optional
        Precomputed RGBA gradient array (flat, length = N*4).
        If None, it is generated internally.
    scale_factor : float
        Controls the spread of the radial gradient.
    threads : int
        Number of threads used for parallel computation.

    Returns
    -------
    pygame.Surface
        A 32-bit RGBA surface containing the radial gradient.

    Raises
    ------
    ValueError
        If inputs are invalid (dimensions, colors, gradient format).
    TypeError
        If precomputed_gradient is not contiguous or incorrect type.

    Notes
    -----
    - The gradient array is expected to be flat (1D) with RGBA ordering.
    - Each pixel is computed independently, making this function suitable
      for parallel execution using prange.
    """


    if not isinstance(color_start, tuple) or len(color_start) != 4:
        raise ValueError("color_start must be a tuple of four integers (R, G, B, A) in the range 0-255.")
    if not isinstance(color_end, tuple) or len(color_end) != 4:
        raise ValueError("color_end must be a tuple of four integers (R, G, B, A) in the range 0-255.")

    cdef int channel
    # Ensure all RGBA components are valid integers in [0, 255]
    for channel in (*color_start, *color_end):
        if not isinstance(channel, int) or not (0 <= channel <= 255):
            raise ValueError("All RGBA values in color_start and color_end must be integers between 0 and 255.")


    if scale_factor is None or scale_factor <= 0:
        raise ValueError("scale_factor must be greater than 0.")
    if w <= 1:
        raise ValueError("Width (w) must be greater than 1.")
    if h <= 1:
        raise ValueError("Height (h) must be greater than 1.")


    if precomputed_gradient is not None:
        if not is_type_memoryview(precomputed_gradient):
            if isinstance(precomputed_gradient, numpy.ndarray) and not precomputed_gradient.flags['C_CONTIGUOUS']:
                raise TypeError("precomputed_gradient must be a contiguous array.")

            # Must be 1D flat array (RGBA packed)
            if precomputed_gradient.ndim != 1:
                raise ValueError(
                    f"precomputed_gradient must be a 1D array. Received: "
                    f"{(<object> precomputed_gradient).ndim} dimensions."
                )

            # Must be uint8 (byte data)
            if (<object> precomputed_gradient).dtype != numpy.uint8:
                raise ValueError(
                    f"precomputed_gradient must be of type uint8, got {precomputed_gradient.dtype}."
                )

            # Must contain at least one color
            if (<object> precomputed_gradient).shape[0] <= 1:
                raise ValueError(
                    f"precomputed_gradient length must be >1, got {precomputed_gradient.shape[0]}."
                )

    # Note: assumes gradient is in RGBA byte order (4 bytes per pixel)

    cdef:
        unsigned char[:, :, ::1] rgb_array = empty((h, w, 4), order='C', dtype=numpy.uint8)

        # Normalized coordinates
        float nx, ny

        # Precompute scaled width/height
        float w2 = <float>w * <float>scale_factor
        float h2 = <float>h * <float>scale_factor

        # Maximum radial scaling factor
        float r0 = <float>sqrt(w2 * w2 + h2 * h2) * r_max

        int i, j
        unsigned int x

        # Precompute normalization factors
        float n1 = <float>1.0 / w
        float n2 = <float>1.0 / h

        # Thread count
        unsigned short int THREADS = threads

        # Raw pointers for fast memory access
        unsigned char *p1  # destination pixel
        unsigned char *p2  # source gradient pixel


    cdef unsigned char[::1] gradient_array = (
        create_line_gradient_rgba(
            <int>sqrt(w ** 2 + h ** 2),
            color_start=color_start,
            color_end=color_end
        ) if precomputed_gradient is None else precomputed_gradient
    )

    # Total byte length of gradient
    cdef unsigned int l = len(gradient_array) - 1

    with nogil:
        for j in prange(h, schedule=SCHEDULE, num_threads=THREADS):

            # Normalize Y coordinate relative to center
            ny = (<float>j * n2) - <float>offset_y

            for i in range(w):

                # Normalize X coordinate relative to center
                nx = (<float>i * n1) - <float>offset_x

                # Compute radial distance and map to gradient index
                x = <int>(<float>sqrt(nx * nx + ny * ny) * r0)

                # Pointer to destination pixel (RGBA)
                p1 = &rgb_array[j, i, 0]

                # If outside gradient range → set transparent black
                if x > l:
                    memset(p1, 0, 4)
                    continue

                # Pointer to gradient color (4 bytes per pixel)
                p2 = &gradient_array[x * 4]

                # Copy RGBA from gradient to output
                memcpy(p1, p2, 4)

    return frombuffer(rgb_array, (w, h), "RGBA")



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
cpdef inline object quadrant_radial_gradient(
        const int w,
        const int h,
        tuple color_start=(255, 0, 0),
        tuple color_end=(0, 0, 0),
        object gradient_lut=None,
        float scale_factor=1.4,
        unsigned short int threads=8
):
    """
    Generate a radial RGB gradient using quadrant symmetry for performance.

    This function computes only the top-left quarter of the image and mirrors
    the result into the other three quadrants (NW, NE, SE, SW), reducing
    computation by ~4x.

    The gradient is sampled from a 1D RGB lookup table (gradient_lut)

    Parameters
    ----------
    w : int
        Image width.
    h : int
        Image height.
    color_start : tuple (R, G, B)
        Starting color of the gradient.
    color_end : tuple (R, G, B)
        Ending color of the gradient.
    gradient_lut : 1D uint8 buffer (optional)
        Precomputed RGB gradient lookup table (interleaved RGBRGB...).
        If None, it is generated internally.
    scale_factor : float
        Scales the effective radius of the gradient.
        Larger values "stretch" the gradient outward.
    threads : int
        Number of threads used for parallel computation.

    Returns
    -------
    Image-like object
        RGB image buffer of shape (h, w).

    Notes
    -----
    - Memory layout is C-contiguous: (h, w, 3)
    - Uses prange for parallelism (thread-safe due to quadrant partitioning)
    - Uses memcpy for fast RGB copy (3 bytes per pixel)
    """

    # --- Input validation ---
    assert r_max != 0, "Constant r_max cannot be null"

    if scale_factor <= 0:
        raise ValueError("Argument amplitude cannot be <= 0.0 (default is 1.4)")

    assert w > 0, "Argument w cannot be <= 0"
    assert h > 0, "Argument h cannot be <= 0"

    cdef:
        # Normalized coordinates centered around 0
        float nx, ny

        # Scaled dimensions (used to compute max radius)
        float w2 = <float>w * scale_factor
        float h2 = <float>h * scale_factor

        # Maximum radius scaling factor
        float r0 = <float>sqrt(w2 * w2 + h2 * h2) * r_max

        # Output RGB image buffer (C-contiguous: [row, col, channel])
        unsigned char[:, :, ::1] rgb_array = empty((h, w, 3), order='C', dtype=uint8)

        int i, j
        unsigned int x  # index into gradient LUT

        # Precompute normalization factors (avoid division in loop)
        float n1 = <float>1.0 / w
        float n2 = <float>1.0 / h

        # Pointers for fast memory access
        unsigned char *p1  # source (gradient LUT)
        unsigned char *p2  # destination (image buffer)

        # Precompute bounds for symmetry
        unsigned int w1 = w - 1
        unsigned int h1 = h - 1
        unsigned int w_i
        unsigned int h_j

    cdef unsigned short int THREADS = threads

    # 1D gradient buffer (interleaved RGB)
    cdef unsigned char[::1] gradient_1d

    # --- Build gradient lookup table if not provided ---
    if gradient_lut is None:
        gradient_lut = create_line_gradient_rgb(
            <int>sqrt(w * w + h * h),
            color_start=color_start,
            color_end=color_end
        )

    gradient_1d = gradient_lut

    # Last valid index in LUT (used for clamping if needed)
    cdef unsigned int l = len(gradient_1d) - 1

    # --- Main computation (parallel over half height) ---
    with nogil:
        for j in prange(h >> 1, schedule=SCHEDULE, num_threads=THREADS):

            # Normalize Y to [-0.5, 0.5]
            ny = (<float>j * n2) - 0.5

            for i in range(w >> 1):

                # Normalize X to [-0.5, 0.5]
                nx = (<float>i * n1) - 0.5

                # Compute radial distance and map to LUT index
                # (distance -> gradient position)
                x = <int>(sqrt(nx * nx + ny * ny) * r0)

                # Convert pixel index to RGB index (3 bytes per pixel)
                x = x * 3

                # Pointer to current pixel (top-left quadrant)
                p2 = &rgb_array[ j, i, 0 ]

                # Symmetric coordinates
                w_i = w1 - i
                h_j = h1 - j

                if x > l:
                    memset(p2, 0, 3)
                    # NE
                    memset(&rgb_array[ j, w_i, 0 ], 0, 3)
                    # SE
                    memset(&rgb_array[ h_j, w_i, 0 ], 0, 3)
                    # SW
                    memset(&rgb_array[ h_j, i, 0 ], 0, 3)
                    continue


                # Pointer to gradient color (R,G,B)
                p1 = &gradient_1d[x]

                # NW (original)
                memcpy(p2, p1, 3)
                # NE
                memcpy(&rgb_array[j, w_i, 0], p1, 3)
                # SE
                memcpy(&rgb_array[h_j, w_i, 0], p1, 3)
                # SW
                memcpy(&rgb_array[h_j, i, 0], p1, 3)

    # Convert raw buffer into image object
    return frombuffer(rgb_array, (w, h), "RGB")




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
cpdef inline object quadrant_radial_gradient_alpha(
        const int w,
        const int h,
        tuple color_start=(255, 0, 0, 255),
        tuple color_end=(0, 0, 0, 0),
        object gradient_lut=None,
        float scale_factor=1.4,
        unsigned short int threads=8
):
    """
    Generate a radial RGBA gradient using quadrant symmetry and a lookup table.

    This function computes the gradient for the top-left quadrant only and mirrors
    the result into the other three quadrants (NE, SE, SW), reducing computation
    by ~4x.

    The gradient is sampled from a 1D RGBA lookup table (gradient_lut) where
    each pixel is stored as 4 consecutive bytes (R, G, B, A).

    Parameters
    ----------
    w : int
        Image width.
    h : int
        Image height.
    color_start : tuple (R, G, B, A)
        Starting color of the gradient.
    color_end : tuple (R, G, B, A)
        Ending color of the gradient (often transparent).
    gradient_lut : 1D uint8 buffer (optional)
        Precomputed RGBA gradient (interleaved: RGBARGBA...).
        If None, it is generated internally.
    scale_factor : float
        Controls how far the gradient extends. Larger values stretch it.
    threads : int
        Number of threads used for parallel computation (prange).

    Returns
    -------
    Image-like object
        RGBA image buffer of shape (h, w).

    Notes
    -----
    - Memory layout is C-contiguous: (h, w, 4)
    - Uses memcpy (fast) for pixel writes (4 bytes per pixel)
    - Thread-safe due to quadrant partitioning (no overlapping writes)
    """

    # --- Input validation ---
    assert r_max != 0, "Constant r_max cannot be null"

    if scale_factor <= 0:
        raise ValueError("Argument amplitude cannot be <= 0.0 (default is 1.4)")

    assert w > 0, "Argument w cannot be <= 0"
    assert h > 0, "Argument h cannot be <= 0"

    cdef:
        # Normalized coordinates centered around 0
        float nx, ny

        # Scaled dimensions (affects gradient radius)
        float w2 = <float>w * scale_factor
        float h2 = <float>h * scale_factor

        # Maximum radius scaling factor
        float r0 = <float>sqrt(w2 * w2 + h2 * h2) * r_max

        # Output buffer: (row, col, RGBA), C-contiguous
        unsigned char[:, :, ::1] rgb_array = empty((h, w, 4), order='C', dtype=numpy.uint8)

        int i, j
        unsigned int x  # index into LUT

        # Precomputed normalization factors
        float n1 = 1.0 / w
        float n2 = 1.0 / h

        # Pointers for fast memory operations
        unsigned char *p1  # source (gradient LUT)
        unsigned char *p2  # destination (image buffer)

        # Precomputed symmetry bounds
        unsigned int width_1 = w - 1
        unsigned int height_1 = h - 1
        unsigned int w_i
        unsigned int h_j

    cdef unsigned short int THREADS = threads

    # 1D RGBA gradient buffer
    cdef unsigned char[::1] gradient_1d

    # --- Build gradient LUT if not provided ---
    if gradient_lut is None:
        gradient_lut = create_line_gradient_rgba(
            <int>sqrt(w * w + h * h),
            color_start=color_start,
            color_end=color_end
        )

    gradient_1d = gradient_lut

    # Last valid index in LUT (used for bounds checking)
    cdef unsigned int l = len(gradient_1d) - 1

    # --- Main loop (parallel over half height) ---
    with nogil:
        for j in prange(h >> 1, schedule=SCHEDULE, num_threads=THREADS):

            # Normalize Y coordinate to [-0.5, 0.5]
            ny = (j * n2) - 0.5

            for i in range(w >> 1):

                # Normalize X coordinate to [-0.5, 0.5]
                nx = (i * n1) - 0.5

                # Compute radial distance and map to LUT index
                x = <int>(sqrt(nx * nx + ny * ny) * r0)

                # Convert pixel index → byte index (RGBA = 4 bytes)
                x = x * 4

                # Pointers to source color and destination pixel
                p1 = &gradient_1d[x]
                p2 = &rgb_array[j, i, 0]

                # Compute symmetric coordinates
                w_i = width_1 - i
                h_j = height_1 - j

                # --- Bounds safety check ---
                # If index exceeds LUT, write transparent pixels
                if x > l:
                    # Fill 4 symmetric pixels with zeros (RGBA = 0,0,0,0)
                    memset(p2, 0, 4)                              # NW
                    memset(&rgb_array[j, w_i, 0], 0, 4)           # NE
                    memset(&rgb_array[h_j, w_i, 0], 0, 4)         # SE
                    memset(&rgb_array[h_j, i, 0], 0, 4)           # SW

                    # Skip remaining code in this iteration
                    continue

                # --- Copy color to 4 quadrants (symmetry optimization) ---

                # NW (original computed pixel)
                memcpy(p2, p1, 4)

                # NE (mirror horizontally)
                memcpy(&rgb_array[j, w_i, 0], p1, 4)

                # SE (mirror horizontally + vertically)
                memcpy(&rgb_array[h_j, w_i, 0], p1, 4)

                # SW (mirror vertically)
                memcpy(&rgb_array[h_j, i, 0], p1, 4)

    # Convert raw buffer to image-like object
    return frombuffer(rgb_array, (w, h), "RGBA")  # .convert_alpha()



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
cpdef inline float _test_color_dist_hsv(list rgb1, list rgb2):
    """
    TEST ONLY
    """
    cdef hsv hsv_1, hsv_2
    hsv_1 = struct_rgb_to_hsv(<float>rgb1[0]/<float>255.0, <float>rgb1[1]/<float>255.0, <float>rgb1[2]/<float>255.0)
    hsv_2 = struct_rgb_to_hsv(<float>rgb2[0]/<float>255.0, <float>rgb2[1]/<float>255.0, <float>rgb2[2]/<float>255.0)
    return squared_hsv_distance(hsv_1, hsv_2)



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
cdef inline float squared_hsv_distance(const hsv hsv_1, const hsv hsv_2)nogil:

    """
    Computes the squared Euclidean distance between two colors in the HSV color space.

    This function calculates the perceptual difference between two colors 
    represented in the HSV (Hue, Saturation, Value) model using the squared 
    Euclidean distance formula:

        d^2 = (h1 - h2)^2 + (s1 - s2)^2 + (v1 - v2)^2

    Since this function returns the squared distance, it avoids the computational 
    cost of computing the square root. If the actual distance is needed, the 
    square root can be taken externally.

    Note:
        - The hue component (h) is assumed to be on a linear scale (not wrapped around 360°).
        - This function is marked `nogil` for efficient multi-threaded execution.

    :param hsv_1: normalised values; struct hsv (h, s, v) - First HSV color.
    :param hsv_2: normalised values; struct hsv (h, s, v) - Second HSV color.
    
    :return: float - Squared Euclidean distance between the two colors.
    
    """
    return (hsv_1.h - hsv_2.h) ** 2 + (hsv_1.s - hsv_2.s) ** 2 + (hsv_1.v - hsv_2.v) ** 2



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
cpdef inline float _test_color_dist_hsl(list rgb1, list rgb2):
    """
    TEST ONLY
    """
    cdef hsl hsl_1, hsl_2
    hsl_1 = struct_rgb_to_hsl(<float>rgb1[0]/255.0, <float>rgb1[1]/255.0, <float>rgb1[2]/255.0)
    hsl_2 = struct_rgb_to_hsl(<float>rgb2[0]/255.0, <float>rgb2[1]/255.0, <float>rgb2[2]/255.0)
    return squared_hsl_distance(hsl_1, hsl_2)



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
cdef inline float squared_hsl_distance(const hsl hsl_1, const hsl hsl_2)nogil:
    """
    Computes the squared Euclidean distance between two colors in the HSL color space.
    
    This function calculates the perceptual difference between two colors 
    represented in the HSL (Hue, Saturation, Luma) model using the squared 
    Euclidean distance formula:
    
       d^2 = (h1 - h2)^2 + (s1 - s2)^2 + (l1 - l2)^2
    
    Since this function returns the squared distance, it avoids the computational 
    cost of computing the square root. If the actual distance is needed, the 
    square root can be taken externally.
    
    Note:
       - The hue component (h) is assumed to be on a linear scale (not wrapped around 360°).
       - This function is marked `nogil` for efficient multi-threaded execution.
    
    :param hsl_1: hsl - normalised values; struct (h, s, l) First HSL color.
    :param hsl_2: hsl - normalised values; struct (h, s, l) Second HSL color.
    
    :return: float - Squared Euclidean distance between the two colors.
    """
    return (hsl_1.h - hsl_2.h) ** 2 + (hsl_1.s - hsl_2.s) ** 2 + (hsl_1.l - hsl_2.l) ** 2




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
cpdef inline (unsigned char, unsigned char, unsigned char) test_color_diff_hsv(
        list rgb__,
        palette_
):
    """
    TEST ONLY
    A helper function for testing purposes that finds the closest color match in HSV space.

    :param rgb__: A list of three integers representing an RGB color in the range [0, 255].
    :param palette_: A color palette, expected to be a list or NumPy array of RGB colors.

    :return: A tuple of three unsigned char values representing the closest matching RGB color.

    :raises ValueError: If `palette_` is None.
    """

    # Define a struct to store the normalized RGB values
    cdef rgb rgb_

    # Normalize RGB values from [0, 255] to [0.0, 1.0]
    rgb_.r = <float> rgb__[ 0 ] / <float> 255.0
    rgb_.g = <float> rgb__[ 1 ] / <float> 255.0
    rgb_.b = <float> rgb__[ 2 ] / <float> 255.0

    # Define a variable to store the number of colors in the palette
    cdef Py_ssize_t l

    if palette_ is not None:
        # Get the length of the palette (number of colors)
        l = len(palette_)
    else:
        # Raise an error if the palette is None
        raise ValueError(f"Argument palette_ cannot be None")

    # Call the function to find the closest color match in HSV space
    return closest_hsv_color(rgb_, palette_, l)



# todo pass pointer for variable and modify inplace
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
cdef inline (unsigned char, unsigned char, unsigned char) closest_hsv_color(
        const rgb target_color,
        const float [:, ::1] color_palette,
        const Py_ssize_t palette_size):

    """
    Find the closest color match in HSV color space for a given color from a palette.
    
    This function compares a given color (target_color) with a palette of RGB colors, 
    finding the closest match based on the difference in their HSV values. The comparison 
    is done in the HSV color space to achieve a perceptually accurate distance, which is 
    often more aligned with human color perception than direct RGB comparison.

    :param target_color: 
        A struct RGB (float, float, float) containing the target pixel color, with RGB values normalized 
        in the range [0.0, 1.0].
        
    :param color_palette: 
        A numpy.ndarray with shape (w, 3) and dtype float32, representing a palette of 
        colors in RGB, with each color normalized in the range [0.0, 1.0]. The palette 
        should contain `w` colors, where each color is a 3-element array of RGB values.
        
    :param palette_size: 
        An integer representing the number of colors in the palette (`w`).
        
    :return: 
        A tuple containing the RGB values of the closest matching color from the palette, 
        in the range [0, 255].
    
    :raises ValueError:
        - If `target_color` contains values greater than 1.0.
        - If `palette_size` does not match the length of `color_palette`.
    
    :raises TypeError:
        - If `color_palette` is not a contiguous 2D NumPy array.
        - If `color_palette` does not have exactly 3 color components per row.
        - If `color_palette` has zero length.
         
    **Example**:
    ```python
    palette = numpy.asarray(create_line_gradient_rgb(256, (0, 0, 0), (0, 255, 0)), dtype=numpy.float32)
    palette /= 255.0
    print(test_color_diff_hsv([0, 254, 0], palette))
    ```
    This example creates a palette from black to green, and then finds the closest match to 
    the color [0, 254, 0] (a green shade) in the palette using the `closest_hsv_color` function.
    """

    if target_color.r > 1.0 or target_color.g > 1.0 or target_color.b > 1.0:
        raise ValueError(
            f"target_color values must be <= 1.0, got "
            f"{target_color.r}, {target_color.g}, {target_color.b}"
        )

    if palette_size <= 0:
        raise ValueError("palette_size must be > 0")

    if isinstance(color_palette, np.ndarray):

        if color_palette.ndim != 2 or color_palette.shape[1] != 3:
            raise TypeError(
                f"argument palette_ must have 2 dimensions (w, 3) "
                f"containing RGB values, got '{color_palette.ndim} "
                f"dimensions and '{color_palette.shape[1]} color components.")


        if palette_size != color_palette.shape[0]:
            raise ValueError(f"Argument palette_size ({palette_size}) does not match the "
                     f"length of the array palette_ ({color_palette.shape[0]}).")

    cdef:
        int i  # Loop index for iterating through the palette
        hsv hsv1, hsv2  # HSV color structs for target_color and each palette color
        float max_value  # Stores the minimum color difference (HSV)
        float current_value  # Holds the current HSV difference for each palette color
        int min_index = 0 # Index of the color with the minimum difference
        const float * p1  # Pointer to the current palette color in the loop

    with nogil:
        # Convert the RGB value of target_color to HSV (target_color is in RGB normalized)
        hsv1 = struct_rgb_to_hsv(target_color.r, target_color.g, target_color.b)

        #  (max possible RGB distance)
        max_value = <float> (255 ** 2 + 255 ** 2 + 255 ** 2)

        # Loop through the palette to find the closest color in HSV space
        for i in range(palette_size):
            p1 = &color_palette[ i, 0 ]  # Pointer to the current palette color
            # Convert the current palette color from RGB to HSV
            hsv2 = struct_rgb_to_hsv(p1[0], p1[1], p1[2])

            # Calculate the HSV distance between target_color and the current palette color
            current_value = <float> squared_hsv_distance(hsv1, hsv2)

            # If the current distance is smaller than the previous smallest, update
            if current_value < max_value:
                max_value = current_value  # Update the minimum distance
                min_index = i  # Update the index of the closest color

        # Return the RGB values of the closest color, scaled to [0..255] and rounded
        return <unsigned char> round_c(color_palette[ min_index, 0 ] * <float> 255.0), \
               <unsigned char> round_c(color_palette[ min_index, 1 ] * <float> 255.0), \
               <unsigned char> round_c(color_palette[ min_index, 2 ] * <float> 255.0)



# todo pass pointer for variable and modify inplace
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
cpdef inline (unsigned char, unsigned char, unsigned char) test_color_diff_hsl(
        list rgb__,
        palette_):
    """
    TEST ONLY
    A helper function for testing purposes that finds the closest color match in HSL space.

    :param rgb__: A list of three integers representing an RGB color in the range [0, 255].
    :param palette_: A color palette, expected to be a list or NumPy array of RGB colors.

    :return: A tuple of three unsigned char values representing the closest matching RGB color.

    :raises ValueError: If `palette_` is None.
    """

    # Define a struct to store the normalized RGB values
    cdef rgb rgb_

    # Normalize RGB values from [0, 255] to [0.0, 1.0]
    rgb_.r = <float> rgb__[ 0 ] / <float> 255.0
    rgb_.g = <float> rgb__[ 1 ] / <float> 255.0
    rgb_.b = <float> rgb__[ 2 ] / <float> 255.0

    # Define a variable to store the size of the palette
    cdef Py_ssize_t l

    if palette_ is not None:
        # Get the number of colors in the palette
        l = len(palette_)
    else:
        # Raise an error if the palette is None
        raise ValueError(f"Argument palette_ cannot be None")

    # Call the function to find the closest color match in HSL space
    return closest_hsl_color(rgb_, palette_, l)


# todo pass pointer for variable and modify inplace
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
cdef inline (unsigned char, unsigned char, unsigned char) closest_hsl_color(
        const rgb target_color,
        const float [:, :] color_palette,
        const Py_ssize_t palette_size):

    """
    Find the closest color match in HSL color space for a given color from a palette.
    
    This function compares a given color (target_color) with a palette of RGB colors, 
    finding the closest match based on the difference in their HSL values. The comparison 
    is done in the HSL color space to achieve a perceptually accurate distance, which is 
    often more aligned with human color perception than direct RGB comparison.

    :param target_color: 
        A struct RGB (float, float, float) containing the target pixel color, with RGB values normalized 
        in the range [0.0, 1.0].
        
    :param color_palette: 
        A numpy.ndarray with shape (w, 3) and dtype float32, representing a palette of 
        colors in RGB, with each color normalized in the range [0.0, 1.0]. The palette 
        should contain `w` colors, where each color is a 3-element array of RGB values.
        
    :param palette_size: 
        An integer representing the number of colors in the palette (`w`).
        
    :return: 
        A tuple containing the RGB values of the closest matching color from the palette, 
        in the range [0, 255].
    
    :raises ValueError:
        - If `target_color` contains values greater than 1.0.
        - If `palette_size` does not match the length of `color_palette`.
    
    :raises TypeError:
        - If `color_palette` is not a contiguous 2D NumPy array.
        - If `color_palette` does not have exactly 3 color components per row.
        - If `color_palette` has zero length.
        
    **Example**:
    ```python
    palette = numpy.asarray(create_line_gradient_rgb(256, (0, 0, 0), (0, 255, 0)), dtype=numpy.float32)
    palette /= 255.0
    print(test_color_diff_hsl([0, 254, 0], palette))
    ```
    This example creates a palette from black to green, and then finds the closest match to 
    the color [0, 254, 0] (a green shade) in the palette using the `closest_hsl_color` function.
    """

    if target_color.r > 1.0 or target_color.g > 1.0 or target_color.b > 1.0:
        raise ValueError(f"Argument target_color struct has at least "
                         f"one value greater than 1.0, values are: "
                         f"'{target_color.r}, {target_color.g}, {target_color.b}'")

    if color_palette is not None:

        if not is_type_memoryview(color_palette) and isinstance(color_palette, np.ndarray):
            if not color_palette.flags['C_CONTIGUOUS']:
                raise TypeError(f"Argument color_palette must be a contiguous 2d array.")

            if color_palette.ndim != 2 or color_palette.shape[1] != 3:
                raise TypeError(
                    f"argument color_palette must have 2 dimensions (w, 3) "
                    f"containing RGB values, got '{color_palette.ndim} "
                    f"dimensions and '{color_palette.shape[1]} color components.")

            if color_palette.shape[0] == 0:
                raise TypeError(f"Argument color_palette length cannot be zero.")


            if palette_size != color_palette.shape[0]:
                raise ValueError(f"Argument palette_size ({palette_size}) does not match the "
                         f"length of the array color_palette ({color_palette.shape[0]}).")


    cdef:
        hsl hsl1, hsl2
        float max_value, current_value = 0
        int min_index = 0, i

    with nogil:

        # THE RGB TO HSL VALUE NEVER CHANGE INSIDE THE LOOP
        hsl1 = struct_rgb_to_hsl(<float>target_color.r, <float>target_color.g, <float>target_color.b)

        # Set initial minimum difference to a large value (max possible RGB distance)
        max_value = <float> (255 ** 2 + 255 ** 2 + 255 ** 2)

        for i in range(palette_size):

            p1 = &color_palette[ i, 0 ]  # Pointer to the current palette color
            # Convert the current palette color from RGB to HSL
            hsl2 = struct_rgb_to_hsl(p1[ 0 ], (p1 + 1)[ 0 ], (p1 + 2)[ 0 ])

            # Calculate the HSL distance between target_color and the current palette color
            current_value = <float> squared_hsl_distance(hsl1, hsl2)

            # If the current distance is smaller than the previous smallest, update
            if current_value < max_value:
                max_value = current_value  # Update the minimum distance
                min_index = i  # Update the index of the closest color

        # Return the RGB values of the closest color, scaled to [0..255] and rounded
        return <unsigned char> round_c(color_palette[ min_index, 0 ] * 255.0), \
               <unsigned char> round_c(color_palette[ min_index, 1 ] * 255.0), \
               <unsigned char> round_c(color_palette[ min_index, 2 ] * 255.0)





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
cpdef inline test_closest_color_rgb(list color_rgb, palette_rgb):
    """
    TEST FUNCTION (DEBUG ONLY)

    Finds the closest color in an RGB palette using `closest_color_rgb`.

    This function is intended for testing and validating the RGB-based
    nearest-color implementation.

    It does not perform any preprocessing or optimization and should
    not be used in performance-critical code.

    Parameters
    ----------
    color_rgb : list
        Input RGB color as [R, G, B] in the range [0–255].
    palette_rgb : array-like (Nx3)
        RGB palette to search from.

    Returns
    -------
    rgb
        Closest matching palette color in RGB space.
    """

    cdef rgb rgb_color

    # Convert Python list into C RGB struct
    rgb_color.r = <float>color_rgb[0]
    rgb_color.g = <float>color_rgb[1]
    rgb_color.b = <float>color_rgb[2]

    # Call optimized RGB nearest-color search
    return closest_color_rgb(rgb_color, palette_rgb)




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
cdef inline rgb closest_color_rgb(
        const rgb rgb_colors,
        float[:, ::1] palette_rgb,
) nogil:
    """
    Find the closest color in a palette using a weighted RGB distance.

    This function computes the squared distance between an input color and
    each color in the palette using a perceptually weighted RGB metric:

        distance = 0.3 * ΔR² + 0.59 * ΔG² + 0.11 * ΔB²

    The weights approximate human sensitivity (green > red > blue).

    Parameters
    ----------
    rgb_colors : rgb
        Input color (expected in the same scale as palette, typically 0–255).
    palette_rgb : float[:, ::1]
        2D array of shape (N, 3) containing palette colors (R, G, B).
        Must be C-contiguous along rows.

    Returns
    -------
    rgb
        The closest color from the palette.

    Notes
    -----
    - Runs in O(N) time (linear scan).
    - Uses squared distance (no sqrt for performance).
    - Assumes palette and input are in the same color space and scale.
    - Safe for nogil execution.
    """

    cdef:
        int i
        rgb best_rgb                # output color
        float v_min = 65025.0      # current minimum distance (max possible ≈ 255²)
        float* color_index = NULL  # pointer to best palette color (IMPORTANT: initialized)
        Py_ssize_t w = len(palette_rgb)

        # Input color components (local copies for speed)
        float red = rgb_colors.r
        float green = rgb_colors.g
        float blue = rgb_colors.b

        float* p1                  # pointer to current palette color
        float RGB_weighted         # computed distance

        # channel differences
        float dr, dg, db

    # Iterate over all palette colors
    for i in range(w):

        # Pointer to the i-th palette color (R, G, B)
        p1 = &palette_rgb[i, 0]

        # Compute channel differences
        dr = red - p1[0]
        dg = green - p1[1]
        db = blue - p1[2]

        # Weighted squared RGB distance
        RGB_weighted = \
            0.3 * dr * dr + \
            0.59 * dg * dg + \
            0.11 * db * db

        # Keep track of the minimum distance found so far
        if RGB_weighted < v_min:
            v_min = RGB_weighted
            color_index = p1

    # Safety check (in case palette is empty)
    if color_index == NULL:
        return rgb_colors

    # Assign best matching color
    best_rgb.r = color_index[0]
    best_rgb.g = color_index[1]
    best_rgb.b = color_index[2]

    return best_rgb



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
cpdef inline test_closest_color_lab(list color_rgb, palette_rgb):
    """
    TEST FUNCTION (DEBUG / VALIDATION ONLY)

    Converts an RGB input color and an RGB palette into CIELAB space,
    then finds the closest palette color using `closest_color_lab`.

    This function is intended only for testing correctness of the Lab
    pipeline and comparing results against RGB-based matching.

    Warning
    -------
    This function is not optimized for production use.
    It allocates memory and converts the entire palette to Lab on every call.

    Parameters
    ----------
    color_rgb : list
        Input RGB color as [R, G, B] in the range [0–255].
    palette_rgb : array-like (Nx3)
        RGB palette to search from.

    Returns
    -------
    rgb
        Closest matching color from the palette (RGB space).
    """

    cdef rgb rgb_color

    # Convert Python input list into C RGB struct
    rgb_color.r = <float>color_rgb[0]
    rgb_color.g = <float>color_rgb[1]
    rgb_color.b = <float>color_rgb[2]

    cdef Py_ssize_t length = len(palette_rgb)
    cdef int i

    # Allocate temporary Lab palette for testing purposes
    cdef float[:, ::1] palette_lab = numpy.empty(
        (length, 3),
        order='C',
        dtype=numpy.float32
    )

    # Convert each palette RGB color into Lab space
    for i in range(length):
        rgb_to_lab(
            palette_rgb[i, 0],
            palette_rgb[i, 1],
            palette_rgb[i, 2],
            &palette_lab[i, 0],
            &palette_lab[i, 1],
            &palette_lab[i, 2],
        )

    # Compute closest color using Lab distance
    return closest_color_lab(rgb_color, palette_rgb, palette_lab)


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
cdef inline void rgb_to_lab(
        float R, float G, float B,
        float* L, float* a, float* b
) nogil:
    """
    Convert an RGB color (0–255, sRGB) to CIELAB (D65).

    This function performs a full color space conversion:
        sRGB → linear RGB → XYZ → Lab

    It is designed to be used in performance-critical contexts where
    colors must be compared in a perceptually uniform space.

    ⚠️ Intended usage
    ----------------
    This function is specifically intended to be used together with
    `closest_color_lab`, where:
        - The input color is converted once to Lab
        - A palette is precomputed in Lab space
        - Distance comparisons are performed in Lab

    Parameters
    ----------
    R, G, B : float
        Input RGB components in the range [0, 255] (sRGB space).
    L, a, b : float*
        Output pointers for Lab components:
            L → lightness   [0, 100]
            a → green–red   (~[-128, 127])
            b → blue–yellow (~[-128, 127])

    Notes
    -----
    - Uses D65 reference white.
    - Assumes standard sRGB gamma correction.
    - Avoid calling this inside tight loops over large palettes;
      instead, precompute palette values in Lab.
    - Safe for nogil execution.
    """

    # Normalize RGB values to [0, 1]
    cdef float r = R / <float>255.0
    cdef float g = G / <float>255.0
    cdef float b_ = B / <float>255.0

    # ---------------------------------------------------------
    # sRGB → linear RGB (remove gamma correction)
    # ---------------------------------------------------------
    # This step converts from nonlinear sRGB to linear light space

    if r > <float>0.04045:
        r = ((r + <float>0.055) / <float>1.055) ** <float>2.4
    else:
        r /= <float>12.92

    if g > <float>0.04045:
        g = ((g + <float>0.055) / <float>1.055) ** <float>2.4
    else:
        g /= <float>12.92

    if b_ > <float>0.04045:
        b_ = ((b_ + <float>0.055) / <float>1.055) ** <float>2.4
    else:
        b_ /= <float>12.92

    # ---------------------------------------------------------
    # linear RGB → XYZ (using sRGB color space matrix)
    # ---------------------------------------------------------
    # These coefficients correspond to the D65 standard illuminant

    cdef float X = r * <float>0.4124 + g * <float>0.3576 + b_ * <float>0.1805
    cdef float Y = r * <float>0.2126 + g * <float>0.7152 + b_ * <float>0.0722
    cdef float Z = r * <float>0.0193 + g * <float>0.1192 + b_ * <float>0.9505

    # ---------------------------------------------------------
    # Normalize XYZ by D65 reference white
    # ---------------------------------------------------------
    X /= <float>0.95047
    Y /= <float>1.00000
    Z /= <float>1.08883

    # ---------------------------------------------------------
    # XYZ → Lab
    # ---------------------------------------------------------
    # Apply nonlinear transformation (cube root or linear approx)

    cdef float fx, fy, fz

    if X > <float>0.008856:
        fx = X ** (<float>1.0 / <float>3.0)
    else:
        fx = <float>7.787 * X + <float>16.0 / <float>116.0

    if Y > <float>0.008856:
        fy = Y ** (<float>1.0 / <float>3.0)
    else:
        fy = <float>7.787 * Y + <float>16.0 / <float>116.0

    if Z > <float>0.008856:
        fz = Z ** (<float>1.0 / <float>3.0)
    else:
        fz = <float>7.787 * Z + <float>16.0 / <float>116.0

    # Final Lab components
    L[0] = <float>116.0 * fy - <float>16.0
    a[0] = <float>500.0 * (fx - fy)
    b[0] = <float>200.0 * (fy - fz)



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
cdef inline rgb closest_color_lab(
        const rgb rgb_colors,
        float[:, ::1] palette_rgb,   # original RGB palette
        float[:, ::1] palette_lab    # precomputed Lab palette
) nogil:
    """
    Find the closest color in a palette using CIELAB distance.

    This function compares an input color to a palette using Euclidean
    distance in Lab space:

        distance = ΔL² + Δa² + Δb²

    This provides much better perceptual accuracy than RGB distance.

    Parameters
    ----------
    rgb_colors : rgb
        Input color (0–255 RGB).
    palette_rgb : float[:, ::1]
        Original palette (Nx3 RGB, used for output).
    palette_lab : float[:, ::1]
        Precomputed palette in Lab space (Nx3).

    Returns
    -------
    rgb
        Closest palette color (RGB).

    Notes
    -----
    - Palette must be precomputed in Lab for performance.
    - Runs in O(N).
    - More perceptually accurate than RGB matching.
    - Safe for nogil execution.
    """

    cdef:
        int i
        rgb best_rgb
        Py_ssize_t w = len(palette_lab)

        float v_min
        float* best_ptr

        # Input color in Lab
        float L0, a0, b0

        # Loop variables
        float* p_lab
        float* p_rgb
        float dL, da, db
        float dist

    # Safety: empty palette
    if w == 0:
        return rgb_colors

    # Initialize with first palette color (avoids NULL checks)
    best_ptr = &palette_rgb[0, 0]
    v_min = 1e30

    # Convert input color once
    rgb_to_lab(rgb_colors.r, rgb_colors.g, rgb_colors.b, &L0, &a0, &b0)

    for i in range(w):

        p_lab = &palette_lab[i, 0]
        p_rgb = &palette_rgb[i, 0]

        # Lab distance
        dL = L0 - p_lab[0]
        da = a0 - p_lab[1]
        db = b0 - p_lab[2]

        dist = dL*dL + da*da + db*db

        if dist < v_min:
            v_min = dist
            best_ptr = p_rgb

    best_rgb.r = best_ptr[0]
    best_rgb.g = best_ptr[1]
    best_rgb.b = best_ptr[2]

    return best_rgb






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
cdef inline rgb use_palette(
        rgb colors,
        float [:, :] palette_,
        Py_ssize_t w) nogil:
    """
    Selects RGB values from a given palette to approximate a target color.
    
    **PAINTING MODE**
    
    Instead of selecting the closest color directly from the palette, this function 
    independently picks the closest **red, green, and blue** values from the palette.  
    The resulting color **may not exist in the palette** but will be composed of 
    individual RGB components that best match the input color.
    
    Parameters:
    ----------
    colors : struct  
        A struct containing the RGB values of the target color, with integer values 
        in the range **[0, 255]**.  
    palette_ : numpy.ndarray (float32)  
        A **2D array** of shape `(w, 3)`, containing RGB color values in the range **[0, 255]**.  
    w : int  
        The number of colors available in the palette.  
    
    Returns:
    -------
    rgb  
        A struct containing the **approximated RGB color**, where each channel is 
        selected independently from the closest matching palette values.
    """

    cdef:
        int i, j, k  # Loop variables
        float * v_red   = <float *> malloc(w * sizeof(float))   # Array to store red differences
        float * v_green = <float *> malloc(w * sizeof(float))   # Array to store green differences
        float * v_blue  = <float *> malloc(w * sizeof(float))   # Array to store blue differences
        float r_min, g_min, b_min  # Minimum difference for each channel
        rgb rgb_  # Struct to store the final RGB values

    # Compute the absolute difference between the input color and each color in the palette
    # for the R, G, and B channels separately.
    for i in prange(w):
        v_red[i]   = abs_c(colors.r - palette_[i, 0])
        v_green[i] = abs_c(colors.g - palette_[i, 1])
        v_blue[i]  = abs_c(colors.b - palette_[i, 2])

    # Find the minimum difference for each channel.
    r_min = <float> min_f(v_red, w)
    g_min = <float> min_f(v_green, w)
    b_min = <float> min_f(v_blue, w)

    # Identify the closest matching red value in the palette.
    for i in range(w):
        if v_red[i] == r_min:
            break  # Stop at the first occurrence

    # Identify the closest matching green value in the palette.
    for j in range(w):
        if v_green[j] == g_min:
            break  # Stop at the first occurrence

    # Identify the closest matching blue value in the palette.
    for k in range(w):
        if v_blue[k] == b_min:
            break  # Stop at the first occurrence

    # Assign the closest R, G, and B values from the palette independently.
    rgb_.r = palette_[i, 0]
    rgb_.g = palette_[j, 1]
    rgb_.b = palette_[k, 2]

    # Free dynamically allocated memory.
    free(v_red)
    free(v_green)
    free(v_blue)

    return rgb_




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
cpdef inline object scroll_surface(surface, const short int dx, const short int dy):

    """
    Return a new surface with a cyclic (wrap-around) shift applied.

    This function shifts the pixel data of a pygame Surface horizontally (`dx`)
    and/or vertically (`dy`). Pixels that move beyond the image boundaries
    reappear on the opposite side (toroidal wrapping).

    ✅ Supported formats:
    - 24-bit RGB surfaces (3 bytes per pixel)
    - 32-bit surfaces with per-pixel alpha (4 bytes per pixel)

    The function automatically adapts to the surface format and preserves
    all pixel data, including the alpha channel when present.

    Parameters
    ----------
    surface : pygame.Surface
        Input surface in either:
        - 24-bit RGB format, or
        - 32-bit format with per-pixel alpha

    dx : int
        Horizontal shift in pixels:
        - Positive values shift right
        - Negative values shift left

    dy : int
        Vertical shift in pixels:
        - Positive values shift down
        - Negative values shift up

    Returns
    -------
    pygame.Surface
        A new surface containing the shifted image.
        - 24-bit input → 24-bit output
        - 32-bit input → 32-bit output (alpha preserved)

    Raises
    ------
    TypeError
        If `surface` is not a pygame.Surface instance.

    Notes
    -----
    - This function performs a full buffer copy (not in-place).
    - It is optimized using low-level memory operations (`memcpy`).
    - Much faster than pixel-by-pixel Python approaches.

    Examples
    --------
    >>> shifted = scroll_surface(surface, dx=10, dy=-5)
    Shift the image 10 pixels right and 5 pixels up.
    """

    # Validate that the input is a pygame Surface
    if not isinstance(surface, pygame.Surface):
        raise TypeError(f"surface must be a pygame.Surface (got {type(surface)})")

    return scroll_surface_c(surface, dx, dy, surface.get_height(), surface.get_width())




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
cdef inline object scroll_surface_c(
    surface,
    const short int dx,
    const short int dy,
    const Py_ssize_t h,
    const Py_ssize_t w
):

    """
    Low-level implementation of cyclic (wrap-around) surface scrolling.

    This function performs a high-performance toroidal shift of a surface's
    pixel buffer using direct memory access and manual byte manipulation.

    ✅ Supported formats:
    - 24-bit (RGB, 3 bytes per pixel)
    - 32-bit (RGBA/BGRA, 4 bytes per pixel with per-pixel alpha)

    The implementation dynamically adapts using `surface.get_bytesize()`,
    ensuring correct handling of both formats and preserving alpha data.

    Parameters
    ----------
    surface : object
        Source surface exposing a contiguous pixel buffer via `get_buffer()`.
    dx : int
        Horizontal shift in pixels (positive = right, negative = left).
    dy : int
        Vertical shift in pixels (positive = down, negative = up).
    h : Py_ssize_t
        Image height (number of rows).
    w : Py_ssize_t
        Image width (number of columns).

    Returns
    -------
    object
        A new surface reconstructed from the shifted buffer:
        - BGR format for 24-bit input
        - BGRA format for 32-bit input

    Implementation Details
    ----------------------
    - Uses raw byte buffer access (`unsigned char[::1]`)
    - Copies `byte_size` bytes per pixel (3 or 4)
    - Performs horizontal shifts via byte offsets (`dx * byte_size`)
    - Uses `memcpy` for efficient block transfers
    - Applies vertical wrapping via row index remapping
    - Parallelized with `prange`
    - Executes without the GIL

    Notes
    -----
    - Assumes a contiguous buffer with no row padding.
    - No safety checks are performed for maximum performance.
    - Output buffer is newly allocated and tightly packed.
    - Alpha channel (if present) is preserved automatically.

    """

    cdef short int byte_size = surface.get_bytesize()

    cdef:
        Py_ssize_t x, y                  # Loop indices (x unused, y for rows)
        Py_ssize_t dst_y                 # Destination row index after vertical shift
        unsigned int row_bytes = w * byte_size     # Number of bytes per row (3 bytes per pixel)
        int dx_bytes = dx * byte_size            # Horizontal shift in bytes
        Py_ssize_t split = row_bytes - dx_bytes  # Split point for wrap-around copy
        unsigned char[ ::1 ] new_array = numpy.empty((h * row_bytes), order='C', dtype=numpy.uint8)
        unsigned char[ ::1 ] rgb_array = surface.get_buffer()  # Source buffer
        Py_ssize_t adx_bytes             # Absolute value of dx_bytes for left shift

    cdef unsigned char * src            # Pointer to source row
    cdef unsigned char * dst            # Pointer to destination row

    with nogil:
        # Parallel loop over rows
        for y in prange(h, schedule=SCHEDULE, num_threads=THREADS):

            # Compute wrapped vertical destination index
            dst_y = y + dy

            if dst_y >= h:
                dst_y = dst_y - h
            elif dst_y < 0:
                dst_y = dst_y + h

            # Get pointers to source and destination rows
            src = &rgb_array[y * row_bytes]
            dst = &new_array[dst_y * row_bytes]

            if dx == 0:
                # Fast path: no horizontal shift, just copy entire row
                memcpy(dst, src, row_bytes)
                continue

            # Recompute byte shift (redundant but ensures correctness if dx changed)
            dx_bytes = dx * byte_size
            split = row_bytes - dx_bytes

            if dx_bytes > 0:
                # Right shift:
                # Copy left part of source to shifted position
                memcpy(dst + dx_bytes, src, split)
                # Wrap-around: copy rightmost part to beginning
                memcpy(dst, src + split, dx_bytes)
                continue

            # Left shift (dx_bytes < 0)
            adx_bytes = -dx_bytes

            # Copy right part of source to beginning
            memcpy(dst, src + adx_bytes, split)
            # Wrap-around: copy leftmost part to end
            memcpy(dst + split, src, adx_bytes)


    return frombuffer(new_array, (w, h), 'BGR' if byte_size == 3 else 'BGRA')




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
cpdef inline unsigned char[::1] scroll_buffer(
    unsigned char[::1] src_buffer,
    const short int dx,
    const short int dy,
    const Py_ssize_t h,
    const Py_ssize_t w,
    const short int byte_size
):
    """
    Public wrapper for buffer-based cyclic scrolling.

    This function provides a Python-accessible interface to the optimized
    low-level implementation (`scroll_buffer_c`).

    It performs a toroidal (wrap-around) shift of a raw pixel buffer.

    Parameters
    ----------
    src_buffer : unsigned char[::1]
        Input contiguous buffer of size (h * w * byte_size).
    dx : int
        Horizontal shift in pixels (positive = right, negative = left).
    dy : int
        Vertical shift in pixels (positive = down, negative = up).
    h : Py_ssize_t
        Image height (rows).
    w : Py_ssize_t
        Image width (columns).
    byte_size : short int
        Bytes per pixel (3 for RGB, 4 for RGBA with per-pixel alpha).

    Returns
    -------
    unsigned char[::1]
        A newly allocated buffer containing the shifted image.

    Notes
    -----
    - This function performs no validation for performance reasons.
    - The buffer must be tightly packed (no padding between rows).
    - Delegates all heavy work to `scroll_buffer_c`.
    """

    # Direct call to optimized C-level implementation
    return scroll_buffer_c(
        src_buffer,
        dx,
        dy,
        h,
        w,
        byte_size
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
@cython.inline
@cython.final
cdef inline unsigned char[::1] scroll_buffer_c(
    unsigned char[::1] src_buffer,
    const short int dx,
    const short int dy,
    const Py_ssize_t h,
    const Py_ssize_t w,
    const short int byte_size
):
    """
    Low-level implementation of cyclic (wrap-around) scrolling on a raw pixel buffer.

    This function performs a high-performance toroidal shift directly on a
    contiguous byte buffer representing an image.

    ✅ Supported formats:
    - 24-bit (RGB, 3 bytes per pixel)
    - 32-bit (RGBA/BGRA, 4 bytes per pixel with per-pixel alpha)

    Parameters
    ----------
    src_buffer : unsigned char[::1]
        Contiguous 1D buffer of size (h * w * byte_size).
    dx : int
        Horizontal shift in pixels (positive = right, negative = left).
    dy : int
        Vertical shift in pixels (positive = down, negative = up).
    h : Py_ssize_t
        Image height (rows).
    w : Py_ssize_t
        Image width (columns).
    byte_size : short int
        Number of bytes per pixel (3 or 4).

    Returns
    -------
    unsigned char[::1]
        New buffer containing the shifted image (same layout as input).

    Notes
    -----
    - Buffer must be C-contiguous and tightly packed (no row padding).
    - No validation is performed for maximum performance.
    - Alpha channel (if present) is preserved automatically.
    - Output buffer is newly allocated.
    - Parallelized over rows using `prange`.
    """

    cdef:
        Py_ssize_t y, dst_y

        # Total number of bytes per row (width * bytes per pixel)
        Py_ssize_t row_bytes = w * byte_size

        # Horizontal shift expressed in bytes
        int dx_bytes = dx * byte_size

        # Split point used for wrap-around copies
        Py_ssize_t split = row_bytes - dx_bytes

        # Allocate destination buffer (contiguous, 1D)
        unsigned char[::1] dst_buffer = numpy.empty(h * row_bytes, dtype=numpy.uint8)

        # Absolute value of dx_bytes (used for left shift)
        Py_ssize_t adx_bytes

    cdef unsigned char *src   # Pointer to current source row
    cdef unsigned char *dst   # Pointer to destination row

    with nogil:
        # Parallel loop over rows
        for y in prange(h, schedule=SCHEDULE, num_threads=THREADS):

            # Compute wrapped vertical destination index
            dst_y = y + dy

            if dst_y >= h:
                dst_y = dst_y - h
            elif dst_y < 0:
                dst_y = dst_y + h

            # Compute pointers to source and destination rows
            src = &src_buffer[y * row_bytes]
            dst = &dst_buffer[dst_y * row_bytes]

            # Fast path: no horizontal shift → copy entire row
            if dx == 0:
                memcpy(dst, src, row_bytes)
                continue

            # Recompute byte shift (safe if dx changes externally)
            dx_bytes = dx * byte_size
            split = row_bytes - dx_bytes

            if dx_bytes > 0:
                # Right shift:
                # 1. Move left part of row to the right
                memcpy(dst + dx_bytes, src, split)
                # 2. Wrap rightmost pixels to the beginning
                memcpy(dst, src + split, dx_bytes)
                continue

            # Left shift (dx_bytes < 0)
            adx_bytes = -dx_bytes

            # 1. Move right part of row to the beginning
            memcpy(dst, src + adx_bytes, split)
            # 2. Wrap leftmost pixels to the end
            memcpy(dst + split, src, adx_bytes)

    return dst_buffer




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
cpdef inline void scroll_inplace(surface, const short int dx, const short int dy):

    """
    In-place cyclic scrolling of a pygame Surface (24-bit and 32-bit supported).

    This function shifts the pixel data of a pygame Surface horizontally (`dx`)
    and/or vertically (`dy`) using wrap-around (toroidal) semantics.

    Pixels that move beyond one edge of the surface reappear on the opposite edge.
    The operation is performed **in-place**, directly modifying the original surface.

    ✅ Supported formats:
    - 24-bit RGB surfaces (3 bytes per pixel)
    - 32-bit surfaces with per-pixel alpha (4 bytes per pixel)

    Support for both formats is achieved by dynamically using the surface's
    actual byte size (`get_bytesize()`), ensuring correct memory copying.

    Parameters
    ----------
    surface : pygame.Surface
        A valid pygame Surface in either:
        - 24-bit RGB format, or
        - 32-bit format with per-pixel alpha

    dx : short int
        Horizontal displacement:
        - dx > 0 → shift left
        - dx < 0 → shift right

    dy : short int
        Vertical displacement:
        - dy > 0 → shift up
        - dy < 0 → shift down

    Returns
    -------
    None
        The surface is modified in place.

    Raises
    ------
    TypeError
        If `surface` is not a pygame.Surface instance.

    ValueError
        If the surface does not support a compatible pixel view.

    Notes
    -----
    - This function uses direct memory access and performs no Python-level copying.
    - It is significantly faster than high-level pixel manipulation methods.
    - The function relies on `surface.get_view('3')` to access pixel data.
    - For 32-bit surfaces, the alpha channel is preserved during the shift.

    Example
    -------
    ```python
    scroll_inplace(surface, dx=5, dy=-2)
    ```
    """
    if not isinstance(surface, pygame.Surface):
        raise TypeError(f"Argument surface must be a pygame surface type got '{type(surface)}'")

    scroll_inplace_c(surface, dx, dy)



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
cdef inline void scroll_inplace_c(surface, const short int dx, const short int dy):
    """
    Low-level in-place scrolling of a pygame Surface using direct memory access.

    This function performs an efficient wrap-around scroll on the surface's pixel
    buffer by manipulating raw memory via a 3D typed memoryview. It is designed
    for performance-critical use and runs without the GIL.
    
    ✅ Supported formats:
    - 24-bit RGB surfaces (3 bytes per pixel)
    - 32-bit surfaces with per-pixel alpha (4 bytes per pixel)

    Parameters
    ----------
    surface : pygame.Surface
        A pygame Surface providing a 3-byte-per-pixel view (RGB layout).
        The surface must support `get_view('3')`.

    dx : short int
        Horizontal displacement:
        - dx > 0 → shift left
        - dx < 0 → shift right

    dy : short int
        Vertical displacement:
        - dy > 0 → shift up
        - dy < 0 → shift down

    Returns
    -------
    void
        The surface buffer is modified directly.

    Raises
    ------
    ValueError
        If the surface pixel format is incompatible or the buffer cannot be accessed.

    Implementation Details
    ----------------------
    - Uses a typed memoryview: `unsigned char[:, :, :]`
    - Operates on raw pixel pointers (`unsigned char*`)
    - Copies 3 bytes per pixel via `memcpy` (RGB)
    - Wrap-around is handled manually (avoids modulo for performance)
    - Parallelized with `prange` across rows/columns
    - Runs in `nogil` mode for maximum throughput

    Notes
    -----
    - If `dx == 0` and `dy == 0`, the function returns immediately.
    - The operation is truly in-place: intermediate overwrites may occur,
      but iteration order is chosen to preserve correctness.
    - Assumes tightly packed RGB data (no padding per pixel).

    Example
    -------
    ```python
    scroll_inplace_c(surface, dx=2, dy=-1)
    ```
    """


    cdef int w, h, dim

    cdef:
        unsigned char [:, :, : ] rgb_array

    try:
        rgb_array = surface.get_view('3')

    except (ValueError, pygame.error) as e:
            raise ValueError('\nIncompatible pixel format.')

    try:
        w, h = rgb_array.shape[:2]

    except (ValueError, pygame.error) as e:
        raise ValueError('\nArray shape not compatible.')

    cdef short int byte_size = surface.get_bytesize()
    cdef short int bit_size = surface.get_bitsize()

    # print(numpy.array(rgb_array).shape, bit_size, byte_size)

    cdef:
        int i=0, j=0, ii=0, jj=0
        unsigned char *p1
        unsigned char *p2

    with nogil:

        if dx==0 and dy==0:
            return

        if dx > 0:
            for j in prange(h, schedule=SCHEDULE, num_threads=THREADS):
                for i in range(w):

                    ii = i + dx
                    if ii >= w:
                        ii = ii - w

                    elif ii < 0:
                        ii = ii + w

                    p1 = &rgb_array[i, j, 0]
                    p2 = &rgb_array[ii, j, 0]

                    memcpy(p1, p2, byte_size)


        else:
            for j in prange(h, schedule=SCHEDULE, num_threads=THREADS):
                for i in range(w-1, -1, -1):

                    ii = i + dx
                    if ii >= w:
                        ii = ii - w
                    elif ii < 0:
                        ii = ii + w

                    p1 = &rgb_array[ i, j, 0 ]
                    p2 = &rgb_array[ ii, j, 0 ]

                    memcpy(p1, p2, byte_size)


        if dy > 0:
            for i in prange(w, schedule=SCHEDULE, num_threads=THREADS):
                for j in range(h):

                    jj = j + dy
                    if jj >= h:
                        jj = jj - h
                    elif jj < 0:
                        jj = jj + h

                    p1 = &rgb_array[ i, j, 0 ]
                    p2 = &rgb_array[ i, jj, 0 ]

                    memcpy(p1, p2, byte_size)


        else:
            for i in prange(w, schedule=SCHEDULE, num_threads=THREADS):
                for j in range(h-1, -1, -1):

                    jj = j + dy
                    if jj >= h:
                        jj = jj - h
                    elif jj < 0:
                        jj = jj + h

                    p1 = &rgb_array[ i, j, 0 ]
                    p2 = &rgb_array[ i, jj, 0 ]

                    memcpy(p1, p2, byte_size)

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
cpdef inline void roll3d_inplace(
    unsigned char [:, :, :] rgb_array,
    const short int dx,
    const short int dy,
    bint format_32 = False
    ):
    """
    Perform an in-place cyclic shift (roll) of a 3D image array.

    The array is shifted horizontally by `dx` and vertically by `dy`,
    with wraparound (toroidal behavior). The operation is done in-place,
    meaning the input array is modified directly.

    This function is compatible with:
    - 24-bit images (RGB, 3 bytes per pixel)
    - 32-bit images (RGBA, 4 bytes per pixel with per-pixel alpha),
      when `format_32=True`

    Expected input format
    ---------------------
    - The array is expected to have shape (w, h, 3), as typically returned
      by `pygame.surfarray.pixels3d`.
    - If `format_32=True`, the underlying surface must be converted using
      `Surface.convert_alpha()` and contain a valid per-pixel alpha channel.
      In this case, 4 bytes per pixel are assumed internally.

    Parameters
    ----------
    rgb_array : numpy.ndarray or memoryview (uint8[:, :, :])
        3D array representing an image buffer, usually (w, h, 3).
    dx : short int
        Horizontal shift (positive = left, negative = right).
    dy : short int
        Vertical shift (positive = up, negative = down).
    format_32 : bool, optional
        If True, forces pixel size to 4 bytes (RGBA with per-pixel alpha).
        Default is False (RGB, 3 bytes per pixel).

    Raises
    ------
    TypeError
        If input is not a numpy array or memoryview.
    ValueError
        If array shape or dtype is invalid.
    """

    # Validate input type: must be numpy array or memoryview slice
    if not (isinstance(rgb_array, numpy.ndarray) or rgb_array.__class__.__name__ == '_memoryviewslice'):
        raise TypeError("Input rgb_array must be a numpy.ndarray or memoryviewslice.")

    # Additional validation if not already a typed memoryview
    if not is_type_memoryview(rgb_array):

        # Ensure dtype is uint8
        if <object>rgb_array.dtype != numpy.uint8:
            raise ValueError("rgb_array must have dtype uint8.")

        # Ensure shape is (w, h, 3)
        if <object> rgb_array.ndim != 3 or <object> rgb_array.shape[2] != 3:
            raise ValueError("Input rgb_array must be a 3D array with shape (w, h, 3).")

        # Ensure non-empty array
        if <object>rgb_array.shape[0] == 0:
            raise ValueError("Input `rgb_array` cannot be empty.")

    # Delegate to low-level optimized implementation
    roll3d_inplace_c(rgb_array, dx, dy, format_32)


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
cdef inline void roll3d_inplace_c(
    unsigned char [:, :, :] rgb_array,
    const short int dx,
    const short int dy,
    bint format_32 = False
    ):
    """
    Low-level implementation of in-place 3D image rolling.

    Supports both:
    - 24-bit RGB (3 bytes per pixel, typically from pixels3d)
    - 32-bit RGBA (4 bytes per pixel, including per-pixel alpha),
      when the source surface has been converted with convert_alpha()

    This function assumes inputs are already validated and operates
    without the GIL for performance. It uses pointer arithmetic and
    memcpy for fast pixel copying.

    Notes
    -----
    - The array is assumed to originate from `pygame.surfarray.pixels3d`
      and therefore has shape (w, h, 3).
    - If `format_32=True`, the underlying buffer is treated as 4 bytes
      per pixel even though the exposed array shape remains (w, h, 3).
    - The operation is performed in two passes:
        1. Horizontal shift (dx)
        2. Vertical shift (dy)
    - Wraparound is handled manually.
    - Parallelized using `prange`.
    - In-place writes may overwrite source values, so iteration
      direction is adjusted depending on shift sign.
    """


    cdef int w, h, byte_size

    # Extract shape safely
    try:
        w, h, byte_size = (<object> rgb_array).shape[:3]
    except (ValueError, pygame.error):
        raise ValueError('\nrgb_array shape not compatible.')

    # Force 4 bytes per pixel if requested (e.g., RGBA)
    if format_32:
        byte_size = 4

    cdef:
        int i = 0, j = 0
        int ii = 0, jj = 0   # wrapped indices
        unsigned char *p1    # destination pointer
        unsigned char *p2    # source pointer

    with nogil:

        # Early exit if no shift
        if dx == 0 and dy == 0:
            return

        if dx > 0:
            # Forward iteration to avoid overwriting unread data
            for j in prange(h, schedule=SCHEDULE, num_threads=THREADS):
                for i in range(w):

                    ii = i + dx

                    if ii >= w:
                        ii = ii - w
                    elif ii < 0:
                        ii = ii + w

                    p1 = &rgb_array[i, j, 0]
                    p2 = &rgb_array[ii, j, 0]
                    memcpy(p1, p2, byte_size)

        else:
            # Reverse iteration for negative shift
            for j in prange(h, schedule=SCHEDULE, num_threads=THREADS):
                for i in range(w - 1, -1, -1):

                    ii = i + dx

                    if ii >= w:
                        ii = ii - w
                    elif ii < 0:
                        ii = ii + w

                    p1 = &rgb_array[i, j, 0]
                    p2 = &rgb_array[ii, j, 0]
                    memcpy(p1, p2, byte_size)

        if dy > 0:
            for i in prange(w, schedule=SCHEDULE, num_threads=THREADS):
                for j in range(h):

                    jj = j + dy

                    if jj >= h:
                        jj = jj - h
                    elif jj < 0:
                        jj = jj + h

                    p1 = &rgb_array[i, j, 0]
                    p2 = &rgb_array[i, jj, 0]
                    memcpy(p1, p2, byte_size)

        else:
            for i in prange(w, schedule=SCHEDULE, num_threads=THREADS):
                for j in range(h - 1, -1, -1):

                    jj = j + dy

                    if jj >= h:
                        jj = jj - h
                    elif jj < 0:
                        jj = jj + h

                    p1 = &rgb_array[i, j, 0]
                    p2 = &rgb_array[i, jj, 0]
                    memcpy(p1, p2, byte_size)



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
cpdef inline void roll2d_inplace(
    unsigned char[:, :] alpha_array,
    const short int dx,
    const short int dy
):
    """
    In-place toroidal (wrap-around) shift of a 2D alpha channel array.

    This function provides a Python-level wrapper for the optimized C kernel.
    The input array is modified directly with no allocations.

    Expected usage:
    - alpha buffers from `pixel_alpha`
    - alpha buffers from `array_alpha`

    These represent per-pixel transparency values:
    0 = fully transparent, 255 = fully opaque.
    """

    # Validate input type
    if not (isinstance(alpha_array, numpy.ndarray) or alpha_array.__class__.__name__ == '_memoryviewslice'):
        raise TypeError("alpha_array must be a numpy.ndarray or memoryviewslice.")

    if not is_type_memoryview(alpha_array):

        if <object>alpha_array.dtype != numpy.uint8:
            raise ValueError("alpha_array must be uint8.")

        if <object>alpha_array.ndim != 2:
            raise ValueError("alpha_array must have shape (w, h).")

        if <object>alpha_array.shape[0] == 0:
            raise ValueError("alpha_array cannot be empty.")

    roll2d_inplace_c(alpha_array, dx, dy)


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
cdef inline void roll2d_inplace_c(
    unsigned char[:, :] alpha_array,
    const short int dx,
    const short int dy
):
    """
    Low-level in-place cyclic shift kernel for 2D alpha buffers.

    This function performs wrap-around translation in both axes without
    allocating additional memory.

    Typically used with:
    - pixel_alpha buffers
    - array_alpha buffers

    These are single-channel alpha representations (0–255).
    """

    cdef Py_ssize_t w, h

    try:
        w, h = (<object>alpha_array).shape[:2]
    except (ValueError, pygame.error):
        raise ValueError("alpha_array shape not compatible.")

    cdef:
        int i = 0
        int j = 0
        int ii = 0
        int jj = 0

    with nogil:

        if dx == 0 and dy == 0:
            return

        # Horizontal shift
        if dx > 0:
            for j in prange(h, schedule=SCHEDULE, num_threads=THREADS):
                for i in range(w):

                    ii = i + dx

                    if ii >= w:
                        ii = ii - w
                    elif ii < 0:
                        ii = ii + w

                    alpha_array[i, j] = alpha_array[ii, j]

        else:
            for j in prange(h, schedule=SCHEDULE, num_threads=THREADS):
                for i in range(w - 1, -1, -1):

                    ii = i + dx

                    if ii >= w:
                        ii = ii - w
                    elif ii < 0:
                        ii = ii + w

                    alpha_array[i, j] = alpha_array[ii, j]

        # Vertical shift
        if dy > 0:
            for i in prange(w, schedule=SCHEDULE, num_threads=THREADS):
                for j in range(h):

                    jj = j + dy

                    if jj >= h:
                        jj = jj - h
                    elif jj < 0:
                        jj = jj + h

                    alpha_array[i, j] = alpha_array[i, jj]

        else:
            for i in prange(w, schedule=SCHEDULE, num_threads=THREADS):
                for j in range(h - 1, -1, -1):

                    jj = j + dy

                    if jj >= h:
                        jj = jj - h
                    elif jj < 0:
                        jj = jj + h

                    alpha_array[i, j] = alpha_array[i, jj]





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
cpdef inline uint32_t rgb_to_int(
    const uint8_t red,
    const uint8_t green,
    const uint8_t blue) nogil:
    """
    Convert 8-bit RGB components into a packed 32-bit integer (0xRRGGBB).

    Each color channel (red, green, blue) is stored in one byte of the
    resulting integer using bit shifting:

        - Red   → bits [23:16]
        - Green → bits [15:8]
        - Blue  → bits [7:0]

    Parameters
    ----------
    red : uint8_t
        Red channel value (0–255).
    green : uint8_t
        Green channel value (0–255).
    blue : uint8_t
        Blue channel value (0–255).

    Returns
    -------
    uint32_t
        Packed RGB color as a 32-bit unsigned integer.

    Notes
    -----
    - Declared as `cpdef inline` for both Python and C-level access with
      minimal call overhead.
    - `nogil` allows safe use in parallel sections.
    - Explicit casting ensures correct bit shifting without implicit promotion.

    Example
    -------
    >>> rgb_to_int(255, 128, 64)
    16744448
    >>> hex(rgb_to_int(255, 128, 64))
    '0xff8040'
    """

    # Move red into the highest byte (bits 16–23)
    # Move green into the middle byte (bits 8–15)
    # Keep blue in the lowest byte (bits 0–7)
    # Combine all components using bitwise OR
    return ((<uint32_t>red << 16) |
            (<uint32_t>green << 8) |
            <uint32_t>blue)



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
cdef inline uint32_t rgb_to_int_c(
    const uint8_t red,
    const uint8_t green,
    const uint8_t blue) nogil:
    """
    Convert 8-bit RGB components into a packed 32-bit integer (0xRRGGBB).

    Each color channel (red, green, blue) is stored in one byte of the
    resulting integer using bit shifting:

        - Red   → bits [23:16]
        - Green → bits [15:8]
        - Blue  → bits [7:0]

    Parameters
    ----------
    red : uint8_t
        Red channel value (0–255).
    green : uint8_t
        Green channel value (0–255).
    blue : uint8_t
        Blue channel value (0–255).

    Returns
    -------
    uint32_t
        Packed RGB color as a 32-bit unsigned integer.

    Notes
    -----
    - Declared as `cpdef inline` for both Python and C-level access with
      minimal call overhead.
    - `nogil` allows safe use in parallel sections.
    - Explicit casting ensures correct bit shifting without implicit promotion.

    Example
    -------
    >>> rgb_to_int_c(255, 128, 64)
    16744448
    >>> hex(rgb_to_int_c(255, 128, 64))
    '0xff8040'
    """

    # Move red into the highest byte (bits 16–23)
    # Move green into the middle byte (bits 8–15)
    # Keep blue in the lowest byte (bits 0–7)
    # Combine all components using bitwise OR
    return ((<uint32_t>red << 16) |
            (<uint32_t>green << 8) |
            <uint32_t>blue)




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
cpdef inline (unsigned char, unsigned char, unsigned char) int_to_rgb(const unsigned int n)nogil:
    """
    Convert a 32-bit integer into an RGB color representation.

    This function extracts the red, green, and blue components from a packed
    integer format (similar to pygame's unmap_rgb()) and returns them as tuple RGB 
    containing values in the range [0, 255].

    :param n: A 32-bit unsigned integer representing an RGB color.
    :return : An tuple of unsigned char containing the extracted red, green, and blue values.
    """

    return <unsigned char> ((n >> 16) & 0xff), <unsigned char> ((n >> 8) & 0xff), <unsigned char> (n & 0xff)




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
cdef inline (unsigned char, unsigned char, unsigned char) int_to_rgb_c(const unsigned int n)nogil:
    """
    Convert a 32-bit integer into an RGB color representation.

    This function extracts the red, green, and blue components from a packed
    integer format (similar to pygame's unmap_rgb()) and returns them as tuple RGB 
    containing values in the range [0, 255].

    :param n: A 32-bit unsigned integer representing an RGB color.
    :return : An tuple of unsigned char containing the extracted red, green, and blue values.
    
    """

    return <unsigned char> ((n >> 16) & 0xff), <unsigned char> ((n >> 8) & 0xff), <unsigned char> (n & 0xff)





# NOTE: new version 1.0.12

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
cpdef inline int randRangeTLSFast(int lower, int upper) nogil:
    """
    Fast, thread-safe, GIL-free wrapper for generating a random integer
    in the inclusive range [lower, upper] using a thread-local RNG.

    This function calls the low-level C function `randRangeTLS()`, which:
    - Uses a thread-local xorshift32 RNG.
    - Avoids modulo bias via rejection sampling.
    - Is safe to call in multithreaded or nogil contexts.

    Parameters
    ----------
    lower : int
        Inclusive lower bound of the random range.
    upper : int
        Inclusive upper bound of the random range.

    Notes
    -----
    - This function executes without holding the Python GIL (`nogil`), 
      making it suitable for parallel loops such as `cython.parallel.prange`.
    - Each thread should seed its own RNG state using `seed_rng_tls()` before calling this function.
    """

    # Call the low-level thread-local RNG to get a random integer.
    # The result is not returned here because the function signature is void;
    # in practice, you would normally capture the return value if needed.
    return randRangeTLS(lower, upper)



# NOTE: new version 1.0.12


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
cpdef void seed_rng(unsigned int seed) nogil:
    """
    Seed the thread-local random number generator.

    This function initializes the RNG state for the *current thread*.
    Each thread maintains its own independent random number sequence,
    making this function safe to use in multi-threaded and `nogil`
    contexts such as `cython.parallel.prange`.

    Parameters
    ----------
    seed : unsigned int
        Initial seed value for the RNG.
        A seed value of zero is allowed but will be internally
        replaced with a safe non-zero default.

    Notes
    -----
    - This function must be called **once per thread** before
      generating random numbers.
    - Calling this function from different threads produces
      independent random streams.
    - No locking or synchronization is required.

    Examples
    --------
    Example usage with parallel execution:

        from cython.parallel import prange

        # Seed each thread with a unique value
        seed_rng(thread_id + 12345)

        for i in prange(n, nogil=True):
            x = randRangeFFast(0.0, 1.0)

    See Also
    --------
    randRangeFFast : Generate fast random floating-point values.
    """

    # Initialize the thread-local RNG state
    seed_rng_tls(seed)


# NOTE: new version 1.0.12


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
cpdef inline float randRangeFFast(const float lower, const float upper) nogil:
    """
    Generate a random floating-point number in the range [lower, upper).

    This function is a high-performance alternative to Python's
    `random.uniform(lower, upper)`.

    It delegates the actual random number generation to a
    low-level C implementation (`randRangeFloatFast`), avoiding
    Python overhead and enabling use in tight numerical loops.

    Notes:
    - Executes without the Python GIL, making it suitable for
      multi-threaded and parallel Cython code.
    - Assumes `lower < upper`; no runtime validation is performed.
    - Not thread-safe if the underlying RNG uses shared state.
    - Not cryptographically secure.

    Parameters:
        lower (float): Inclusive lower bound.
        upper (float): Exclusive upper bound.

    Returns:
        float: A random value in the range [lower, upper).
    """

    # Delegate to the fast C-level RNG.
    # This call is inlined and executes without Python overhead.
    return randRangeFloatFast(lower, upper)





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
cpdef inline float _randf(const float lower, const float upper) nogil:
    """
    Generate a random floating-point number in the range [lower, upper).

    This function is an optimized alternative to `random.uniform(lower, upper)`, 
    leveraging an external C function (`randRangeFloat`) for improved performance.

    **Note:** This function operates without the Python GIL (`nogil`), 
    making it safe for parallel execution in Cython.

    :param lower: The lower bound of the range (inclusive).
    :param upper: The upper bound of the range (exclusive).
    :return: A random float value in the range [lower, upper).
    """

    # Call an external C function to generate a random float
    return randRangeFloat(lower, upper)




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
cdef inline float _randf_c(const float lower, const float upper) nogil:
    """
    Generate a random floating-point number in the range [lower, upper).

    This function is a highly optimized alternative to `random.uniform(lower, upper)`, 
    utilizing an external C function (`randRangeFloat`) for improved performance.

    **Performance Note:**  
    - This function is declared `inline` for faster execution.
    - It operates without the Python Global Interpreter Lock (`nogil`), making it safe 
      for use in parallelized Cython code.

    **Parameters:**
    :param lower: The lower bound of the range (inclusive).
    :param upper: The upper bound of the range (exclusive).

    **Returns:**
    :return: A random float value in the range [lower, upper).
    """

    # Call an external C function to generate a random float within the given range
    return randRangeFloat(lower, upper)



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
cpdef inline int _randi(const int lower, const int upper) nogil:
    """
    Generate a random integer in the range [lower, upper].

    This function is an optimized alternative to `random.randint(lower, upper)`, 
    using an external C function (`randRange`) for improved performance.

    **Performance Notes:**
    - Declared as `inline` for faster execution.
    - Operates without the Python Global Interpreter Lock (`nogil`), making it 
      safe for use in parallelized Cython code.

    **Parameters:**
    :param lower: The lower bound of the range (inclusive).
    :param upper: The upper bound of the range (inclusive).

    **Returns:**
    :return: A random integer in the range [lower, upper].

    **Note:** 
    - The function does not check whether `lower <= upper`, so incorrect usage 
      may result in undefined behavior depending on `randRange` implementation.
    """

    # Call an external C function to generate a random integer within the given range
    return randRange(lower, upper)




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
cdef inline int _randi_c(const int lower, const int upper) nogil:
    """
    Generate a random integer in the range [lower, upper].

    This function is an optimized equivalent to `random.randint(lower, upper)`, 
    utilizing an external C function (`randRange`) for better performance.

    **Performance Notes:**
    - Declared as `inline` for reduced function call overhead.
    - Operates without the Python Global Interpreter Lock (`nogil`), allowing 
      safe execution in multithreaded Cython code.

    **Parameters:**
    :param lower: The lower bound of the range (inclusive).
    :param upper: The upper bound of the range (inclusive).

    **Returns:**
    :return: A random integer in the range [lower, upper].

    **Notes:** 
    - This function directly calls an external C function (`randRange`).
    - No input validation is performed, so passing `lower > upper` may lead 
      to undefined behavior depending on the `randRange` implementation.
    """

    # Call an external C function to generate a random integer within the given range
    return randRange(lower, upper)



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
cpdef inline unsigned char[::1] combine_rgba_buffers(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const unsigned char[::1] rgb_buffer,
    const unsigned char[::1] alpha_channel,
    unsigned char[::1] output_rgba_buffer,
    bint transpose_output=False):
    """
    Combine a RGB buffer and a separate alpha channel into an RGBA buffer.

    This function merges a flat RGB byte buffer (3 bytes per pixel) with a
    flat alpha buffer (1 byte per pixel) into a flat RGBA buffer (4 bytes
    per pixel). Optionally, the resulting RGBA buffer can be transposed.

    Parameters
    ----------
    w : Py_ssize_t
        Image width (number of columns).
    h : Py_ssize_t
        Image height (number of rows).
    rgb_buffer : const unsigned char[::1]
        Input buffer of size (w * h * 3), storing pixels in RGB order.
    alpha_channel : const unsigned char[::1]
        Input buffer of size (w * h), containing alpha values.
    output_rgba_buffer : unsigned char[::1]
        Preallocated buffer of size (w * h * 4) where RGBA data is written.
    transpose_output : bint, optional
        If True, returns a transposed RGBA buffer (shape h × w instead of w × h).

    Returns
    -------
    unsigned char[::1]
        A flat RGBA buffer. Returns `output_rgba_buffer` if no transpose is
        requested, otherwise returns a newly allocated transposed buffer.

    Raises
    ------
    ValueError
        If dimensions are invalid or buffer sizes do not match expectations.

    Notes
    -----
    - Executes most of the work without the GIL.
    - Uses parallel loops (`prange`) for pixel-wise processing.
    - Assumes all buffers are contiguous (`::1` layout).
    - Uses `memcpy` for fast byte-level copying.
    - Transposition is performed in a second pass for simplicity and cache behavior.
    """

    cdef:
        Py_ssize_t rgb_bytesize = 3        # bytes per pixel in BGR input
        Py_ssize_t rgba_bytesize = 4       # bytes per pixel in RGBA output
        Py_ssize_t pixels = w * h          # total number of pixels
        Py_ssize_t buffer_size = pixels * rgb_bytesize
        Py_ssize_t new_size = pixels * rgba_bytesize

    if w <= 0 or h <= 0:
        raise ValueError("Width and height must be positive integers.")

    if len(rgb_buffer) != buffer_size:
        raise ValueError("rgb_buffer size does not match expected dimensions.")

    if len(alpha_channel) != pixels:
        raise ValueError("alpha_channel size does not match expected dimensions.")

    if len(output_rgba_buffer) != new_size:
        raise ValueError("output_rgba_buffer size does not match expected dimensions.")

    cdef:
        unsigned char[::1] transposed_buffer
        Py_ssize_t i, j
        Py_ssize_t index, rgba_index

    if transpose_output:
        transposed_buffer = numpy.empty(new_size, order = 'C', dtype = uint8)

    with nogil:

        # For each pixel, copy 3 bytes (BGR) and append 1 byte (alpha)
        for i in prange(pixels, schedule=SCHEDULE, num_threads=THREADS):
            index = i * rgb_bytesize
            rgba_index = i * rgba_bytesize

            memcpy(
                &output_rgba_buffer[rgba_index],
                &rgb_buffer[index],
                rgb_bytesize
            )
            output_rgba_buffer[ rgba_index + 3 ] = alpha_channel[ i ]
            # memcpy(
            #     &output_rgba_buffer[rgba_index + 3],
            #     &alpha_channel[i],
            #     1
            # )

        # If requested, transpose pixel positions: (j, i) -> (i, j)
        if transpose_output:
            for i in prange(h, schedule=SCHEDULE, num_threads=THREADS):
                for j in range(w):
                    memcpy(
                        &transposed_buffer[(i * w + j) * rgba_bytesize],
                        &output_rgba_buffer[(j * h + i) * rgba_bytesize],
                        rgba_bytesize
                    )

    return transposed_buffer if transpose_output else output_rgba_buffer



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
cpdef inline float[:, :] normalize_2d(const unsigned char[:, :] array2d):
    """
    Normalize a 2D uint8 array to float32 values in the range [0.0, 1.0].

    This function converts an input 2D array of unsigned bytes (0–255)
    into a float32 array by multiplying each element by 1/255.

    Parameters
    ----------
    array2d : const unsigned char[:, :]
        Input 2D memoryview (typically uint8 image or grayscale data).

    Returns
    -------
    float[:, :]
        A newly allocated 2D float32 memoryview with normalized values.

    Raises
    ------
    ValueError
        If the input array is not 2-dimensional.

    Notes
    -----
    - This function allocates a new output array.
    - The actual computation is delegated to a low-level Cython function
      (`norm_2darray_c`) for performance.
    - Bounds checking and safety checks are disabled for speed.
    """

    cdef:
        Py_ssize_t w, h  # Dimensions of the input array

    # Validate and extract shape
    try:
        w, h = array2d.shape[0], array2d.shape[1]
    except (ValueError, IndexError):
        raise ValueError(
            '\nArray shape not understood. Only 2D array shape (w, h) is supported.'
        )

    # Allocate output array (float32)
    cdef float[:, :] norm_array = numpy.empty((w, h), float32)

    # Delegate computation to optimized C-level function
    return normalize_2d_c(w, h, norm_array, array2d)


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
cdef inline float[:, :] normalize_2d_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    float[:, :] normalized_array,
    const unsigned char[:, :] array2d
) nogil:
    """
    Low-level parallel normalization kernel.

    Performs element-wise normalization:
        normalized_array[i, j] = array2d[i, j] * ONE_255

    Parameters
    ----------
    w : Py_ssize_t
        Width (number of rows).
    h : Py_ssize_t
        Height (number of columns).
    normalized_array : float[:, :]
        Preallocated output array (float32).
    array2d : const unsigned char[:, :]
        Input array (uint8 values).

    Returns
    -------
    float[:, :]
        The normalized output array (same reference as input buffer).

    Notes
    -----
    - Runs without the GIL for maximum performance.
    - Uses `prange` for parallelization across rows.
    - Assumes:
        * Input is valid and correctly shaped.
        * Memory is properly allocated and contiguous.
    - No bounds checking or safety checks are performed.
    - `ONE_255` should be defined as (1.0 / 255.0f).
    """

    cdef:
        int i = 0, j = 0  # Loop indices

    # Parallel loop over rows
    with nogil:
        for i in prange(w, schedule=SCHEDULE, num_threads=THREADS):
            # Iterate over columns
            for j in range(h):
                # Normalize pixel value to [0, 1]
                normalized_array[i, j] = array2d[i, j] * ONE_255

    return normalized_array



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
cpdef object render_visible_spectrum(const int width, const int height, float gamma=1.0):
    """
    Create a Pygame surface displaying the visible light spectrum (380–750 nm).

    This is a Python-exposed wrapper around the low-level Cython implementation
    `generate_spectrum_surface_c`, which performs the actual computation.

    The spectrum is generated by mapping wavelengths in the visible range
    to RGB values and constructing a horizontal gradient.

    Visible spectrum reference:
        Red     : 620–750 nm
        Orange  : 590–620 nm
        Yellow  : 570–590 nm
        Green   : 495–570 nm
        Blue    : 450–495 nm
        Violet  : 380–450 nm

    Parameters
    ----------
    width : int
        Width of the output surface.
    height : int
        Height of the output surface.
    gamma : float, optional
        Gamma correction factor controlling brightness (default = 1.0).

    Returns
    -------
    pygame.Surface
        24-bit RGB surface of size (width, height), scaled for display.
    """

    # Delegate to optimized Cython implementation
    return render_visible_spectrum_c(width, height, gamma)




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
cdef inline object render_visible_spectrum_c(
        const int width,
        const int height,
        float gamma=1.0
):
    """
    Generate a Pygame surface representing the visible light spectrum.

    This function creates a horizontal color gradient where each column
    corresponds to a wavelength linearly mapped from 380 nm to 750 nm.
    The generated spectrum is computed once as a single row and then
    replicated vertically to fill the image.

    Parameters
    ----------
    width : int
        Width of the output surface (number of wavelength samples).
    height : int
        Height of the output surface.
    gamma : float, optional
        Gamma correction applied during wavelength to RGB conversion.
        Default is 1.0.

    Returns
    -------
    pygame.Surface
        A 24-bit RGB surface of size (width, height).

    Notes
    -----
    - Uses parallel loops (`prange`) for performance.
    - Assumes `wavelength_to_rgb` is safe to call without the GIL.
    - Each pixel column corresponds to one wavelength sample.
    - The spectrum is generated directly at the requested resolution
      (no post-scaling).
    """

    cdef:
        int i
        rgb_color_int rgb_c

        # Minimum wavelength (nm) and total visible range
        float wl_min = 380.0
        float wl_range = 370.0  # 750 - 380

        # Number of bytes per row (RGB = 3 bytes per pixel)
        unsigned int row = width * 3

        # Buffer storing one horizontal line of the spectrum
        unsigned char[::1] line = numpy.empty(row, dtype=numpy.uint8)

        # Full image buffer (height × row)
        unsigned char[::1] visible_spectrum = numpy.empty(
            height * row,
            dtype=numpy.uint8
        )

        # Pointer for fast memory access when writing RGB values
        unsigned char* p1

        # Current wavelength value
        float wavelength

    # Compute the spectrum row and replicate it vertically
    with nogil:

        # Generate one row where each column maps to a wavelength
        for i in prange(width, schedule=SCHEDULE, num_threads=THREADS):

            # Linearly map pixel index to wavelength in [380, 750] nm
            # Note: assumes width > 1 to avoid division by zero
            wavelength = wl_min + (i / <float>(width - 1)) * wl_range

            # Convert wavelength to RGB color
            rgb_c = wavelength_to_rgb(<int>wavelength, gamma)

            # Write RGB values into the row buffer
            p1 = &line[i * 3]

            p1[0] = rgb_c.r
            p1[1] = rgb_c.g
            p1[2] = rgb_c.b

        # Copy the computed row into each line of the output image
        for i in prange(height):
            memcpy(&visible_spectrum[i * row], &line[0], row)

    # Create a Pygame surface from the raw RGB buffer
    return frombuffer(visible_spectrum, (width, height), "RGB")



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
cdef bint get_image_format(surface_):
    """
    Determines whether the given Pygame surface is in a 32-bit (RGBA) format.

    This function checks if the provided `pygame.Surface` has a **bit depth of 32** 
    and a **byte size of 4**, which indicates compatibility with **RGBA (32-bit) pixel format**.

    Parameters:
    ----------
    surface_ : pygame.Surface  
        A Pygame surface, expected to be either **24-bit (RGB) or 32-bit (RGBA)**.

    Returns:
    -------
    bool  
        **True** if the surface is **32-bit (RGBA)**, otherwise **False**.

    Raises:
    ------
    TypeError  
        If the provided argument is **not** a `pygame.Surface` object.
    """

    cdef:
        int bitsize, bytesize  # Variables to store bit depth and byte size of the surface

    try:
        # Retrieve the bit depth and byte size of the surface
        bitsize = surface_.get_bitsize()
        bytesize = surface_.get_bytesize()
    except AttributeError:
        # Raise an error if the provided object is not a pygame.Surface
        raise TypeError(
            f'\nExpecting pygame.Surface type for argument surface_, got {type(surface_)}')

    # A 32-bit surface has 32 bits per pixel and 4 bytes per pixel (RGBA format)
    if bitsize == 32 and bytesize == 4:
        return True

    return False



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
cdef inline bint is_type_memoryview(object object_):
    """
    Checks if the given object is of the `memoryview` type.

    This function verifies if the provided object is a **memoryview** object, 
    which is a built-in Python type used for accessing memory buffers directly. 
    This is useful for working with large data sets, such as arrays, without 
    creating unnecessary copies.

    Parameters
    ----------
    object_ : object
        The Python object to check for being of type `memoryview`.

    Returns
    -------
    bint
        Returns `1` (True) if the object is of type `memoryview`, otherwise `0` (False).

    Example
    -------
    >>> is_type_memoryview(memoryview(b'abc'))
    True

    >>> is_type_memoryview('not a memoryview')
    False
    """
    
    # Check if the type of object is "_memoryviewslice", which indicates it is a memoryview
    if type(object_).__name__ == "_memoryviewslice":
        return True  # Return True if it's a memoryview type
    
    return False  # Return False if it's not a memoryview type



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
cdef inline bint is_uint8(rgb_array):
    """
    Checks if the given array has the `uint8` data type.

    This function verifies if the provided `rgb_array` has a data type of 
    `numpy.uint8` (unsigned 8-bit integer), which is commonly used for image 
    data with pixel values in the range of [0, 255].

    Parameters
    ----------
    rgb_array : numpy.ndarray or memoryviewslice
        The array to check. It can be a `numpy` array or a `memoryview` slice, 
        typically representing an image with pixel values (e.g., RGB channels).

    Returns
    -------
    bint
        Returns `1` (True) if the array has the `uint8` data type, otherwise `0` (False).

    Raises
    ------
    TypeError
        If the provided array is `None`, indicating no valid array was passed.

    Example
    -------
    >>> is_uint8(numpy.array([[255, 0, 255]], dtype=numpy.uint8))
    True

    >>> is_uint8(numpy.array([[255, 0, 255]], dtype=numpy.float32))
    False
    """

    # Check if the input array is None and raise an error if so
    if rgb_array is None:
        raise TypeError("\nArray cannot be a NoneType")

    # If the input is a memoryview, convert it to a numpy array and check its dtype
    if is_type_memoryview(rgb_array):
        return True if numpy.asarray(rgb_array).dtype == numpy.uint8 else False

    # If the input is a numpy array, check its dtype directly
    else:
        if hasattr(rgb_array, 'dtype'):
            return True if rgb_array.dtype == numpy.uint8 else False

    # Return False if the array is of an unsupported type
    return False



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
cdef inline bint is_float32(rgb_array):
    """
    Checks if the given array has the `float32` data type.

    This function verifies if the provided `rgb_array` has a data type of 
    `numpy.float32`, which is commonly used for storing floating-point values 
    with 32-bit precision. This can be used to represent images with higher 
    precision pixel values or scientific data.

    Parameters
    ----------
    rgb_array : numpy.ndarray or memoryviewslice
        The array to check. It can be a `numpy` array or a `memoryview` slice, 
        typically representing image data or other numerical arrays.

    Returns
    -------
    bint
        Returns `1` (True) if the array has the `float32` data type, otherwise `0` (False).

    Raises
    ------
    TypeError
        If the provided array is `None`, indicating no valid array was passed.

    Example
    -------
    >>> is_float32(numpy.array([[0.5, 1.0, 0.0]], dtype=numpy.float32))
    True

    >>> is_float32(numpy.array([[0.5, 1.0, 0.0]], dtype=numpy.uint8))
    False
    """

    # Check if the input array is None and raise an error if so
    if rgb_array is None:
        raise TypeError("\nArray cannot be a NoneType")

    # If the input is a memoryview, convert it to a numpy array and check its dtype
    if is_type_memoryview(rgb_array):
        return True if numpy.asarray(rgb_array).dtype == numpy.float32 else False

    # If the input is a numpy array, check its dtype directly
    else:
        if hasattr(rgb_array, 'dtype'):
            return True if rgb_array.dtype == numpy.float32 else False

    # Return False if the array is of an unsupported type
    return False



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
cdef inline bint is_float64(rgb_array):
    """
    Checks if the given array has the `float64` data type.

    This function checks whether the provided `rgb_array` has the data type of 
    `numpy.float64`, which is a 64-bit floating-point data type commonly used 
    for applications requiring higher precision than `float32`.

    Parameters
    ----------
    rgb_array : numpy.ndarray or memoryviewslice
        The array to check. It can be either a `numpy` array or a `memoryview` slice, 
        typically representing image data or any numerical array that could 
        potentially use 64-bit floating point numbers.

    Returns
    -------
    bint
        Returns `1` (True) if the array has the `float64` data type, otherwise `0` (False).

    Raises
    ------
    TypeError
        If the provided array is `None`, indicating no valid array was passed.

    Example
    -------
    >>> is_float64(numpy.array([[1.5, 2.0, 3.0]], dtype=numpy.float64))
    True

    >>> is_float64(numpy.array([[1.5, 2.0, 3.0]], dtype=numpy.float32))
    False
    """
    
    # Check if the input array is None and raise an error if so
    if rgb_array is None:
        raise TypeError("\nArray cannot be a NoneType")

    # If the input is a memoryview, convert it to a numpy array and check its dtype
    if is_type_memoryview(rgb_array):
        return True if numpy.asarray(rgb_array).dtype == numpy.float64 else False

    # If the input is a numpy array, check its dtype directly
    else:
        if hasattr(rgb_array, 'dtype'):
            return True if rgb_array.dtype == numpy.float64 else False

    # Return False if the array is of an unsupported type
    return False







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
cdef inline bint is_int32(rgb_array):
    """
    Checks if the given array has the `int32` data type.

    This function checks whether the provided `rgb_array` has the data type of 
    `numpy.int32`, which is a 32-bit signed integer data type commonly used 
    for applications that require integer precision.

    Parameters
    ----------
    rgb_array : numpy.ndarray or memoryviewslice
        The array to check. It can be either a `numpy` array or a `memoryview` slice, 
        typically representing image data or numerical arrays that use 32-bit signed integers.

    Returns
    -------
    bint
        Returns `1` (True) if the array has the `int32` data type, otherwise `0` (False).

    Raises
    ------
    TypeError
        If the provided array is `None`, indicating no valid array was passed.

    Example
    -------
    >>> is_int32(numpy.array([[1, 2, 3]], dtype=numpy.int32))
    True

    >>> is_int32(numpy.array([[1, 2, 3]], dtype=numpy.float32))
    False
    """
    
    # Check if the input array is None and raise an error if so
    if rgb_array is None:
        raise TypeError("\nArray cannot be a NoneType")

    # If the input is a memoryview, convert it to a numpy array and check its dtype
    if is_type_memoryview(rgb_array):
        return True if numpy.asarray(rgb_array).dtype == numpy.int32 else False

    # If the input is a numpy array, check its dtype directly
    else:
        if hasattr(rgb_array, 'dtype'):
            return True if rgb_array.dtype == numpy.int32 else False

    # Return False if the array is of an unsupported type
    return False




# ************* SORTING ALGORITHM FOR MEDIAN FILTER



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
cpdef inline void bubble_sort(unsigned char [::1] nums, const unsigned int size) nogil:
    """
    Sorts an array of unsigned chars (e.g., bytes or pixel values)
    using the bubble sort algorithm.

    The function iteratively compares adjacent elements of the array
     and swaps them if they are in the wrong order,
    continuing this process until the array is fully sorted.
    The algorithm stops when no swaps are made during a complete pass.

    Parameters
    ----------
    nums : unsigned char [::1]
        A one-dimensional memoryview or array of unsigned char values to be sorted.
        Typically, this array will represent byte values or pixel data (e.g., RGB values).

    size : int
        The number of elements in the `nums` array to sort.

    Returns
    -------
    None
        This function sorts the array in place. No value is returned;
         the input array is modified directly.

    Example
    -------
    >>> nums = bytearray([4, 2, 3, 1, 5])
    >>> bubble_sort(nums, len(nums))
    >>> print(nums)
    bytearray(b'\x01\x02\x03\x04\x05')

    Notes
    -----
    This is an in-place sorting algorithm, meaning it modifies the original array.
    Bubble sort is not the most efficient sorting algorithm,
    but it is simple to implement.

    The algorithm runs in O(n^2) time in the worst and average cases,
     which makes it less efficient for large datasets.
    """

    cdef:
        int i
        int last_swapped
        unsigned char *p
        bint swapped

    # Set swapped to True to start the loop at least once
    swapped = True
    last_swapped = size - 1  # Initially, the last swapped index is the last element in the array

    while swapped:
        swapped = False
        # Limit the comparison range based on the last swapped index
        for i in range(last_swapped):
            p  = &nums[i]
            # If the current element is greater than the next, swap them
            if p[0] > p[1]:
                p[0], p[1] = p[1], p[0]
                swapped = True
                last_swapped = i  # Update the last swapped index


#
#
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
# @cython.inline
# @cython.final
# cpdef inline void insertion_sort(unsigned char [::1] nums, const unsigned int size) nogil:
#     """
#     Sorts an array of unsigned char elements using the Insertion Sort algorithm.
#
#     Insertion sort iterates through the array and picks each element one by one,
#     inserting it into the sorted portion of the array, shifting the other elements
#     accordingly. This implementation uses parallel processing for improved performance.
#
#     Example usage:
#     nums = bytearray([5, 2, 9, 1, 5, 6])
#     insertion_sort(nums, len(nums))
#
#     :param nums:
#         A 1D numpy array or memory view of unsigned char (uint8) elements,
#         representing the array to be sorted.
#
#     :param size:
#         The size of the array `nums`. It specifies the number of elements in the array.
#
#     :return:
#         This function does not return any value; it sorts the array in-place.
#     """
#
#     cdef:
#         int i, j               # Loop variables for iterating through the array
#         unsigned char item_to_insert  # The current item being inserted into the sorted portion
#
#     # Iterate through the array starting from the second element (index 1)
#     for i in prange(1, size, schedule=SCHEDULE, num_threads=THREADS):
#         item_to_insert = nums[i]  # Store the current item to be inserted
#
#         j = i - 1  # Start comparing the item with the previous elements
#         # Find the correct position for the item by shifting larger elements
#         while j >= 0 and nums[j] > item_to_insert:
#             nums[j + 1] = nums[j]  # Shift the larger element to the right
#             j = j - 1  # Move to the next element
#
#         # Insert the item into its correct position
#         nums[j + 1] = item_to_insert
#
#
#
#
#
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
# @cython.inline
# @cython.final
# # There are different ways to do a Quick Sort partition, this implements the
# # Hoare partition scheme. Tony Hoare also created the Quick Sort algorithm.
# cpdef inline int partition_cython(unsigned char [::1] nums, const unsigned int low, const unsigned int high) nogil:
#     """
#     Partition function for quicksort algorithm.
#
#     This function selects a pivot element and partitions the input array
#     `nums` such that all elements less than the pivot are moved to its left,
#     and all elements greater than the pivot are moved to its right. It returns
#     the index of the partition point.
#
#     :param nums: 1D memoryview of unsigned char values (input array).
#     :param low: The starting index of the subarray to be partitioned.
#     :param high: The ending index of the subarray to be partitioned.
#     :return: The index of the partition point.
#     """
#     cdef:
#         unsigned int pivot  # Pivot element for partitioning
#         int i, j   # Indices used for scanning the array
#
#     pivot = nums[(low + high) >> 1]  # Choose the middle element as pivot
#     i = low - 1
#     j = high + 1
#
#     while True:
#         # Move `i` to the right until an element >= pivot is found
#         i += 1
#         while nums[i] < pivot:
#             i += 1
#
#         # Move `j` to the left until an element <= pivot is found
#         j -= 1
#         while nums[j] > pivot:
#             j -= 1
#
#         # If pointers meet or cross, return partition index
#         if i >= j:
#             return j
#
#         # Swap elements at i and j to ensure correct partitioning
#         nums[i], nums[j] = nums[j], nums[i]
#
#
#
#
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
# @cython.inline
# @cython.final
# cpdef inline void _quick_sort(unsigned char [::1] items, unsigned int low, unsigned int high) nogil:
#     """
#     In-place quicksort implementation for an array of unsigned char values.
#
#     This function recursively sorts the array `items` by selecting a pivot and partitioning
#     the array such that elements smaller than the pivot move to the left and larger elements
#     move to the right.
#
#     Optimized to reduce recursion depth by sorting the smaller partition first.
#
#     :param items: 1D memoryview of unsigned char values (input array).
#     :param low: The starting index of the subarray to be sorted.
#     :param high: The ending index of the subarray to be sorted.
#     """
#     cdef int split_index
#
#     while low < high:
#         # Partition the array and get the pivot index
#         split_index = partition_cython(items, low, high)
#
#         # Recur on the smaller half to minimize recursion depth
#         if split_index - low < high - split_index:
#             _quick_sort(items, low, split_index)  # Sort left half first
#             low = split_index + 1  # Move to sorting the right half
#         else:
#             _quick_sort(items, split_index + 1, high)  # Sort right half first
#             high = split_index  # Move to sorting the left half
#
#
#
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
# @cython.inline
# @cython.final
# cpdef inline void heapify(unsigned char [::1] nums, const unsigned int heap_size, unsigned int root_index) nogil:
#     """
#     Ultra-optimized iterative heapify function for maintaining the max heap property.
#
#     This function “sifts down” the value at the given root index so that the subtree
#     rooted at that index becomes a valid max heap. It is assumed that the subtrees
#     below are already valid heaps. For full heapsort, make sure to build the heap by
#     calling this function on all non-leaf nodes in reverse order.
#
#     :param nums: 1D memoryview of unsigned char values representing the heap.
#     :param heap_size: The number of elements in the heap.
#     :param root_index: The index of the root node of the subtree to heapify.
#     """
#
#     cdef int largest, left_child, right_child
#     cdef unsigned char temp
#     cdef unsigned char* arr = &nums[0]  # Use raw pointer for faster access
#
#     temp = arr[root_index]  # Store the original root value
#
#     while True:
#         left_child = (root_index << 1) + 1  # Compute left child index: 2 * root_index + 1
#         if left_child >= heap_size:
#             break  # No children exist; stop
#
#         # Assume left child is the largest candidate
#         largest = left_child
#         right_child = left_child + 1  # Right child index
#
#         # More robust: compare right child with the current largest candidate
#         if right_child < heap_size and arr[right_child] > arr[largest]:
#             largest = right_child
#
#         # If the root's value is larger than or equal to the largest child's value, we're done
#         if temp >= arr[largest]:
#             break
#
#         # Move the larger child up
#         arr[root_index] = arr[largest]
#         root_index = largest  # Continue sifting down from the child position
#
#     # Place the original root value into its correct position
#     arr[root_index] = temp
#




#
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
# @cython.inline
# @cython.final
# cpdef inline void heap_sort(unsigned char [::1] nums, const unsigned int n) nogil:
#     """
#     Performs in-place heap sort on an array of unsigned char values.
#
#     This function first builds a max heap from the input array, ensuring the largest
#     element is at the root. Then, it repeatedly extracts the maximum element
#     (swaps it with the last element) and re-heapifies the reduced heap to maintain
#     heap properties until the entire array is sorted.
#
#     Time Complexity:
#         - Heap construction: O(n)
#         - Extraction and re-heapification: O(n log n)
#         - Overall: O(n log n)
#
#     Space Complexity: O(1) (in-place sorting)
#
#     :param nums: 1D memoryview of unsigned char values to be sorted.
#     :param n: Number of elements in the array.
#     """
#     cdef int i
#
#     # Step 1: Build a max heap by heapifying all non-leaf nodes in reverse order
#     for i in range(n >> 1, -1, -1):  # Start from last non-leaf node down to root
#         heapify(nums, n, i)
#
#     # Step 2: Extract elements one by one from the heap
#     for i in range(n - 1, 0, -1):
#         # Swap the root (largest element) with the last element of the heap
#         nums[i], nums[0] = nums[0], nums[i]
#
#         # Heapify the reduced heap to restore heap property
#         heapify(nums, i, 0)
#
