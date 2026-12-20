# cython: binding=False, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True,
# profile=Fal5se, initializedcheck=False, exceptval(check=False)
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

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ImportWarning)

import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"

try:
    cimport cython
    from cython.parallel cimport prange, parallel

except ImportError:
    raise ImportError("\n<cython> library is missing on your system."
          "\nTry: \n   C:\\pip install cython on a window command prompt.")

try:
    import numpy
    from numpy import empty, uint8, int16, float32, asarray, \
        ascontiguousarray, zeros, uint16, uint32, int32, int8
except ImportError:
    raise ImportError("\n<numpy> library is missing on your system."
          "\nTry: \n   C:\\pip install numpy on a window command prompt.")

try:
    import pygame
    from pygame import Surface
    from pygame.surfarray import pixels3d, array_alpha, pixels_alpha, array3d, \
        make_surface, blit_array, array_to_surface
    from pygame.transform import smoothscale, rotate, scale

except ImportError:
    raise ImportError("\n<Pygame> library is missing on your system."
          "\nTry: \n   C:\\pip install pygame on a window command prompt.")


try:
    cimport cython
    from cython.parallel cimport prange
    from cpython cimport PyObject_CallFunctionObjArgs, PyObject, \
        PyList_SetSlice, PyObject_HasAttr, PyObject_IsInstance, \
        PyObject_CallMethod, PyObject_CallObject
    from cpython.dict cimport PyDict_DelItem, PyDict_Clear, PyDict_GetItem, PyDict_SetItem, \
        PyDict_Values, PyDict_Keys, PyDict_Items
    from cpython.list cimport PyList_Append, PyList_GetItem, PyList_Size, PyList_SetItem
    from cpython.object cimport PyObject_SetAttr

except ImportError:
    raise ImportError("\n<cython> library is missing on your system."
          "\nTry: \n   C:\\pip install cython on a window command prompt.")


from libc.stdlib cimport rand, RAND_MAX
from libc.string cimport memcpy, memset
from libc.stddef cimport size_t


from PygameShader.config import OPENMP, THREAD_NUMBER
from PygameShader.misc cimport randRange
from PygameShader.Palette cimport make_palette_c
from PygameShader.shader cimport brightness_bpf_c, bloom_c, brightness_exclude_c
from PygameShader.shader import shader_bloom_fast1
from PygameShader.gaussianBlur5x5 cimport blur3d_c


cdef int THREADS = 1

if OPENMP:
     THREADS = THREAD_NUMBER

DEF SCHEDULE = 'static'


# This can be improved removing % modulo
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
):
    """
    Generate a fire effect restricted to the left and right edges.

    The fire intensity array uses the shape (height, width), while the
    RGB destination uses the shape (width, height, 3).

    Fire is initialized along the bottom of both side strips and propagated
    upward. Pixels outside these strips remain black.

    Args:
        width (int):
            Width of the fire texture.

        height (int):
            Height of the fire texture.

        factor (float):
            Scaling factor applied to the neighboring fire intensities.

        palette (unsigned int memoryview):
            Contiguous palette of packed 0xRRGGBB colors.

        fire (float memoryview):
            Fire intensity array with shape (height, width), modified
            in place.

        intensity (int):
            Lower bound used to initialize random fire intensity values.

        low (unsigned int):
            Retained for compatibility with the standard fire function.
            Not used to select the side strips.

        high (unsigned int):
            Retained for compatibility with the standard fire function.
            Not used to select the side strips.

        destination (unsigned char memoryview):
            Fully contiguous RGB buffer with shape (width, height, 3).

    Notes:
        The calling hook must validate positive dimensions, array shapes,
        palette length, and destination memory layout.
        The destination is cleared on each call.
        The fire propagation loop is sequential to avoid data races.
    """
    init_clock()

    cdef unsigned int max_intensity = 255

    cdef:
        Py_ssize_t x, y
        Py_ssize_t h_1, w_1
        Py_ssize_t left, right, next_row
        Py_ssize_t border_width, palette_size, palette_index
        float d
        float *row1
        float *row2
        unsigned int ii, dd
        unsigned char *dest

    # Calculate the last valid row and column indices.
    h_1 = height - 1
    w_1 = width - 1

    # Determine the thickness of each vertical side strip.
    # Use at least one pixel for narrow textures.
    border_width = width >> 2
    if border_width < 1:
        border_width = 1

    # Record the palette length for safe color-index clamping.
    palette_size = palette.shape[0]

    # Clear the destination to black.
    # Assumes a fully contiguous RGB buffer with shape (width, height, 3).
    memset(
        &destination[0, 0, 0],
        0,
        <size_t>width * <size_t>height * 3
    )

    # Clear the interior columns of the fire array.
    # This prevents leftover fire from previous frames from appearing
    # in the centre when the array is reused.
    with nogil:
        # for y in range(height):
        #     for x in range(border_width, width - border_width):
        #         fire[y, x] = <float>0.0

        # Initialize the bottom row of the left and right fire strips.
        # The centre columns remain zero and will not be rendered.
        for x in range(width):
            if x < border_width or x >= width - border_width:

                # Generate a random intensity for the fire base.
                d = <float>randRange(intensity, max_intensity)

                # # Clamp the initial intensity to the RGB palette range.
                # if d < 0:
                #     d = <float>0.0
                # elif d > 255:
                #     d = <float>255.0

                # Store the initial fire intensity in the bottom row.
                fire[h_1, x] = d

                # Select a valid palette entry without modulo.
                dd = <unsigned int>d
                palette_index = (
                    dd if dd < palette_size else palette_size - 1
                )
                ii = palette[palette_index]

                # Convert the packed 0xRRGGBB color into RGB channels.
                dest = &destination[x, h_1, 0]
                dest[0] = <unsigned char>(ii >> 16)
                dest[1] = <unsigned char>(ii >> 8)
                dest[2] = <unsigned char>ii

            else:
                # Keep all interior pixels of the bottom row unlit.
                fire[h_1, x] = <float>0.0

        # Propagate the fire from the bottom row toward the top.
        # Descending row order ensures that the row below has already
        # been updated before it is used by the current row.
        for y in range(height - 2, -1, -1):

            # Select the source rows, clamping the final index to the
            # bottom row rather than wrapping around the image.
            next_row = y + 2
            if next_row >= height:
                next_row = h_1

            # Obtain pointers to contiguous rows for faster pixel access.
            row1 = &fire[y + 1, 0]
            row2 = &fire[next_row, 0]

            for x in range(width):

                # Process only the left and right side strips.
                if x < border_width or x >= width - border_width:

                    # Clamp horizontal neighbours at the image boundaries.
                    # Interior columns remain zero, preventing the flame
                    # from spreading into the centre of the display.
                    left = x - 1 if x > 0 else 0
                    right = x + 1 if x < w_1 else w_1

                    # Combine neighbouring fire intensities and apply
                    # the propagation factor.
                    d = (
                        row1[left]
                        + row1[x]
                        + row1[right]
                        + row2[x]
                    ) * factor


                    # Apply a small random perturbation to the intensity.
                    # d = d - <float>(
                    #     <float>rand() * perturbation
                    # )
                    # d = d - <float> randRangeFloat(d - perturbation, d + perturbation)


                    d = d - (<float>rand() / <float>RAND_MAX) * perturbation

                    # Store the updated intensity.
                    fire[y, x] = d

                    # Clamp the resulting intensity to [0, 255].
                    if d < 0:
                        d = <float>0.0
                    elif d > 255:
                        d = <float>255.0

                    # Clamp the palette index to the available entries.
                    dd = <unsigned int>d
                    palette_index = (
                        dd if dd < palette_size else palette_size - 1
                    )
                    ii = palette[palette_index]

                    # Write the packed RGB color into the side strip.
                    dest = &destination[x, y, 0]
                    dest[0] = <unsigned char>(ii >> 16)  # Red
                    dest[1] = <unsigned char>(ii >> 8)   # Green
                    dest[2] = <unsigned char>ii          # Blue

                else:
                    # Keep all interior fire intensities at zero.
                    fire[y, x] = <float>0.0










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
cpdef inline fire_sub(
    const int width,
    const int height,
    const float factor,
    const unsigned int [::1] palette,
    float [:, ::1] fire_array,
    unsigned int intensity,
    unsigned int low,
    unsigned int high,
    unsigned char [:, :, ::1] destination,
    const float perturbation
):
    """
    Validate the inputs and generate an RGB fire effect.

    This Python-callable hook validates the dimensions, memory layout,
    palette, fire intensity array, initial fire intensity, and optional
    horizontal interval before invoking fire_surface24_c().

    Args:
        width (int):
            Width of the fire simulation and RGB destination.

        height (int):
            Height of the fire simulation and RGB destination.

        factor (float):
            Scaling factor controlling fire propagation intensity.

        palette (unsigned int[::1]):
            Contiguous array of packed 0xRRGGBB colors. Must contain
            at least width entries.

        fire_array (float[:, ::1]):
            Fire intensity array with shape (height, width).
            The simulation modifies this array in place.

        intensity (unsigned int):
            Lower bound used to generate random fire intensities
            along the bottom row. Must not exceed 255.

        low (unsigned int):
            Optional lower bound for the horizontal fire-base interval.
            Both low and high must be zero to select the default interval.

        high (unsigned int):
            Optional upper bound for the horizontal fire-base interval.
            When custom bounds are provided, high must not exceed width.

        destination (unsigned char[:, :, ::1]):
            RGB output buffer with shape (width, height, 3).
            Must be fully contiguous, with strides (height * 3, 3, 1).

    Raises:
        ValueError:
            If the dimensions, array shapes, palette size, output layout,
            intensity, or custom interval are invalid.

    Returns:
        None. The fire_array and destination buffers are modified in place.
    """

    # Validate the image dimensions before accessing array elements.
    if width <= 0 or height <= 0:
        raise ValueError(
            f"width and height must be positive. "
            f"Got width={width}, height={height}."
        )

    # Ensure the palette contains enough entries for the fire intensity
    # lookup. The simulation clamps palette indices to [0, width - 1].
    if palette.shape[0] < width:
        raise ValueError(
            f"palette must contain at least width elements. "
            f"Got palette length={palette.shape[0]}, width={width}."
        )

    # Ensure the fire intensity array matches the expected layout:
    # rows correspond to height and columns correspond to width.
    if fire_array.shape[0] != height or fire_array.shape[1] != width:
        raise ValueError(
            "fire_array must have shape (height, width). "
            f"Got shape=({fire_array.shape[0]}, "
            f"{fire_array.shape[1]}), "
            f"expected ({height}, {width})."
        )

    # Validate the RGB destination dimensions.
    # The expected axis order is (width, height, channels).
    if (
        destination.shape[0] != width
        or destination.shape[1] != height
        or destination.shape[2] != 3
    ):
        raise ValueError(
            "destination must have shape (width, height, 3). "
            f"Got shape=({destination.shape[0]}, "
            f"{destination.shape[1]}, {destination.shape[2]}), "
            f"expected ({width}, {height}, 3)."
        )

    # Verify full C-style contiguity of the destination buffer.
    # The memoryview declaration guarantees that the channel axis is
    # contiguous, but does not guarantee that the entire buffer is.
    # These strides are required for the memset() call in fire_surface24_c.
    if (
        destination.strides[0] != <Py_ssize_t>height * 3
        or destination.strides[1] != 3
        or destination.strides[2] != 1
    ):
        raise ValueError(
            "destination must be fully contiguous RGB memory "
            "with strides (height * 3, 3, 1). "
            f"Got strides=({destination.strides[0]}, "
            f"{destination.strides[1]}, {destination.strides[2]})."
        )

    # Validate the initial fire intensity.
    # randRangeFloat() must generate values within the 8-bit intensity range.
    if intensity > 255:
        raise ValueError(
            f"intensity must be in range [0, 255]. Got {intensity}."
        )

    # Validate the optional horizontal interval.
    # When both bounds are zero, fire_surface24_c() selects its default range.
    if low != 0 or high != 0:

        # Ensure the custom interval is non-empty and correctly ordered.
        if low >= high:
            raise ValueError(
                "Arguments must satisfy 0 <= low < high. "
                f"Got low={low}, high={high}."
            )

        # Ensure the upper bound remains within the image width.
        if high > width:
            raise ValueError(
                f"Argument high must be <= width. "
                f"Got high={high}, width={width}."
            )

    # All hook-level validation has passed.
    # Generate the fire simulation and convert its intensities into RGB.
    fire_surface24_c(
        width,
        height,
        factor,
        palette,
        fire_array,
        intensity,
        low,
        high,
        destination,
        perturbation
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
cdef inline void fire_surface24_c(
    const int width,
    const int height,
    const float factor,
    const unsigned int [::1] palette,
    float [:, ::1] fire_array,
    const unsigned int intensity,
    const unsigned int low,
    const unsigned int high,
    unsigned char [:, :, ::1] destination,
    const float perturbation
) nogil:
    """
    Generate a fire effect and convert its intensity values into RGB pixels.

    The fire simulation propagates upward through fire_array. Each pixel's
    intensity is calculated from three horizontal neighbors in the row below
    and one additional pixel from the next source row, scaled by factor.
    A small random perturbation is applied to introduce variation.

    The bottom row is initialized with random fire intensities over a
    randomly selected horizontal interval. Its pixels are immediately
    converted to RGB using the supplied palette.

    Args:
        width (int):
            Width of the fire simulation and palette. The palette is assumed
            to contain at least width entries.

        height (int):
            Height of the fire simulation.

        factor (float):
            Scaling factor applied to the sum of neighboring fire intensities.
            Controls how the fire intensity propagates through the array.

        palette (unsigned int[::1]):
            Contiguous array of packed RGB colors in 0xRRGGBB format.
            Each intensity is mapped to a valid palette entry.

        fire_array (float[:, ::1]):
            Contiguous, row-major fire intensity array with shape
            (height, width). Modified in place.

        intensity (unsigned int):
            Lower bound supplied to randRangeFloat() when initializing
            the fire at the bottom of the array.

        low (unsigned int):
            Optional lower horizontal bound for the base fire interval.
            If both low and high are zero, the full width is used.

        high (unsigned int):
            Optional upper horizontal bound for the base fire interval.
            Must not exceed width when custom bounds are specified.

        destination (unsigned char[:, :, ::1]):
            RGB output buffer with shape (width, height, 3). The buffer must
            be fully contiguous, with strides (height * 3, 3, 1).

    Notes:
        - The Python-facing hook must validate dimensions, array shapes,
          buffer layout, and palette size before calling this function.
        - The destination is cleared to black before the fire is rendered.
        - The first output row remains black because propagation starts
          at row 1.
        - The propagation loop is sequential to preserve the order in which
          source rows are read before they are overwritten.
        - The function runs without the GIL except when raising ValueError.
    """

    init_clock()

    cdef:
        Py_ssize_t x, y
        Py_ssize_t h_1, w_1
        Py_ssize_t left, right, next_row
        float d
        float *row1
        float *row2
        unsigned int ii
        unsigned int min_, max_, middle
        unsigned char *dest

    # Determine the last valid row and column indices.
    # These values avoid repeatedly calculating height - 1 and width - 1
    # inside the fire propagation loop.
    h_1 = height - 1
    w_1 = width - 1

    # Select the horizontal interval where the initial fire will be generated.
    # Custom bounds are used when either low or high is non-zero.
    if low != 0 or high != 0:

        # Validate the custom interval.
        # Since low and high are unsigned, low cannot be negative.
        if low >= high:
            with gil:
                raise ValueError(
                    "Arguments must satisfy 0 <= low < high. "
                    f"Got low={low}, high={high}."
                )

        # Ensure that the upper bound does not exceed the image width.
        if high > width:
            with gil:
                raise ValueError(
                    f"Argument high must be <= width. "
                    f"Got high={high}, width={width}."
                )

        # Calculate the midpoint using integer division by two.
        middle = low + ((high - low) >> 1)

        # Randomly select the beginning and end of the base fire interval.
        min_ = randRange(low, middle)
        max_ = randRange(middle + 1, high)

    else:

        # When no custom interval is supplied, use the complete image width.
        # Split the width at its midpoint to select the base interval.
        middle = width >> 1

        # Randomly select the beginning and end of the base fire interval.
        min_ = randRange(0, middle)
        max_ = randRange(middle + 1, width)

    # Clear the destination buffer to black before writing any fire pixels.
    # This assumes a fully contiguous RGB buffer with shape (width, height, 3)
    # and strides (height * 3, 3, 1), as guaranteed by the calling hook.
    # Cast each dimension to size_t before multiplication to avoid
    # intermediate signed-int multiplication overflow.
    memset(
        &destination[0, 0, 0],
        0,
        <size_t>width * <size_t>height * 3
    )

    # Initialize the bottom row with random fire intensities.
    # Parallel processing is used because each iteration writes to a
    # different column of the bottom row.

    for x in prange(
        min_,
        max_,
        schedule=SCHEDULE,
        num_threads=THREADS
    ):

        d = randRangeFloat(intensity, 255)
        fire_array[h_1, x] = d

        # Map the initial fire intensity to a palette entry.
        # Clamp the index to [0, width - 1], avoiding the modulo operation.
        ii = palette[
            <unsigned int>d
            if <unsigned int>d < width
            else w_1
        ]

        # Obtain a pointer to the first RGB channel of the destination pixel.
        # The packed 0xRRGGBB color is then separated into its three channels.
        dest = &destination[x, h_1, 0]
        dest[0] = <unsigned char>(ii >> 16)  # Red
        dest[1] = <unsigned char>(ii >> 8)   # Green
        dest[2] = <unsigned char>ii          # Blue

    # Propagate the fire toward the top of the array.
    # Keep this loop sequential: each iteration must read its source rows
    # before a later iteration overwrites one of those rows.
    for y in range(1, h_1):

        # Select the second source row.
        # Wrap to row zero when y + 2 reaches the image height.
        next_row = y + 2
        if next_row >= height:
            next_row = 0

        # Obtain pointers to the first elements of both source rows.
        # The second axis of fire_array is contiguous, allowing direct
        # pointer-based access to the neighboring intensity values.
        row1 = &fire_array[y + 1, 0]
        row2 = &fire_array[next_row, 0]

        # Calculate the new intensity for each column in the current row.
        for x in range(width):

            # Determine the horizontal neighbors, wrapping at both edges.
            # Explicit boundary checks avoid modulo operations.
            left = x - 1 if x > 0 else w_1
            right = x + 1 if x < w_1 else 0

            # Combine the three neighboring intensities from row1 with
            # the corresponding intensity from row2, then apply the
            # propagation factor to control the resulting fire intensity.
            d = (
                row1[left]
                + row1[x]
                + row1[right]
                + row2[x]
            ) * factor

            # Apply a small random perturbation to introduce variation
            # and reduce uniform patterns in the propagated fire.
            d = d - <float>(<float>rand() * perturbation)

            # Clamp negative intensity values to zero.
            if d < 0:
                d = <float>0.0

            # Limit the maximum fire intensity to 255.
            if d > 255:
                d = <float>255.0

            # Store the updated intensity in the fire simulation array.
            fire_array[y, x] = d

            # Convert the intensity into a palette index.
            # The index is clamped to the valid palette range, avoiding
            # modulo and ensuring it does not exceed the last column.
            ii = palette[
                <unsigned int>d
                if <unsigned int>d < width
                else w_1
            ]

            # Write the packed 0xRRGGBB color into the destination buffer.
            # Casting each shifted value to unsigned char retains the
            # corresponding 8-bit color channel.
            dest = &destination[x, y, 0]
            dest[0] = <unsigned char>(ii >> 16)  # Red
            dest[1] = <unsigned char>(ii >> 8)   # Green
            dest[2] = <unsigned char>ii          # Blue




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
cpdef inline fire_effect(
    const ssize_t width_,
    const ssize_t height_,
    const float factor_,
    unsigned int [::1] palette_,
    float [:, ::1] fire_,

    # OPTIONAL
    unsigned short int reduce_factor_ = 3,
    unsigned short int fire_intensity_= 32,
    bint smooth_                      = True,
    bint bloom_                       = True,
    bint fast_bloom_                  = True,
    unsigned char bpf_threshold_      = 0,
    unsigned int low_                 = 0,
    unsigned int high_                = 600,
    bint brightness_                  = True,
    float brightness_intensity_       = 0.15,
    object surface_                   = None,
    bint adjust_palette_              = False,
    tuple hsl_                        = (10, 80, 1.8),
    bint transpose_                   = False,
    bint border_                      = False,
    bint blur_                        = True,
    float perturbation                = 0.0001
):
    """
    Generate an animated fire effect and return it as a Pygame surface.

    This function simulates fire propagation, maps the resulting intensity
    values to a color palette, and optionally applies brightness adjustment,
    blur, bloom, and scaling.

    To improve performance, the fire simulation can run at a reduced
    resolution. The resulting texture is then scaled to the requested
    output dimensions.

    Args:
        width_ (ssize_t):
            Width of the output surface in pixels. Must be greater than zero.

        height_ (ssize_t):
            Height of the output surface in pixels. Must be greater than zero.

        factor_ (float):
            Fire propagation control parameter. Must be greater than or
            equal to 1.0. Values around 3.95 to 4.2 are commonly useful
            for adjusting the flame appearance.

        palette_ (unsigned int memoryview):
            One-dimensional, contiguous array of packed RGB colors.
            Each entry represents a color encoded as 0xRRGGBB.
            The palette must contain enough entries for the reduced
            simulation width.

        fire_ (float memoryview):
            Two-dimensional fire intensity array with shape
            (height, width), using row-major layout.

            The array is modified in place by the fire simulation and
            must be large enough to accommodate the reduced texture
            dimensions.

        reduce_factor_ (unsigned short int, optional):
            Controls the internal fire texture resolution. Defaults to 3.

            Supported values:
                0: Use the original width and height.
                1: Divide both dimensions by 2.
                2: Divide both dimensions by 4.
                3: Use a fixed width of 150 pixels.
                4: Use a fixed width of 100 pixels.

            For values 3 and 4, the reduced height is calculated from
            the original aspect ratio. Lower-resolution simulation can
            improve performance at the expense of visual detail.

        fire_intensity_ (unsigned short int, optional):
            Controls the minimum intensity used when initializing the
            fire base. Accepted values are in the range [0, 32].
            Defaults to 32.

        smooth_ (bool, optional):
            Enables smooth scaling when enlarging the reduced fire texture
            to the requested output dimensions. When False, ordinary
            scaling is used. Defaults to True.

        bloom_ (bool, optional):
            Enables the bloom shader to enhance the appearance of bright
            regions in the fire. Defaults to True.

        fast_bloom_ (bool, optional):
            Reserved for selecting the bloom implementation. Defaults to
            True. In the current implementation, the fast bloom shader
            is called whenever bloom_ is enabled, regardless of this flag.

        bpf_threshold_ (unsigned char, optional):
            Brightness threshold passed to the bloom shader. Its
            representable range is [0, 255]. Defaults to 0.

        low_ (unsigned int, optional):
            Lower horizontal bound of the initial fire-base interval.
            Defaults to 0.

            When both low_ and high_ are zero, the fire generator selects
            its default interval. Otherwise, the bounds specify the
            horizontal region used to initialize the fire.

        high_ (unsigned int, optional):
            Upper horizontal bound of the initial fire-base interval.
            Defaults to 600.

            For a custom interval, high_ must be greater than low_ and
            must not exceed the original image width. The bounds are
            rescaled when reduction factors 3 or 4 are selected.

        brightness_ (bool, optional):
            Enables the brightness adjustment shader. Defaults to True.

        brightness_intensity_ (float, optional):
            Brightness adjustment intensity in the range [-1.0, 1.0].
            Negative values reduce brightness, while positive values
            increase it. Defaults to 0.15.

        surface_ (pygame.Surface, optional):
            Reusable temporary surface for storing the reduced-resolution
            fire texture. Defaults to None.

            When None, a new 24-bit surface is created. For better
            performance, provide a reusable surface with dimensions
            (reduced_width, reduced_height).

            Initialize the Pygame display before creating a surface
            that requires convert(24).

        adjust_palette_ (bool, optional):
            Enables generation of a custom color palette using the
            supplied HSL-related parameters. Defaults to False.

        hsl_ (tuple, optional):
            Three values passed to make_palette_c():
                (hue_scale, saturation, lightness_scale).

            The hue scale controls the change in hue across the palette,
            saturation remains constant, and lightness changes according
            to lightness_scale.

            The accepted ranges are hue_scale [0, 360] and saturation
            and lightness_scale [0, 255]. Defaults to (10, 80, 1.8).

            These parameters describe palette progression rather than
            the HSL coordinates of a single color.

        transpose_ (bool, optional):
            Transposes the RGB texture and rotates the corresponding
            intermediate surface by 90 degrees. Defaults to False.

        border_ (bool, optional):
            Selects the border-aware fire-generation routine when True.
            Defaults to False.

        blur_ (bool, optional):
            Enables the blur shader on the generated RGB texture.
            Defaults to True.

    Returns:
        pygame.Surface:
            The generated fire effect, scaled to (width_, height_).
            The returned surface can be blitted directly onto a Pygame
            display or another surface.

    Raises:
        ValueError:
            If the reduction factor is unsupported, the fire intensity
            is outside its accepted range, the dimensions are invalid,
            the HSL parameters are outside their accepted ranges, the
            supplied fire array is too small, the temporary surface is
            invalid, the brightness intensity is out of range, or the
            bloom shader cannot process the surface dimensions.

    Raises:
        ImportError:
            If a required dependency is unavailable during module import.

    Notes:
        - The Pygame display must be initialized before this function
          creates a display-converted temporary surface.
        - The fire intensity array is modified in place and can be reused
          between successive calls.
        - Reusing surface_ avoids repeated temporary-surface allocation.
        - The palette can be generated externally or replaced internally
          when adjust_palette_ is enabled.
        - The bloom implementation currently uses shader_bloom_fast1()
          whenever bloom_ is True.
        - The output surface always uses the original requested dimensions,
          regardless of the internal simulation resolution.

    
    """

    # The Pygame display module itself must be initialized.
    if not pygame.display.get_init():
        raise ValueError(
            "\nCannot use `force_convert=True`: the Pygame display "
            "module is not initialized. "
            "\nInitialize the display before converting surfaces, "
            "for example with `pygame.display.set_mode()`."
        )


    if reduce_factor_ not in (0, 1, 2, 3, 4):
        raise ValueError(
            "Argument reduce factor must be in range 0 ... 4 "
            "\n reduce_factor_ = 1 correspond to dividing the image size by 2"
            "\n reduce_factor_ = 2 correspond to dividing the image size by 4"
        )

    if not 0 <= fire_intensity_ < 33:
        raise ValueError(
            "Argument fire_intensity_ must be in range [0 ... 32] got %s"
            % fire_intensity_
        )

    if width_ < 1:
        raise ValueError("Argument width_ must be greater than 1")

    if height_ < 1:
        raise ValueError("Argument height_ must be greater than 1")

    if factor_ < 1:
        raise ValueError("factor_ must be >= 1.")



    # Extract the hue, saturation, and lightness values from the HSL tuple.
    cdef float h, s, l

    h, s, l = hsl_

    # Validate the hue in degrees.
    # Accepted range: 0 to 360, inclusive.
    if h < 0 or h > 360:
        raise ValueError(
            "HSL hue must be in range [0, 360], got %s" % h
        )

    # Validate the saturation.
    # Accepted range: 0 to 255, inclusive.
    if s < 0 or s > 255:
        raise ValueError(
            "HSL saturation must be in range [0, 255], got %s" % s
        )

    # Validate the lightness.
    # Accepted range: 0 to 255, inclusive.
    if l < 0 or l > 255:
        raise ValueError(
            "HSL lightness must be in range [0, 255], got %s" % l
        )


    return fire_effect_c(
        width_,
        height_,
        factor_,
        palette_,
        fire_,
        reduce_factor_,
        fire_intensity_,
        smooth_,
        bloom_,
        fast_bloom_,
        bpf_threshold_,
        low_,
        high_,
        brightness_,
        brightness_intensity_,
        surface_,
        adjust_palette_,
        hsl_,
        transpose_,
        border_,
        blur_,
        perturbation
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
):
    """
    Generate an animated fire effect and return the resulting Pygame surface.

    This internal function calculates the fire texture dimensions, optionally
    generates a custom color palette, simulates the fire, converts the RGB
    pixel data to a Pygame surface, applies optional post-processing, and
    scales the result to the requested output dimensions.

    The fire simulation is performed at a reduced resolution when requested.
    This reduces the number of pixels that must be processed by the fire
    generator and the subsequent shader effects.

    Args:
        width_ (ssize_t):
            Original output width in pixels.

        height_ (ssize_t):
            Original output height in pixels.

        factor_ (float):
            Fire propagation control parameter. Its reciprocal is passed
            to the fire-generation function.

        palette_ (unsigned int memoryview):
            One-dimensional contiguous array of packed RGB colors used
            to convert fire intensity values into pixel colors.

        fire_ (float memoryview):
            Two-dimensional fire intensity array, organized as
            (height, width). The array is modified by the fire simulation.

        reduce_factor_ (unsigned short int):
            Controls the fire simulation resolution:
                0: original dimensions.
                1: dimensions divided by 2.
                2: dimensions divided by 4.
                3: output width fixed at 150 pixels.
                4: output width fixed at 100 pixels.

            Factors 3 and 4 preserve the original aspect ratio and reset
            the internal reduction factor to zero.

        fire_intensity_ (unsigned short int):
            Initial fire intensity passed to the fire-generation function.

        smooth_ (bint):
            When enabled, smoothly scales the generated surface to the
            original output dimensions. Otherwise, uses ordinary scaling.

        bloom_ (bint):
            Enables the bloom post-processing effect.

        fast_bloom_ (bint):
            Intended to control the fast bloom mode. This parameter is
            currently unused in this implementation, which calls
            shader_bloom_fast1() whenever bloom_ is enabled.

        bpf_threshold_ (unsigned char):
            Brightness threshold passed to the bloom shader.
            The parameter type restricts its representable values to
            the unsigned 8-bit range [0, 255].

        low_ (unsigned int):
            Optional lower horizontal bound for initializing the fire base.
            Rescaled when using fixed-width reduction factors 3 or 4.

        high_ (unsigned int):
            Optional upper horizontal bound for initializing the fire base.
            Rescaled when using fixed-width reduction factors 3 or 4.

        brightness_ (bint):
            Enables the brightness adjustment shader.

        brightness_intensity_ (float):
            Brightness adjustment intensity. The accepted range is [-1.0, 1.0].

        surface_ (object):
            Optional reusable Pygame surface for the reduced-resolution fire.
            When None, a new 24-bit surface is created. A supplied surface
            must have the expected reduced dimensions.

        adjust_palette_ (bint):
            Enables generation of a new palette using make_palette_c().

        hsl_ (tuple):
            Three parameters passed to make_palette_c(): hue scale,
            saturation, and lightness scale. Their accepted ranges are
            determined by the palette-generation function and its caller.

        transpose_ (bint):
            Transposes the RGB array and rotates the corresponding surface
            by 90 degrees.

        border_ (bint):
            Selects the border-aware fire-generation function when enabled.

        blur_ (bint):
            Enables the blur shader on the generated RGB array.

    Returns:
        object:
            A Pygame surface scaled to (width_, height_).

    Raises:
        ValueError:
            If the reduction factor is unsupported, the fire array is too
            small, the supplied surface is invalid, the brightness intensity
            is outside its accepted range, or the bloom shader reports an
            unsupported surface size.

    Notes:
        - Public argument validation is primarily handled by the calling hook.
        - The intermediate RGB buffer has shape (reduced_width,
          reduced_height, 3), with the channel axis contiguous.
        - A reusable surface can reduce repeated allocation overhead.
        - The reduced-resolution surface is converted to the original output
          dimensions only after the requested post-processing is complete.
    """
    cdef:
        ssize_t reduced_width, reduced_height
        ssize_t fire_array_height, fire_array_width
        float h, s, l
        object fire_surface_smallest
        unsigned char [:, :, ::1] destination

    # Calculate the internal fire texture dimensions according to the
    # requested reduction factor.
    if reduce_factor_ in (0, 1, 2):

        # Reduce both dimensions by a power of two using bit shifts.
        # Factor 0: original size; factor 1: half size; factor 2: quarter size.
        reduced_width = width_ >> reduce_factor_
        reduced_height = height_ >> reduce_factor_

    elif reduce_factor_ == 3:

        # Use a fixed width of 150 pixels and preserve the original
        # aspect ratio when calculating the reduced height.
        reduced_width = 150
        reduced_height = <ssize_t>(
            <float>reduced_width * height_ / width_
        )

        # Rescale the fire-base interval to the reduced texture width.
        low_ = <unsigned int>(
            low_ * <float>reduced_width / <float>width_
        )
        high_ = <unsigned int>(
            high_ * <float>reduced_width / <float>width_
        )

        # Prevent the fire-generation function from applying another
        # power-of-two reduction to these explicitly calculated dimensions.
        reduce_factor_ = 0

    elif reduce_factor_ == 4:

        # Use a fixed width of 100 pixels and preserve the original
        # aspect ratio when calculating the reduced height.
        reduced_width = 100
        reduced_height = <ssize_t>(
            <float>100.0 * height_ / width_
        )

        # Rescale the fire-base interval to the reduced texture width.
        low_ = <unsigned int>(
            low_ * <float>reduced_width / <float>width_
        )
        high_ = <unsigned int>(
            high_ * <float>reduced_width / <float>width_
        )

        # Use the calculated dimensions directly without further reduction.
        reduce_factor_ = 0

    else:

        # Reject unsupported reduction factors.
        raise ValueError(
            f"Invalid reduce_factor_: {reduce_factor_}. "
            "Expected a value in (0, 1, 2, 3, 4)."
        )

    # Retrieve the dimensions of the supplied fire intensity array.
    # Its shape uses the conventional (height, width) axis order.
    fire_array_height, fire_array_width = (<object>fire_).shape[:2]

    # Verify that the fire array can accommodate the calculated texture.
    # Larger arrays are accepted; only insufficient dimensions raise an error.
    if (
        fire_array_width < reduced_width
        or fire_array_height < reduced_height
    ):
        raise ValueError(
            "Fire array dimensions do not match the reduced texture dimensions.\n"
            "Set fire_ to numpy.empty((%s, %s), dtype=numpy.float32)"
            % (reduced_height, reduced_width)
        )

    # Prepare the temporary surface used to display the reduced-resolution
    # fire. Reusing a correctly sized surface avoids creating and converting
    # a new Pygame surface on every frame.
    if surface_ is None:

        # Create a 24-bit RGB surface when no reusable surface is provided.
        # The display must already be initialized for convert(24) to succeed.
        surface_ = pygame.Surface(
            (reduced_width, reduced_height)
        ).convert(24)

    else:

        # Ensure the provided object is a Pygame Surface.
        if not isinstance(surface_, pygame.Surface):
            raise ValueError(
                "Argument surface_ must be a pygame.Surface, "
                "got %s" % type(surface_)
            )

        # Check that the supplied surface matches the calculated dimensions.
        # A mismatch would prevent the generated texture from being copied
        # to the intended destination surface correctly.
        if (
            surface_.get_width() != reduced_width
            or surface_.get_height() != reduced_height
        ):
            raise ValueError(
                "Surface argument has incorrect dimensions.\n"
                "Expected (w: %s, h: %s), got (w: %s, h: %s).\n"
                "Set surface_ to None to create a correctly sized surface."
                % (
                    reduced_width,
                    reduced_height,
                    surface_.get_width(),
                    surface_.get_height()
                )
            )

    # Keep a reference to the reduced-resolution surface used throughout
    # the remaining simulation and post-processing steps.
    fire_surface_smallest = surface_

    # Extract the three palette-generation parameters.
    # These values are used only when custom palette generation is enabled.
    h, s, l = hsl_

    if adjust_palette_:

        # Generate a new palette containing one packed RGB color per
        # reduced-width position. The supplied palette reference is replaced
        # locally; the original array is not modified in place by this
        # reassignment.
        palette_ = make_palette_c(
            reduced_width,
            h,  # Hue scale
            s,  # Saturation
            l   # Lightness scale
        )

    # Allocate an RGB destination array for the reduced-resolution fire.
    # The axis order is (width, height, channels), matching the fire
    # generation function and the Pygame array-conversion routine.
    # C-order storage keeps the three RGB channels contiguous for each pixel.
    destination = empty(
        (reduced_width, reduced_height, 3),
        dtype=uint8,
        order="C"
    )

    # Generate the fire texture using the requested rendering mode.
    # The reciprocal of factor_ controls propagation in the fire generator.
    # The bounds are shifted when a power-of-two reduction is active.
    if border_:

        # Generate the fire using the border-aware implementation.
        fire_surface24_c_border(
            reduced_width,
            reduced_height,
            <float>1.0 / factor_,
            palette_,
            fire_,
            fire_intensity_,
            low_ >> reduce_factor_,
            high_ >> reduce_factor_,
            destination,
            perturbation = perturbation
        )

    else:

        # Generate the standard fire texture without the border variant.
        fire_surface24_c(
            reduced_width,
            reduced_height,
            <float>1.0 / factor_,
            palette_,
            fire_,
            fire_intensity_,
            low_ >> reduce_factor_,
            high_ >> reduce_factor_,
            destination,
            perturbation=perturbation
        )

    # Apply brightness adjustment only when explicitly enabled.
    if brightness_:

        # Validate the brightness adjustment intensity.
        # Negative values decrease brightness; positive values increase it.
        if (
            brightness_intensity_ < -1.0
            or brightness_intensity_ > 1.0
        ):
            raise ValueError(
                "brightness_intensity_ must be in range [-1.0, 1.0], "
                "got %s" % brightness_intensity_
            )

        # Apply the brightness adjustment directly to the RGB array.
        # shift_ controls brightness adjustment; bpf_threshold_ is fixed
        # at 16 for this shader call.
        brightness_bpf_c(
            rgb_array_=destination,
            shift_=brightness_intensity_,
            bpf_threshold_=16
        )

    # Apply the blur shader to the generated RGB array when requested.
    if blur_:
        blur3d_c(destination)

    dest = numpy.asarray(destination, copy=False)
    # Optionally transpose the image orientation.
    # The array's width and height axes are swapped, and the associated
    # Pygame surface is rotated to match the transposed pixel data.
    if transpose_:

        # Swap the first two array dimensions while retaining the RGB axis.
        dest = dest.transpose(1, 0, 2)

        # Rotate the reduced-resolution surface to match the new orientation.
        fire_surface_smallest = rotate(fire_surface_smallest, 90)

    # Copy the RGB array into the Pygame surface.
    # numpy.asarray(..., copy=False) requests an array representation without
    # copying data when possible. Whether a copy is necessary depends on
    # the input array's layout and the installed NumPy version.
    array_to_surface(
        fire_surface_smallest,
        dest
    )

    # Apply the bloom effect only when enabled.
    if bloom_:

        # bpf_threshold_ is declared as unsigned char, so its representable
        # range is already [0, 255].
        if bpf_threshold_ < 0 or bpf_threshold_ > 255:
            raise ValueError(
                "bpf_threshold_ must be in range [0, 255], "
                "got %s" % bpf_threshold_
            )

        try:

            # Apply the fast bloom shader to the generated fire surface.
            # threshold_ selects the brightness threshold used by the shader.
            # smooth_=1 selects the configured smoothing level.
            # saturation_=True enables the shader's saturation adjustment.
            shader_bloom_fast1(
                surface_=fire_surface_smallest,
                threshold_=bpf_threshold_,
                smooth_=1,
                saturation_=True
            )

        except ValueError:

            # Replace the shader's ValueError with a more descriptive
            # message containing the surface dimensions.
            raise ValueError(
                "The surface is too small and cannot be bloomed with "
                "shader_bloom_fast1.\n"
                f"Surface size: w={fire_surface_smallest.get_width()}, "
                f"h={fire_surface_smallest.get_height()}.\n"
                "Increase the size of the image."
            )

    # Scale the processed fire surface back to the original dimensions.
    # Smooth scaling interpolates pixels to reduce visible pixelation.
    # Ordinary scaling is used when smooth_ is disabled.
    if smooth_:
        return smoothscale(
            fire_surface_smallest,
            (width_, height_)
        )

    return scale(
        fire_surface_smallest,
        (width_, height_)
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
cpdef inline cloud_effect(
    const Py_ssize_t width_,
    const Py_ssize_t height_,
    const float factor_,
    unsigned int [::1] palette_,
    float [:, ::1] cloud_,

    # Optional parameters
    unsigned char reduce_factor_=2,
    unsigned short int cloud_intensity_=16,
    bint smooth_=True,
    bint bloom_=False,
    bint fast_bloom_=True,
    unsigned char bpf_threshold_=128,
    ssize_t low_=0,
    ssize_t high_=0,
    bint brightness_=False,
    float brightness_intensity_=0.0,
    object surface_=None,
    bint transpose_=False,
    bint blur_=True
):
    """
    Generate a procedural cloud or smoke effect and return it as a Pygame surface.

    The effect is generated from a floating-point cloud intensity array and a color
    palette. Optional resolution reduction and post-processing control the rendering
    performance and final appearance.

    Parameters
    ----------
    width_ : Py_ssize_t
        Width of the output cloud texture in pixels. Must be greater than zero.

    height_ : Py_ssize_t
        Height of the output cloud texture in pixels. Must be greater than zero.

    factor_ : float
        Scaling factor used by the cloud generation algorithm. Must be greater
        than zero. Its value influences the distribution and vertical propagation
        of cloud intensities.

    palette_ : unsigned int memoryview
        One-dimensional color palette containing packed RGB color values.
        The palette must contain at least one element.

    cloud_ : float memoryview
        Two-dimensional floating-point array containing the cloud intensity data.
        Its dimensions must be sufficient for the intermediate texture dimensions
        selected by `reduce_factor_`. The expected intensity range depends on the
        cloud generation algorithm.

    reduce_factor_ : unsigned char, optional
        Controls the resolution used to generate the intermediate cloud texture.
        Values 0, 1, and 2 reduce the dimensions by factors of 1, 2, and 4,
        respectively. Values 3 and 4 use fixed intermediate widths of 150 and
        100 pixels, respectively, with the height calculated to preserve the
        output aspect ratio. Default is 2.

    cloud_intensity_ : unsigned short int, optional
        Controls the initial intensity used when generating the cloud texture.
        Default is 16.

    smooth_ : bool, optional
        If True, uses smooth scaling when resizing the intermediate texture to
        the requested output dimensions. If False, uses regular scaling for a
        more pixelated appearance. Default is True.

    bloom_ : bool, optional
        If True, applies a bloom effect to emphasize bright areas of the cloud
        texture. Default is False.

    fast_bloom_ : bool, optional
        Selects the faster bloom implementation when `bloom_` is enabled.
        Default is True.

    bpf_threshold_ : unsigned char, optional
        Brightness threshold used by the bloom effect. Default is 128.

    low_ : ssize_t, optional
        Lower horizontal boundary of the region used by the cloud generation
        algorithm. Default is 0.

    high_ : ssize_t, optional
        Upper horizontal boundary of the region used by the cloud generation
        algorithm. A value of 0 selects the default region. When a nonzero value
        is supplied, it must be greater than `low_` and must not exceed the
        applicable intermediate texture width. Default is 0.

    brightness_ : bool, optional
        If True, applies a brightness adjustment to the generated RGB texture.
        Default is False.

    brightness_intensity_ : float, optional
        Controls the brightness adjustment when `brightness_` is enabled.
        Expected range is [-1.0, 1.0]. Negative values decrease brightness,
        while positive values increase it. Default is 0.0.

    surface_ : pygame.Surface or None, optional
        Optional surface to reuse for rendering the intermediate texture.
        When provided, it must be a Pygame surface whose dimensions exactly
        match the intermediate texture dimensions. If None, a surface is created
        internally. Default is None.

    transpose_ : bool, optional
        If True, transposes the generated RGB array before creating the
        intermediate surface. This swaps the array's first two dimensions.
        Default is False.

    blur_ : bool, optional
        If True, applies a blur operation to the generated RGB texture before
        creating the final output. Default is True.

    Returns
    -------
    pygame.Surface
        The generated cloud or smoke texture, scaled to `(width_, height_)`
        and ready to be blitted onto a Pygame display.

    Raises
    ------
    TypeError
        If `surface_` is not None and is not a `pygame.Surface`.

    ValueError
        If the dimensions, scaling factor, resolution reduction setting,
        brightness intensity, or other validated arguments are invalid.

    Notes
    -----
    The actual validation behavior depends on the implementation of
    `cloud_effect_c`. Cython integer types such as `unsigned char` and
    `unsigned short int` may constrain or convert argument values before
    the function body receives them.

    This wrapper delegates the cloud generation and post-processing to
    `cloud_effect_c`, forwarding all parameters in the same order.
    """

    # Delegate cloud generation and post-processing to the Cython core.
    return cloud_effect_c(
        width_,
        height_,
        factor_,
        palette_,
        cloud_,
        reduce_factor_,
        cloud_intensity_,
        smooth_,
        bloom_,
        fast_bloom_,
        bpf_threshold_,
        low_,
        high_,
        brightness_,
        brightness_intensity_,
        surface_,
        transpose_,
        blur_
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
cdef inline cloud_surface24_c(
    const Py_ssize_t width,
    const Py_ssize_t height,
    const float factor,
    const unsigned int [::1] palette,
    float [:, ::1] cloud_,
    unsigned char [:, :, ::1] out,
    unsigned short int intensity=0,
    ssize_t low=0,
    ssize_t high=0
):
    """
    Generate a cloud or smoke effect as a 24-bit RGB pixel array.

    This low-level routine generates a procedural cloud effect by
    initializing random smoke values and propagating them through a
    two-dimensional floating-point cloud buffer. The resulting values
    are converted to packed RGB colors using a palette lookup.

    The output buffer is indexed as out[x, y, channel], where channel
    0 is red, channel 1 is green, and channel 2 is blue.

    Parameters
    ----------
    width : int
        Width of the output texture in pixels. Must be greater than zero.

    height : int
        Height of the output texture in pixels. Must be greater than zero.

    factor : float
        Multiplier controlling the propagation and vertical appearance
        of the cloud effect. Values around 3.95 to 4.2 are recommended
        for the intended visual effect.

    palette : unsigned integer buffer
        Contiguous one-dimensional buffer of packed RGB color values.
        The buffer must contain at least one entry.

    cloud_ : two-dimensional float buffer
        Mutable floating-point buffer used to store the evolving cloud
        intensity values. Its logical layout must support the indexing
        performed by this routine.

    out : three-dimensional unsigned byte buffer
        Writable RGB output buffer indexed as (width, height, 3).
        Its dimensions must be sufficient for all indexed pixels.

    intensity : int, optional
        Lower bound for the random initial smoke intensity at the base.
        Default is 0. The random upper bound is 260, exclusive or
        inclusive according to the implementation of randRange.

    low : int, optional
        Starting horizontal coordinate for the initialization region.
        Used when high is nonzero.

    high : int, optional
        Ending horizontal coordinate for the initialization region.
        Used when nonzero. Must be greater than low and no greater
        than width.

    Returns
    -------
    numpy.ndarray
        RGB pixel data with logical shape (width, height, 3).

    Raises
    ------
    ValueError
        If the specified horizontal interval is invalid.

    Notes
    -----
    - This function is optimized for internal use by cloud_effect_c.
    - The cloud buffer is modified in place.
    - The palette maps clamped cloud intensity values to packed RGB.
    - Horizontal neighbor lookups wrap around the texture boundaries.
    - The caller must provide valid buffers with compatible dimensions.
    """

    cdef:
        Py_ssize_t x
        Py_ssize_t y
        float d
        unsigned int ii
        Py_ssize_t c1
        Py_ssize_t c2
        Py_ssize_t p_length = (<object>palette).size
        Py_ssize_t height_1
        unsigned char *p
        Py_ssize_t min_, max_, middle

    # Select the horizontal interval used to initialize the smoke source.
    # When high is zero, choose a random interval around the texture center.
    if high != 0:
        if low >= high:
            raise ValueError("Argument low must be less than high.")

        if high > width:
            raise ValueError(
                "Argument high must be less than or equal to width."
            )

        middle = low + ((high - low) >> 1)
        min_ = randRange(low, middle)
        max_ = randRange(middle + 1, high)

    else:
        middle = width >> 1
        min_ = randRange(0, middle)
        max_ = randRange(middle + 1, width)

    # Cache the last valid vertical index.
    height_1 = height - 1

    with nogil:
        # Initialize a random horizontal source of smoke near the base
        # of the cloud buffer. These values seed the propagation step.
        for x in prange(
            min_,
            max_,
            schedule=SCHEDULE,
            num_threads=THREADS
        ):
            cloud_[
                height_1 - height if height_1 >= height else height_1,
                x - width if x > width else x
            ] = randRange(intensity, 260)

        # Propagate cloud intensity from the lower rows toward the top.
        # Each output value is influenced by three horizontal neighbors
        # and one neighboring row below the current propagation row.
        for y in prange(
            0,
            height - 1,
            schedule=SCHEDULE,
            num_threads=THREADS
        ):
            # Select the next row, wrapping if necessary.
            c1 = (y + 1) - height if (y + 1) > height else (y + 1)

            for x in range(width):
                # Wrap the horizontal index when it exceeds the width.
                c2 = x - width if x > width else x

                # Combine neighboring cloud values and scale their sum.
                # Modulo indexing wraps horizontal and vertical neighbors
                # around the texture boundaries.
                d = (
                    cloud_[c1, (x - 1 + width) % width]
                    + cloud_[c1, c2]
                    + cloud_[c1, (x + 1) % width]
                    + cloud_[(y + 2) % height, c2]
                ) * factor

                # Add a small random perturbation to introduce variation.
                d = d - <float>(rand() * 0.0001)

                # Clamp the cloud intensity to the supported range.
                if d < 0.0:
                    d = 0.0

                if d > 512.0:
                    d = <float>512.0

                # Store the propagated intensity in the cloud buffer.
                cloud_[y % height, x % width] = d

                # Convert the intensity into a palette index and retrieve
                # its packed RGB color.
                ii = palette[<unsigned int>d % p_length]

                # Write the packed color to the three output channels.
                p = &out[x, y, 0]
                p[0] = (ii >> 16) & 255
                p[1] = (ii >> 8) & 255
                p[2] = ii & 255

    # Return the RGB data as a NumPy array, retaining the requested rows.
    return asarray(out[:, 0:height, :])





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
cdef inline cloud_effect_c(
    const Py_ssize_t width_,
    const Py_ssize_t height_,
    const float factor_,
    const unsigned int [::1] palette_,
    float [:, ::1] cloud_,

    # Optional parameters controlling resolution and post-processing.
    unsigned char reduce_factor_=2,
    unsigned short int cloud_intensity_=16,
    bint smooth_=True,
    bint bloom_=False,
    bint fast_bloom_=True,
    unsigned char bpf_threshold_=128,
    ssize_t low_=0,
    ssize_t high_=0,
    bint brightness_=False,
    float brightness_intensity_=0.0,
    object surface_=None,
    bint transpose_=False,
    bint blur_=True
):
    """
    Generate a cloud or smoke effect for a game display.

    Creates a procedural cloud or smoke texture from a floating-point
    cloud array and a packed RGB color palette. The generated texture
    can optionally be blurred, adjusted for brightness, processed with
    bloom, transposed, and scaled to the requested output dimensions.

    The intermediate texture resolution is controlled by
    ``reduce_factor_``. Lower resolutions generally reduce processing
    costs, while smooth scaling can improve the final appearance.

    Parameters
    ----------
    width_ : int
        Width of the output texture in pixels. Must be greater than zero.

    height_ : int
        Height of the output texture in pixels. Must be greater than zero.

    factor_ : float
        Positive scaling factor passed to the cloud-generation routine.
        Its effect on the cloud's vertical appearance depends on the
        implementation of ``cloud_surface24_c``. A value around 3.95
        is recommended for the intended effect.

    palette_ : unsigned integer buffer
        Contiguous one-dimensional buffer containing packed RGB colors
        used to map cloud intensity values to colors.

    cloud_ : two-dimensional float buffer
        Floating-point cloud data, interpreted by the generation routine.
        Its dimensions must be large enough for the selected intermediate
        texture resolution. The expected logical shape is (height, width)
        if the buffer is indexed in row-major order.

    reduce_factor_ : int, optional
        Controls the intermediate texture resolution. Valid values are
        0, 1, 2, 3, and 4.

        - 0: use the original dimensions.
        - 1: reduce each dimension by approximately two.
        - 2: reduce each dimension by approximately four.
        - 3: use a fixed intermediate width of 150 pixels.
        - 4: use a fixed intermediate width of 100 pixels.

        For values 3 and 4, the intermediate height is calculated from
        the original aspect ratio.

    cloud_intensity_ : int, optional
        Intensity parameter passed to the cloud-generation routine.
        Default is 16. The intended range is [0, 32], provided this
        restriction is enforced by the caller.

    smooth_ : bool, optional
        If True, use smooth scaling for the final output. Otherwise,
        use regular scaling.

    bloom_ : bool, optional
        If True, apply the bloom effect to the generated intermediate
        surface.

    fast_bloom_ : bool, optional
        Select the faster bloom implementation when True.

    bpf_threshold_ : int, optional
        Brightness threshold passed to the bloom routine. Its Cython
        type, unsigned char, represents values from 0 through 255.

    low_ : int, optional
        Starting horizontal coordinate for the cloud-generation routine.
        Default is zero.

    high_ : int, optional
        Ending horizontal coordinate for the cloud-generation routine.
        Default is zero. Its interpretation depends on
        ``cloud_surface24_c``.

    brightness_ : bool, optional
        If True, apply brightness adjustment to the generated RGB array.

    brightness_intensity_ : float, optional
        Brightness adjustment in the range [-1.0, 1.0]. Negative values
        decrease brightness, while positive values increase it.

    surface_ : pygame.Surface or None, optional
        Optional reusable surface for the intermediate texture. When
        supplied, its dimensions must match the intermediate texture.
        If None, a new surface is created.

    transpose_ : bool, optional
        If True, transpose the generated RGB array before creating the
        intermediate surface.

    blur_ : bool, optional
        If True, apply the 3D array blur routine to the generated RGB data.

    Returns
    -------
    pygame.Surface
        The cloud effect scaled to (width_, height_).

    Raises
    ------
    ValueError
        If the reduction factor, dimensions, scaling factor, cloud array
        dimensions, or brightness intensity is invalid.

    TypeError
        If ``surface_`` is neither None nor a pygame.Surface.

    Notes
    -----
    - This is an optimized internal Cython routine.
    - The display must be initialized before creating a converted surface
      when ``surface_`` is None.
    - The cloud buffer and palette must satisfy the memory layout expected
      by the underlying Cython routines.
    - The caller is responsible for ensuring that low_ and high_ have
      meaningful values for the selected reduction mode.
    """

    # Validate the requested reduction mode before calculating dimensions.
    if reduce_factor_ not in (0, 1, 2, 3, 4):
        raise ValueError(
            "Argument reduce_factor_ must be one of (0, 1, 2, 3, 4), "
            "got %s." % reduce_factor_
        )

    # Prevent division by zero and invalid cloud scaling.
    if factor_ <= 0:
        raise ValueError(
            "Argument factor_ must be greater than 0, got %s." % factor_
        )

    # Validate the requested output dimensions.
    if width_ <= 0 or height_ <= 0:
        raise ValueError(
            "Arguments width_ and height_ must both be greater than 0. "
            "Got width_=%s, height_=%s." % (width_, height_)
        )

    cdef:
        Py_ssize_t w4, h4
        rgb_color_int color

    # Calculate the intermediate texture dimensions.
    # Modes 0, 1, and 2 use power-of-two reduction.
    if reduce_factor_ in (0, 1, 2):
        w4 = width_ >> reduce_factor_
        h4 = height_ >> reduce_factor_

    # Modes 3 and 4 use fixed widths and preserve the aspect ratio.
    # Scale horizontal coordinates to match the intermediate width.
    elif reduce_factor_ == 3:
        w4 = 150
        h4 = <int>(150 * height_ / width_)
        low_ = <Py_ssize_t>(low_ * 150 / width_)
        high_ = <Py_ssize_t>(high_ * 150 / width_)

        # Coordinates are already scaled for the fixed-width texture.
        reduce_factor_ = 0

    elif reduce_factor_ == 4:
        w4 = 100
        h4 = <int>(100 * height_ / width_)
        low_ = <Py_ssize_t>(low_ * 100 / width_)
        high_ = <Py_ssize_t>(high_ * 100 / width_)

        # Prevent the generation routine from reducing coordinates again.
        reduce_factor_ = 0

    # Small dimensions or extreme aspect ratios can produce zero-sized
    # intermediate textures, even when the original dimensions are valid.
    if w4 <= 0 or h4 <= 0:
        raise ValueError(
            "Intermediate texture dimensions must be greater than 0. "
            "Got width=%s, height=%s." % (w4, h4)
        )

    # Read the cloud buffer dimensions. The expected logical layout is
    # (height, width), matching the validation below.
    cdef unsigned int f_height, f_width

    f_height, f_width = (<object> cloud_).shape[:2]

    # Both dimensions must be large enough for the intermediate texture.
    if f_width < w4 or f_height < h4:
        raise ValueError(
            "Cloud array dimensions are too small for the texture. "
            "Expected at least (height=%s, width=%s), got "
            "(height=%s, width=%s)."
            % (h4, w4, f_height, f_width)
        )

    # Reuse the supplied surface when possible; otherwise create a new one.
    if surface_ is None:
        cloud_surface_smallest = pygame.Surface((w4, h4)).convert()

    else:
        # Reject objects that cannot be used as a Pygame surface.
        if not isinstance(surface_, pygame.Surface):
            raise TypeError(
                "Argument surface_ must be a pygame.Surface or None, "
                "got %s." % type(surface_).__name__
            )

        # A reusable surface must exactly match the intermediate dimensions.
        if surface_.get_width() != w4 or surface_.get_height() != h4:
            raise ValueError(
                "Argument surface_ has incorrect dimensions. "
                "Expected (width=%s, height=%s), got "
                "(width=%s, height=%s). "
                "Pass surface_=None to create a correctly sized surface."
                % (
                    w4,
                    h4,
                    surface_.get_width(),
                    surface_.get_height()
                )
            )

        cloud_surface_smallest = surface_

    # Allocate the temporary RGB buffer used by the cloud-generation routine.
    # Confirm that these dimensions match the memory layout expected by
    # cloud_surface24_c before changing them.
    cdef unsigned char [:, :, ::1] tmp_array = empty(
        (w4, h4, 3),
        dtype=uint8,
        order='C'
    )

    # Generate the cloud RGB array from the cloud data and color palette.
    # The reciprocal factor controls the scale passed to the generation code.
    rgb_array_ = cloud_surface24_c(
        w4,
        h4,
        <float>1.0 / factor_,
        palette_,
        cloud_,
        tmp_array,
        cloud_intensity_,
        low_ >> reduce_factor_,
        high_ >> reduce_factor_,
    )

    # Optionally adjust brightness using a neutral RGB exclusion color.
    if brightness_:
        if not -1.0 <= brightness_intensity_ <= 1.0:
            raise ValueError(
                "Argument brightness_intensity_ must be in range "
                "[-1.0, 1.0], got %s." % brightness_intensity_
            )

        # Black is used as the exclusion color for the brightness operation.
        color.r = 0
        color.g = 0
        color.b = 0

        brightness_exclude_c(
            rgb_array_,
            shift=brightness_intensity_,
            color=color
        )

    # Optionally blur the generated RGB array to soften the cloud appearance.
    if blur_:
        blur3d_c(rgb_array_)

    # Convert the generated array into a surface. When transpose_ is enabled,
    # swap the first two axes before creating the surface.
    if transpose_:
        rgb_array_ = rgb_array_.transpose(1, 0, 2)
        cloud_surface_smallest = make_surface(rgb_array_)

    else:
        array_to_surface(
            cloud_surface_smallest,
            rgb_array_
        )

    # Optionally apply bloom to bright regions of the intermediate surface.
    if bloom_:
        bloom_c(
            cloud_surface_smallest,
            bpf_threshold_,
            fast_=fast_bloom_
        )

    # Scale the intermediate surface to the requested output dimensions.
    # Smooth scaling reduces visible pixelation; regular scaling is faster.
    if smooth_:
        cloud_effect = smoothscale(
            cloud_surface_smallest,
            (width_, height_)
        )
    else:
        cloud_effect = scale(
            cloud_surface_smallest,
            (width_, height_)
        )

    return cloud_effect