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

import numpy
from pygame._sdl2.video import Image, Texture

try:
    cimport cython
    from cython.parallel cimport prange
    from cpython cimport PyObject_CallFunctionObjArgs, PyObject, \
        PyList_SetSlice, PyObject_HasAttr, PyObject_IsInstance, \
        PyObject_CallMethod, PyObject_CallObject
    from cpython.dict cimport PyDict_DelItem, PyDict_Clear, PyDict_GetItem, PyDict_SetItem, \
        PyDict_Values, PyDict_Keys, PyDict_Items
    from cpython.list cimport PyList_Append, PyList_GetItem, PyList_Size
    from cpython.object cimport PyObject_SetAttr
except ImportError:
    raise ImportError("\n<cython> library is missing on your system."
        "\nTry: \n   C:\\pip install cython on a window command prompt.")

from numpy import empty, uint8, asarray, ascontiguousarray

cdef extern from 'Include/Shaderlib.c':
    float randRangeFloat(const float lower, const float upper)nogil;
    int randRange(const int lower, const int upper)nogil;

from libc.stdio cimport printf

cdef const float M_PI = <float>3.14159265358979323846

import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"
try:
    import pygame
    from pygame import freetype, Color, BLEND_RGB_ADD, RLEACCEL, Surface, Rect
    from pygame import freetype
    from pygame.freetype import STYLE_STRONG
    from pygame.transform import rotate, smoothscale
    from pygame.surfarray import pixels3d, pixels_alpha
    from pygame.image import frombuffer
    from pygame.math import Vector2
    from pygame.sprite import Group

except ImportError:
    print("\n<Pygame> library is missing on your system."
          "\nTry: \n   C:\\pip install pygame on a window command prompt.")
    raise SystemExit

from pygame import sprite
from libc.math cimport sinf, cosf
from libc.string cimport memcpy, memset

from PygameShader.config import OPENMP, THREAD_NUMBER
from PygameShader.PygameTools import compose_rgba

cdef int THREADS = 1

if OPENMP:
     THREADS = THREAD_NUMBER

DEF SCHEDULE = 'static'

# -------------------------------------- INTERFACE -------------------------------------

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
cdef inline bint is_sprite_mostly_transparent_c(
    const unsigned char[:, :, ::1] src_array,
    const unsigned char percentage
) nogil:

    cdef:
        Py_ssize_t height = src_array.shape[0]
        Py_ssize_t width = src_array.shape[1]
        Py_ssize_t i, j
        Py_ssize_t transparent_count = 0
        Py_ssize_t total_pixels = height * width

    if total_pixels == 0:
        return False

    for i in prange(
        height,
        schedule=SCHEDULE,
        num_threads=THREADS):
        for j in range(width):
            if src_array[i, j, 3] == 0:
                transparent_count += 1
    return (
        transparent_count * 100 >= total_pixels * percentage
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
cpdef unsigned char [:, :, ::1] get_sprite(
    const unsigned char [:, :, ::1] src_array,
    const unsigned int start_x,
    const unsigned int start_y,
    unsigned char [:, :, ::1] dst_array,
    const unsigned char bytesize
):
    """
    Extract an RGB or RGBA block from a source image into a Pygame-
    compatible destination buffer.

    The source array uses the `[width, height, channels]` indexing
    convention. Depending on ``bytesize``, it must contain either
    3 bytes per pixel (RGB) or 4 bytes per pixel (RGBA).

    The destination array intentionally uses the shape
    `(height, width, channels)`, corresponding to the `(1, 0, 2)`
    permutation of the first two source dimensions. This layout is
    required by the subsequent use of the destination buffer with
    ``pygame.frombuffer()`` to create a Pygame surface or sprite without
    requiring an additional transpose or copy.

    The destination layout is therefore intentional and must not be
    changed to `(width, height, channels)`.

    Only the image data represented by ``bytesize`` is copied. When
    ``bytesize`` is 3, the operation extracts RGB data. When ``bytesize``
    is 4, RGBA data is extracted and the alpha channel is preserved.

    Parameters
    ----------
    src_array : const unsigned char[:, :, ::1]
        C-contiguous source image with shape
        `(width, height, channels)`, where ``channels`` corresponds to
        the specified ``bytesize`` value.

    start_x : unsigned int
        X-coordinate of the source block origin.

    start_y : unsigned int
        Y-coordinate of the source block origin.

    dst_array : unsigned char[:, :, ::1]
        Destination buffer with shape `(height, width, channels)`.
        Its first two axes intentionally use the `(1, 0)` permutation
        of ``src_array`` so that the resulting buffer can be passed
        directly to ``pygame.frombuffer()``.

    bytesize : unsigned char, optional
        Number of bytes per pixel. Supported values are:

            3
                24-bit RGB.

            4
                32-bit RGBA.

        Defaults to 3 (RGB).

    Returns
    -------
    unsigned char[:, :, ::1]
        The destination buffer containing the extracted image block in
        the layout required for direct use with Pygame.

    Raises
    ------
    ValueError
        If ``bytesize`` is not 3 or 4, if either array does not contain
        the expected number of channels, if ``src_array`` is not
        C-contiguous, or if the starting coordinates are outside the
        corresponding arrays.
    """

    cdef:
        Py_ssize_t src_w, src_h
        Py_ssize_t dst_w, dst_h
        Py_ssize_t src_stride_x, src_stride_y
        unsigned char src_bytesize, dst_bytesize

    # Only 24-bit RGB and 32-bit RGBA pixel formats are supported.
    if bytesize not in (3, 4):
        raise ValueError(
            f"Unsupported pixel format: expected 3 (RGB) or 4 (RGBA) "
            f"bytes per pixel, got {bytesize}."
        )

    # Retrieve the source dimensions and number of bytes per pixel.
    src_w, src_h, src_bytesize = src_array.shape[:3]

    # The destination intentionally reverses the first two dimensions.
    #
    # Source:
    #     (width, height, channels)
    #
    # Destination:
    #     (height, width, channels)
    #
    # This `(1, 0, 2)` axis permutation produces the memory layout
    # required for the destination buffer to be used directly by
    # pygame.frombuffer() when creating the sprite surface.
    dst_h, dst_w, dst_bytesize = dst_array.shape[:3]

    # Retrieve the source strides for the C-contiguity check.
    src_stride_x = src_array.strides[0]
    src_stride_y = src_array.strides[1]

    # Verify that the source contains the expected number of bytes per pixel.
    if src_bytesize != bytesize:
        raise ValueError(
            f"Argument `src_array` must have a bytesize of {bytesize}, "
            f"got {src_bytesize}."
        )

    # Verify that the destination contains the expected number of bytes
    # per pixel.
    if dst_bytesize != bytesize:
        raise ValueError(
            f"Argument `dst_array` must have a bytesize of {bytesize}, "
            f"got {dst_bytesize}."
        )

    # Require the source to use a standard C-contiguous layout.
    #
    # For `(width, height, channels)`, the expected byte strides are:
    #
    #     (height * bytesize, bytesize, 1)
    #
    # The `::1` declaration already guarantees unit stride for the
    # channel dimension.
    if src_stride_y != bytesize or src_stride_x != src_h * bytesize:
        raise ValueError(
            f"Argument `src_array` must be C-contiguous. "
            f"Expected strides ({src_h * bytesize}, {bytesize}, 1), "
            f"got ({src_stride_x}, {src_stride_y}, "
            f"{src_array.strides[2]})."
        )

    # Verify that the source X-coordinate is inside the source array.
    if start_x >= src_w:
        raise ValueError(
            f"Argument `start_x` is outside `src_array`: "
            f"{start_x} >= {src_w}."
        )

    # Verify that the source Y-coordinate is inside the source array.
    if start_y >= src_h:
        raise ValueError(
            f"Argument `start_y` is outside `src_array`: "
            f"{start_y} >= {src_h}."
        )

    # Verify that the corresponding X-coordinate is inside the destination.
    if start_x >= dst_w:
        raise ValueError(
            f"Argument `start_x` is outside `dst_array`: "
            f"{start_x} >= {dst_w}."
        )

    # Verify that the corresponding Y-coordinate is inside the destination.
    if start_y >= dst_h:
        raise ValueError(
            f"Argument `start_y` is outside `dst_array`: "
            f"{start_y} >= {dst_h}."
        )

    # Copy the image block using the optimized C-level implementation.
    get_sprite_c(
        src_array,
        start_x,
        start_y,
        dst_w,
        dst_h,
        dst_array,
        bytesize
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
cdef inline void get_sprite_c(
    const unsigned char [:, :, ::1] src_array,
    const unsigned int start_x,
    const unsigned int start_y,
    const unsigned int block_width,
    const unsigned int block_height,
    unsigned char [:, :, ::1] block,
    const unsigned char bytesize
) nogil:
    """
    Copy a rectangular pixel block from ``src_array`` into ``block``.

    The source array uses Pygame's ``[width, height, channels]``
    indexing convention. The destination array intentionally uses
    ``[height, width, channels]`` indexing so that its C-contiguous
    memory layout can be passed directly to ``pygame.image.frombuffer()``
    without an additional transpose or copy.

    The source block begins at ``(start_x, start_y)`` and has the
    dimensions ``(block_width, block_height)``. The number of bytes
    copied for each pixel is controlled by ``bytesize``.

    For a 24-bit surface, ``bytesize`` is 3 and the three RGB bytes
    are copied. For a 32-bit surface, ``bytesize`` is 4 and all four
    pixel bytes are copied.

    ``memcpy`` is used to copy the complete pixel rather than assigning
    each channel individually.

    The X dimension is parallelized with ``prange``. Each iteration
    processes one complete source column and writes to a distinct
    destination column, so parallel iterations do not overlap.

    Parameters
    ----------
    src_array : const unsigned char[:, :, ::1]
        Source pixel array using ``[width, height, channels]`` indexing.

    start_x : unsigned int
        X-coordinate of the top-left corner of the source block.

    start_y : unsigned int
        Y-coordinate of the top-left corner of the source block.

    block_width : unsigned int
        Width of the pixel block to copy.

    block_height : unsigned int
        Height of the pixel block to copy.

    block : unsigned char[:, :, ::1]
        Destination array using ``[height, width, channels]`` indexing.

    bytesize : unsigned char
        Number of bytes to copy for each pixel. Expected values are
        3 for RGB data or 4 for RGBA/BGRA data.

    Notes
    -----
    The first two dimensions are intentionally exchanged between the
    source and destination:

    ``src_array[x + start_x, y + start_y, channel]``

    becomes

    ``block[y, x, channel]``.

    No pixel-format conversion is performed. The bytes are copied
    exactly as they appear in the source buffer.
    """

    cdef:
        Py_ssize_t x, y

    for x in prange(
        block_width,
        schedule=SCHEDULE,
        num_threads=THREADS
    ):
        for y in range(block_height):

            # Copy the complete pixel for the current source position.
            # The destination intentionally swaps the X/Y dimensions.
            memcpy(
                &block[y, x, 0],
                &src_array[x + start_x, y + start_y, 0],
                bytesize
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
cpdef tuple burst_surface(
    object surface_,
    tuple block_size_,
    bint force_convert = False,
    bint has_alpha = False,
    bint verbose = False
):
    """
    Decompose a Pygame surface into equally sized rectangular blocks.

    The source surface is divided into complete rectangular blocks using
    ``block_size_``. The source dimensions must be exactly divisible by
    the requested block width and height.

    The source surface must use either a 24-bit or 32-bit pixel format.
    By default, the pixel data is processed as RGB. When ``has_alpha``
    is enabled, the source must use a 32-bit pixel format with the
    ``pygame.SRCALPHA`` flag enabled, allowing the per-pixel alpha
    information to be preserved.

    RGB pixels are obtained from Pygame's ``get_view('3')`` interface.
    Alpha-enabled pixels are constructed from the RGB and alpha views
    using ``compose_rgba()`` so that all four channels are preserved.

    The source pixel data follows Pygame's
    ``[width, height, channels]`` memory layout. Each extracted block is
    stored in a C-contiguous array using the
    ``[height, width, channels]`` layout.

    This intentional permutation of the first two dimensions provides
    the memory arrangement required by ``pygame.image.frombuffer()``
    without requiring an additional transpose or copy.

    Blocks are extracted in row-major traversal order: the Y coordinate
    is traversed by the outer loop and the X coordinate by the inner
    loop. Consequently, the returned list is ordered from top to bottom,
    with each row traversed from left to right.

    If ``force_convert`` is enabled, each generated surface is converted
    to the current Pygame display format. RGB surfaces use ``convert()``
    while alpha-enabled surfaces use ``convert_alpha()``.

    :param surface_:
        pygame.Surface; Source surface to decompose. The surface must
        use a supported 24-bit or 32-bit pixel format.

    :param block_size_:
        tuple; Block dimensions specified as ``(width, height)``.
        Both dimensions must be greater than zero, must not exceed the
        corresponding source dimensions, and must exactly divide the
        source dimensions.

    :param force_convert:
        bint, optional; If True, convert each generated surface to the
        current display pixel format. RGB surfaces use ``convert()``
        while alpha-enabled surfaces use ``convert_alpha()``.
        Conversion can provide faster rendering. Defaults to False.

    :param has_alpha:
        bint, optional; If True, require the source surface to use a
        32-bit pixel format with ``pygame.SRCALPHA`` enabled. The
        per-pixel alpha information is preserved in the extracted
        surfaces. Defaults to False.

    :param verbose:
        bint, optional; If True, display diagnostic information about
        the source surface, pixel format, dimensions, pixel count,
        block size, and number of generated blocks. Defaults to False.

    :return:
        list; List of Pygame surfaces containing the extracted blocks.
        The returned surfaces use RGB or RGBA pixel data according to
        the final source bytesize and selected alpha-processing mode.

    :raises TypeError:
        If ``surface_`` is not a ``pygame.Surface`` or ``block_size_``
        is not a two-element tuple.

    :raises ValueError:
        If the source surface uses an unsupported pixel format, an
        alpha-enabled operation does not use a 32-bit surface with
        ``pygame.SRCALPHA``, a block dimension is zero or exceeds the
        corresponding source dimension, the source dimensions are not
        exactly divisible by the block dimensions, the Pygame display
        is not initialized when conversion is requested, or the source
        pixels cannot be exposed as a contiguous array.

    :notes:
        The source array uses the Pygame
        ``[width, height, channels]`` memory layout, while each
        destination block uses ``[height, width, channels]``.

        This intentional axis permutation produces the C-contiguous
        memory layout required by ``pygame.image.frombuffer()``.

        The returned list follows the nested extraction loops: Y
        coordinates are processed from top to bottom and X coordinates
        from left to right.

        When a 32-bit surface does not have ``pygame.SRCALPHA`` enabled,
        its fourth byte is not treated as a valid alpha channel and the
        surface is converted to 24-bit RGB.

        When a valid ``SRCALPHA`` surface is supplied with
        ``has_alpha=False``, it is converted to 24-bit RGB and its
        alpha channel is discarded.
    """

    # Validate the Pygame display before allowing display-format
    # conversion. `convert()` and `convert_alpha()` require an
    # initialized display surface to determine the target format.
    if force_convert:

        if not pygame.display.get_init():
            raise ValueError(
                "\nCannot use `force_convert=True`: the Pygame display "
                "module is not initialized. "
                "\nInitialize the display before converting surfaces, "
                "for example with `pygame.display.set_mode()`."
            )

        if pygame.display.get_surface() is None:
            raise ValueError(
                "\nCannot use `force_convert=True`: no Pygame display "
                "surface is currently available. "
                "\nCreate a display surface before converting surfaces, "
                "for example with `pygame.display.set_mode()`."
            )

    cdef Py_ssize_t w, h

    # Ensure that the input object is a Pygame surface.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            f"Argument `surface_` must be a pygame.Surface, "
            f"got {type(surface_)}."
        )

    cdef unsigned char bytesize

    # Retrieve the number of bytes used to represent each source pixel.
    bytesize = surface_.get_bytesize()

    # Only 24-bit and 32-bit pixel formats are supported.
    if bytesize not in (3, 4):
        raise ValueError(
            f"\nAttribute `bytesize` must be 3 or 4 bytes "
            f"(24-bit or 32-bit), got {bytesize}."
        )

    # Alpha-aware processing requires four bytes per pixel because the
    # RGB channels must be accompanied by a per-pixel alpha channel.
    if has_alpha and bytesize == 3:
        raise ValueError(
            f"\nInvalid surface format: surfaces with an alpha channel "
            f"must use a 32-bit pixel format. "
            f"Got bytesize={bytesize} "
            f"({bytesize * 8}-bit)."
        )

    # Alpha-aware processing requires the Pygame SRCALPHA flag.
    if has_alpha:

        if not (surface_.get_flags() & pygame.SRCALPHA):
            raise ValueError(
                f"\nInvalid surface flags: surfaces with an alpha channel "
                f"must have the pygame.SRCALPHA flag set. "
                f"Got flags={surface_.get_flags()}."
            )

    else:

        # Inform the caller when the source contains a per-pixel alpha
        # channel that will not be preserved because `has_alpha=False`.
        if surface_.get_flags() & pygame.SRCALPHA:

            if verbose:
                print(
                    "\nWorth noting: the surface contains a per-pixel alpha channel. "
                    "\nSet `has_alpha=True` to enable alpha-aware processing and preserve "
                    "\nthe full transparency information of the 32-bit image."
                    "\nA JPG image converted with `convert_alpha()` may also have a "
                    "\n32-bit pixel format and `SRCALPHA` enabled, but it does not contain "
                    "\na valid alpha layer and is therefore not suitable for alpha processing. "
                    "\nOnly a PNG image with a valid alpha channel, converted with "
                    "\n`convert_alpha()`, can be successfully processed with "
                    "\n`has_alpha=True`."
                )

    # Handle 32-bit surfaces according to their SRCALPHA state and
    # the requested alpha-processing mode.
    if bytesize == 4:

        # A 32-bit surface without SRCALPHA does not provide a validated
        # per-pixel alpha channel. Convert it to 24-bit RGB and discard
        # the unused fourth byte.
        if not (surface_.get_flags() & pygame.SRCALPHA):

            surface_ = surface_.convert(24)

            if verbose:
                print(
                    "\nThe surface uses a 32-bit pixel format but does not have "
                    "\nthe per-pixel alpha flag (SRCALPHA) enabled. "
                    "\nTherefore, its fourth byte cannot be treated as a valid "
                    "\nalpha channel. The image is consequently downgraded to "
                    "\na 24-bit RGB format, discarding the unvalidated alpha byte."
                )

        # A valid SRCALPHA surface is converted to RGB when alpha
        # processing has not explicitly been requested.
        elif not has_alpha:

            surface_ = surface_.convert(24)

            if verbose:
                print(
                    "\nThe surface contains a valid per-pixel alpha channel, "
                    "\nbut `has_alpha=False` was specified. "
                    "\nThe image is consequently downgraded to a 24-bit RGB "
                    "\nformat and its alpha channel is discarded. "
                    "\nSet `has_alpha=True` to preserve and process the "
                    "\nper-pixel alpha information."
                )

    # Re-read the pixel size because the surface may have been converted
    # from 32-bit to 24-bit RGB above.
    bytesize = surface_.get_bytesize()

    # Retrieve the final surface dimensions after any format conversion.
    w, h = surface_.get_size()

    # Validate the block-size argument before unpacking its dimensions.
    if not isinstance(block_size_, tuple) or len(block_size_) != 2:
        raise TypeError(
            f"Argument `block_size_` must be a tuple `(width, height)`, "
            f"got {block_size_}."
        )

    cdef:
        unsigned int block_width
        unsigned int block_height

    # Extract the requested block dimensions.
    block_width, block_height = block_size_

    # Ensure the block width is positive and does not exceed the
    # corresponding source dimension.
    if block_width <= 0 or block_width > w:
        raise ValueError(
            f"Argument `block_width` must be between 1 and {w}, "
            f"got {block_width}."
        )

    # Ensure the block height is positive and does not exceed the
    # corresponding source dimension.
    if block_height <= 0 or block_height > h:
        raise ValueError(
            f"Argument `block_height` must be between 1 and {h}, "
            f"got {block_height}."
        )

    # Ensure that the source width can be decomposed into complete
    # blocks without leaving a partial block at the right edge.
    if w % block_width != 0:
        raise ValueError(
            f"Surface width {w} is not divisible by block width "
            f"{block_width}."
        )

    # Ensure that the source height can be decomposed into complete
    # blocks without leaving a partial block at the bottom edge.
    if h % block_height != 0:
        raise ValueError(
            f"Surface height {h} is not divisible by block height "
            f"{block_height}."
        )

    cdef:
        Py_ssize_t x, y
        unsigned char [:, :, ::1] src_array
        unsigned char [:, :, ::1] block_array
        list blocks = []
        object block_surface

    if has_alpha:

        try:
            # Combine the RGB and alpha views into a contiguous
            # [width, height, 4] RGBA array.
            src_array = compose_rgba(
                rgb=pixels3d(surface_),
                alpha=pixels_alpha(surface_),
                transpose=False
            )

        except Exception as e:
            # Report failures while exposing the source pixels as
            # a contiguous RGBA memoryview.
            raise ValueError(
                f"Unable to create a contiguous RGBA pixel array "
                f"from the Pygame surface: {e}"
            ) from e

    else:

        try:
            # Expose the RGB pixels using Pygame's [width, height, 3]
            # memory layout and ensure the source is C-contiguous.
            src_array = numpy.ascontiguousarray(
                surface_.get_view('3')
            )

        except Exception as e:
            # Report failures while exposing the source pixels as
            # a contiguous RGB memoryview.
            raise ValueError(
                f"Unable to create a contiguous RGB pixel array "
                f"from the Pygame surface: {e}"
            ) from e

    # Cache frequently used Python callables to avoid repeated
    # attribute lookup during block generation.
    cdef object pygame_image_frombuffer = pygame.image.frombuffer
    cdef object blocks_append = blocks.append


    # Select the Pygame pixel format corresponding to the final
    # number of bytes per pixel.
    cdef str pixel_format = "RGB" if bytesize == 3 else "RGBA"
    cdef ssize_t sprite_number = (w // block_width) * (h // block_height)

    if verbose:
        print(
            "\n"
            f"Pixel format        : {pixel_format}\n"
            f"Original surface    : ({w}, {h})\n"
            f"Number of pixels    : {w * h}\n"
            f"Force convert       : {force_convert}\n"
            f"Has alpha           : {has_alpha}\n"
            f"Verbose             : {verbose}\n"
            f"Bytesize            : {bytesize}\n"
            f"Surface flags       : {surface_.get_flags()}\n"
            f"SRCALPHA flag       : {pygame.SRCALPHA}\n"
            f"SRCALPHA enabled    : "
            f"{bool(surface_.get_flags() & pygame.SRCALPHA)}\n"
            f"Source array shape  : {(<object> src_array).shape}\n"
            f"Number of sprites   : "
            f"{sprite_number}\n"
            f"Sprite size         : ({block_width}, {block_height})"
        )

    cdef list transparent = [_ for _ in range(sprite_number)]
    sprite_number = 0
    # Traverse the source surface row by row.
    #
    # Y is the outer coordinate and X is the inner coordinate, so
    # blocks are returned from top to bottom, with each row traversed
    # from left to right.
    for y in range(0, h, block_height):

        for x in range(0, w, block_width):

            # Allocate a C-contiguous destination buffer using the
            # [height, width, channels] layout expected by the
            # subsequent pygame.image.frombuffer() call.
            #
            # The first two dimensions are intentionally reversed
            # relative to the source [width, height, channels] layout.
            block_array = empty(
                (
                    block_height,
                    block_width,
                    bytesize
                ),
                dtype=uint8,
                order='C'
            )

            # Copy the selected source block into the destination
            # buffer. The number of copied channels is determined by
            # `bytesize`: three bytes for RGB or four bytes for RGBA.
            get_sprite_c(
                src_array,
                x,
                y,
                block_width,
                block_height,
                block_array,
                bytesize
            )


            # Create a Pygame surface directly from the C-contiguous
            # destination buffer.
            block_surface = pygame_image_frombuffer(
                block_array,
                (
                    block_width,
                    block_height
                ),
                pixel_format
            )

            transparent[sprite_number] = False

            if force_convert:

                # Convert the generated block to the current display
                # format. Preserve per-pixel alpha when requested.
                if has_alpha:
                    block_surface = block_surface.convert_alpha()
                    if is_sprite_mostly_transparent_c(block_array, 50):
                        transparent[sprite_number] = True

                else:
                    block_surface = block_surface.convert()

            # Append the generated block to the result list.
            blocks_append(block_surface)

            sprite_number += 1

    # Return the generated surfaces in the order established by the
    # nested Y/X extraction loops.
    return blocks, transparent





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
cdef inline bint is_power_of_two(
    const unsigned int n
) nogil:
    """
    Check whether an unsigned integer is a power of two.

    A positive integer is a power of two when exactly one bit is set
    in its binary representation. This is tested using the expression
    ``n & (n - 1)``, which clears the lowest set bit.

    :param n:
        unsigned int; The integer to check.

    :return:
        bint; Returns True if `n` is a power of two, otherwise False.

    Examples:
        1  -> True
        2  -> True
        4  -> True
        8  -> True
        3  -> False
        0  -> False
    """
    return n != 0 and (n & (n - 1)) == 0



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
cpdef void burst_effect(
    object image_,
    list vertex_array_,
    const unsigned int block_size_,
    unsigned int x_ = 0,
    unsigned int y_ = 0,
    int max_angle_ = 359,
    bint force_convert = True,
    bint has_alpha = False,
    bint verbose = False
):
    """
    Create an explosion/burst effect from square surface blocks.

    The source ``pygame.Surface`` is divided into equally sized square
    blocks using ``block_size_``. Each block is converted into a sprite,
    positioned at its original location relative to ``(x_, y_)``, and
    assigned a random movement direction and velocity.

    The generated sprites are appended to ``vertex_array_``. Each sprite
    is initialized with its original position and animation state so that
    it can subsequently be used by the burst and rebuild animation.

    :param image_:
        pygame.Surface; Source surface to decompose into square blocks.

    :param vertex_array_:
        list; Destination list receiving the generated sprite objects.
        The list is modified in place.

    :param block_size_:
        unsigned int; Width and height of each square block in pixels.
        The source surface dimensions must be exactly divisible by this
        value. A value of ``1`` creates one sprite per pixel.

    :param x_:
        unsigned int; X-coordinate of the top-left position where the
        source surface is placed.

    :param y_:
        unsigned int; Y-coordinate of the top-left position where the
        source surface is placed.

    :param max_angle_:
        int; Maximum angle in degrees used to determine the random
        movement direction of each block. The value is normalized to
        one complete revolution before the movement vectors are created.
        Defaults to ``359``.

    :param force_convert:
        bint; Force conversion of the source surface when extracting
        the individual blocks. Defaults to ``True``.

    :param has_alpha:
        bint; Preserve the alpha channel when extracting blocks from
        a 32-bit source surface. Defaults to ``False``.

    :param verbose:
        bint; Enable verbose output during surface block extraction.
        Defaults to ``False``.

    :return:
        void; The generated sprites are appended to ``vertex_array_``.

    :raises TypeError:
        If ``image_`` is not a ``pygame.Surface``.

    :raises ValueError:
        If the source surface uses an unsupported pixel format, has
        invalid dimensions, ``block_size_`` is invalid, or the surface
        dimensions are not exactly divisible by ``block_size_``.
    """

    # Decompose the source surface into square blocks, create one
    # sprite for each block, initialize its burst animation state,
    # and append the generated sprites to `vertex_array_`.
    burst_effect_c(
        image_,
        vertex_array_,
        block_size_,
        x_,
        y_,
        max_angle_,
        force_convert,
        has_alpha,
        verbose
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
):
    """
    Create an explosion/burst effect from square surface blocks.

    The source ``pygame.Surface`` is divided into equally sized square
    blocks using ``block_size_``. Each block is converted into a sprite,
    positioned at its original location relative to ``(x_, y_)``, and
    assigned a random movement vector and velocity.

    The generated sprites are appended directly to ``vertex_array_``.
    Each sprite also stores its original position and is initialized for
    the subsequent burst and rebuild animation phases.

    :param image_:
        pygame.Surface; Source surface to decompose into square blocks.

    :param vertex_array_:
        list; Destination list receiving the generated sprite objects.
        The list is modified in place.

    :param block_size_:
        unsigned int; Width and height of each square block in pixels.
        The value must be greater than zero, and the source surface
        dimensions must be exactly divisible by this value.

    :param x_:
        unsigned int; X-coordinate of the top-left position of the
        source surface. This value is added to each generated sprite's
        local X-coordinate.

    :param y_:
        unsigned int; Y-coordinate of the top-left position of the
        source surface. This value is added to each generated sprite's
        local Y-coordinate.

    :param max_angle_:
        int; Maximum angle used when generating the random movement
        direction of each block. The value is normalized to one
        complete revolution before generating the random angle.

    :param force_convert:
        bint; Force conversion of the source surface during block
        extraction.

    :param has_alpha:
        bint; Indicates whether the source surface should preserve
        its alpha channel when generating the blocks.

    :param verbose:
        bint; Enable verbose output during surface block extraction.

    :return:
        void; Each generated sprite is appended to ``vertex_array_``.

    :raises TypeError:
        If ``image_`` is not a ``pygame.Surface``.

    :raises ValueError:
        If the source surface uses an unsupported pixel format, has
        invalid dimensions, ``block_size_`` is zero, or the source
        dimensions are not exactly divisible by ``block_size_``.
    """

    # Ensure that the input object is a pygame.Surface.
    if not isinstance(image_, Surface):
        raise TypeError(
            f"\nAttribute `image_` must be a pygame.Surface, "
            f"got {type(image_)}."
        )

    cdef unsigned char bytesize

    # Get the number of bytes used to represent each source pixel.
    bytesize = image_.get_bytesize()

    # Only 24-bit RGB and 32-bit RGBA surfaces are supported.
    if bytesize not in (3, 4):
        raise ValueError(
            f"\nAttribute `bytesize` must be 24 or 32 bits, "
            f"got {bytesize}."
        )

    cdef Py_ssize_t w, h

    # Retrieve the source surface dimensions.
    w, h = image_.get_size()

    # Reject surfaces with an invalid width.
    if w < 1:
        raise ValueError(
            f"\nImage width must be greater than 0, got {w}."
        )

    # Reject surfaces with an invalid height.
    if h < 1:
        raise ValueError(
            f"\nImage height must be greater than 0, got {h}."
        )

    # A block size of zero would result in an invalid division/modulo
    # operation and cannot be used to decompose the surface.
    if block_size_ <= 0:
        raise ValueError(
            f"\nAttribute `block_size_` must be greater than 0, "
            f"got {block_size_}."
        )

    # The surface dimensions must contain an exact integer number
    # of square blocks. Partial blocks are not supported.
    if (w % block_size_) != 0 or (h % block_size_) != 0:
        raise ValueError(
            f"\nImage dimensions ({w}, {h}) must be exactly divisible "
            f"by block size {block_size_}."
        )

    cdef unsigned int block_x, block_y

    # Calculate the number of blocks along the horizontal and
    # vertical axes.
    block_x = w // block_size_
    block_y = h // block_size_

    # Normalize the maximum angle to one complete revolution.
    max_angle_ %= 360

    cdef list subsurface, transparent

    # Split the source surface into square blocks.
    subsurface, transparent = burst_surface(
        image_,
        (block_size_, block_size_),
        force_convert,
        has_alpha,
        verbose
    )

    cdef:

        # Linear index of the current block in `subsurface`.
        Py_ssize_t n = 0

        # Random movement angle generated for the current block.
        float random_angle

        # Sprite created from the current surface block.
        object s

    # Cache the list append method to avoid repeated attribute lookup
    # while generating the sprites.
    cdef object vertex_array_append = vertex_array_.append

    # Temporary storage for the sprite's original top-left position.
    cdef object s_rect_topleft

    # Generate one sprite for every extracted surface block.
    for surf in subsurface:


        # Create a sprite and assign the extracted block as its image.
        s = sprite.Sprite()
        s.image = surf

        # Convert the linear block index into a two-dimensional
        # block coordinate and position the sprite at its original
        # location within the source surface.
        s.rect = surf.get_rect(
            topleft=(
                (n % block_x) * block_size_ + x_,
                <int>(n / block_x) * block_size_ + y_
            )
        )

        # Preserve the initial sprite position for the rebuild phase.
        s_rect_topleft = s.rect.topleft

        # Generate a random movement angle for this block.
        random_angle = randRangeFloat(
            <float>0.0,
            max_angle_
        )

        # Convert the random angle into a two-dimensional unit vector
        # and scale it by a randomly selected movement velocity.
        s.vector = Vector2(
            <float>cosf(random_angle),
            <float>sinf(random_angle)
        ) * randRangeFloat(
            <float>5.0,
            <float>10.0
        )

        if transparent[n]:
            s.transparent = True
        else:
            s.transparent = False


        # Advance to the next block.
        n += 1

        # Store the sprite's original position so that the animation
        # can later reconstruct the source image.
        s.org = (
            s_rect_topleft[0],
            s_rect_topleft[1]
        )

        # Initialize the sprite animation state.
        s.counter = 0
        s.stop = False
        s.rebuild_state = False

        # Append the initialized sprite to the output list.
        vertex_array_append(s)



# todo
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cpdef void display_burst(
        object screen_,
        list vertex_array_,
        unsigned char blend_=0
):
    """
    Display an explosion effect on the screen by rendering the burst of sprites.

    This function iterates through the list of sprites (created by the burst effect),
    rendering each sprite onto the provided screen surface. The sprites are drawn
    with optional blending effects for smoother transitions, such as additive blending.

    :param screen_:
        pygame.Surface; The screen (or rendering surface) where the explosion effect
        (burst of sprites) will be drawn.

    :param vertex_array_:
        list; A list of sprite objects that represent the subsurfaces or pixels created
        during the explosion effect. These sprites will be rendered on the screen.

    :param blend_:
        unsigned char, optional; The blending mode to apply when drawing the sprites.
        Default is 0 (no blending). A non-zero value may specify an additive or
        other blending mode depending on how it's defined.

    :return:
        void; The function draws each sprite from `vertex_array_` to the `screen_` surface.
    """
    display_burst_c(screen_, vertex_array_, blend_)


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
cpdef void rebuild_from_frame(
    object screen_,
    const unsigned int current_frame_,
    const unsigned int start_frame_,
    list sprite_array_,
    unsigned char blend_ = 0
):
    """
    Rebuild and render an explosion effect from a specified frame.

    The sprites created by the explosion effect are moved back toward
    their original positions once `current_frame_` exceeds
    `start_frame_`. Each sprite reverses its movement vector once,
    continues moving toward its original position, and stops when it
    is sufficiently close to that position.

    The sprites are rendered to `screen_` during the rebuild process.
    The optional `blend_` parameter controls the Pygame blending mode
    used when rendering each sprite.

    :param screen_:
        pygame.Surface; The destination surface on which the sprites
        are rendered.

    :param current_frame_:
        unsigned int; The current animation frame used to control the
        progression of the rebuild effect.

    :param start_frame_:
        unsigned int; The frame at which the rebuild phase begins.
        Rebuilding starts when `current_frame_` exceeds this value.

    :param sprite_array_:
        list; List containing the sprites that make up the explosion.
        Each sprite is updated and rendered in place.

    :param blend_:
        unsigned char, optional; Pygame blending mode used when
        rendering the sprites. Defaults to `0`, which performs a
        normal blit without an additional blending mode.

    :return:
        void; The sprites are updated and rendered directly onto
        `screen_`.
    """

    # Update the sprite positions and render the current rebuild frame.
    rebuild_from_frame_c(
        screen_,
        current_frame_,
        start_frame_,
        sprite_array_,
        blend_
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
cdef void rebuild_from_frame_c(
    object screen_,
    const unsigned int current_frame_,
    const unsigned int start_frame_,
    list sprite_array_,
    unsigned char blend_ = 0
):
    """
    Rebuild an exploded image from a specified animation frame.

    The sprites that make up the exploded image are moved back toward
    their original positions once `current_frame_` exceeds
    `start_frame_`. Each sprite reverses its movement vector once,
    then continues moving toward its stored original position.

    A sprite is considered to have reached its original position when
    the squared distance between its current and original positions is
    less than 4 pixels squared. The sprite is then stopped and its
    position is restored exactly to its original coordinates.

    Sprites that remain within the screen boundaries are rendered using
    the specified Pygame blending mode.

    :param screen_:
        pygame.Surface; The destination surface on which the sprites
        are rendered.

    :param current_frame_:
        unsigned int; The current animation frame.

    :param start_frame_:
        unsigned int; The frame at which the rebuild phase begins.
        Rebuilding starts when `current_frame_` exceeds this value.

    :param sprite_array_:
        list; List containing the sprites that make up the exploded
        image. Each sprite must provide `rect`, `vector`, `org`,
        `rebuild_state`, `stop`, and `image` attributes.

    :param blend_:
        unsigned char, optional; Pygame special blending flag used when
        rendering the sprites. Defaults to `0`.

    :return:
        void; The sprites are updated and rendered directly onto
        `screen_`.

    :raises ValueError:
        If `start_frame_` is zero.
    """

    # Ensure the rebuild phase starts from a valid non-zero frame.
    if start_frame_ == 0:
        raise ValueError(
            "\nAttribute `start_frame_` must be greater than 0."
        )

    cdef:
        # Cache the blit method to avoid repeated attribute lookups.
        object screen_blit = screen_.blit

        # Cache the sprite rectangle and its current position.
        object sprite_rect
        object sprite_rect_topleft

        # Store the original integer sprite coordinates.
        int original_x, original_y

        # Determine once whether the rebuild phase is active.
        bint rebuilding = current_frame_ > start_frame_

    # Get the screen boundaries used to determine whether a sprite
    # should be rendered.
    screen_rect = screen_.get_rect()

    # Update and render each sprite participating in the rebuild.
    for sprite_ in sprite_array_:

        if sprite_.transparent:
            continue

        # Get the sprite rectangle once to avoid repeated attribute lookups.
        sprite_rect = sprite_.rect

        # Reverse the sprite's movement vector once the rebuild phase begins.
        if rebuilding and not sprite_.rebuild_state:
            sprite_.vector = -sprite_.vector
            sprite_.rebuild_state = True

        # Move the sprite according to its current movement vector.
        if not sprite_.stop:
            sprite_rect.topleft += sprite_.vector

        # Check whether the sprite has reached its original position.
        if rebuilding and not sprite_.stop:

            # Get the sprite's original position.
            original_x = sprite_.org[0]
            original_y = sprite_.org[1]

            # Get the current position after movement.
            sprite_rect_topleft = sprite_rect.topleft

            # Calculate the squared distance from the original position.
            # Avoid sqrtf() because only the distance threshold matters.
            if (
                (original_x - sprite_rect_topleft[0])
                * (original_x - sprite_rect_topleft[0])
                + (original_y - sprite_rect_topleft[1])
                * (original_y - sprite_rect_topleft[1])
            ) < 4:

                # Stop the existing movement vector without allocating
                # or sharing a new Vector2 object.
                sprite_.vector.x = <float>0.0
                sprite_.vector.y = <float>0.0

                # Restore the exact original position.
                sprite_rect.topleft = (
                    original_x,
                    original_y
                )

                # Mark the sprite as stopped.
                sprite_.stop = True

        # Render the sprite only while it remains within the screen boundaries.
        if screen_rect.contains(sprite_rect):
            screen_blit(
                sprite_.image,
                sprite_rect,
                special_flags=blend_
            )



# todo
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cpdef void burst_into_memory(
        unsigned int n_,
        object sg_,
        object screenrect,
        bint warn_ = False,
        bint auto_n_ = False
):
    """
    Burst a sprite group into memory, creating an explosion effect.

    This function processes a sprite group (`sg_`) and generates an explosion effect by
    bursting it into memory. The function creates a set of sprites or subsurfaces that
    are distributed across a specified region of the screen defined by `screenrect`.
    The number of sprites (`n_`) determines how many parts the sprite group will be
    divided into. It also supports warnings and automatic configuration for the number
    of elements to process.

    :param n_:
        unsigned int; The number of elements to burst into memory. This controls
        how many parts the sprite group will be split into for the explosion effect.

    :param sg_:
        object; A pygame.sprite.Group containing the sprites to be processed and
        exploded into memory.

    :param screenrect:
        object; The pygame.Rect object that defines the area of the screen where
        the explosion effect will be displayed. This helps control the positioning
        of the sprites within the screen area.

    :param warn_:
        bint, optional; A flag to trigger warnings if certain conditions are met
        (e.g., if the sprite group is too large to process efficiently). Defaults to False.

    :param auto_n_:
        bint, optional; A flag that, if set to True, automatically determines the
        number of elements to burst based on the sprite group’s size. Defaults to False.

    :return:
        void; This function modifies the memory by creating and storing the explosion
        effect, which can then be displayed on the screen.
    """
    burst_into_memory_c(n_, sg_, screenrect, warn_, auto_n_)



# todo
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cpdef void rebuild_from_memory(
        object screen_,
        list vertex_array_,
        unsigned char blend_ = 0
):
    """
    Rebuild and render an image from stored memory data.

    This function takes a list of vertex data (`vertex_array_`) and reconstructs
    an image or animation by rendering the stored memory information onto the
    provided screen. The image is rendered using the specified blending mode
    (`blend_`). This can be used for reconstructing exploded or fragmented
    visual effects from previously stored memory.

    :param screen_:
        object; The surface or screen where the rebuilt image will be rendered.
        Typically, this would be a pygame.Surface representing the display window.

    :param vertex_array_:
        list; A list containing the vertex data (e.g., pixels, sprite blocks,
        or fragmented image parts) used to reconstruct the image. This data
        is used to render the final visual output on the screen.

    :param blend_:
        unsigned char, optional; The blend mode to be used when rendering the
        image. A blend mode of 0 typically represents no blending (normal mode),
        while other values may represent different additive or subtractive blending
        effects. Defaults to 0 (no blending).

    :return:
        void; This function modifies the screen object by rendering the rebuilt
        image from the provided vertex data without returning a value.
    """
    rebuild_from_memory_c(screen_, vertex_array_, blend_)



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
cpdef void burst_image_sdl(
    object render_,
    object image_,
    object group_,
    const unsigned int block_size_,
    const ssize_t x_,
    const ssize_t y_,
    int max_angle_ = 359
):
    """
    Explode a surface into multiple sprite blocks with random projections
    using SDL2 texture rendering.

    The input Pygame surface is divided into equally sized square blocks
    according to ``block_size_``. Each block is converted into an SDL2
    texture-backed sprite, positioned at its original location, and
    assigned a random projection angle and velocity.

    The generated sprites are added to ``group_`` for subsequent
    animation and rendering through the SDL2 rendering context.

    This function uses the SDL2 texture-based rendering path rather than
    creating standard Pygame display-surface sprites. The supplied
    ``render_`` object is therefore the SDL2 rendering context used to
    create and render the texture associated with each image block.

    A ``block_size_`` of 1 produces individual pixel-sized blocks.

    :param render_:
        object; SDL2 rendering context used to create the texture-backed
        sprites from the surface blocks. The context is passed to the
        SDL2 texture creation and rendering system.

    :param image_:
        object; pygame.Surface containing the source image to explode
        into individual square blocks. The surface is used as the source
        pixel data for the SDL2 textures.

    :param group_:
        object; pygame.sprite.Group that receives the generated
        texture-backed sprites.

    :param block_size_:
        unsigned int; Width and height of each square block in pixels.
        The value must be a positive power of two, and the surface width
        and height must be evenly divisible by it.

    :param x_:
        ssize_t; X-coordinate of the top-left corner of the original
        surface in the SDL2 rendering coordinate system.

    :param y_:
        ssize_t; Y-coordinate of the top-left corner of the original
        surface in the SDL2 rendering coordinate system.

    :param max_angle_:
        int, optional; Maximum projection angle in degrees. Each block
        receives a random angle between 0 and ``max_angle_``. The value
        is normalized to the range [0, 359]. Defaults to 359 degrees.

    :return:
        void; The function does not return a value. The generated
        texture-backed sprites are added directly to ``group_``.
    """

    # Delegate the burst operation to the optimized Cython
    # implementation, which performs the SDL2 texture creation
    # and sprite initialization.
    burst_image_sdl_c(
        render_,
        image_,
        group_,
        block_size_,
        x_,
        y_,
        max_angle_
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
cdef void burst_image_sdl_c(
    object render_,
    object image_,
    object group_,
    const unsigned int block_size_,
    const ssize_t x_,
    const ssize_t y_,
    int max_angle_=359
):
    """
    Explode a Pygame surface into SDL2 texture-backed sprite blocks.

    The input Pygame surface is decomposed into equally sized square
    blocks. Each block is converted from a Pygame surface into an SDL2
    texture through the supplied SDL2 rendering context. The resulting
    texture is stored in a sprite and assigned a random velocity vector.

    The velocity direction is determined by a random angle and its
    magnitude is randomly selected between 5.0 and 10.0. Each generated
    sprite retains its original position so that the blocks can later
    be reconstructed by the corresponding rebuild operation.

    This function performs the low-level implementation of the SDL2
    burst effect. The source image remains a Pygame ``Surface``, while
    the generated sprite images are texture-backed objects intended
    for SDL2 rendering.

    :param render_:
        object; SDL2 rendering context used to convert each Pygame
        surface block into an SDL2 texture. The context is passed to
        ``Texture.from_surface()``.

    :param image_:
        object; pygame.Surface containing the source image to explode
        into individual square blocks.

    :param group_:
        object; pygame.sprite.Group that receives the generated
        texture-backed sprite objects.

    :param block_size_:
        unsigned int; Width and height of each square block in pixels.
        A value of 1 produces individual pixel-sized blocks. The value
        must be a positive power of two, and both image dimensions must
        be evenly divisible by it.

    :param x_:
        ssize_t; X-coordinate of the top-left corner of the original
        image in the SDL2 rendering coordinate system.

    :param y_:
        ssize_t; Y-coordinate of the top-left corner of the original
        image in the SDL2 rendering coordinate system.

    :param max_angle_:
        int, optional; Maximum random projection angle in degrees.
        Each block receives a random angle between 0 and
        ``max_angle_``. The value is normalized to the range [0, 359].
        Defaults to 359 degrees.

    :return:
        void; Generated texture-backed sprites are added directly to
        ``group_``. The function does not return a value.
    """

    # Validate that the source image is a Pygame Surface.
    if not isinstance(image_, Surface):
        raise TypeError(
            "\nAttribute `image_` must be a pygame.Surface type, "
            "got %s" % type(image_)
        )

    cdef:
        unsigned char bytesize
        Py_ssize_t w, h

    # Retrieve the source surface dimensions and pixel format.
    w, h = image_.get_size()
    bytesize = image_.get_bytesize()

    # Validate that the image width is greater than zero.
    if w < 1:
        raise ValueError(
            f"Image width `w` must be greater than 0, got {w}."
        )

    # Validate that the image height is greater than zero.
    if h < 1:
        raise ValueError(
            f"Image height `h` must be greater than 0, got {h}."
        )

    # Validate that the source surface uses a supported pixel format:
    # 3 bytes per pixel (RGB) or 4 bytes per pixel (RGBA).
    if bytesize not in (3, 4):
        raise ValueError(
            f"Unsupported pixel format: expected 3 (RGB) or 4 (RGBA) "
            f"bytes per pixel, got {bytesize}."
        )

    # Validate that the input object is a pygame.sprite.Group.
    if not isinstance(group_, Group):
        raise TypeError(
            "\nAttribute `group_` must be a pygame.sprite.Group type, "
            "got %s" % type(group_)
        )

    # Validate that block_size_ is a positive power of two.
    if not is_power_of_two(block_size_) or block_size_ <= 0:
        raise ValueError(
            "\nAttribute `block_size_` must be a power of two and greater than 0"
        )

    # Validate that the image width is evenly divisible by the block size.
    if w % block_size_ != 0:
        raise ValueError(
            f"Width `w` ({w}) must be evenly divisible by "
            f"`block_size_` ({block_size_})."
        )

    # Validate that the image height is evenly divisible by the block size.
    if h % block_size_ != 0:
        raise ValueError(
            f"Height `h` ({h}) must be evenly divisible by "
            f"`block_size_` ({block_size_})."
        )

    # Normalize the maximum projection angle to the range [0, 359].
    max_angle_ %= 360

    cdef:
        list subsurface
        list transparent
        ssize_t n = 0
        float random_angle
        ssize_t rows_, columns_

    # Split the source Pygame surface into equally sized square blocks.
    subsurface, transparent = burst_surface(
        image_,
        (block_size_, block_size_)
    )

    # Calculate the number of block rows and columns.
    rows_ = h // block_size_
    columns_ = w // block_size_

    cdef:
        # Cache frequently accessed Python objects locally.
        object pygame_sprite_Sprite = pygame.sprite.Sprite
        object group_add = group_.add

    # Conversion factor used to convert degrees to radians.
    cdef float rad = <float> M_PI / <float> 180.0

    # Process every surface block and create a corresponding SDL2
    # texture-backed sprite.
    for surf in subsurface:

        # Create a new Pygame sprite to hold the texture and animation
        # state associated with the current image block.
        s = pygame_sprite_Sprite()

        # Convert the Pygame surface block into an SDL2 texture.
        #
        # `render_` is the SDL2 rendering context and is used by
        # Texture.from_surface() to create the GPU/rendering resource.
        # The resulting Image object wraps the SDL2 texture for use
        # by the rendering system.
        s.image = Image(
            Texture.from_surface(render_, surf)
        )

        # Calculate the original position of the block within the
        # source image.
        #
        # The modulo operation determines the block column, while
        # integer division determines the block row.
        s.rect = surf.get_rect(
            topleft=(
                (n % columns_) * block_size_ + x_,
                <int>(n / columns_) * block_size_ + y_)
        )

        # Generate a random projection angle in degrees and convert
        # it to radians for the trigonometric functions.
        random_angle = randRangeFloat(
            <float>0.0,
            <float>max_angle_
        ) * rad

        # Generate the normalized velocity direction from the random
        # projection angle.
        #
        # cos(angle) provides the X component and sin(angle) provides
        # the Y component.
        #
        # The unit vector is then multiplied by a random velocity
        # magnitude between 5.0 and 10.0.
        s.vector = Vector2(
            <float>cosf(random_angle),
            <float>sinf(random_angle)
        ) * randRangeFloat(
            <float>5.0,
            <float>10.0
        )

        # Advance to the next block index.
        n += 1

        # Store the original sprite position so the block can later
        # be returned to its starting position during reconstruction.
        s.org = (
            s.rect.topleft[0],
            s.rect.topleft[1]
        )

        # Initialize the sprite animation state.
        s.counter = 0
        s.stop = False
        s.rebuild_state = False

        # Add the texture-backed sprite to the supplied sprite group.
        group_add(s)





# todo
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cpdef void db_experimental(
        object screenrect_,
        object render_,
        object group_,
        bint clean_ = False,
        unsigned char blend_=0):
    db_experimental_c(
        screenrect_,
        render_,
        group_,
        clean_,
        blend_)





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
cpdef void rebuild_burst_sdl2(
    object render_,
    object screenrect_,
    const ssize_t current_frame_,
    const ssize_t start_frame,
    object group_,
    unsigned char blend_ = 0
):
    """
    Rebuild an exploded image from a specified animation frame using SDL2
    texture rendering.

    This function is the public wrapper for ``rff_experimental_c``.
    It delegates the animation and rendering operations to the C-level
    implementation for improved execution performance.

    Each sprite in ``group_`` represents a block or pixel of an exploded
    image. Once ``current_frame_`` exceeds ``start_frame``, the movement
    vector of each sprite is reversed, causing the exploded pieces to
    travel back toward their original positions.

    The sprite textures are submitted through the supplied SDL2 rendering
    context. This uses the SDL2 texture-based rendering path rather than
    rendering directly onto a standard Pygame display surface.

    Sprites are only submitted to the renderer when their rectangles are
    contained within the specified screen rectangle. Once a sprite reaches
    its original position, its movement is stopped and its original
    coordinates are restored.

    :param render_:
        object; SDL2 rendering context used to render the texture-backed
        sprite images. The context must provide the ``blit`` operation
        required by the rendering system.

    :param screenrect_:
        object; pygame.Rect defining the visible screen boundaries.
        Sprites outside this rectangle are not submitted to the SDL2
        renderer.

    :param current_frame_:
        ssize_t; Current animation frame number. The rebuild phase is
        activated when ``current_frame_`` exceeds ``start_frame``.

    :param start_frame:
        ssize_t; Frame number used as the trigger for the rebuilding
        phase. The value must not be zero.

    :param group_:
        object; pygame.sprite.Group containing the exploded sprites.
        Each sprite is expected to provide ``image``, ``rect``, ``org``,
        ``vector``, ``stop``, and ``rebuild_state`` attributes.

    :param blend_:
        unsigned char, optional; SDL2/Pygame blend mode passed to the
        rendering operation through ``special_flags``. Defaults to 0,
        corresponding to normal blending.

    :return:
        void; The function does not return a value. Sprite positions and
        animation state are modified in place, and visible sprite textures
        are submitted to the SDL2 renderer.
    """

    # Delegate the animation and SDL2 texture-rendering operations to
    # the optimized Cython implementation.
    rebuild_burst_sdl2_c(
        render_,
        screenrect_,
        current_frame_,
        start_frame,
        group_,
        blend_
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
cdef void rebuild_burst_sdl2_c(
    object render_,
    object screenrect_,
    const ssize_t current_frame_,
    const ssize_t start_frame,
    object group_,
    unsigned char blend_ = 0
):
    """
    Rebuild an exploded image from a specified animation frame using SDL2
    rendering.

    Each sprite in ``group_`` represents a block or pixel of an exploded
    image. Before ``start_frame``, the sprites continue moving according
    to their current velocity vectors. Once ``current_frame_`` exceeds
    ``start_frame``, each sprite reverses its velocity and moves back
    toward its original position.

    The sprite textures are rendered through the supplied SDL2 rendering
    context. This function therefore uses the SDL2 texture-based
    rendering path rather than Pygame's standard display-surface
    rendering.

    A squared-distance comparison is used to determine when a sprite has
    reached its original position. This avoids the computational cost of
    calculating a square root for every sprite.

    Once a sprite reaches its original position, its movement is stopped
    and its position is restored exactly to its original coordinates.

    Only sprites whose rectangles are contained within the supplied
    screen rectangle are submitted to the SDL2 renderer.

    :param render_:
        object; SDL2 rendering context used to render the sprite textures.
        The context must provide the ``blit`` method used by the rendering
        system to submit each sprite texture.

    :param screenrect_:
        object; pygame.Rect defining the visible screen boundaries.
        Sprites outside this rectangle are not submitted to the SDL2
        renderer.

    :param current_frame_:
        ssize_t; Current animation frame number.

    :param start_frame:
        ssize_t; Frame number at which the rebuilding phase begins.
        The value must not be zero.

    :param group_:
        object; pygame.sprite.Group containing the exploded sprites.
        Each sprite is expected to provide ``image``, ``rect``, ``org``,
        ``vector``, ``stop``, and ``rebuild_state`` attributes.

    :param blend_:
        unsigned char, optional; SDL2/Pygame blend mode passed to the
        rendering operation through ``special_flags``. Defaults to 0,
        which uses normal blending.

    :return:
        void; Sprite positions and animation state are modified in place,
        and visible sprite textures are submitted to the SDL2 renderer.
    """

    # Validate that a non-zero frame is provided as the rebuild trigger.
    if start_frame == 0:
        raise ValueError(
            "\nAttribute `start_frame` must not be 0."
        )

    cdef:
        # Cache the blit method to avoid repeated attribute lookups.
        render_blit = render_.blit

        # Store the original X and Y coordinates of each sprite.
        int s_org0, s_org1

    # Store the screen rectangle locally for faster access.
    screenrect = screenrect_

    cdef:
        # The rebuild phase begins only after the specified start frame.
        bint logic = current_frame_ > start_frame

        # Local references used during sprite processing.
        object s_rect, s_vector

        # Cache Rect.contains for repeated visibility checks.
        object screenrect_contains = screenrect.contains

        # Zero vector used when a sprite reaches its original position.
        object null_vector = Vector2(
            <float> 0.0,
            <float> 0.0
        )

    # Process every exploded sprite in the group.
    for s in group_:

        # Once the rebuild phase starts, reverse the current velocity.
        # This causes each sprite to travel back toward its original
        # position. The state flag prevents the vector from being
        # inverted on every subsequent frame.
        if logic and not s.rebuild_state:
            s.vector = -s.vector
            s.rebuild_state = True

        # Cache the sprite rectangle and movement vector locally.
        s_rect = s.rect
        s_vector = s.vector

        # Move the sprite according to its current velocity.
        s_rect.topleft += s_vector

        # Cache the updated top-left position.
        s_rect_topleft = s_rect.topleft

        # Only perform the rebuild distance check after the rebuild
        # phase has started and while the sprite is still moving.
        if logic and not s.stop:

            # Retrieve the sprite's original position.
            s_org0 = s.org[0]
            s_org1 = s.org[1]

            # Calculate the squared distance between the current
            # position and the original position.
            #
            # Squared distance is used instead of sqrt(distance)
            # because only a threshold comparison is required.
            if <float> (
                (s_org0 - s_rect_topleft[0]) *
                (s_org0 - s_rect_topleft[0]) +
                (s_org1 - s_rect_topleft[1]) *
                (s_org1 - s_rect_topleft[1])
            ) < <float> 4.0:

                # Stop the sprite once it is sufficiently close to its
                # original position.
                s.vector = null_vector

                # Restore the exact original coordinates. This prevents
                # the sprite from remaining slightly offset due to the
                # discrete movement step.
                s_rect_topleft = (
                    s_org0,
                    s_org1
                )

                # Mark the sprite as completely rebuilt.
                s.stop = True

        # Render the sprite only when its rectangle is inside the
        # visible screen boundaries.
        if screenrect_contains(s_rect):

            # Draw the sprite using the requested Pygame blend mode.
            render_blit(
                s.image,
                s_rect,
                special_flags=blend_
            )







# todo




@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cpdef void rfm_experimental(
        object screenrect_,
        object render_,
        object group_,
        unsigned char blend_=0):
    """
    Rebuild an exploded image with pixels or pixel blocks outside the screen boundaries.

    This function applies an experimental process to rebuild an image using pixels or
    pixel blocks that are outside the boundaries of the screen. It delegates the core
    logic to the `rfm_experimental_c` function for better performance. This process
    is often used for creating effects where the image "explodes" or pieces of it move
    outside the screen area.

    :param screenrect_:
        Pygame.Rect; The rectangle representing the boundaries of the screen or
        the game display. Used to check if a sprite is within the screen's area.

    :param render_:
        Pygame.Surface; The surface where the rebuilt image will be rendered. This is
        typically the game display or render target.

    :param group_:
        Pygame.sprite.Group; A group of sprites that represent the pixels or blocks
        being used to rebuild the image. Each sprite in the group will be processed
        and blitted onto the surface.

    :param blend_:
        unsigned char (optional, default 0); A blend mode to be used when rendering
        the sprites. Blend modes control how the colors of the sprites are combined
        with the existing colors on the surface.

    :return:
        None; This function modifies the surface directly and does not return any
        value. It also modifies the group of sprites in place.
    """
    rfm_experimental_c(
        screenrect_,
        render_,
        group_,
        blend_)


# todo
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cpdef void build_surface_inplace(
        object surface_,
        object group_,
        unsigned int block_width,
        unsigned int block_height
):
    """
    Rebuild a Pygame surface from a group of sprites (inplace).

    This function takes a group of sprites and blits their images onto the specified
    surface at their respective positions, updating the surface in place. The process
    modifies the surface directly without creating a new one.

    It delegates the task to the `build_surface_inplace_c` function, which is written
    in C for improved performance.

    :param surface_:
        Pygame.Surface; The surface that will be updated by blitting the sprites onto it.
        The original surface is modified directly, and no new surface is created.

    :param group_:
        Pygame.sprite.Group; A group of sprites to be blitted onto the surface. Each sprite's
        position is determined by its `rect` attribute.

    :param block_width:
        unsigned int; The width of the block used for the tiling or reconstruction process.
        It can influence how the surface is rebuilt.

    :param block_height:
        unsigned int; The height of the block used for the tiling or reconstruction process.
        It works in conjunction with `block_width` to determine the surface layout.

    :return:
        None; This function modifies the surface directly and does not return any value.
    """
    build_surface_inplace_c(surface_, group_, block_width, block_height)


# todo
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cpdef void build_surface_inplace_fast(
        object surface_,
        object group_,
        unsigned int block_width,
        unsigned int block_height
):
    """
    Efficiently rebuild a Pygame surface from a group of sprites (inplace).

    This function rapidly constructs a surface by blitting individual sprite images
    onto the given surface at their respective positions. The process is performed
    in place, meaning the surface is directly updated without creating a new surface.

    It delegates the actual work to the optimized `build_surface_inplace_fast_c`
    function for performance.

    :param surface_:
        Pygame.Surface; The surface to which the sprites will be blitted.
        This surface is modified directly.

    :param group_:
        Pygame.sprite.Group; The group of sprites whose images will be blitted onto
        the surface. Each sprite's position is taken from its `rect` attribute.

    :param block_width:
        unsigned int; The width of the blocks that will be used to build the surface.
        This is important for any tiling logic and might impact performance depending
        on the block size.

    :param block_height:
        unsigned int; The height of the blocks that will be used to build the surface.
        Similar to `block_width`, it affects how the surface is reconstructed.

    :return:
        None; The surface is modified directly, so there is no return value.
    """
    build_surface_inplace_fast_c(surface_, group_, block_width, block_height)







#

# << ----------------------------------- EXPERIMENTAL ---------------------------------------- >>
# Using pygame._sdl2.video library
#
# ** Blending process is currently not working with _sdl2 (PYGAME 2.4.0)
# """


# todo
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cdef void db_experimental_c(
        object screenrect_,
        object render_,
        object group_,
        bint clean_ = False,
        unsigned char blend_=0):
    """
    DB_EXPERIMENTAL (DISPLAY BURST)

    Module using the _sdl pygame library
    """

    cdef:
        screen_blit = render_.blit

    for s in group_:

        if s.rect.colliderect(screenrect_):

            s_rect          = s.rect
            s_vector        = s.vector
            s_rect.centerx += s_vector.x
            s_rect.centery += s_vector.y

            screen_blit(s.image, s.rect)

        else:
            if clean_:
                group_.remove(s)


# todo
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cdef void rfm_experimental_c(
        object screenrect_,
        object render_,
        object group_,
        unsigned char blend_=0
):
    """
    (RFM_EXPERIMENTAL REBUILD FROM MEMORY)
    Rebuild an image with exploded pixels or pixel blocks, some of which may be outside screen boundaries.

    This function uses the _SDL Pygame library to handle the rendering of exploded pixel blocks or pixels.
    Each sprite in the group is checked for its position relative to the screen boundaries, and pixels are
    blitted (drawn) on the screen while considering their movement based on a predefined vector.

    :param screenrect_:
        pygame.Surface; The game display surface that acts as the boundary for the rendering.

    :param render_:
        list; A Python list containing objects (pixels or blocks of pixels), each with predefined attributes and values.
        These objects are used to render the exploded image.

    :param group_:
        pygame.SpriteGroup; A group of sprite objects, where each sprite represents a pixel or block of pixels.
        Each sprite has attributes such as `rect`, `org`, `vector`, and `stop` to control its movement and status.

    :param blend_:
        unsigned char; A blend mode flag used when drawing the pixels, for example,
        additive blending modes (e.g., BLEND_RGB_ADD).
    """
    cdef:
        render_blit = render_.blit  # Reference to the blit function for rendering
        int s_org0, s_org1, s_0, s_1  # Coordinates for the original position and current position of the block
        float s_r  # Distance from the original position
        bint s_stop  # Flag to stop the movement of the block

    screenrect = screenrect_
    screenrect_contains = screenrect.contains  # Function to check if the block is within the screen boundaries

    # Iterate over each sprite (pixel/block) in the sprite group
    for s in group_:
        # Update the sprite's position based on its movement vector
        s.rect.topleft -= s.vector
        s_rect = s.rect  # Get the current position (rect) of the sprite
        s_stop = s.stop  # Get the current status of the sprite (whether it should stop moving)

        # Check if the block is still moving
        if not s_stop:
            # Get the original and current positions of the sprite
            s_org0, s_org1 = s.org[0], s.org[1]
            s_0, s_1 = s_rect.topleft[0], s_rect.topleft[1]

            # Calculate the distance squared from the original position (avoiding square root for performance)
            s_r = ((s_org0 - s_0) * (s_org0 - s_0)
                        + (s_org1 - s_1) * (s_org1 - s_1))

            # If the sprite is close enough to its original position, stop its movement
            if s_r < <float>8.0:
                s.vector = Vector2(<float>0.0, <float>0.0)  # Set the movement vector to zero
                s_0, s_1 = s_org0, s_org1  # Reset the position to the original
                s_stop = True  # Mark the sprite as stopped
                # group_.remove(s)  # Optionally remove the sprite from the group (commented out)

        # Check if the sprite's rectangle is within the screen boundaries
        if screenrect_contains(s_rect):
            # If the sprite is inside the screen boundaries, blit it to the screen
            render_blit(s.image, s_rect, special_flags=blend_)  # Render the sprite with the specified blend mode


# todo
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cdef void build_surface_inplace_c(
        object surface_,
        object group_,
        unsigned int block_width,
        unsigned int block_height
):
    """
    Build a Pygame surface from a sprite group (in-place) with block-based pixel manipulation.

    This function takes an existing Pygame surface and a sprite group, then draws (blits)
    each sprite from the group onto the surface at its appropriate position. Additionally,
    it manipulates individual pixel blocks of the surface, potentially altering the pixel
    data directly within the provided surface.

    The function uses a block-based approach to handle pixel manipulation and transfers
    pixel data from the sprite's image to the surface in block-sized chunks.

    :param surface_:
        pygame.Surface; The target surface to which the sprites and pixel blocks will be drawn.
        This surface is modified in place.

    :param group_:
        object; A Pygame sprite group (or any iterable) containing sprite objects. Each sprite
        should have an `image` attribute (the visual representation) and a `rect` attribute
        (the position on the surface).

    :param block_width:
        unsigned int; The width of each pixel block used for manipulating and drawing onto the surface.

    :param block_height:
        unsigned int; The height of each pixel block used for manipulating and drawing onto the surface.
    """

    # Prepare the surface view for manipulation and create a temporary block for pixel transfer
    cdef:
        unsigned char [:, :, :] array_ = surface_.get_view('3')  # Access the surface as a 3D numpy array
        unsigned char [:, :, :] block_ = \
            numpy.empty((block_width, block_height, 3), dtype=numpy.uint8)  # Temporary block for pixel data
        int i, j
        int x_, y_
        int w_, h_
        unsigned char x = 0
        unsigned char ii = 0, jj = 0
        unsigned int ww = surface_.get_width() - block_width  # Width limit for block position
        unsigned int hh = surface_.get_height() - block_height  # Height limit for block position

    # Iterate through each sprite in the sprite group
    for s in group_:
        # Get the top-left corner coordinates of the sprite
        x_ = s.rect[0]
        y_ = s.rect[1]

        # Blit the sprite onto the surface at the specified rect
        surface_.blit(s.image, s.rect)

        # Ensure coordinates are within the valid range of the surface
        with nogil:
            x_ = 0 if x_ < 0 else x_
            y_ = 0 if y_ < 0 else y_
            if x_ >= ww: x_ = ww
            if y_ >= hh: y_ = hh

            # Define the bottom-right corner for the block
            w_ = x_ + block_width
            h_ = y_ + block_height

            # Transfer the pixel data from the temporary block to the surface in blocks
            for i in prange(x_, w_, schedule=SCHEDULE, num_threads=THREADS):
                jj = 0  # Reset vertical block counter
                x = i - x_  # Calculate the offset within the block
                for j in range(y_, h_):
                    # Copy the pixel data from the block to the surface
                    array_[i, j, 0] = block_[x, jj, 0]
                    array_[i, j, 1] = block_[x, jj, 1]
                    array_[i, j, 2] = block_[x, jj, 2]
                    jj = jj + 1  # Increment the vertical counter for the block transfer


# todo
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cdef void build_surface_inplace_fast_c(
        object surface_,
        object group_,
        unsigned int block_width,
        unsigned int block_height
):
    """
    Build a Pygame surface from a sprite group (in-place).

    This function takes an existing Pygame surface and a sprite group, then draws (blits)
    each sprite from the group onto the surface at the appropriate position. The drawing
    is done directly onto the provided surface, so no new surface is created.

    :param surface_:
        pygame.Surface; The target surface where the sprites will be drawn. This surface is modified in place.

    :param group_:
        object; A Pygame sprite group (or any iterable) containing sprite objects. Each sprite should
        have an `image` attribute (the visual representation) and a `rect` attribute (the position on the surface).

    :param block_width:
        unsigned int; The width of the blocks if needed for context, though this isn't currently utilized in the code.
        It may be used for future extension (e.g., to fit sprites into a grid or constrain the block size).

    :param block
    """
    for s in group_:
        surface_.blit(s.image, s.rect)




# todo
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cdef void display_burst_c(object screen_, list vertex_array_, unsigned char blend_=0):
    """
    Display an exploded image effect by decreasing the alpha value of each pixel/block every frame.

    This function simulates an "exploding" effect by decrementing the alpha value of the pixels
    or blocks of pixels in `vertex_array_` each frame. It also supports different blend modes
    through the `blend_` parameter. Note that using certain blend modes (like BLEND_RGB_ADD)
    may prevent the alpha channel from being modified.

    :param screen_: Surface; the game display surface on which to render the pixels/blocks.
    :param vertex_array_: list; a Python list containing objects (pixels or blocks) which have
                          attributes like `rect` (for position), `vector` (for movement),
                          `image` (for appearance), and `counter` (for alpha decay).
    :param blend_: unsigned char; specifies the blend mode to be used (e.g., BLEND_RGB_ADD).
                   A value of 0 defaults to no blending mode.
    """

    cdef:
        # Get references to blit and screen rectangle methods for performance
        screen_blit = screen_.blit
        screenrect  = screen_.get_rect()

    # Iterate through all the elements in the vertex array
    for s in vertex_array_:
        # Check if the pixel/block is within the screen boundaries
        if s.rect.colliderect(screenrect):

            # Update the position of the pixel/block based on its movement vector
            s_rect = s.rect
            s_vector = s.vector
            s_rect.centerx += s_vector.x
            s_rect.centery += s_vector.y

            # Blit the image onto the screen with the specified blending mode
            screen_blit(s.image, s.rect, special_flags=blend_)

            # Decrease the alpha value of the image to create the "explosion" effect
            # The alpha value is reduced by `counter` each frame (incremented by 2)
            s.image.set_alpha(max(<unsigned char>255 - s.counter, 0), RLEACCEL)
            s.counter += 2  # Increase the counter to progressively reduce alpha

        else:
            # Remove the pixel/block if it is outside the screen boundaries
            vertex_array_.remove(s)





# todo
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cdef void burst_into_memory_c(
        unsigned int n_,
        object sg_,
        object screenrect,
        bint warn_ = False,
        bint auto_n_ = False
):
    """
    Moves image pixel blocks into memory and tracks their locations over iterations.

    This function moves a set of pixels or blocks of pixels across the screen by adjusting
    their position incrementally. It can be used in conjunction with `rebuild_from_memory`
    to create the effect of an image exploding and then reforming from scattered pixel blocks.

    :param n_: Number of iterations. In each iteration, pixels or blocks move to a new
               location determined by their respective vectors.
    :param sg_: List or pygame Sprite group containing objects with `rect` and `vector` attributes.
                - `rect`: Defines the position and boundaries of the pixel block.
                - `vector`: Determines the direction and movement of the block.
    :param screenrect: A `pygame.Rect` object representing the display area.
    :param warn_: If True, raises a warning if any pixels are still visible after the movement.
                  Ignored if `auto_n_` is True.
    :param auto_n_: If True, overrides `n_` and automatically determines the necessary iterations
                    to move all pixels/blocks outside the screen bounds recursively.
    :return: None (void function).
    """
    assert n_ > 0, "\nArgument n_ must be > 0"

    cdef bint contain_rect

    # If auto_n_ is enabled, initialize with a single iteration and disable warnings
    if auto_n_:
        n_ = 1
        warn_ = False

    # Iterate through `n_` frames to move all pixel blocks
    for _ in range(n_):
        contain_rect = False  # Reset flag to check if any pixel block is still within bounds

        # Move each pixel block according to its vector
        for s in sg_:
            s.rect.topleft += s.vector  # Update position

            # Check if the block is still within the screen bounds
            if screenrect.contains(s.rect):
                contain_rect = True

    # If any pixel block remains within bounds and auto_n_ is enabled, recurse
    if contain_rect and auto_n_:
        burst_into_memory_c(
            n_,
            sg_,
            screenrect,
            warn_=warn_,
            auto_n_=auto_n_
        )

    # If warnings are enabled and some pixels remain visible, raise an error
    if warn_ and contain_rect:
        raise ValueError("\nburst_into_memory - Some pixels are still visible, increase n_.")


#todo
@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cdef void rebuild_from_memory_c(object screen_, list vertex_array_, unsigned char blend_=0):
    """
    Rebuilds an image by repositioning pixel blocks that have moved outside the screen boundaries.
    This function ensures that displaced pixels or pixel blocks return to their original positions
    when they have reached a certain threshold distance from their origin.

    :param screen_: Pygame.Surface object representing the game display.
    :param vertex_array_: List of objects (pixels or blocks of pixels) containing pre-defined attributes
        such as position, movement vector, and image.
    :param blend_: Unsigned char specifying the blend mode for rendering (e.g., additive blending).
    """

    cdef:
        screen_blit = screen_.blit  # Optimized local reference to the blit method for performance
        int s_org0, s_org1, s_0, s_1  # Integer variables to store original and current positions
        float s_r  # Squared distance from the original position (avoiding sqrt for performance)
        bint s_stop  # Boolean flag to check if a block has stopped moving

    screenrect = screen_.get_rect()
    screenrect_contains = screenrect.contains  # Optimized local reference for boundary checking

    # Iterate over each pixel block in the vertex array
    for s in vertex_array_:
        s.rect.topleft -= s.vector  # Apply movement vector to update position
        s_rect = s.rect
        s_stop = s.stop

        # Check if the block is still in motion
        if not s_stop:
            s_org0, s_org1 = s.org[0], s.org[1]  # Original coordinates
            s_0, s_1 = s_rect.topleft[0], s_rect.topleft[1]  # Current coordinates

            # Calculate squared distance from origin to avoid performance-heavy sqrt operation
            s_r = ((s_org0 - s_0) * (s_org0 - s_0) + (s_org1 - s_1) * (s_org1 - s_1))

            # If the block is close to its original position, stop its movement
            if s_r < <float>8.0:
                s.vector = Vector2(<float>0.0, <float>0.0)  # Reset movement
                s_0, s_1 = s_org0, s_org1  # Snap to original position
                s_stop = True  # Mark as stopped

        # Only draw the block if it is within the screen boundaries
        if screenrect_contains(s_rect):
            screen_blit(s.image, s_rect, special_flags=blend_)  # Render the pixel block


