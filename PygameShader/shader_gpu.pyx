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



from PygameShader.config import __VERSION__

import warnings

from PygameShader.shader cimport heatmap_c
from PygameShader.shader import shader_bloom_fast1
from PygameShader.misc cimport is_type_memoryview

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ImportWarning)

try:
    import numpy
    from numpy import empty, uint8, int16, float32, asarray, linspace, \
        ascontiguousarray, zeros, uint16, uint32, int32, int8
except ImportError:
    raise ImportError("\n<numpy> library is missing on your system."
          "\nTry: \n   C:\\pip install numpy on a window command prompt.")

cimport numpy as np
np.import_array()


try:
    cimport cython
    from cython.parallel cimport prange

except ImportError:
    raise ImportError("\n<cython> library is missing on your system."
          "\nTry: \n   C:\\pip install cython on a window command prompt.")

import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"

# PYGAME IS REQUIRED
try:
    import pygame
    from pygame import Color, Surface, SRCALPHA, RLEACCEL, BufferProxy, HWACCEL, HWSURFACE, \
    QUIT, K_SPACE, BLEND_RGB_ADD, Rect, BLEND_RGB_MAX, BLEND_RGB_MIN
    from pygame.surfarray import pixels3d, array_alpha, pixels_alpha, array3d, \
        make_surface, blit_array, pixels_red, \
    pixels_green, pixels_blue
    from pygame.image import frombuffer, fromstring, tostring
    from pygame.math import Vector2
    from pygame import _freetype
    from pygame._freetype import STYLE_STRONG, STYLE_NORMAL
    from pygame.transform import scale, smoothscale, rotate, scale2x
    from pygame.pixelcopy import array_to_surface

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

try:
    import cupy
    import cupy as cp
    import cupyx.scipy.ndimage
    from cupyx.scipy import ndimage
except ImportError:
    raise ImportError("\n<cupy> library is missing on your system."
          "\nTry: \n   C:\\pip install cupy on a window command prompt.")

from libc.stdlib cimport malloc, free

from libc.math cimport sqrtf as sqrt, atan2f as atan2, sinf as sin,\
    cosf as cos, nearbyintf as nearbyint, expf as exp, powf as pow, floorf as floor, \
roundf as round_c, fminf as fmin, fmaxf as fmax
from libc.string cimport memcpy



DEF ONE_255 = 1.0/255.0

CP_VERSION = cupy.__version__
GPU_DEVICE = cupy.cuda.Device()

# https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#compute-capabilities
# Maximum number of resident grids per device (Concurrent Kernel Execution)
COMPUTE_CAPABILITY = {
    '35':32,  '37':32,  '50':32,  '52':32,	'53':16,
    '60':128, '61':32,  '62':16,  '70':128, '72':16,
    '75':128, '80':128, '86':128, '87':128
}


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
cpdef long long int get_gpu_free_mem():
    """
    Return the amount of currently available free memory on the GPU.

    The function queries the active GPU device and retrieves its current
    memory information. The first value returned by ``GPU_DEVICE.mem_info``
    corresponds to the amount of free device memory.

    Returns
    -------
    long long int
        Free GPU device memory in bytes.

    Notes
    -----
    The returned value represents the GPU memory currently reported as
    available by the device/context. It is not the amount of memory
    allocated by the current application.

    Examples
    --------
    >>> free_mem = get_gpu_free_mem()
    >>> print(f"Available GPU memory: {free_mem / (1024 ** 2):.2f} MB")
    """

    # GPU_DEVICE.mem_info returns:
    #   [0] -> free GPU memory in bytes
    #   [1] -> total GPU memory in bytes
    #
    # Return only the currently available free memory.
    return <long long int>GPU_DEVICE.mem_info[0]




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
cpdef long long int get_gpu_maxmem():
    """
    Return the total memory capacity of the GPU.

    The function queries the active GPU device and retrieves its total
    available device memory. The second value returned by
    ``GPU_DEVICE.mem_info`` corresponds to the total VRAM capacity.

    Returns
    -------
    long long int
        Total GPU memory capacity in bytes.

    Notes
    -----
    The returned value represents the total physical VRAM capacity
    reported by the GPU device. It is independent of the amount of
    memory currently allocated by the application.

    Examples
    --------
    >>> total_mem = get_gpu_maxmem()
    >>> print(f"Total GPU memory: {total_mem / (1024 ** 2):.2f} MB")
    """

    # GPU_DEVICE.mem_info returns:
    #   [0] -> free GPU memory in bytes
    #   [1] -> total GPU memory in bytes
    #
    # Return the total GPU memory capacity.
    return <long long int>GPU_DEVICE.mem_info[1]




# GPU PCI bus ID
#
# Returns the PCI bus identifier of the GPU in the following format:
#     [domain]:[bus]:[device].[function]
#
# Domain, bus, device, and function are represented as hexadecimal
# values. For example:
#     0000:01:00.0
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
cpdef str get_gpu_pci_bus_id():
    """
    Return the PCI Bus ID of the GPU.

    The function queries the active GPU device and returns its PCI bus
    identifier. The PCI Bus ID uniquely identifies the GPU's location
    on the system PCI bus and is particularly useful for multi-GPU
    configurations, device identification, debugging, and device
    management.

    Returns
    -------
    str
        PCI Bus ID of the GPU in the format
        ``[domain]:[bus]:[device].[function]``.

        Example:
            ``"0000:01:00.0"``

    Notes
    -----
    The domain, bus, device, and function components are represented
    as hexadecimal values.

    Examples
    --------
    >>> pci_id = get_gpu_pci_bus_id()
    >>> print(f"GPU PCI Bus ID: {pci_id}")
    GPU PCI Bus ID: 0000:01:00.0
    """

    # Return the PCI bus identifier reported by the GPU device.
    return GPU_DEVICE.pci_bus_id





# GPU compute capability
#
# The compute capability is represented by a string containing the
# major and minor architecture indices without a separator.
#
# For example:
#     Compute capability 3.5 -> "35"
#     Compute capability 7.5 -> "75"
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
cpdef str get_compute_capability():
    """
    Return the compute capability of the GPU.

    The compute capability identifies the CUDA architecture supported
    by the active GPU device. It is represented by a string containing
    the major and minor compute capability indices.

    Returns
    -------
    str
        GPU compute capability represented as a string in the
        ``major.minor`` format.

        For example:
            Compute capability ``7.5`` -> ``"7.5"``

    Notes
    -----
    The value returned by ``GPU_DEVICE.compute_capability`` may be
    represented without a separator between the major and minor
    indices, depending on the underlying GPU API.

    Examples
    --------
    >>> capability = get_compute_capability()
    >>> print(f"GPU Compute Capability: {capability}")
    GPU Compute Capability: 7.5
    """

    # Return the compute capability reported by the GPU device.
    return GPU_DEVICE.compute_capability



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
cpdef unsigned int get_max_grid_per_block():
    """
    Return the maximum number of resident grid blocks per multiprocessor.

    The value is determined from the compute capability of the active
    GPU device and is retrieved from the ``COMPUTE_CAPABILITY`` lookup
    table.

    Returns
    -------
    unsigned int
        Maximum number of simultaneously resident blocks that can be
        scheduled on a single multiprocessor for the GPU architecture.

    Notes
    -----
    The returned value depends on the GPU's compute capability.

    This value represents a per-multiprocessor block residency limit.
    It should not be confused with the maximum number of blocks that
    can be specified in a CUDA grid launch.

    Examples
    --------
    >>> max_blocks = get_max_grid_per_block()
    >>> print(f"Max resident blocks per multiprocessor: {max_blocks}")
    """

    # Retrieve the maximum number of resident blocks per multiprocessor
    # for the compute capability of the active GPU.
    return <unsigned int>COMPUTE_CAPABILITY[get_compute_capability()]


# USED BY grid_block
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
cdef list get_divisors(const unsigned int n):
    """
    Return all positive proper divisors of an integer.

    A proper divisor is a positive integer that divides ``n`` exactly,
    excluding ``n`` itself. The function searches from ``1`` through
    ``n // 2`` because no proper divisor of ``n`` can be greater than
    half of ``n``.

    Parameters
    ----------
    n : int
        Integer for which the proper divisors are computed.
        Must be a positive integer.

    Returns
    -------
    list[int]
        List containing all positive divisors of ``n``, excluding
        ``n`` itself.

    Notes
    -----
    - ``get_divisors(1)`` returns an empty list because ``1`` has no
      proper positive divisors.
    - Divisors are returned in ascending order.
    - The current implementation has a time complexity of ``O(n / 2)``,
      which is equivalent to ``O(n)``.
    - The function is used internally by ``grid_block``.

    Examples
    --------
    >>> get_divisors(12)
    [1, 2, 3, 4, 6]
    """

    # Store the proper divisors found during the search.
    divisors = []

    # Search all possible proper divisors from 1 through n // 2.
    # No proper divisor can be greater than n / 2.
    for i in range(1, (n // 2) + 1):

        # A zero remainder means that i divides n exactly.
        if n % i == 0:
            divisors.append(i)

    return divisors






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
cpdef grid_block(
        const Py_ssize_t w,
        const Py_ssize_t h
):
    """
    Automatically compute grid and block sizes for GPU execution.

    The function determines the largest valid block dimensions that
    evenly divide the supplied width and height. Each block dimension
    is limited to a maximum of 32 threads. The corresponding grid
    dimensions are then calculated from the selected block dimensions.

    Parameters
    ----------
    w : Py_ssize_t
        Width of the computational domain. Must be greater than zero.

    h : Py_ssize_t
        Height of the computational domain. Must be greater than zero.

    Returns
    -------
    tuple
        A tuple containing ``(grid, block)``.

        ``grid``
            Tuple ``(grid_y, grid_x)`` containing the number of blocks
            in the Y and X dimensions.

        ``block``
            Tuple ``(block_y, block_x)`` containing the number of
            threads in the Y and X dimensions of each block.

            Note that both tuples intentionally use ``(Y, X)`` ordering.
            This is the opposite of the conventional CUDA ordering,
            which is ``(X, Y)``. The reversed ordering is retained by
            this function for consistency with the array and image
            coordinate conventions used by the surrounding code.

            When passing the returned dimensions directly to a CUDA
            kernel, the dimensions must therefore be reversed:

                CUDA grid  = ``(grid_x, grid_y)``
                CUDA block = ``(block_x, block_y)``

    Raises
    ------
    AssertionError
        If ``w`` or ``h`` is less than or equal to zero.

    AssertionError
        If the computed grid and block dimensions do not exactly
        cover the supplied width and height.

    Notes
    -----
    The function first determines the proper divisors of ``w`` and
    ``h``. The dimensions are divided by these divisors to generate
    possible block sizes.

    Because the divisors are returned in ascending order, the
    resulting block sizes are ordered in descending order. Therefore,
    ``valid_blocks_*[0]`` contains the largest valid block dimension.

    Only block dimensions less than or equal to 32 are considered.

    The selected block dimensions exactly divide the corresponding
    computational dimensions, ensuring that no partial blocks are
    required.

    Examples
    --------
    >>> grid, block = grid_block(128, 64)
    >>> print(grid, block)
    (2, 4) (32, 32)

    The returned values use ``(Y, X)`` ordering:

    ``grid = (grid_y, grid_x) = (2, 4)``
    ``block = (block_y, block_x) = (32, 32)``

    Therefore, the equivalent CUDA launch dimensions are:

    ``grid = (4, 2)``
    ``block = (32, 32)``
    """

    # Validate the computational domain dimensions.
    assert w > 0, "Width (w) must be greater than zero."
    assert h > 0, "Height (h) must be greater than zero."

    # Get proper divisors of w and h.
    #
    # get_divisors() returns divisors in ascending order.
    divisors_w = numpy.array(
        get_divisors(w),
        dtype=numpy.int32
    )

    divisors_h = numpy.array(
        get_divisors(h),
        dtype=numpy.int32
    )

    # Compute possible block dimensions.
    #
    # Since the divisors are ascending, these block dimensions
    # are ordered from largest to smallest.
    possible_blocks_w = w // divisors_w
    possible_blocks_h = h // divisors_h

    # Keep only block dimensions that do not exceed 32 threads.
    valid_blocks_w = possible_blocks_w[
        possible_blocks_w <= 32
        ]

    valid_blocks_h = possible_blocks_h[
        possible_blocks_h <= 32
        ]

    # Select the largest valid block dimensions.
    #
    # valid_blocks_* is descending, so index 0 is the largest
    # valid block dimension.
    block_x = int(numpy.maximum(1, valid_blocks_w[0]))
    block_y = int(numpy.maximum(1, valid_blocks_h[0]))

    # Compute the corresponding grid dimensions.
    grid_x = w // block_x
    grid_y = h // block_y

    # Verify that the grid and block dimensions exactly cover
    # the computational domain.
    assert (
            block_y * grid_y == h
    ), (
        f"Invalid grid {(grid_y, grid_x)} or "
        f"block {(block_y, block_x)}, adjust manually."
    )

    assert (
            block_x * grid_x == w
    ), (
        f"Invalid grid {(grid_y, grid_x)} or "
        f"block {(block_y, block_x)}, adjust manually."
    )

    return (grid_y, grid_x), (block_y, block_x)




volume = ["", "K", "M", "G", "T", "P", "E", "Z", "Y"]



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
def conv(v):
    """
    Convert a numeric value to a human-readable size.

    The value is repeatedly divided by 1024 until it is smaller than
    1024 or the largest available unit is reached.

    Parameters
    ----------
    v : int or float
        Value to convert, typically representing a memory or data size
        in bytes.

    Returns
    -------
    str
        Human-readable value followed by its corresponding unit,
        rounded to three decimal places.

    Notes
    -----
    Binary units are used:

    - 1024 B  = 1 KB
    - 1024 KB = 1 MB
    - 1024 MB = 1 GB
    - 1024 GB = 1 TB
    - 1024 TB = 1 PB

    The ``volume`` sequence must contain the units in ascending order,
    starting with ``B``.

    Examples
    --------
    >>> conv(512)
    '512 B'

    >>> conv(1024)
    '1.0 KB'

    >>> conv(1048576)
    '1.0 MB'

    >>> conv(123456789)
    '117.738 MB'
    """

    # Start with the smallest unit.
    unit_index = 0

    # Scale the value by powers of 1024 until the appropriate
    # human-readable unit is reached.
    while v >= 1024 and unit_index < len(volume) - 1:
        v /= 1024.0
        unit_index += 1

    # Return the scaled value with its corresponding unit.
    return f"{round(v, 3)} {volume[unit_index]}"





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
cpdef grid_and_block_info(
    const Py_ssize_t w,
    const Py_ssize_t h
):
    """
    Calculate, validate, and display detailed CUDA grid and block information.

    The function uses ``grid_block()`` to determine the largest valid
    block dimensions for the supplied computational domain. The resulting
    grid and block dimensions are validated to ensure that they exactly
    cover the specified width and height.

    Parameters
    ----------
    w : Py_ssize_t
        Width of the computational domain. Must be greater than zero.

    h : Py_ssize_t
        Height of the computational domain. Must be greater than zero.

    Returns
    -------
    None
        The function only displays the calculated CUDA configuration.

    Raises
    ------
    ValueError
        If ``w`` or ``h`` is less than or equal to zero.

    ValueError
        If the calculated grid and block dimensions do not exactly
        cover the computational domain.

    Notes
    -----
    ``grid_block()`` returns dimensions in the following order::

        (grid_y, grid_x), (block_y, block_x)

    This ordering is the opposite of the native CUDA convention,
    which expects dimensions in X, Y order::

        (grid_x, grid_y), (block_x, block_y)

    The dimensions displayed by this function are therefore labelled
    explicitly as ``X`` and ``Y``.

    The total number of CUDA blocks is calculated as::

        grid_x * grid_y

    The number of CUDA threads contained in each block is calculated as::

        block_x * block_y

    The total number of CUDA threads launched is calculated as::

        grid_x * grid_y * block_x * block_y

    Because the selected grid and block dimensions exactly cover the
    computational domain, the total number of CUDA threads is equal
    to ``w * h``.

    Examples
    --------
    >>> grid_and_block_info(1920, 1080)

    CUDA COMPUTATIONAL DOMAIN
        Width                 : 1920 pixels
        Height                : 1080 pixels
        Total pixels          : 2073600

    CUDA GRID
        Grid Y                : 34 blocks
        Grid X                : 60 blocks
        Total CUDA blocks     : 2040 blocks

    CUDA BLOCK
        Block Y               : 32 threads
        Block X               : 32 threads
        Threads per block     : 1024 threads

    CUDA EXECUTION
        Total CUDA threads    : 2088960 threads
        Threads per pixel     : 1
    """

    # Validate the computational domain dimensions.
    if w <= 0:
        raise ValueError(
            "Width (w) must be greater than zero."
        )

    if h <= 0:
        raise ValueError(
            "Height (h) must be greater than zero."
        )

    cdef:
        Py_ssize_t total_pixels
        Py_ssize_t number_of_blocks
        Py_ssize_t threads_per_block
        Py_ssize_t total_threads

    # Compute the GPU grid and block configuration.
    #
    # grid_block() returns:
    #     grid  = (grid_y, grid_x)
    #     block = (block_y, block_x)
    grid, block = grid_block(w, h)

    # Verify that the Y dimension is completely covered by
    # the selected block and grid dimensions.
    if block[0] * grid[0] != h:
        raise ValueError(
            "\nInvalid grid or block values; "
            "you may want to set grid and block manually."
        )

    # Verify that the X dimension is completely covered by
    # the selected block and grid dimensions.
    if block[1] * grid[1] != w:
        raise ValueError(
            "\nInvalid grid or block values; "
            "you may want to set grid and block manually."
        )

    # Calculate the total number of pixels in the computational domain.
    total_pixels = w * h

    # Calculate the total number of CUDA blocks.
    number_of_blocks = grid[0] * grid[1]

    # Calculate the number of CUDA threads contained in each block.
    threads_per_block = block[0] * block[1]

    # Calculate the total number of CUDA threads launched.
    total_threads = number_of_blocks * threads_per_block

    print(
        "\nCUDA COMPUTATIONAL DOMAIN"
        "\n    Width                 : {w:d} pixels"
        "\n    Height                : {h:d} pixels"
        "\n    Total pixels          : {total_pixels:d}"
        .format(
            w=w,
            h=h,
            total_pixels=total_pixels
        )
    )

    print(
        "\nCUDA GRID"
        "\n    Grid Y                : {grid_y:d} blocks"
        "\n    Grid X                : {grid_x:d} blocks"
        "\n    Total CUDA blocks     : {number_of_blocks:d} blocks"
        .format(
            grid_y=grid[0],
            grid_x=grid[1],
            number_of_blocks=number_of_blocks
        )
    )

    print(
        "\nCUDA BLOCK"
        "\n    Block Y               : {block_y:d} threads"
        "\n    Block X               : {block_x:d} threads"
        "\n    Threads per block     : {threads_per_block:d}"
        .format(
            block_y=block[0],
            block_x=block[1],
            threads_per_block=threads_per_block
        )
    )

    print(
        "\nCUDA EXECUTION"
        "\n    Total CUDA threads    : {total_threads:d}"
        "\n    Threads per pixel     : 1"
        .format(
            total_threads=total_threads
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
cpdef get_gpu_info():
    """
    Display detailed information about the active GPU device.

    The function retrieves and displays GPU identification, CUDA
    environment information, memory usage, compute capability,
    multiprocessor resources, thread limits, grid and block limits,
    shared memory, register limits, clock frequencies, memory bus
    information, and PCI identification.

    Returns
    -------
    None
        The function only displays GPU information to the console.

    Notes
    -----
    GPU memory is displayed both as a raw byte count and using the
    human-readable ``conv()`` function.

    The CUDA runtime and driver versions are returned as integer
    versions by the CUDA Runtime API and are converted to the
    conventional ``major.minor`` representation.

    Device properties are queried once using
    ``cupy.cuda.runtime.getDeviceProperties()``.

    Examples
    --------
    >>> get_gpu_info()
    """

    # ------------------------------------------------------------------
    # DEVICE IDENTIFICATION
    # ------------------------------------------------------------------
    device_id = GPU_DEVICE.id
    properties = cp.cuda.runtime.getDeviceProperties(device_id)
    gpu_name = properties["name"]

    if isinstance(gpu_name, bytes):
        gpu_name = gpu_name.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------
    # CUDA / DRIVER INFORMATION
    # ------------------------------------------------------------------
    runtime_version = cp.cuda.runtime.runtimeGetVersion()
    driver_version = cp.cuda.runtime.driverGetVersion()

    runtime_major = runtime_version // 1000
    runtime_minor = (runtime_version % 1000) // 10
    driver_major = driver_version // 1000
    driver_minor = (driver_version % 1000) // 10

    # ------------------------------------------------------------------
    # GPU MEMORY
    # ------------------------------------------------------------------
    free_memory, total_memory = GPU_DEVICE.mem_info
    used_memory = total_memory - free_memory

    if total_memory > 0:
        memory_utilization = (
                (<double>used_memory / <double>total_memory)
                * <double>100.0
        )
    else:
        memory_utilization = <double>0.0

    # ------------------------------------------------------------------
    # COMPUTE CAPABILITY
    # ------------------------------------------------------------------
    compute_capability = GPU_DEVICE.compute_capability

    # ------------------------------------------------------------------
    # GPU PROCESSOR INFORMATION
    # ------------------------------------------------------------------
    sm_count = properties["multiProcessorCount"]
    warp_size = properties["warpSize"]
    max_threads_sm = properties["maxThreadsPerMultiProcessor"]
    max_blocks_sm = properties.get(
        "maxBlocksPerMultiProcessor",
        get_max_grid_per_block()
    )

    # ------------------------------------------------------------------
    # THREAD / GRID / BLOCK LIMITS
    # ------------------------------------------------------------------
    max_threads_block = properties["maxThreadsPerBlock"]
    max_threads_dim = properties["maxThreadsDim"]
    max_grid_size = properties["maxGridSize"]

    # ------------------------------------------------------------------
    # SHARED MEMORY / REGISTER RESOURCES
    # ------------------------------------------------------------------
    shared_memory_block = properties["sharedMemPerBlock"]
    shared_memory_sm = properties["sharedMemPerMultiprocessor"]
    registers_block = properties["regsPerBlock"]
    registers_sm = properties["regsPerMultiprocessor"]

    # ------------------------------------------------------------------
    # CLOCK / MEMORY BUS INFORMATION
    # ------------------------------------------------------------------
    core_clock_mhz = properties["clockRate"] / 1000.0
    memory_clock_mhz = properties["memoryClockRate"] / 1000.0
    memory_bus_width = properties["memoryBusWidth"]

    # ------------------------------------------------------------------
    # PCI INFORMATION
    # ------------------------------------------------------------------
    pci_bus_id = get_gpu_pci_bus_id()

    # ------------------------------------------------------------------
    # DEVICE FEATURES
    # ------------------------------------------------------------------
    ecc_enabled = properties.get("ECCEnabled", 0)
    unified_addressing = properties.get("unifiedAddressing", 0)
    concurrent_kernels = properties.get("concurrentKernels", 0)

    # ------------------------------------------------------------------
    # DISPLAY
    # ------------------------------------------------------------------
    print(
        "\n"
        "+----------------------------------------------------------+\n"
        "|                    GPU INFORMATION                       |\n"
        "+----------------------------------------------------------+"
    )

    # Device identification.
    print("GPU DEVICE            : %d" % device_id)
    print("GPU NAME              : %s" % gpu_name)
    print("GPU PCI BUS ID        : %s" % pci_bus_id)
    print("GPU COMPUTE CAPABILITY: %s" % compute_capability)

    # CUDA environment.
    print("\nCUDA RUNTIME          : %d.%d" % (
        runtime_major,
        runtime_minor
    ))
    print("CUDA DRIVER           : %d.%d" % (
        driver_major,
        driver_minor
    ))
    print("CUPY VERSION          : %s" % CP_VERSION)

    # Memory information.
    print("\nGPU MEMORY")
    print("  FREE                : %s" % conv(free_memory))
    print("  USED                : %s" % conv(used_memory))
    print("  TOTAL               : %s" % conv(total_memory))
    print("  UTILIZATION         : %.2f %%" % memory_utilization)

    # Processor information.
    print("\nGPU PROCESSORS")
    print("  SM COUNT            : %d" % sm_count)
    print("  WARP SIZE           : %d" % warp_size)
    print("  MAX THREADS/SM      : %d" % max_threads_sm)
    print("  MAX BLOCKS/SM       : %d" % max_blocks_sm)

    # Thread and launch limits.
    print("\nGPU THREAD LIMITS")
    print("  MAX THREADS/BLOCK   : %d" % max_threads_block)
    print("  MAX BLOCK DIM       : (%d, %d, %d)" % (
        max_threads_dim[0],
        max_threads_dim[1],
        max_threads_dim[2]
    ))
    print("  MAX GRID DIM        : (%d, %d, %d)" % (
        max_grid_size[0],
        max_grid_size[1],
        max_grid_size[2]
    ))

    # Shared memory and registers.
    print("\nGPU RESOURCES")
    print("  SHARED MEM/BLOCK    : %s" % conv(shared_memory_block))
    print("  SHARED MEM/SM       : %s" % conv(shared_memory_sm))
    print("  REGISTERS/BLOCK     : %d" % registers_block)
    print("  REGISTERS/SM        : %d" % registers_sm)

    # Clock and memory subsystem.
    print("\nGPU CLOCKS")
    print("  CORE CLOCK          : %.0f MHz" % core_clock_mhz)
    print("  MEMORY CLOCK        : %.0f MHz" % memory_clock_mhz)
    print("  MEMORY BUS          : %d bits" % memory_bus_width)

    # Feature flags.
    print("\nGPU FEATURES")
    print("  ECC                 : %s" % (
        "Enabled" if ecc_enabled else "Disabled"
    ))
    print("  UNIFIED ADDRESSING  : %s" % (
        "Yes" if unified_addressing else "No"
    ))
    print("  CONCURRENT KERNELS  : %s" % (
        "Yes" if concurrent_kernels else "No"
    ))

    print(
        "+----------------------------------------------------------+"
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
cpdef tuple validate_cuda_parameters(
    object surface_,
    tuple block_,
    tuple grid_
):
    """
    Validate the parameters required by a CUDA image-processing operation.

    Parameters
    ----------
    surface_ : pygame.Surface
        Source or destination surface. The surface must use either
        3 bytes per pixel (24-bit RGB) or 4 bytes per pixel
        (32-bit RGB/RGBA) and must have non-zero dimensions.

    block_ : tuple
        CUDA thread-block dimensions. Must be a 2-element tuple
        containing the block dimensions `(x, y)`.

    grid_ : tuple
        CUDA grid dimensions. Must be a 2-element tuple containing
        the grid dimensions `(x, y)`.

    Raises
    ------
    TypeError
        If `surface_` is not a pygame.Surface, or if `block_` or
        `grid_` does not contain exactly two elements.

    ValueError
        If the surface pixel format is unsupported, if `block_` or
        `grid_` is None, or if the surface has invalid dimensions.

    Notes
    -----
    This function validates the basic Python-level parameters used
    to configure CUDA image-processing operations. It does not
    validate the individual values contained in `block_` and
    `grid_`.
    """

    # Validate that the input object is a pygame.Surface.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            f"Argument `surface_` must be a pygame.Surface, "
            f"got {type(surface_)}."
        )

    cdef unsigned char bytesize

    # Get the number of bytes used to represent each pixel.
    bytesize = surface_.get_bytesize()

    # Only 24-bit RGB and 32-bit RGB/RGBA surfaces are supported.
    if bytesize not in (3, 4):
        raise ValueError(
            f"Argument `surface_` must have 3 or 4 bytes per pixel, "
            f"got {bytesize}."
        )

    # Validate that CUDA grid dimensions were provided.
    if grid_ is None:
        raise ValueError(
            "grid_ cannot be None; expected a tuple containing "
            "two positive integers (x, y)."
        )

    # CUDA grid dimensions must contain exactly two elements.
    if len(grid_) != 2:
        raise TypeError(
            f"grid_ must be a tuple of two positive integers (x, y), "
            f"got {grid_!r}."
        )

    # Validate that CUDA block dimensions were provided.
    if block_ is None:
        raise ValueError(
            "block_ cannot be None; expected a tuple containing "
            "two positive integers (x, y)."
        )

    # CUDA block dimensions must contain exactly two elements.
    if len(block_) != 2:
        raise TypeError(
            f"block_ must be a tuple of two positive integers (x, y), "
            f"got {block_!r}."
        )

    cdef Py_ssize_t w, h

    # Get the surface dimensions.
    w, h = surface_.get_size()

    # Reject surfaces with zero or negative dimensions.
    if w < 1 or h < 1:
        raise ValueError(
            f"Surface width and height must be greater than zero! "
            f"Got w={w}, h={h}."
        )

    return w, h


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
cpdef object invert_gpu(object surface_):
    """
    Perform GPU-accelerated color inversion on a Pygame surface.

    The pixel buffer of the source `pygame.Surface` is exposed as a 1D
    unsigned-byte memoryview and transferred to the GPU using CuPy.
    Each byte is inverted using the operation::

        inverted_value = 255 - value

    The resulting GPU array is synchronized, converted back to bytes, and
    used to create a new Pygame surface. The original surface is not modified.

    Parameters
    ----------
    surface_ : pygame.Surface
        Source Pygame surface containing the image to invert.
        Both 24-bit (BGR) and 32-bit (BGRA) surfaces are supported.

    Returns
    -------
    pygame.Surface
        A new Pygame surface containing the inverted image.
        The pixel format is selected according to the source surface:
        ``"BGR"`` for 24-bit surfaces and ``"BGRA"`` for 32-bit surfaces.

    Raises
    ------
    TypeError
        If `surface_` is not a `pygame.Surface` instance.

    ValueError
        If the surface pixel buffer cannot be referenced as a 1D array,
        or if the surface has a zero-length pixel buffer.

    Notes
    -----
    - Pixel inversion is performed entirely on the GPU using CuPy.
    - The source Pygame surface is never modified.
    - The operation processes all bytes in the surface buffer, including
      the alpha channel for 32-bit surfaces.
    - GPU synchronization is performed before the result is converted
      back to a CPU byte string.
    - The function assumes the surface uses a 24-bit BGR or 32-bit BGRA
      pixel layout.

    Examples
    --------
    >>> import pygame
    >>> surface = pygame.image.load("image.png").convert()
    >>> inverted_surface = invert_gpu(surface)
    >>> pygame.image.save(inverted_surface, "inverted_image.png")
    """

    # Validate the input type explicitly.
    # `assert` should not be used for argument validation because Python
    # can disable assertions when running with optimization enabled.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            "\nArgument surface_ must be a pygame.Surface type, got %s "
            % type(surface_)
        )

    cdef Py_ssize_t bytesize, w, h

    # Retrieve the surface pixel format and dimensions.
    bytesize = surface_.get_bytesize()
    w, h = surface_.get_size()

    cdef unsigned char [::1] cpu_array

    # Expose the Pygame surface pixel buffer as a 1D unsigned-byte view.
    # This avoids creating an intermediate Python-level pixel array.
    try:
        cpu_array = surface_.get_buffer()
    except Exception as e:
        raise ValueError(
            "\nCannot reference source pixels into a 1D array.\n%s"
            % e
        )

    cdef:
        # Determine the total number of bytes available in the pixel buffer.
        Py_ssize_t length = len(cpu_array)

    # Reject an empty pixel buffer before transferring it to the GPU.
    if length == 0:
        raise ValueError(
            "Argument `surface_` cannot have null length."
        )

    # Transfer the CPU pixel buffer to the GPU and invert every byte.
    #
    # XOR with 0xFF flips all 8 bits:
    #     0x00 -> 0xFF
    #     0xFF -> 0x00
    #     0x55 -> 0xAA
    #
    # This is equivalent to:
    #     255 - value
    #
    # but expresses the operation directly as a bitwise inversion.
    gpu_array = cp.asarray(cpu_array, copy=False)
    gpu_array ^= 0xff

    # Reconstruct a new Pygame surface from the processed pixel data.
    # 24-bit surfaces use BGR, while 32-bit surfaces use BGRA.
    return pygame.image.frombuffer(
        gpu_array.tobytes(),
        (w, h),
        "BGR" if bytesize == 3 else "BGRA"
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
cpdef void invert_gpu_inplace(object surface_):
    """
    Perform in-place GPU-accelerated color inversion on a Pygame surface.

    The pixel buffer of the supplied Pygame surface is transferred to the
    GPU using CuPy. Every byte is inverted using a bitwise XOR with
    ``0xFF`` and the resulting data is copied back into the original
    surface buffer.

    The operation modifies the supplied surface directly and does not
    create a second Pygame surface.

    Parameters
    ----------
    surface_ : pygame.Surface
        Pygame surface whose pixel data will be inverted.
        24-bit BGR and 32-bit BGRA surfaces are supported.

    Raises
    ------
    TypeError
        If `surface_` is not a `pygame.Surface` instance.

    ValueError
        If the surface pixel buffer cannot be exposed as a 1D array,
        or if the pixel buffer has zero length.

    Notes
    -----
    - Pixel inversion is performed on the GPU using CuPy.
    - The original surface is modified in-place.
    - ``value ^ 0xFF`` is used instead of ``255 - value``.
    - For 32-bit surfaces, the alpha byte is also inverted.
    - ``gpu_array.get()`` performs the required GPU-to-CPU synchronization.
    """

    # Validate the input explicitly rather than using `assert`.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            "\nArgument surface_ must be a pygame.Surface type, got %s"
            % type(surface_)
        )

    cdef Py_ssize_t length

    cdef unsigned char [::1] cpu_array

    # Obtain a 1D view of the Pygame surface pixel buffer.
    try:
        cpu_array = surface_.get_buffer()
    except Exception as e:
        raise ValueError(
            "\nCannot reference source pixels into a 1D array.\n%s"
            % e
        )

    length = len(cpu_array)

    if length == 0:
        raise ValueError(
            "Argument `surface_` cannot have null length."
        )

    # Transfer the pixel buffer to the GPU and invert every byte.
    gpu_array = cp.asarray(cpu_array, copy=False)
    gpu_array ^= 0xff
    # Transfer the result back to host memory.
    # `.get()` also waits for the GPU operation to complete.
    cdef const unsigned char [::1] arr = gpu_array.get()

    # Copy the inverted pixels directly into the original Pygame buffer.
    memcpy(
        &cpu_array[0],
        &arr[0],
        length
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
cpdef void invert_buffer_gpu(
    unsigned char [::1] bgr_array
):
    """
    Perform an in-place GPU-accelerated inversion of an 8-bit pixel buffer.

    The input buffer is transferred to the GPU using CuPy. Each byte is
    inverted using a bitwise XOR with ``0xFF`` and the resulting data is
    copied back into the original buffer.

    Parameters
    ----------
    bgr_array : unsigned char[::1]
        Mutable, contiguous 1D pixel buffer. The buffer may originate from
        a NumPy array, Python buffer object, or Cython memoryview.

    Raises
    ------
    ValueError
        If `bgr_array` has zero length.

    Notes
    -----
    - The operation modifies `bgr_array` in-place.
    - Pixel inversion is performed on the GPU using CuPy.
    - ``value ^ 0xFF`` is equivalent to ``255 - value`` for uint8 data.
    - Every byte is inverted, including alpha bytes if the buffer contains
      BGRA data.
    - ``gpu_array.get()`` performs the required GPU synchronization.
    """

    cdef Py_ssize_t length = len(bgr_array)

    # Reject an empty buffer before accessing its first element.
    if length == 0:
        raise ValueError(
            "Argument `bgr_array` buffer cannot be null."
        )

    # Transfer the input buffer to the GPU and invert every byte.
    #
    # XOR with 0xFF flips all eight bits:
    #
    #     0x00 -> 0xFF
    #     0xFF -> 0x00
    #     0x55 -> 0xAA
    #
    # CuPy performs this operation on the GPU.
    gpu_array = cp.asarray(bgr_array, copy=False) ^ 0xff

    # Copy the GPU result back to host memory.
    # `.get()` also waits for the CUDA operation to complete.
    cdef const unsigned char [::1] temp = gpu_array.get()

    # Copy the inverted data back into the original buffer.
    memcpy(
        &bgr_array[0],
        &temp[0],
        length
    )


@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cpdef void invert_rgb_array_inplace(
    rgb_array
):

    """
    Inverts the RGB values of an image (3D numpy array or memoryview) in place using GPU.

    This function performs an in-place inversion of the RGB channels in the input array.
    It operates on the assumption that the input `rgb_array` is a 3D numpy array or memoryview
    with shape (height, width, 3), where the last dimension represents the RGB color channels.

    **Note**: This operation is performed using GPU to speed up the computation.

    Parameters
    ----------
    rgb_array : numpy.ndarray or memoryview
        A 3D array or memoryview of shape (height, width, 3) containing the RGB values of the image.
        The dtype must be numpy.uint8. If `rgb_array` is a memoryview, it should be of compatible type.

    Raises
    ------
    TypeError
        If `rgb_array` is not a numpy.ndarray or memoryview.

    ValueError
        If the `rgb_array` is not of dtype numpy.uint8 or does not have 3 dimensions.
        If the width or height of the array is zero.

    Description
    -----------
    This function directly modifies the input `rgb_array` by inverting the RGB channels using
    GPU-accelerated operations. The inversion is done in place, meaning the original array will
    be updated. The GPU is used to perform the inversion efficiently.

    Example
    -------
    >>> import numpy as np
    >>> rgb_image = np.ones((100, 100, 3), dtype=np.uint8) * 255  # White image
    >>> invert_rgb_array_inplace(rgb_image)
    >>> print(rgb_image[0, 0])  # Should print [0, 0, 0] for a black pixel

    """

    if not (isinstance(rgb_array, numpy.ndarray) or is_type_memoryview(rgb_array)):
        raise TypeError(f"Argument rgb_array must be a numpy.ndarray "
                        f"or a memoryviewtype, got {type(rgb_array)}.")

    if isinstance(rgb_array, numpy.ndarray):
        if (<object>rgb_array).dtype != numpy.uint8:
            raise ValueError("\nArgument rgb_array datatype is invalid, "
                             "expecting numpy.uint8 got %s " % rgb_array.dtype)

        if (<object>rgb_array).ndim != 3:
            raise ValueError(f"Expecting 3 dimensions for rgb_array got {(<object>rgb_array).ndim}.")

    cdef:
        Py_ssize_t w, h, bytesize

    w, h, bytesize = (<object>rgb_array).shape

    if w == 0 or h == 0:
        raise ValueError("rgb_array width or height cannot be null!")

    gpu_array = cp.asarray(rgb_array)
    gpu_array ^= 0xff


    rgb_array[ :, :, 0 ] = gpu_array[ :, :, 0 ].get()
    rgb_array[ :, :, 1 ] = gpu_array[ :, :, 1 ].get()
    rgb_array[ :, :, 2 ] = gpu_array[ :, :, 2 ].get()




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
cpdef object sepia_gpu(object surface_):
    """
    Apply a Sepia shader to a Pygame surface and return a new RGB surface.

    The input surface can be either 24-bit RGB or 32-bit RGBA.
    The RGB pixel data is extracted from the source surface, transferred
    to the GPU, and processed using a GPU-based Sepia kernel.

    The processed image is returned as a new 24-bit RGB surface.
    Any alpha channel present in the source surface is discarded.

    Parameters
    ----------
    surface_ : pygame.Surface
        Source Pygame surface in 24-bit RGB or 32-bit RGBA format.

    Returns
    -------
    pygame.Surface
        A new 24-bit RGB surface with the Sepia effect applied.

    Raises
    ------
    TypeError
        If surface_ is not a pygame.Surface.

    ValueError
        If the surface is not 24-bit or 32-bit, if its dimensions are
        invalid, or if its RGB pixel data cannot be referenced.
    """

    # Validate the input object before accessing Pygame surface methods.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            "\nArgument surface_ must be a pygame.Surface "
            "type, got %s " % type(surface_)
        )

    # Pygame reports the pixel format in bytes per pixel.
    # 3 bytes = 24-bit RGB, 4 bytes = 32-bit RGBA.
    if surface_.get_bytesize() not in (3, 4):
        raise ValueError(
            "Surface must be 24-bit or 32-bit!"
        )

    cdef:
        unsigned char[:, :, :] cpu_array_
        Py_ssize_t w, h

    try:
        # Obtain a 3-channel RGB view of the source surface.
        # The resulting array uses Pygame's (width, height, channels) layout.
        cpu_array_ = surface_.get_view('3')

    except Exception as e:
        # Convert failures while creating the pixel view into a clear error.
        raise ValueError(
            "\nCannot reference source pixels into a 3D array.\n%s " % e
        )

    # Extract the surface dimensions from the RGB view.
    w, h = cpu_array_.shape[0], cpu_array_.shape[1]

    # Reject surfaces with invalid dimensions.
    if w < 1 or h < 1:
        raise ValueError(
            "Surface width and height cannot be null!"
        )

    # Create a CuPy array referencing the source pixel data.
    # No explicit CPU-side copy is requested at this stage.
    gpu_array = cp.asarray(
        cpu_array_,
        copy=False
    )

    # Apply the Sepia transformation to the RGB channels on the GPU.
    sepia_cupy(gpu_array)

    # Convert from Pygame's (width, height, RGB) layout to the
    # (height, width, RGB) layout expected by frombuffer().
    # Ensure the resulting GPU array is C-contiguous before transferring it.
    gpu_array = cp.ascontiguousarray(
        gpu_array.transpose(1, 0, 2)
    )

    # Transfer the processed RGB image back to CPU memory and create
    # a new 24-bit RGB Pygame surface from the resulting pixel buffer.
    return frombuffer(
        gpu_array.get(),
        (w, h),
        "RGB"
    )


# =============================================================================
# SEPIA GPU KERNEL
# =============================================================================
#
# Applies a Sepia transformation to uint8 RGB pixel values using integer
# fixed-point arithmetic instead of floating-point operations.
#
# INPUT
# -----
# r, g, b are uint8 RGB values in the range [0, 255].
#
# FIXED-POINT COEFFICIENTS
# ------------------------
# The standard Sepia transformation uses the following coefficients:
#
#     R' = R * 0.393 + G * 0.769 + B * 0.189
#     G' = R * 0.349 + G * 0.686 + B * 0.168
#     B' = R * 0.272 + G * 0.534 + B * 0.131
#
# The floating-point coefficients are scaled by 1024 (2^10) and rounded
# to integers:
#
#     0.393 * 1024 ≈ 402
#     0.769 * 1024 ≈ 787
#     0.189 * 1024 ≈ 194
#
#     0.349 * 1024 ≈ 357
#     0.686 * 1024 ≈ 702
#     0.168 * 1024 ≈ 172
#
#     0.272 * 1024 ≈ 279
#     0.534 * 1024 ≈ 547
#     0.131 * 1024 ≈ 134
#
# Because the coefficients are scaled by 1024, the accumulated result must
# be divided by 1024 after the multiplication. Since 1024 is a power of two,
# integer division can be replaced by a fast right shift:
#
#     value / 1024  ->  value >> 10
#
# ROUNDING
# --------
# Adding 512 (1024 / 2) before the right shift provides rounding to the
# nearest integer instead of truncating the fractional part:
#
#     (value + 512) >> 10
#
# OUTPUT
# ------
# The resulting values are clamped to the valid uint8 range [0, 255].
# The blue channel does not require an upper-bound clamp because its maximum
# possible value for uint8 RGB input remains below 255.
#
# =============================================================================

sepia_kernel = cp.ElementwiseKernel(
    'uint8 r, uint8 g, uint8 b',
    'uint8 rr, uint8 gg, uint8 bb',
    '''
    int r2 = (r * 402 + g * 787 + b * 194 + 512) >> 10;
    int g2 = (r * 357 + g * 702 + b * 172 + 512) >> 10;
    int b2 = (r * 279 + g * 547 + b * 134 + 512) >> 10;

    rr = r2 > 255 ? 255 : r2;
    gg = g2 > 255 ? 255 : g2;
    bb = b2;
    ''',
    'sepia_kernel'
)



#
# # Define a kernel to apply the Sepia effect to RGB pixel values using element-wise operations.
# sepia_kernel = cp.ElementwiseKernel(
#     'float32 r, float32 g, float32 b',
#     'float32 rr, float32 gg, float32 bb',
#
#     '''
#     // SEPIA RGB TRANSFORMATION
#     // Apply the Sepia tone effect to the RGB channels by combining them with specific weights.
#     // These formulas are based on a common Sepia transformation matrix.
#     rr = (r * (float)0.393 + g * (float)0.769 + b * (float)0.189) * (float)255.0;  // New red channel
#     gg = (r * (float)0.349 + g * (float)0.686 + b * (float)0.168) * (float)255.0;  // New green channel
#     bb = (r * (float)0.272 + g * (float)0.534 + b * (float)0.131) * (float)255.0;  // New blue channel
#
#     // CLAMPING RGB VALUES TO THE RANGE [0, 255]
#     // Ensure that the transformed pixel values are clamped to the valid range for an 8-bit image.
#     // This ensures that no value goes beyond the typical byte range (0 to 255).
#
#     // For red channel:
#     if ( rr > (float)255.0) { rr = (float)255.0; }  // If red is greater than 255, cap it to 255
#     else if ( rr < 0 ) { rr = (float)0.0; }  // If red is less than 0, set it to 0
#
#     // For green channel:
#     if ( gg > (float)255.0) { gg = (float)255.0; }  // If green is greater than 255, cap it to 255
#     else if ( gg < 0 ) { gg = (float)0.0; }  // If green is less than 0, set it to 0
#
#     // For blue channel:
#     if ( bb > (float)255.0) { bb = (float)255.0; }  // If blue is greater than 255, cap it to 255
#     else if ( bb < 0 ) { bb = (float)0.0; }  // If blue is less than 0, set it to 0
#
#     ''', 'sepia_kernel'
# )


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
cdef inline void sepia_cupy(object gpu_array_):
    """
    Apply a Sepia filter to an RGB image using a GPU-based elementwise kernel.

    The input image is expected to be a CuPy uint8 array with shape
    (width, height, 3), containing RGB pixel values in the range [0, 255].
    The three RGB channels are processed simultaneously and the resulting
    channels are written back to the input GPU array.

    Parameters
    ----------
    gpu_array_ : cupy.ndarray
        A 3D uint8 CuPy array with shape (width, height, 3).
        The array must contain RGB pixel data and reside on the GPU.

    Returns
    -------
    None
        The input GPU array is modified in place.
    """

    gpu_array_[:, :, 0], gpu_array_[:, :, 1], gpu_array_[:, :, 2] = (
        sepia_kernel(
            gpu_array_[:, :, 0],
            gpu_array_[:, :, 1],
            gpu_array_[:, :, 2]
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
cpdef void sepia_rgb_array_gpu(rgb_array):
    """
    Apply a Sepia filter in-place to an RGB image array using the GPU.

    This function processes a 3-channel RGB image by modifying the provided
    `numpy.ndarray` of shape (w, h, 3) containing uint8 RGB values. The Sepia
    effect is applied using a GPU-based kernel, and the transformed pixel
    values are copied back into the original array.

    The function expects the input array to contain RGB values in the uint8
    format. The image data is transferred from CPU memory to GPU memory,
    processed by the Sepia kernel, and then transferred back to CPU memory.

    The original `rgb_array` is modified in-place and no new image array
    is returned.

    :param rgb_array : numpy.ndarray
        A 3D numpy array with shape (w, h, 3), representing an RGB image.
        The array must have dtype numpy.uint8, with the three channels
        corresponding to Red, Green, and Blue.

    :return : void
        This function modifies the input `rgb_array` in-place and returns
        nothing.
    """

    # Check that the input is a NumPy array before accessing its
    # dtype and shape.
    if not isinstance(rgb_array, numpy.ndarray):
        raise TypeError(
            "\nArgument rgb_array must be of numpy.ndarray type, "
            "but got %s " % type(rgb_array)
        )

    # The Sepia GPU kernel operates on 8-bit unsigned RGB values.
    if rgb_array.dtype != numpy.uint8:
        raise ValueError(
            "\nArgument rgb_array must have dtype numpy.uint8, "
            "but got %s " % rgb_array.dtype
        )

    if rgb_array.ndim != 3:
        raise ValueError(
            "\nArgument rgb_array must be a 3-dimensional numpy.ndarray, "
            "but got %s dimensions " % rgb_array.ndim
        )

    if rgb_array.shape[2] not in (3, 4):
        raise ValueError(
            "\nArgument rgb_array must have 3 or 4 channels, "
            "but got %s " % rgb_array.shape[2]
        )

    cdef:
        Py_ssize_t w, h
        object rr, gg, bb

    # Extract the image width and height from the first two dimensions.
    # The expected array layout is (width, height, channels).
    w = rgb_array.shape[0]
    h = rgb_array.shape[1]

    # Reject images with an empty width or height.
    if w == 0 or h == 0:
        raise ValueError(
            "Image width or height cannot be zero!"
        )

    # Transfer the RGB image from CPU memory to GPU memory.
    # CuPy creates a GPU array containing the image data.
    gpu_array = cp.asarray(
        rgb_array,
        copy=False
    )

    # Apply the Sepia transformation independently to the
    # Red, Green, and Blue channels on the GPU.
    rr, gg, bb = sepia_kernel(
        gpu_array[:, :, 0],
        gpu_array[:, :, 1],
        gpu_array[:, :, 2]
    )

    # Transfer the processed channels back to CPU memory and write
    # them into the corresponding channels of the original array.
    # The input NumPy array is therefore modified in-place.
    rgb_array[:, :, 0] = rr.get()
    rgb_array[:, :, 1] = gg.get()
    rgb_array[:, :, 2] = bb.get()






sepia_buffer_kernel = cp.RawKernel(
    r'''
    /*
     * =========================================================================
     *                         SEPIA BUFFER KERNEL
     * =========================================================================
     *
     * Purpose
     * -------
     * Apply a Sepia transformation in-place to a packed BGR or BGRA image
     * buffer on the GPU.
     *
     * Input buffer
     * ------------
     * The input buffer contains unsigned 8-bit pixel components:
     *
     *     BGR  : B G R | B G R | B G R | ...
     *     BGRA : B G R A | B G R A | B G R A | ...
     *
     * The buffer is represented as a 1D array, while the image dimensions
     * are supplied separately through `w` and `h`.
     *
     * `bytesize` specifies the number of bytes occupied by each pixel:
     *
     *     bytesize = 3  -> BGR
     *     bytesize = 4  -> BGRA
     *
     * For BGRA images, the alpha channel is not modified.
     *
     * Thread mapping
     * --------------
     * Each CUDA thread is assigned one image position:
     *
     *     i = blockIdx.x * blockDim.x + threadIdx.x
     *     j = blockIdx.y * blockDim.y + threadIdx.y
     *
     * The kernel uses the supplied `(w, h)` indexing convention:
     *
     *     index = j * h + i
     *
     * The corresponding byte offset is:
     *
     *     index1 = j * h * bytesize + i * bytesize
     *
     * The three color components are then accessed as:
     *
     *     Blue  -> index1
     *     Green -> index1 + 1
     *     Red   -> index1 + 2
     *
     * Sepia transformation
     * --------------------
     * The standard Sepia transformation is:
     *
     *     R' = R * 0.393 + G * 0.769 + B * 0.189
     *     G' = R * 0.349 + G * 0.686 + B * 0.168
     *     B' = R * 0.272 + G * 0.534 + B * 0.131
     *
     * The input values are already uint8 values in the range [0, 255].
     * Therefore, no floating-point normalization is required.
     *
     * Fixed-point arithmetic
     * ----------------------
     * Floating-point coefficients are converted to integer coefficients
     * using a scale factor of 1024 (2^10):
     *
     *     0.393 * 1024 ~= 402
     *     0.769 * 1024 ~= 787
     *     0.189 * 1024 ~= 194
     *
     *     0.349 * 1024 ~= 357
     *     0.686 * 1024 ~= 702
     *     0.168 * 1024 ~= 172
     *
     *     0.272 * 1024 ~= 279
     *     0.534 * 1024 ~= 547
     *     0.131 * 1024 ~= 134
     *
     * Division by 1024 is performed with a right shift:
     *
     *     value >> 10
     *
     * Adding 512 before the shift performs rounding to the nearest integer:
     *
     *     (value + 512) >> 10
     *
     * This removes floating-point arithmetic from the Sepia calculation.
     *
     * Output
     * ------
     * The resulting RGB values are clamped to the valid uint8 range [0, 255]
     * before being written back to the input buffer.
     *
     * The output remains in BGR/BGRA order:
     *
     *     bgr_buffer[index1]     = Blue
     *     bgr_buffer[index1 + 1] = Green
     *     bgr_buffer[index1 + 2] = Red
     *
     * The alpha byte at `index1 + 3` is preserved when `bytesize == 4`.
     *
     * Memory behavior
     * ---------------
     * The transformation is performed in-place. No additional image buffer
     * is required by the CUDA kernel. Each thread reads one pixel, calculates
     * its three transformed color components, and writes them back to the
     * same pixel location.
     * =========================================================================
     */

    extern "C" __global__ __forceinline__

    void sepia_buffer_kernel(
        const int w,
        const int h,
        unsigned char * bgr_buffer,
        const unsigned short int bytesize
    )
    {
        // Calculate the current thread position in the 2D CUDA grid.
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        const int j = blockIdx.y * blockDim.y + threadIdx.y;

        // Maximum number of pixel positions in the image.
        const int t_max = w * h;

        // Calculate the current pixel index using the buffer's
        // (w, h) indexing convention.
        const int index = j * h + i;

        // Calculate the byte offset of the current pixel.
        // Each pixel occupies either 3 bytes (BGR) or 4 bytes (BGRA).
        const int index1 = j * h * bytesize + i * bytesize;

      

        // Process only valid pixel indices.
        if (index > 0 && index < t_max)
        {
            // Read the BGR channels as 8-bit unsigned values.
            // Convert them to int before performing the arithmetic.
            const int r = bgr_buffer[index1 + 2];
            const int g = bgr_buffer[index1 + 1];
            const int b = bgr_buffer[index1];

            // SEPIA RGB TRANSFORMATION
            //
            // The coefficients are represented using fixed-point
            // arithmetic with a scale factor of 1024.
            //
            // The addition of 512 provides rounding before the
            // division by 1024 performed by the right shift.
            int rr = (r * 402 + g * 787 + b * 194 + 512) >> 10;
            int gg = (r * 357 + g * 702 + b * 172 + 512) >> 10;
            int bb = (r * 279 + g * 547 + b * 134 + 512) >> 10;

            // CLAMP RGB VALUES TO THE RANGE [0, 255].
            //
            // Clamping prevents values outside the uint8 range
            // from being written to the output buffer.

            // Clamp the red channel.
            if (rr > 255)
                rr = 255;
            else if (rr < 0)
                rr = 0;

            // Clamp the green channel.
            if (gg > 255)
                gg = 255;
            else if (gg < 0)
                gg = 0;

            // Clamp the blue channel.
            if (bb > 255)
                bb = 255;
            else if (bb < 0)
                bb = 0;

            // Write the transformed values back in BGR order.
            // The alpha channel is not touched when bytesize == 4.
            bgr_buffer[index1] = (unsigned char)bb;
            bgr_buffer[index1 + 1] = (unsigned char)gg;
            bgr_buffer[index1 + 2] = (unsigned char)rr;
           
        }
    }
    ''',
    'sepia_buffer_kernel'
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
cpdef void sepia_buffer_gpu(
    tuple grid_,
    tuple block_,
    const Py_ssize_t w,
    const Py_ssize_t h,
    unsigned char [::1] bgr_array,
    bint format_32=False
):
    """
    Apply a Sepia filter in-place to a BGR or BGRA image buffer using the GPU.

    The input image buffer is expected to contain packed BGR or BGRA pixel
    data stored as a contiguous 1D uint8 buffer. Each pixel occupies either
    3 bytes for BGR format or 4 bytes for BGRA format.

    The Sepia transformation is performed in-place by a CUDA kernel. The
    input buffer is transferred to GPU memory using CuPy, processed in
    parallel, and the transformed values are written back to the same
    GPU-backed array.

    The alpha channel of a BGRA buffer is preserved because the CUDA kernel
    modifies only the Blue, Green, and Red channels.

    :param grid_ : tuple
        CUDA grid dimensions used for the kernel launch. The dimensions
        must match the image size and the specified block dimensions.

    :param block_ : tuple
        CUDA block dimensions used for the kernel launch.

    :param w : Py_ssize_t
        Image width in pixels. Must be greater than zero.

    :param h : Py_ssize_t
        Image height in pixels. Must be greater than zero.

    :param bgr_array : unsigned char [::1]
        Contiguous 1D uint8 buffer containing packed BGR or BGRA pixel data.
        The expected buffer length is ``w * h * 3`` for BGR or
        ``w * h * 4`` for BGRA.

    :param format_32 : bint, optional
        Selects the pixel format of the input buffer. ``False`` indicates
        BGR format with 3 bytes per pixel. ``True`` indicates BGRA format
        with 4 bytes per pixel. Default is ``False``.

    :return : void
        The input ``bgr_array`` is modified in-place and nothing is returned.

    :raises TypeError
        If ``bgr_array`` is not a NumPy array or a memoryview.

    :raises ValueError
        If the image dimensions are invalid, the grid and block dimensions
        do not match the image dimensions, or the buffer length does not
        match the expected BGR or BGRA image size.
    """

    # Validate that the input is a NumPy array or a memoryview.
    if not (
        isinstance(bgr_array, numpy.ndarray)
        or is_type_memoryview(bgr_array)
    ):
        raise TypeError(
            "\nArgument bgr_array must be a numpy.ndarray or "
            "a memoryview type, got %s " % type(bgr_array)
        )

    # Validate that the image dimensions are greater than zero.
    if w < 1 or h < 1:
        raise ValueError(
            f"Arguments `w` and `h` must be > 0, "
            f"got w({w}), h({h})"
        )

    # Validate that the CUDA grid and block dimensions cover the complete
    # image according to the kernel's expected width and height ordering.
    if grid_[0] * block_[0] != h or grid_[1] * block_[1] != w:
        raise ValueError(
            f"Invalid grid and block dimensions for image size ({w}, {h}). "
            f"Ensure to use appropriate grid/block values. "
            f"Call `grid, block = "
            f"grid_block(surface.get_width(), surface.get_height())`"
        )

    # Create a CuPy array from the input CPU buffer.
    # The array is used as the GPU input/output buffer for the CUDA kernel.
    gpu_array = cp.asarray(
        bgr_array,
        copy=False
    )

    cdef:
        Py_ssize_t length
        unsigned char bytesize

    # Select the number of bytes used by each pixel.
    # BGR uses 3 bytes, while BGRA uses 4 bytes.
    bytesize = 4 if format_32 else 3

    # Get the total number of bytes in the image buffer.
    length = len(gpu_array)

    # Validate that the buffer contains exactly the expected number
    # of bytes for the specified image dimensions and pixel format.
    if length != w * h * bytesize:
        raise ValueError(
            f"Expecting bgr_array length of {w * h * bytesize}, "
            f"but got {length}. "
            f"Use `format_32=True` for BGRA buffers and "
            f"`format_32=False` for BGR buffers."
        )

    # Launch the CUDA Sepia kernel. The kernel modifies the BGR/BGRA
    # buffer directly and preserves the alpha byte when bytesize is 4.
    sepia_buffer_kernel(
        grid_,
        block_,
        (w, h, gpu_array, bytesize)
    )



    # Copy the processed image data from GPU back to the input buffer in-place.
    # The result is transferred to the `bgr_array` as a bytearray.
    cdef unsigned char [::1] temp = bytearray(gpu_array.get())

    memcpy(&bgr_array[0], &temp[0], length)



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
cpdef object bpf_gpu(
        object surface_,
        unsigned char threshold_ = 128
):
    """
    Apply a Bright Pass Filter (BPF) to a pygame.Surface using the GPU.

    The function converts the RGB pixel data of a pygame.Surface to a CuPy
    GPU array and applies an elementwise Bright Pass Filter. Pixel luminance
    is calculated using an integer approximation of the ITU-R BT.601 luma
    coefficients.

    Pixels with a luminance greater than the specified threshold are retained
    and scaled according to their luminance. Pixels with a luminance equal to
    or below the threshold are set to black.

    The RGB channels are processed on the GPU. If the input surface contains
    an alpha channel, it is not modified because only the RGB channels are
    passed to the BPF kernel.

    Parameters
    ----------
    surface_ : pygame.Surface
        The input surface to process. The surface must have a bytesize of
        either 3 (RGB) or 4 (RGBA).

    threshold_ : unsigned char, optional
        Luminance threshold in the range [0, 255]. Pixels with a luminance
        greater than this value are processed. Pixels with a luminance equal
        to or below this value are set to black.

        The default value is 128.

    Returns
    -------
    pygame.Surface
        A new pygame.Surface containing the filtered RGB image. The returned
        surface has the same width and height as the input surface.

    Raises
    ------
    TypeError
        If `surface_` is not a pygame.Surface.

    ValueError
        If the surface does not have a 24-bit or 32-bit pixel format, if its
        pixels cannot be referenced as a 3D array, or if its dimensions are
        invalid.
    """

    # Validate that the input object is a pygame.Surface.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            "\nArgument surface_ must be a pygame.Surface type, got %s "
            % type(surface_)
        )

    # Only 24-bit RGB and 32-bit RGBA surfaces are supported.
    if surface_.get_bytesize() not in (3, 4):
        raise ValueError(
            "surface_ must be a 24-bit or 32-bit surface "
            "(bytesize must be 3 or 4)"
        )

    try:
        # Reference the surface pixels as a 3D NumPy array.
        #
        # The resulting array uses the pygame/surfarray layout:
        #     (width, height, channels)
        cpu_array_ = pixels3d(surface_)

    except Exception as e:
        # Report an explicit error if the surface pixels cannot be referenced.
        raise ValueError(
            "\nCannot reference `surface_` pixels into a 3D array.\n%s "
            % e
        )

    # Declare the surface dimensions.
    cdef Py_ssize_t w, h

    # Extract width and height from the referenced pixel array.
    w, h = (<object> cpu_array_).shape[:2]

    # Reject surfaces with invalid dimensions.
    if w < 1 or h < 1:
        raise ValueError(
            "Surface width or height cannot be null!"
        )

    # Create a CuPy view of the CPU pixel array without explicitly requesting
    # a copy. The pixel data is transferred to GPU memory as required by CuPy.
    gpu_array = cp.asarray(
        cpu_array_,
        copy=False
    )

    # Apply the Bright Pass Filter to the RGB channels on the GPU.
    bpf_cupy(
        gpu_array,
        threshold_
    )

    # Convert from the surfarray layout:
    #
    #     (width, height, channels)
    #
    # to the layout expected by the output image buffer:
    #
    #     (height, width, channels)
    gpu_array = gpu_array.transpose(
        1, 0, 2
    )

    # Convert the processed GPU array to a CPU byte buffer and create
    # a new RGB pygame.Surface from the resulting pixel data.
    return frombuffer(
        gpu_array.tobytes(),
        (w, h),
        "RGB"
    )





# ============================================================================
# BPF GPU KERNEL
# ============================================================================
#
# Applies a brightness-preserving filter to RGB pixels using the GPU.
#
# The luminance is calculated using an integer approximation of the
# ITU-R BT.601 coefficients:
#
#     Y = 0.299 R + 0.587 G + 0.114 B
#
# To avoid floating-point arithmetic, the coefficients are scaled by 256:
#
#     0.299 * 256 ≈ 77
#     0.587 * 256 ≈ 150
#     0.114 * 256 ≈ 29
#
# Therefore:
#
#     Y ≈ (77 R + 150 G + 29 B) >> 8
#
# When the luminance is above the threshold, a fixed-point scale factor is
# calculated:
#
#     scale = (Y - threshold) / (Y + 1)
#
# The scale factor uses 16 fractional bits, allowing the calculation to
# remain entirely integer-based:
#
#     scale = ((Y - threshold) << 16) / (Y + 1)
#
# Each RGB channel is then multiplied by this fixed-point scale and shifted
# back by 16 bits.
#
# Pixels with luminance equal to or below the threshold are set to black.
#
# The kernel uses:
#
#     - uint8          : ElementwiseKernel input/output declarations
#     - unsigned int   : Integer arithmetic inside the CUDA kernel
#     - unsigned char  : 8-bit RGB output values
#     - No floating-point arithmetic
#     - No fmaxf()
#
# ============================================================================

bpf_kernel = cp.ElementwiseKernel(
    'uint8 r, uint8 g, uint8 b, uint8 threshold',
    'uint8 rr, uint8 gg, uint8 bb',
    '''
    // Calculate luminance using an integer approximation of
    // the ITU-R BT.601 luma coefficients.
    //
    // The coefficients are scaled by 256:
    //     R = 77
    //     G = 150
    //     B = 29
    //
    // Right-shifting by 8 performs an integer division by 256.
    const unsigned int lum =
        (77 * r + 150 * g + 29 * b) >> 8;

    // Only pixels with a luminance above the threshold are processed.
    if (lum > threshold) {

        // Calculate the fixed-point scale factor.
        //
        // The value is shifted left by 16 bits before division,
        // giving the scale factor 16 fractional bits.
        //
        // The +1 prevents division by zero.
        const unsigned int scale =
            ((lum - threshold) << 16) / (lum + 1);

        // Apply the fixed-point scale to each RGB channel.
        //
        // The final right shift removes the 16 fractional bits
        // and converts the result back to an 8-bit channel value.
        rr = (unsigned char)((r * scale) >> 16);
        gg = (unsigned char)((g * scale) >> 16);
        bb = (unsigned char)((b * scale) >> 16);
    }
    else {

        // Pixels at or below the luminance threshold are black.
        rr = 0;
        gg = 0;
        bb = 0;
    }
    ''',
    'bpf_kernel'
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
cdef inline void bpf_cupy(
    object gpu_array_,
    const unsigned char threshold_
):
    """
    Apply a Bright Pass Filter (BPF) to a CuPy GPU image array in-place.

    The filter calculates the luminance of each RGB pixel using an integer
    approximation of the ITU-R BT.601 luma coefficients. Pixels with a
    luminance greater than the specified threshold are retained and scaled
    according to their luminance. Pixels at or below the threshold are set
    to black.

    The RGB channels are processed independently by the CuPy ElementwiseKernel.
    The operation is performed entirely on the GPU and the RGB channels of
    the input array are replaced with the filtered results.

    Parameters
    ----------
    gpu_array_ : cp.ndarray
        A GPU image array containing RGB or RGBA data with uint8 values in
        the range [0, 255]. The expected layout is (height, width, channels).
        Only the first three channels (RGB) are modified. If an alpha channel
        is present, it is left unchanged.

    threshold_ : unsigned char
        Brightness threshold in the range [0, 255]. Pixels with a luminance
        greater than this value are processed. Pixels with a luminance equal
        to or below the threshold are set to black.

    Returns
    -------
    void
        The input GPU array is modified in-place. No value is returned.
    """

    # Apply the BPF kernel independently to the RGB channels.
    # The kernel calculates luminance, applies the threshold, and scales
    # pixels above the threshold using fixed-point integer arithmetic.
    gpu_array_[:, :, 0], \
    gpu_array_[:, :, 1], \
    gpu_array_[:, :, 2] = bpf_kernel(
        gpu_array_[:, :, 0],  # Red channel
        gpu_array_[:, :, 1],  # Green channel
        gpu_array_[:, :, 2],  # Blue channel
        threshold_             # Luminance threshold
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
cpdef void bpf_inplace_gpu(
    tuple grid_,
    tuple block_,
    surface_,
    unsigned char threshold_ = 128
):
    """
    Apply a Bright Pass Filter (BPF) to a pygame.Surface in-place
    using GPU acceleration.

    The surface pixel data is referenced as a 3D NumPy array and
    transferred to the GPU using CuPy. The Bright Pass Filter is then
    applied by the CUDA kernel to the RGB channels.

    The luminance of each pixel is calculated using an integer
    approximation of the ITU-R BT.601 coefficients. Pixels with a
    luminance greater than the specified threshold are retained and
    scaled according to their brightness. Pixels with a luminance
    less than or equal to the threshold are set to black.

    The processed RGB data is copied back into the original surface,
    modifying the surface in-place.

    Parameters
    ----------
    grid_ : tuple
        CUDA grid dimensions used to launch the BPF kernel.

    block_ : tuple
        CUDA block dimensions used to launch the BPF kernel.

    surface_ : pygame.Surface
        The input surface to process. The surface must be a 24-bit
        or 32-bit pygame.Surface.

    threshold_ : unsigned char, optional
        Brightness threshold in the range [0, 255].
        Pixels with luminance greater than this value are processed.
        Pixels with luminance less than or equal to this value are
        set to black. Default is 128.

    Returns
    -------
    void
        The input surface is modified in-place.

    Raises
    ------
    TypeError
        If `surface_` is not a pygame.Surface.

    ValueError
        If the surface is not a 24-bit or 32-bit surface, if its
        pixels cannot be referenced as a 3D array, or if its width
        or height is less than 1.
    """

    cdef Py_ssize_t w, h

    w, h = validate_cuda_parameters(
        surface_,
        block_,
        grid_
    )


    # Reference the surface pixels as a 3D NumPy array.
    #
    # pixels3d() exposes the RGB channels of the pygame.Surface.
    # The returned array contains three channels even when the
    # original surface is 32-bit and has an alpha channel.
    try:
        rgb_array = pixels3d(surface_)

    except Exception as e:
        # Convert any pixel-buffer access error into a ValueError
        # with additional information about the original exception.
        raise ValueError(
            "\nCannot reference `surface_` pixels into a 3D array.\n%s "
            % e
        )


    # Transfer the RGB array to GPU memory.
    #
    # copy=False allows CuPy to avoid an unnecessary copy when
    # possible. The CUDA kernel operates on this GPU array.
    gpu_array = cp.asarray(
        rgb_array,
        copy=False
    )

    # pixels3d() exposes RGB data only, therefore the CUDA kernel
    # must process the buffer as a 3-byte-per-pixel RGB buffer.
    bytesize = 3

    # Apply the Bright Pass Filter on the GPU.
    #
    # The CUDA kernel processes each pixel independently using the
    # supplied grid and block configuration.
    bpf_inplace_cupy(
        grid_,
        block_,
        w,
        h,
        gpu_array,
        threshold_,
        bytesize
    )

    # Copy the processed RGB channels back to the original NumPy
    # array. Because rgb_array references the pygame.Surface pixel
    # buffer, these assignments update the surface in-place.
    rgb_array[:, :, 0] = gpu_array[:, :, 0].get()
    rgb_array[:, :, 1] = gpu_array[:, :, 1].get()
    rgb_array[:, :, 2] = gpu_array[:, :, 2].get()



bpf_rgb_kernel1 = cp.RawKernel(
    r'''
    /*
     * Bright Pass Filter (BPF) CUDA kernel
     *
     * Applies a bright-pass effect directly to an RGB image buffer.
     *
     * Processing:
     *   1. Calculate the pixel position from the CUDA thread indices.
     *   2. Calculate the RGB buffer offset for the current pixel.
     *   3. Calculate luminance using an integer approximation of
     *      the ITU-R BT.601 coefficients.
     *   4. Pixels above the threshold are scaled using 16-bit
     *      fixed-point arithmetic.
     *   5. Pixels at or below the threshold are cleared to black.
     *
     * The kernel performs all calculations using integer arithmetic.
     * No floating-point operations are required.
     *
     * Luminance approximation:
     *
     *   lum = (77R + 150G + 29B) / 256
     *
     * The division by 256 is implemented using an 8-bit right shift.
     *
     * The BPF scale factor uses 16 fractional bits:
     *
     *   scale = ((lum - threshold) << 16) / (lum + 1)
     *
     * The RGB components are then multiplied by this scale factor
     * and shifted right by 16 bits to return to the original
     * 8-bit RGB range.
     *
     * The RGB buffer is modified in-place.
     */

    extern "C" __global__ __forceinline__

    void bpf_rgb_kernel1(
        unsigned char * rgb_array,
        const int w,
        const int h,
        const unsigned char threshold,
        const short int bytesize
        )
    {
        // Calculate the 2D position of the current CUDA thread.
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        const int j = blockIdx.y * blockDim.y + threadIdx.y;

        // Calculate the total number of pixels in the image.
        const int t_max = w * h;

        // Calculate the linear index of the current pixel.
        const int index = j * h + i;

        // Process only pixels inside the valid image range.
        if (index > 0 && index < t_max) {

            // Calculate the byte offset of the current RGB pixel.
            const int index1 =
                j * h * bytesize + i * bytesize;

            // Load the RGB components.
            const unsigned int r = rgb_array[index1];
            const unsigned int g = rgb_array[index1 + 1];
            const unsigned int b = rgb_array[index1 + 2];

            // Calculate luminance using an integer approximation
            // of the ITU-R BT.601 coefficients.
            //
            // 0.299 * 256 = 77
            // 0.587 * 256 = 150
            // 0.114 * 256 = 29
            //
            // Division by 256 is performed by shifting right 8 bits.
            const unsigned int lum =
                (77 * r + 150 * g + 29 * b) >> 8;

            // Keep pixels whose luminance is above the threshold.
            if (lum > threshold) {

                // Calculate the BPF scale factor using fixed-point
                // arithmetic with 16 fractional bits.
                const unsigned int scale =
                    ((lum - threshold) << 16) / (lum + 1);

                // Apply the scale factor to the RGB components.
                // Shifting right by 16 converts the fixed-point
                // result back to an 8-bit RGB value.
                rgb_array[index1] =
                    (unsigned char)((r * scale) >> 16);

                rgb_array[index1 + 1] =
                    (unsigned char)((g * scale) >> 16);

                rgb_array[index1 + 2] =
                    (unsigned char)((b * scale) >> 16);
            }
            else {

                // Pixels at or below the threshold are set to black.
                //
                // Three consecutive bytes are cleared:
                //   RGB -> 0, 0, 0
                //
                // memset() operates directly on the current pixel
                // because index1 points to its first RGB component.
                memset(&rgb_array[index1], 0, 3);
            }
        }
    }
    ''',
    'bpf_rgb_kernel1'
)




bpf_bgr_kernel1 = cp.RawKernel(
    r'''
    /*
     * Bright Pass Filter (BPF) CUDA kernel for BGR images
     *
     * Applies a bright-pass effect directly to a BGR image buffer.
     *
     * Processing:
     *   1. Calculate the pixel position from the CUDA thread indices.
     *   2. Calculate the BGR buffer offset for the current pixel.
     *   3. Calculate luminance using an integer approximation of
     *      the ITU-R BT.601 coefficients.
     *   4. Pixels above the threshold are scaled using 16-bit
     *      fixed-point arithmetic.
     *   5. Pixels at or below the threshold are cleared to black.
     *
     * All calculations use integer arithmetic. No floating-point
     * operations are required.
     *
     * Luminance approximation:
     *
     *   lum = (77R + 150G + 29B) / 256
     *
     * The division by 256 is implemented using an 8-bit right shift.
     *
     * The BPF scale factor uses 16 fractional bits:
     *
     *   scale = ((lum - threshold) << 16) / (lum + 1)
     *
     * The BGR components are then multiplied by this scale factor
     * and shifted right by 16 bits to return to the original
     * 8-bit range.
     *
     * The BGR buffer is modified in-place.
     */

    extern "C" __global__ __forceinline__

    void bpf_bgr_kernel1(
        unsigned char * bgr_array,
        const int w,
        const int h,
        const unsigned char threshold,
        const short int bytesize
        )
    {
        // Calculate the 2D position of the current CUDA thread.
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        const int j = blockIdx.y * blockDim.y + threadIdx.y;

        // Calculate the total number of pixels in the image.
        const int t_max = w * h;

        // Calculate the linear index of the current pixel.
        const int index = j * h + i;

        // Process only pixels inside the valid image range.
        if (index > 0 && index < t_max) {

            // Calculate the byte offset of the current BGR pixel.
            const int index1 =
                j * h * bytesize + i * bytesize;

            // Load the BGR components.
            //
            // The buffer order is:
            //   B = index1
            //   G = index1 + 1
            //   R = index1 + 2
            //
            // RGB variables are used below for the luminance
            // calculation because BT.601 coefficients are defined
            // in RGB order.
            const unsigned int b = bgr_array[index1];
            const unsigned int g = bgr_array[index1 + 1];
            const unsigned int r = bgr_array[index1 + 2];

            // Calculate luminance using an integer approximation
            // of the ITU-R BT.601 coefficients.
            //
            // 0.299 * 256 = 77
            // 0.587 * 256 = 150
            // 0.114 * 256 = 29
            //
            // Division by 256 is performed by shifting right 8 bits.
            const unsigned int lum =
                (77 * r + 150 * g + 29 * b) >> 8;

            // Keep pixels whose luminance is above the threshold.
            if (lum > threshold) {

                // Calculate the BPF scale factor using fixed-point
                // arithmetic with 16 fractional bits.
                const unsigned int scale =
                    ((lum - threshold) << 16) / (lum + 1);

                // Apply the scale factor to the BGR components.
                // Shifting right by 16 converts the fixed-point
                // result back to an 8-bit pixel value.
                bgr_array[index1] =
                    (unsigned char)((b * scale) >> 16);

                bgr_array[index1 + 1] =
                    (unsigned char)((g * scale) >> 16);

                bgr_array[index1 + 2] =
                    (unsigned char)((r * scale) >> 16);
            }
            else {

                // Pixels at or below the threshold are set to black.
                //
                // Three consecutive bytes are cleared:
                //   BGR -> 0, 0, 0
                //
                // index1 points to the first byte of the current pixel.
                memset(&bgr_array[index1], 0, 3);
            }
        }
    }
    ''',
    'bpf_bgr_kernel1'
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
cdef inline void bpf_inplace_cupy(
    tuple grid_,
    tuple block_,
    const unsigned int w,
    const unsigned int h,
    gpu_array_,
    const unsigned char threshold_,
    const unsigned char bytesize
):
    """
    Apply a Bright Pass Filter (BPF) to a GPU image array in-place.

    This function launches the CUDA BPF kernel using the specified
    grid and block configuration. The kernel processes the RGB pixel
    data directly in GPU memory without creating a separate output
    array.

    The luminance of each pixel is calculated using an integer
    approximation of the ITU-R BT.601 coefficients. Pixels with a
    luminance greater than the specified threshold are retained and
    scaled using a fixed-point brightness factor. Pixels with a
    luminance less than or equal to the threshold are set to black.

    Parameters
    ----------
    grid_ : tuple
        CUDA grid dimensions used to launch the kernel.

    block_ : tuple
        CUDA block dimensions used to launch the kernel.

    w : unsigned int
        Width of the image in pixels.

    h : unsigned int
        Height of the image in pixels.

    gpu_array_ : cp.ndarray
        GPU image array containing RGB or RGBA pixel data.
        The array is processed in-place.

    threshold_ : unsigned char
        Brightness threshold in the range [0, 255].
        Pixels with luminance greater than this value are processed.
        Pixels with luminance less than or equal to this value are
        set to black.

    bytesize : unsigned char
        Number of bytes per pixel used by the CUDA kernel when
        calculating the RGB buffer offsets. For the RGB array
        obtained from pygame.pixels3d(), this value is 3.

    Returns
    -------
    void
        The input GPU array is modified in-place.
    """

    # Launch the CUDA BPF kernel using the supplied grid and block
    # configuration. The kernel operates directly on gpu_array_,
    # so no separate output array is allocated.
    bpf_rgb_kernel1(
        grid_,
        block_,
        (
            gpu_array_,
            w,
            h,
            threshold_,
            bytesize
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
cpdef void bpf_buffer_gpu(
    tuple grid,
    tuple block,
    const Py_ssize_t w,
    const Py_ssize_t h,
    unsigned char [::1] bgr_array,
    const unsigned char bytesize,
    unsigned char threshold_ = 128,
    bint format_32 = False
):
    """
    Apply a band-pass filter (BPF) to a BGR/BGRA image buffer using the GPU.

    The input buffer is transferred to GPU memory, processed in-place by the
    BPF CUDA kernel, and copied back into the original buffer.

    Parameters
    ----------
    grid : tuple
        CUDA grid dimensions, expressed as blocks per grid.

    block : tuple
        CUDA block dimensions, expressed as threads per block.

    w : Py_ssize_t
        Image width in pixels.

    h : Py_ssize_t
        Image height in pixels.

    bgr_array : numpy.ndarray or memoryview
        Contiguous 1D image buffer containing BGR or BGRA pixel data.
        The buffer is modified in-place.

    bytesize : unsigned char
        Number of bytes per pixel. Use 3 for BGR and 4 for BGRA.

    threshold_ : unsigned char, optional
        Threshold used by the band-pass filter.
        Default is 128.

    format_32 : bint, optional
        Indicates whether the image uses a 32-bit BGRA pixel format.
        ``True`` indicates BGRA (4 bytes per pixel); ``False`` indicates
        BGR (3 bytes per pixel).

    Raises
    ------
    TypeError
        If `bgr_array` is neither a NumPy array nor a memoryview.

    ValueError
        If the input buffer is empty or its length does not match the
        expected image dimensions and pixel format.

    Returns
    -------
    None
        The filtered image is written back into `bgr_array` in-place.
    """

    # Validate that the input exposes a supported array or buffer object.
    if not (isinstance(bgr_array, numpy.ndarray)
            or is_type_memoryview(bgr_array)):
        raise TypeError(
            "\nArgument bgr_array must be a numpy.ndarray or a memoryview, "
            "but got %s." % type(bgr_array)
        )

    cdef:
        # Get the number of bytes contained in the input buffer.
        Py_ssize_t length = len(<object> bgr_array)

        # Calculate the expected buffer size from the image dimensions.
        Py_ssize_t size = w * h * bytesize

    if length == 0:
        raise ValueError(
            "Argument `bgr_array` cannot be empty; "
            "expected a non-empty BGR/BGRA image buffer."
        )

    # Ensure that the supplied buffer matches the expected image size.
    if length != size:
        raise ValueError(
            f"Expecting bgr_array length of {size}, but got {length}. "
            f"Use `format_32=True` for BGRA buffers and "
            f"`format_32=False` for BGR buffers."
        )

    # Create a CuPy view of the input buffer without an unnecessary copy.
    gpu_array = cp.asarray(bgr_array, copy=False)

    # Execute the BPF CUDA kernel on the GPU.
    # The kernel modifies the GPU buffer using the supplied threshold
    # and pixel format.
    bpf_bgr_kernel1(
        grid,
        block,
        (
            gpu_array,
            w,
            h,
            threshold_,
            bytesize
        )
    )

    # Retrieve the processed GPU buffer and expose it as a contiguous
    # read-only Cython memoryview for the final memory copy.
    cdef const unsigned char [::1] arr = bytearray(gpu_array.get())

    # Copy the filtered data back into the original input buffer.
    memcpy(&bgr_array[0], &arr[0], length)






# =============================================================================
# GPU GRAYSCALE KERNEL
# =============================================================================
#
# Converts RGB pixel values to grayscale using the ITU-R BT.601 luma formula.
#
# The standard floating-point formula is:
#
#     grey = 0.299 R + 0.587 G + 0.114 B
#
# To avoid floating-point arithmetic on the GPU, the coefficients are
# approximated using fixed-point integer values scaled by 256:
#
#     0.299 × 256 ≈ 77
#     0.587 × 256 ≈ 150
#     0.114 × 256 ≈ 29
#
# Since 77 + 150 + 29 = 256, the resulting calculation is:
#
#     grey = (77 R + 150 G + 29 B) / 256
#
# Division by 256 is implemented using a right bit shift:
#
#     value >> 8
#
# The resulting grayscale value is written to all three RGB channels.
# The kernel therefore produces:
#
#     R = grey
#     G = grey
#     B = grey
#
# Only integer arithmetic is used inside the CUDA kernel. The intermediate
# calculations use unsigned int to prevent overflow before the final
# conversion to an unsigned char.
#
# =============================================================================

grayscale_bt601 = cp.ElementwiseKernel(
    'uint8 r, uint8 g, uint8 b',
    'uint8 rr, uint8 gg, uint8 bb',
    r'''
    // Calculate BT.601 luma using fixed-point integer coefficients.
    unsigned char grey = (unsigned char)(
        (77 * (unsigned int)r
       + 150 * (unsigned int)g
       + 29 * (unsigned int)b) >> 8
    );

    // Write the grayscale value to all three RGB output channels.
    rr = grey;
    gg = grey;
    bb = grey;
    ''',
    'grayscale_bt601'
)


# =============================================================================
# GPU LUMINOSITY GRAYSCALE KERNEL
# =============================================================================
#
# Converts RGB pixel values to grayscale using the ITU-R BT.709 luma formula.
#
# The standard floating-point formula is:
#
#     Y = 0.2126 R + 0.7152 G + 0.0722 B
#
# To eliminate floating-point arithmetic, the coefficients are converted to
# fixed-point integer values using a scale factor of 256:
#
#     0.2126 × 256 ≈ 54
#     0.7152 × 256 ≈ 183
#     0.0722 × 256 ≈ 19
#
# The integer coefficients sum to 256:
#
#     54 + 183 + 19 = 256
#
# Therefore, the grayscale value can be calculated as:
#
#     Y = (54 R + 183 G + 19 B) / 256
#
# Division by 256 is replaced by a right shift of 8 bits:
#
#     Y = (54 R + 183 G + 19 B) >> 8
#
# The resulting luminosity value is written to all three RGB channels:
#
#     R = Y
#     G = Y
#     B = Y
#
# Only integer arithmetic is used inside the CUDA kernel. The intermediate
# calculations use unsigned int to prevent overflow before the final result
# is converted to an unsigned char.
#
# =============================================================================

grayscale_bt709 = cp.ElementwiseKernel(
    'uint8 r, uint8 g, uint8 b',
    'uint8 rr, uint8 gg, uint8 bb',
    r'''
    // Calculate BT.709 luma using fixed-point integer coefficients.
    unsigned char luminosity = (unsigned char)(
        (54 * (unsigned int)r
       + 183 * (unsigned int)g
       + 19 * (unsigned int)b) >> 8
    );

    // Store the luminosity value in all three RGB output channels.
    rr = luminosity;
    gg = luminosity;
    bb = luminosity;
    ''',
    'grayscale_bt709'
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
cpdef object grayscale_bt601_gpu(object surface_):
    """
    Convert a Pygame surface to grayscale (ITU-R BT.601) using GPU acceleration.

    The source surface is accessed through its 3D RGB pixel view, transferred
    to GPU memory as a CuPy array, and processed in-place by the grayscale
    CUDA kernel. The resulting RGB data is then converted back into a new
    24-bit Pygame surface.

    Parameters
    ----------
    surface_ : pygame.Surface
        Source Pygame surface containing 24-bit or 32-bit RGB pixel data.

    Raises
    ------
    TypeError
        If `surface_` is not a pygame.Surface.

    ValueError
        If the surface pixel data cannot be exposed as a 3D RGB view.
        If the surface width or height is less than 1.

    Returns
    -------
    pygame.Surface
        A new 24-bit RGB Pygame surface containing the grayscale image.

    Notes
    -----
    Pygame's 3D surface view uses the layout ``(width, height, channels)``.
    The resulting CuPy array is therefore transposed to
    ``(height, width, channels)`` before being passed to `frombuffer()`.
    """

    # Validate that the input object is a Pygame surface.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            "\nArgument `surface_` must be a pygame.Surface; "
            "got %s." % type(surface_)
        )

    cdef unsigned char [:, :, :] rgb_array

    # Obtain a 3D view of the surface's RGB pixel data.
    # The view avoids creating an intermediate Python image array.
    try:
        rgb_array = surface_.get_view('3')

    except Exception as e:
        raise ValueError(
            "\nUnable to obtain a 3D pixel view from `surface_`; "
            "the surface pixel data cannot be referenced as a 3D array.\n"
            f"Reason: {e}"
        )

    cdef Py_ssize_t w, h

    # Pygame exposes the pixel view as (width, height, channels).
    w, h = (<object>rgb_array).shape[:2]

    # Validate that the surface has valid non-zero dimensions.
    if w < 1 or h < 1:
        raise ValueError(
            f"Surface dimensions must be greater than zero; "
            f"got width={w}, height={h}."
        )

    # Create a CuPy array referencing the existing RGB buffer without
    # explicitly requesting an additional host-side copy.
    gpu_array = cp.asarray(rgb_array, copy=False)

    # Convert the RGB channels to grayscale directly on the GPU.
    grayscale_bt601_cupy(gpu_array)

    # Convert from Pygame's (width, height, channels) layout to the
    # (height, width, channels) layout expected by the output buffer.
    gpu_array = gpu_array.transpose(1, 0, 2)

    # Transfer the processed RGB data back to host memory and construct
    # a new 24-bit Pygame surface from the resulting byte buffer.
    return frombuffer(
        gpu_array.tobytes(),
        (w, h),
        "RGB"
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
cdef inline void grayscale_bt601_cupy(object gpu_array_):
    """
    Convert an RGB image array to grayscale (ITU-R BT.601) on the GPU.

    The input CuPy array is processed in-place using the GPU grayscale
    kernel. The three RGB channels are replaced with the grayscale values
    returned by the kernel.

    Parameters
    ----------
    gpu_array_ : cp.ndarray
        A 3D CuPy array containing an RGB image with shape
        ``(height, width, 3)``. Pixel values are expected to be in the
        range [0, 255].

    Returns
    -------
    None
        The input array is modified in-place.

    Notes
    -----
    The array must reside on the GPU and contain three RGB channels.
    """

    # Apply the grayscale kernel independently to the R, G, and B channels.
    # The kernel returns three grayscale-adjusted channels, which replace
    # the corresponding channels of the input array in-place.
    gpu_array_[:, :, 0], \
    gpu_array_[:, :, 1], \
    gpu_array_[:, :, 2] = \
        grayscale_bt601(
            gpu_array_[:, :, 0],
            gpu_array_[:, :, 1],
            gpu_array_[:, :, 2]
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
cpdef object grayscale_bt709_gpu(object surface_):
    """
    Convert a Pygame surface to grayscale using GPU-accelerated BT.709 luma.

    The source surface is exposed as a 3D RGB pixel view, transferred to GPU
    memory through CuPy, and processed in-place using the BT.709 grayscale
    kernel. The resulting grayscale RGB data is then converted into a new
    24-bit Pygame surface.

    Parameters
    ----------
    surface_ : pygame.Surface
        Source Pygame surface containing 24-bit or 32-bit RGB pixel data.

    Raises
    ------
    TypeError
        If `surface_` is not a pygame.Surface.

    ValueError
        If the surface pixel data cannot be exposed as a 3D RGB view.
        If the surface width or height is less than 1.

    Returns
    -------
    pygame.Surface
        A new 24-bit RGB Pygame surface containing the grayscale image.

    Notes
    -----
    The BT.709 luma conversion uses the coefficients:

        Y = 0.2126 R + 0.7152 G + 0.0722 B

    The GPU kernel implements these coefficients using fixed-point integer
    arithmetic, avoiding floating-point calculations.

    Pygame exposes the 3D pixel view as `(width, height, channels)`. The
    processed array is therefore transposed to `(height, width, channels)`
    before being converted into the output surface.
    """

    # Validate that the input object is a Pygame surface.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            "\nArgument `surface_` must be a pygame.Surface; "
            "got %s." % type(surface_)
        )

    cdef unsigned char [:, :, :] rgb_array

    # Obtain a 3D view of the surface's RGB pixel data.
    # This provides direct access to the surface buffer without creating
    # an intermediate NumPy array.
    try:
        rgb_array = surface_.get_view('3')

    except Exception as e:
        raise ValueError(
            "\nUnable to obtain a 3D pixel view from `surface_`; "
            "the surface pixel data cannot be referenced as a 3D array.\n"
            f"Reason: {e}"
        )

    cdef Py_ssize_t w, h

    # Pygame's 3D pixel view uses the (width, height, channels) layout.
    w, h = (<object>rgb_array).shape[:2]

    # Validate that the surface has valid, non-zero dimensions.
    if w < 1 or h < 1:
        raise ValueError(
            f"Surface dimensions must be greater than zero; "
            f"got width={w}, height={h}."
        )

    # Create a CuPy array from the surface pixel view without explicitly
    # requesting an additional copy.
    gpu_array = cp.asarray(rgb_array, copy=False)

    # Apply the BT.709 luma-based grayscale conversion on the GPU.
    grayscale_bt709_cupy(gpu_array)

    # Convert from Pygame's (width, height, channels) layout to the
    # (height, width, channels) layout expected by the output buffer.
    gpu_array = gpu_array.transpose(1, 0, 2)

    # Transfer the processed RGB data back to host memory and create
    # a new 24-bit RGB Pygame surface from the resulting byte buffer.
    return frombuffer(
        gpu_array.tobytes(),
        (w, h),
        "RGB"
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
cdef inline void grayscale_bt709_cupy(object gpu_array_):
    """
    Convert an RGB image array to grayscale using ITU-R BT.709 luma.

    The input CuPy array is processed in-place using a GPU-accelerated
    grayscale kernel. The BT.709 luma coefficients give greater weight
    to the green channel, reflecting the human visual system's greater
    sensitivity to green.

    The conversion is based on the BT.709 luma formula:

        Y = 0.2126 R + 0.7152 G + 0.0722 B

    The underlying GPU kernel uses fixed-point integer arithmetic instead
    of floating-point operations.

    Parameters
    ----------
    gpu_array_ : cp.ndarray
        A 3D CuPy array representing an RGB image with shape
        ``(height, width, 3)``. Pixel values are expected to be in the
        range [0, 255].

    Returns
    -------
    None
        The input CuPy array is modified in-place. The R, G, and B channels
        are replaced with the calculated BT.709 grayscale value.
    """

    # Apply the BT.709 grayscale conversion to the three RGB channels.
    # The GPU kernel calculates one luma value for each pixel and returns
    # that value for the R, G, and B output channels.
    gpu_array_[:, :, 0], \
    gpu_array_[:, :, 1], \
    gpu_array_[:, :, 2] = \
        grayscale_bt709(
            gpu_array_[:, :, 0],  # Red channel
            gpu_array_[:, :, 1],  # Green channel
            gpu_array_[:, :, 2]   # Blue channel
        )




# =============================================================================
# CUDA RGB MEDIAN FILTER KERNEL
# =============================================================================
#
# Applies a square median filter independently to the three RGB channels of
# an 8-bit RGB image stored as a contiguous 1D buffer.
#
# Input / output layout:
#     (height, width, 3)
#
# Memory layout:
#     RGBRGBRGB...
#
# Each CUDA thread processes one output pixel. The thread:
#
#     1. Computes its (x, y) pixel coordinates.
#     2. Collects the filter neighbourhood using clamped border handling.
#     3. Stores the R, G, and B values in separate local arrays.
#     4. Sorts each channel independently using bubble sort.
#     5. Selects the middle element as the median.
#     6. Writes the resulting RGB pixel to the output buffer.
#
# Border handling:
#     Coordinates outside the image are clamped to the nearest valid pixel.
#     This corresponds to edge/replicate padding.
#
# Maximum supported filter size:
#     15 x 15 = 225 elements.
#
# Therefore, the three local window arrays are statically allocated with
# 225 elements each.
#
# Complexity:
#     Window construction : O(filter_size²)
#     Bubble sort          : O(filter_size⁴) worst-case per pixel
#     Median selection     : O(1)
#
# The bubble-sort stage is the dominant operation, especially for large
# filter sizes. The three channels are sorted independently.
#
# =============================================================================

median_rgb_kernel = cp.RawKernel(
    r'''
    extern "C" __global__ __forceinline__
    void median_rgb_kernel(
        const unsigned char* input,
        unsigned char* output,
        const int width,
        const int height,
        const int filter_size
    )
    {
        // Compute the coordinates of the pixel handled by this thread.
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        const int y = blockIdx.y * blockDim.y + threadIdx.y;

        // Threads outside the image dimensions have no work to perform.
        if (x >= width || y >= height)
            return;

        // Calculate the radius of the square filtering window.
        // For example:
        //     3 x 3 -> radius = 1
        //     5 x 5 -> radius = 2
        //     15 x 15 -> radius = 7
        const int radius = filter_size >> 1;

        // Total number of pixels contained in the filtering window.
        const int elements = filter_size * filter_size;

        // Store the neighbourhood values for each RGB channel separately.
        // 15 x 15 is the largest supported window, requiring 225 elements.
        unsigned char window_r[225];
        unsigned char window_g[225];
        unsigned char window_b[225];

        // Number of pixels currently stored in the local windows.
        int count = 0;

        // Traverse the filtering window vertically.
        for (int ky = -radius; ky <= radius; ++ky)
        {
            int yy = y + ky;

            // Clamp the Y coordinate to the image boundaries.
            if (yy < 0)
                yy = 0;
            else if (yy >= height)
                yy = height - 1;

            // Traverse the filtering window horizontally.
            for (int kx = -radius; kx <= radius; ++kx)
            {
                int xx = x + kx;

                // Clamp the X coordinate to the image boundaries.
                if (xx < 0)
                    xx = 0;
                else if (xx >= width)
                    xx = width - 1;

                // Convert the 2D pixel coordinate to the 1D RGB buffer index.
                //
                // Each pixel contains three consecutive bytes:
                //     R = index
                //     G = index + 1
                //     B = index + 2
                const int index = (yy * width + xx) * 3;

                // Store each channel in its corresponding local window.
                window_r[count] = input[index];
                window_g[count] = input[index + 1];
                window_b[count] = input[index + 2];

                ++count;
            }
        }

        // Sort the three channel windows independently.
        //
        // Bubble sort is used here because the filter window is relatively
        // small and the implementation requires no additional memory.
        for (int i = 0; i < elements - 1; ++i)
        {
            for (int j = 0; j < elements - 1 - i; ++j)
            {
                // Sort the red channel.
                if (window_r[j] > window_r[j + 1])
                {
                    unsigned char temp = window_r[j];
                    window_r[j] = window_r[j + 1];
                    window_r[j + 1] = temp;
                }

                // Sort the green channel.
                if (window_g[j] > window_g[j + 1])
                {
                    unsigned char temp = window_g[j];
                    window_g[j] = window_g[j + 1];
                    window_g[j + 1] = temp;
                }

                // Sort the blue channel.
                if (window_b[j] > window_b[j + 1])
                {
                    unsigned char temp = window_b[j];
                    window_b[j] = window_b[j + 1];
                    window_b[j + 1] = temp;
                }
            }
        }

        // Calculate the position of the output pixel in the RGB buffer.
        const int output_index = (y * width + x) * 3;

        // For an odd-sized window, the middle element is the median.
        const int median = elements >> 1;

        // Write the median value of each channel to the output image.
        output[output_index]     = window_r[median];
        output[output_index + 1] = window_g[median];
        output[output_index + 2] = window_b[median];
    }
    ''',
    'median_rgb_kernel'
)


# Median filter kernel used by cupyx.scipy.ndimage.generic_filter.
#
# The kernel follows the RawKernel callback signature required by
# cupyx.scipy.ndimage.generic_filter:
#
#     __global__ void func(
#         double *buffer,
#         int filter_size,
#         double *return_value
#     )
#
# `buffer` contains the values from the current filter window.
# The values are sorted in ascending order using an in-place bubble sort.
# The median value is then selected from the middle position and written
# to `return_value[0]`.
#
# The filter size must be a positive odd integer for the returned value
# to represent the exact median of the window.
#
# Notes:
#     - `buffer` is modified in-place during sorting.
#     - `return_value` contains the single output value expected by
#       `generic_filter`.
#     - The kernel operates on double-precision values because this is
#       the interface required by `generic_filter` for a custom RawKernel.
#     - Bubble sort has O(n²) complexity and is intended for relatively
#       small filter windows.
#
# Parameters:
#     buffer:
#         Pointer to the values contained in the current filter window.
#     filter_size:
#         Number of values in the filter window.
#     return_value:
#         Pointer to the output value. The median is stored at index 0.

median_kernel = cp.RawKernel(
    r'''
    extern "C" __global__ __forceinline__
    void median_kernel(
        double* buffer,
        const int filter_size,
        double* return_value
    )
    {
        int i;
        int j;

        double temp = 0.0;

        /*
         * Sort the filter window in ascending order using bubble sort.
         *
         * After each pass, the largest remaining value is moved
         * toward the end of the buffer.
         */
        for (i = 0; i < filter_size - 1; ++i)
        {
            for (j = 0; j < filter_size - 1 - i; ++j)
            {
                /*
                 * Swap adjacent values when they are out of order.
                 */
                if (buffer[j] > buffer[j + 1])
                {
                    temp = buffer[j + 1];
                    buffer[j + 1] = buffer[j];
                    buffer[j] = temp;
                }
            }
        }

        /*
         * Select the middle element of the sorted window.
         *
         * Integer division gives the median index for an odd
         * filter size:
         *
         *     3 -> index 1
         *     5 -> index 2
         *     7 -> index 3
         */
        return_value[0] = buffer[filter_size / 2];
    }
    ''',
    'median_kernel'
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
cpdef object median_generic_filter_gpu(
    object surface_,
    unsigned int size_ = 5
):
    """
    Apply a generic median filter to a Pygame surface using GPU acceleration.

    The source surface is exposed as a 3D RGB pixel view, transferred to
    GPU memory through CuPy, and processed channel-by-channel by the generic
    median filter kernel. The filtered image is then converted into a new
    24-bit RGB Pygame surface.

    Parameters
    ----------
    surface_ : pygame.Surface
        Source Pygame surface containing 24-bit or 32-bit RGB pixel data.

    size_ : unsigned int, optional
        Size of the median-filter neighborhood. The value must be greater
        than zero. Default is 5.

    Returns
    -------
    pygame.Surface
        A new 24-bit RGB Pygame surface containing the filtered image.

    Raises
    ------
    ValueError
        If `size_` is less than 1.
        If the surface pixel data cannot be exposed as a 3D RGB view.
        If the surface width or height is less than 1.

    TypeError
        If `surface_` is not a pygame.Surface.

    Notes
    -----
    The generic median filter operates independently on the R, G, and B
    channels.

    The underlying generic GPU kernel uses a `double` buffer for the
    neighborhood values. This makes the generic implementation more
    flexible, but potentially slower than a specialized median kernel
    optimized for 8-bit image data.

    The Pygame 3D pixel view uses the layout
    `(width, height, channels)`. The processed CuPy array is therefore
    transposed to `(height, width, channels)` before being converted into
    the output surface.
    """

    # Validate that the median-filter window size is greater than zero.
    if size_ < 1:
        raise ValueError(
            f"Argument `size_` must be greater than zero; got {size_}."
        )

    # Validate that the input object is a Pygame surface.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            f"Argument `surface_` must be a pygame.Surface; "
            f"got {type(surface_)}."
        )

    cdef unsigned char bytesize

    bytesize = surface_.get_bytesize()

    if bytesize not in (3, 4):
        raise ValueError(
            f"Argument `surface_` must have 3 or 4 bytes per pixel, "
            f"got {bytesize}."
        )

    cdef unsigned char [:, :, :] rgb_array

    # Obtain a 3D view of the surface's RGB pixel data.
    # This exposes the surface buffer without explicitly creating a
    # separate CPU-side image array.
    try:
        rgb_array = surface_.get_view('3')

    except Exception as e:
        raise ValueError(
            f"Unable to reference `surface_` pixels as a 3D array.\n"
            f"Reason: {e}"
        )

    cdef Py_ssize_t w, h

    # Extract the surface dimensions from the 3D RGB view.
    # Pygame exposes this view using the (width, height, channels) layout.
    w, h = (<object>rgb_array).shape[:2]

    # Validate that the surface dimensions are greater than zero.
    if w < 1 or h < 1:
        raise ValueError(
            f"Surface dimensions must be greater than zero; "
            f"got width={w}, height={h}."
        )

    # Create a CuPy array from the surface pixel view for GPU processing.
    gpu_array = cp.asarray(rgb_array, copy=False)

    gpu_array = median_generic_filter_cupy(gpu_array, size_)

    # Convert from Pygame's (width, height, channels) layout to the
    # (height, width, channels) layout expected by the output buffer.
    gpu_array = gpu_array.transpose(1, 0, 2)

    # Transfer the filtered RGB data back to host memory and create
    # a new 24-bit RGB Pygame surface from the resulting byte buffer.
    return frombuffer(
        gpu_array.tobytes(),
        (w, h),
        "RGB"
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
cdef object median_generic_filter_cupy(
    object gpu_array,
    unsigned char filter_size=5
):
    """
    Apply a median filter independently to each channel of an RGB
    image stored on the GPU.

    The input array must contain exactly three channels arranged as
    ``(height, width, 3)``. The median filter is applied independently
    to the red, green, and blue channels, preserving the input shape
    and dtype.

    Parameters
    ----------
    gpu_array : cupy.ndarray
        RGB image stored in GPU memory with shape
        ``(height, width, 3)``.
    filter_size : unsigned char, optional
        Size of the square median-filter window. The value must be a
        positive odd integer between 1 and 15. The default is 5.

    Returns
    -------
    cupy.ndarray
        Filtered RGB image with the same shape and dtype as
        ``gpu_array``.

    Raises
    ------
    ValueError
        If the input does not contain exactly three channels.
        If ``filter_size`` is not a positive odd integer.
        If ``filter_size`` is greater than 15.
    """

    # Extract the image dimensions from the GPU array.
    height, width, channels = gpu_array.shape

    # The kernel operates specifically on three-channel RGB images.
    if channels != 3:
        raise ValueError(
            f"Expected an RGB array with 3 channels; got {channels}."
        )

    # The median filter requires a positive odd-sized window so that
    # every pixel has a well-defined central element.
    if filter_size < 1 or filter_size % 2 == 0:
        raise ValueError(
            f"`filter_size` must be a positive odd integer; "
            f"got {filter_size}."
        )

    # Limit the window size to keep the kernel's local sorting workload
    # bounded and avoid excessive register/local-memory usage.
    if filter_size > 15:
        raise ValueError(
            f"`filter_size` must not exceed 15; got {filter_size}."
        )

    # Allocate the output directly on the GPU with the same shape and
    # dtype as the input array.
    output = cp.empty_like(gpu_array)

    # Use a two-dimensional 16 x 16 thread block. Each CUDA thread
    # processes one output pixel.
    block = (16, 16)

    # Calculate the number of blocks required to cover the complete
    # image dimensions.
    grid = (
        (width + block[0] - 1) // block[0],
        (height + block[1] - 1) // block[1]
    )

    # Launch the CUDA kernel. The kernel processes the three RGB
    # channels independently and writes the filtered pixels to output.
    median_rgb_kernel(
        grid,
        block,
        (
            gpu_array,
            output,
            width,
            height,
            filter_size
        )
    )

    return output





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
cpdef object median_filter_gpu(
    object surface_,
    unsigned int size_=5
):
    """
    Apply a median filter to a Pygame surface using GPU acceleration.

    The median filter is a non-linear filter that reduces noise by replacing
    each pixel value with the median value of its surrounding neighborhood.
    The filter is applied independently to the red, green, and blue channels.

    The input surface must be a valid 24-bit or 32-bit Pygame surface.
    The processed pixel data is transferred to the GPU, filtered using
    CuPy, and converted back to a new 24-bit RGB Pygame surface.

    Parameters
    ----------
    surface_ : pygame.Surface
        The input Pygame surface to be processed. The surface must use
        either 3 or 4 bytes per pixel.

    size_ : unsigned int, optional
        Size of the median-filter neighborhood. Must be greater than zero.
        The default is 5.

    Raises
    ------
    TypeError
        If ``surface_`` is not a ``pygame.Surface``.

    ValueError
        If ``size_`` is not greater than zero.
        If the surface does not use 3 or 4 bytes per pixel.
        If the surface pixels cannot be referenced as a 3D array.
        If the surface width or height is less than 1.

    Returns
    -------
    pygame.Surface
        A new 24-bit RGB Pygame surface containing the median-filtered
        image.

    Notes
    -----
    - The red, green, and blue channels are filtered independently.
    - GPU processing is performed using CuPy and
      ``cupyx.scipy.ndimage.median_filter``.
    - The input surface is not modified.
    - A 32-bit input surface is returned as a 24-bit RGB surface.
    """

    # Ensure the neighborhood size is valid.
    if size_ <= 0:
        raise ValueError(
            f"Argument `size_` must be greater than 0, got {size_}."
        )

    # Ensure the input is a valid Pygame surface.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            f"Argument `surface_` must be a pygame.Surface, "
            f"but got {type(surface_)}."
        )

    cdef unsigned char bytesize

    # Get the number of bytes used to represent each surface pixel.
    bytesize = surface_.get_bytesize()

    # Only 24-bit and 32-bit surfaces are supported.
    if bytesize not in (3, 4):
        raise ValueError(
            f"Argument `surface_` must have 3 or 4 bytes per pixel, "
            f"got {bytesize}."
        )

    cdef unsigned char [:, :, :] rgb_array

    # Try to obtain a 3D view of the surface pixel data.
    try:
        rgb_array = surface_.get_view('3')

    except Exception as e:
        raise ValueError(
            "\nCannot reference `surface_` pixels into a 3D array.\n%s" % e
        )

    cdef:
        Py_ssize_t w = (<object>rgb_array).shape[0]
        Py_ssize_t h = (<object>rgb_array).shape[1]

    # Validate surface dimensions.
    if w < 1 or h < 1:
        raise ValueError(
            f"Surface dimensions must be greater than 0, got ({w}, {h})."
        )

    # Convert the surface pixel data to a CuPy array without copying
    # when the underlying memory layout permits it.
    gpu_array = cp.asarray(rgb_array, copy=False)

    # Apply the median filter independently to each RGB channel.
    median_filter_cupy(gpu_array, size_)

    # Convert from (width, height, channels) to (height, width, channels)
    # for conversion back to a Pygame RGB surface.
    gpu_array = gpu_array.transpose(1, 0, 2)

    # Create and return a new 24-bit RGB Pygame surface from the
    # filtered pixel data.
    return frombuffer(
        gpu_array.tobytes(),
        (w, h),
        "RGB"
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
cdef inline void median_filter_cupy(
    object gpu_array_,
    unsigned int size_=5
):
    """
    Apply a median filter independently to each RGB channel on the GPU.

    The median filter replaces each pixel value with the median value of
    the pixels contained within the specified neighborhood. Processing
    each channel independently helps reduce noise while preserving image
    edges and color information.

    Parameters
    ----------
    gpu_array_ : cp.ndarray
        A CuPy 3D array containing an RGB image with shape
        ``(height, width, 3)``. The array is expected to contain
        8-bit unsigned integer pixel values in the range [0, 255].

    size_ : unsigned int, optional
        Size of the median-filter neighborhood. Must be greater than zero.
        The default is 5.

    Returns
    -------
    None
        The input ``gpu_array_`` is modified in-place.

    Notes
    -----
    - The median filter is applied independently to the R, G, and B channels.
    - The filtering operation is performed on the GPU using
      ``cupyx.scipy.ndimage.median_filter``.
    - The filtered channel is written back to the corresponding channel
      of ``gpu_array_``.
    """

    # Apply the median filter independently to the red channel.
    gpu_array_[:, :, 0] = \
        cupyx.scipy.ndimage.median_filter(
            input=gpu_array_[:, :, 0],
            size=size_
        )

    # Apply the median filter independently to the green channel.
    gpu_array_[:, :, 1] = \
        cupyx.scipy.ndimage.median_filter(
            input=gpu_array_[:, :, 1],
            size=size_
        )

    # Apply the median filter independently to the blue channel.
    gpu_array_[:, :, 2] = \
        cupyx.scipy.ndimage.median_filter(
            input=gpu_array_[:, :, 2],
            size=size_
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
cpdef object gaussian_5x5_gpu(
    object surface_,
    unsigned char times = 5
):
    """
    Apply a 5x5 Gaussian blur repeatedly to a Pygame surface using GPU acceleration.

    The function extracts the RGB pixel data from the input surface,
    transfers it to GPU memory through CuPy, and applies the predefined
    5x5 Gaussian kernel independently to the red, green, and blue
    channels. The Gaussian convolution is repeated ``times`` times.

    Parameters
    ----------
    surface_ : pygame.Surface
        The input Pygame surface to be blurred. The surface must use
        either 3 or 4 bytes per pixel.

    times : unsigned char, default=5
        Number of times the 5x5 Gaussian convolution is applied.
        Must be greater than zero. Increasing this value produces
        progressively stronger smoothing.

    Raises
    ------
    TypeError
        If ``surface_`` is not a ``pygame.Surface``.

    ValueError
        If ``surface_`` does not use 3 or 4 bytes per pixel.
        If the surface pixel data cannot be referenced as a 3D array.
        If the surface width or height is less than 1.
        If ``times`` is zero.

    Returns
    -------
    pygame.Surface
        A new 24-bit RGB Pygame surface containing the blurred image.

    Notes
    -----
    - The Gaussian filter uses the predefined ``gaussian_kernel_5x5``.
    - The red, green, and blue channels are processed independently.
    - The convolution is performed ``times`` times.
    - GPU processing uses CuPy and
      ``cupyx.scipy.ndimage.convolve``.
    - The input surface is not modified.
    - A 32-bit input surface is returned as a 24-bit RGB surface.
    """

    # Ensure the input is a valid Pygame surface.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            f"Argument `surface_` must be a pygame.Surface, "
            f"got {type(surface_)}."
        )

    cdef unsigned char bytesize

    # Get the number of bytes used to represent each surface pixel.
    bytesize = surface_.get_bytesize()

    # Only 24-bit and 32-bit surfaces are supported.
    if bytesize not in (3, 4):
        raise ValueError(
            f"Argument `surface_` must have 3 or 4 bytes per pixel, "
            f"got {bytesize}."
        )

    # Ensure at least one Gaussian convolution is requested.
    if times < 1:
        raise ValueError(
            f"Argument `times` must be greater than zero; got {times}."
        )


    # Obtain a 3D RGB view of the surface pixel data.
    try:
        rgb_array = pixels3d(surface_)

    except Exception as e:
        raise ValueError(
            f"Cannot reference `surface_` pixels as a 3D array.\n{e}"
        )

    cdef Py_ssize_t w, h

    # Extract the surface dimensions from the RGB pixel array.
    # Pygame uses the (width, height, channels) layout.
    w, h = (<object>rgb_array).shape[:2]

    # Validate the surface dimensions.
    if w < 1 or h < 1:
        raise ValueError(
            f"Surface dimensions must be greater than zero; "
            f"got width={w}, height={h}."
        )

    # Transfer the RGB pixel data to GPU memory.
    gpu_array = cp.asarray(
        rgb_array,
        order='C',
        copy=False
    )

    # Apply the 5x5 Gaussian blur repeatedly.
    gaussian_5x5_cupy(
        gpu_array,
        times
    )

    # Convert from (width, height, channels) to
    # (height, width, channels) for the output buffer.
    gpu_array = gpu_array.transpose(1, 0, 2)

    # Transfer the filtered RGB data back to host memory and
    # create a new 24-bit RGB Pygame surface.
    return frombuffer(
        gpu_array.tobytes(),
        (w, h),
        "RGB"
    )


# Normalized 5x5 Gaussian blur kernel.
#
# The kernel is derived from the outer product of the 1D Gaussian
# approximation [1, 4, 6, 4, 1], producing a symmetric 5x5 matrix.
#
# The sum of all coefficients is 256, so multiplying by 1 / 256
# normalizes the kernel and preserves the average image brightness.
#
# The kernel uses float32 values to match CuPy's single-precision
# processing and avoid unnecessary double-precision calculations.

gaussian_kernel_5x5 = (
    cp.array(
        [
            [1,  4,  6,  4, 1],
            [4, 16, 24, 16, 4],
            [6, 24, 36, 24, 6],
            [4, 16, 24, 16, 4],
            [1,  4,  6,  4, 1]
        ],
        dtype=cp.float32
    )
    * <float>1.0 / <float>256.0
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
cdef inline void gaussian_5x5_cupy(
    object gpu_array_,
    const unsigned char times
):
    """
    Apply a 5x5 Gaussian blur repeatedly to each RGB channel on the GPU.

    The function convolves each color channel with the predefined
    ``gaussian_kernel_5x5`` using CuPy's GPU-accelerated convolution
    routine. The convolution is repeated ``times`` times, with each
    iteration operating on the result of the previous iteration.

    Parameters
    ----------
    gpu_array_ : cupy.ndarray
        A CuPy 3D array containing an RGB image with shape
        ``(height, width, 3)``. The red, green, and blue channels
        are processed independently.

    times : unsigned char
        Number of times the 5x5 Gaussian convolution is applied.
        Must be greater than zero.

    Returns
    -------
    None
        The input ``gpu_array_`` is modified in-place.

    Notes
    -----
    - The Gaussian kernel is provided by ``gaussian_kernel_5x5``.
    - Each RGB channel is processed independently.
    - ``mode='constant'`` treats pixels outside the image boundaries
      as ``cval=0.0``.
    - Each iteration uses the output of the previous convolution.
    - GPU processing is performed by
      ``cupyx.scipy.ndimage.convolve``.
    """

    # Reference CuPy's GPU-accelerated convolution function.
    conv = cupyx.scipy.ndimage.convolve

    for i in range(times):
        # Apply the 5x5 Gaussian convolution to the red channel.
        gpu_array_[:, :, 0] = conv(
            gpu_array_[:, :, 0],
            gaussian_kernel_5x5,
            mode='constant',
            cval=0.0
        )

        # Apply the 5x5 Gaussian convolution to the green channel.
        gpu_array_[:, :, 1] = conv(
            gpu_array_[:, :, 1],
            gaussian_kernel_5x5,
            mode='constant',
            cval=0.0
        )

        # Apply the 5x5 Gaussian convolution to the blue channel.
        gpu_array_[:, :, 2] = conv(
            gpu_array_[:, :, 2],
            gaussian_kernel_5x5,
            mode='constant',
            cval=0.0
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
cpdef object gaussian_3x3_gpu(
    object surface_,
    unsigned char times = 5
):
    """
    Apply a 3x3 Gaussian blur repeatedly to a Pygame surface using GPU acceleration.

    The function exposes the RGB pixel data of the input surface as a 3D
    array, transfers it to GPU memory through CuPy, and applies the
    predefined 3x3 Gaussian kernel independently to the red, green, and
    blue channels. The Gaussian convolution is repeated ``times`` times.

    Parameters
    ----------
    surface_ : pygame.Surface
        The input Pygame surface to be blurred. The surface must use
        either 3 or 4 bytes per pixel.

    times : unsigned char, default=5
        Number of times the 3x3 Gaussian convolution is applied.
        Must be greater than zero. Increasing this value produces
        progressively stronger smoothing.

    Raises
    ------
    TypeError
        If ``surface_`` is not a ``pygame.Surface``.

    ValueError
        If ``surface_`` does not use 3 or 4 bytes per pixel.
        If the surface pixel data cannot be referenced as a 3D array.
        If the surface width or height is less than 1.
        If ``times`` is zero.

    Returns
    -------
    pygame.Surface
        A new 24-bit RGB Pygame surface containing the blurred image.

    Notes
    -----
    - The Gaussian filter uses the predefined ``gaussian_kernel_3x3``.
    - The red, green, and blue channels are processed independently.
    - The convolution is performed ``times`` times.
    - GPU processing uses CuPy and
      ``cupyx.scipy.ndimage.convolve``.
    - The convolution uses ``mode='constant'`` with ``cval=0.0`` for
      pixels outside the image boundaries.
    - The input surface is not modified.
    - A 32-bit input surface is returned as a 24-bit RGB surface.
    """

    # Ensure the input is a valid Pygame surface.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            f"Argument `surface_` must be a pygame.Surface, "
            f"got {type(surface_)}."
        )

    cdef unsigned char bytesize

    # Get the number of bytes used to represent each surface pixel.
    bytesize = surface_.get_bytesize()

    # Only 24-bit and 32-bit surfaces are supported.
    if bytesize not in (3, 4):
        raise ValueError(
            f"Argument `surface_` must have 3 or 4 bytes per pixel, "
            f"got {bytesize}."
        )

    # Ensure at least one Gaussian convolution is requested.
    if times < 1:
        raise ValueError(
            f"Argument `times` must be greater than zero; got {times}."
        )

    cdef unsigned char[:, :, :] rgb_array

    # Obtain a 3D view of the surface's RGB pixel data.
    try:
        rgb_array = surface_.get_view('3')

    except Exception as e:
        raise ValueError(
            f"Cannot reference `surface_` pixels as a 3D array.\n{e}"
        )

    cdef:
        Py_ssize_t w, h

    # Extract the surface dimensions from the RGB pixel view.
    # Pygame exposes this view using the (width, height, channels) layout.
    w, h = (<object>rgb_array).shape[:2]

    # Validate the surface dimensions.
    if w < 1 or h < 1:
        raise ValueError(
            f"Surface width and height must be greater than zero; "
            f"got width={w}, height={h}."
        )

    # Convert the surface pixel data to a CuPy array for GPU processing.
    gpu_array = cp.asarray(
        rgb_array,
        copy=False
    )

    # Apply the 3x3 Gaussian blur repeatedly.
    gaussian_3x3_cupy(
        gpu_array,
        times
    )

    # Convert from (width, height, channels) to
    # (height, width, channels) for the output buffer.
    gpu_array = gpu_array.transpose(1, 0, 2)

    # Transfer the filtered RGB data back to host memory and
    # create a new 24-bit RGB Pygame surface.
    return pygame.image.frombuffer(
        gpu_array.tobytes(),
        (w, h),
        "RGB"
    )

# Normalized 3x3 Gaussian blur kernel.
#
# The kernel is derived from the outer product of the 1D Gaussian
# approximation [1, 2, 1], producing a symmetric 3x3 matrix.
#
# The sum of all coefficients is 16, so multiplying by 1 / 16
# normalizes the kernel and preserves the average image brightness.
#
# The kernel uses float32 values for single-precision GPU processing.

gaussian_kernel_3x3 = (
    cp.array(
        [
            [1, 2, 1],
            [2, 4, 2],
            [1, 2, 1]
        ],
        dtype=cp.float32
    )
    * <float>1.0 / <float>16.0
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
cdef inline void gaussian_3x3_cupy(
    object gpu_array_,
    const unsigned char times
):
    """
    Apply a 3x3 Gaussian blur repeatedly to each RGB channel on the GPU.

    The function convolves each color channel with the predefined
    ``gaussian_kernel_3x3`` using CuPy's GPU-accelerated convolution
    routine. The convolution is repeated ``times`` times, with each
    iteration operating on the result of the previous iteration.

    Parameters
    ----------
    gpu_array_ : cupy.ndarray
        A CuPy 3D array containing an RGB image with shape
        ``(height, width, 3)``. The red, green, and blue channels
        are processed independently.

    times : unsigned char
        Number of times the 3x3 Gaussian convolution is applied.
        Must be greater than zero.

    Returns
    -------
    None
        The input ``gpu_array_`` is modified in-place.

    Notes
    -----
    - The Gaussian kernel is provided by ``gaussian_kernel_3x3``.
    - Each RGB channel is processed independently.
    - ``mode='constant'`` treats pixels outside the image boundaries
      as ``cval=0.0``.
    - Each iteration uses the output of the previous convolution.
    - GPU processing is performed by
      ``cupyx.scipy.ndimage.convolve``.
    """

    for i in range(times):
        # Apply the 3x3 Gaussian convolution to the red channel.
        gpu_array_[:, :, 0] = cupyx.scipy.ndimage.convolve(
            gpu_array_[:, :, 0],
            gaussian_kernel_3x3,
            mode='constant',
            cval=0.0
        )

        # Apply the 3x3 Gaussian convolution to the green channel.
        gpu_array_[:, :, 1] = cupyx.scipy.ndimage.convolve(
            gpu_array_[:, :, 1],
            gaussian_kernel_3x3,
            mode='constant',
            cval=0.0
        )

        # Apply the 3x3 Gaussian convolution to the blue channel.
        gpu_array_[:, :, 2] = cupyx.scipy.ndimage.convolve(
            gpu_array_[:, :, 2],
            gaussian_kernel_3x3,
            mode='constant',
            cval=0.0
        )

# ============================================================================
# Sobel Edge Detection CUDA Kernel
# ============================================================================
#
# Computes the Sobel gradient magnitude for a filter window.
#
# The kernel applies the horizontal (Gx) and vertical (Gy) Sobel operators
# to the values contained in the filter window. The resulting gradient
# magnitude is used to detect intensity transitions corresponding to image
# edges.
#
# The gradient magnitude is calculated as:
#
#     magnitude = sqrt(s_x^2 + s_y^2)
#
# The result is clamped to the valid 8-bit intensity range [0, 255].
# A user-supplied threshold is then applied to suppress weak gradients.
#
# Parameters
# ----------
# buffer
#     Pointer to the filter window values.
#
# filter_size
#     Number of values contained in the filter window.
#
#
# return_value
#     Pointer where the resulting Sobel magnitude is stored.
#
# Notes
# -----
# The Sobel operators are stored in CUDA constant memory because their
# coefficients are read-only and reused for every filter operation.
#
# The implementation expects a 3x3 filter window containing 9 values.
# ============================================================================

sobel_kernel = cp.RawKernel(
    r'''
    // Horizontal Sobel operator.
    // Detects intensity changes primarily in the vertical direction.
    __constant__ double gx[9] = {
         1.0,  2.0,  1.0,
         0.0,  0.0,  0.0,
        -1.0, -2.0, -1.0
    };

    // Vertical Sobel operator.
    // Detects intensity changes primarily in the horizontal direction.
    __constant__ double gy[9] = {
         1.0,  0.0, -1.0,
         2.0,  0.0, -2.0,
         1.0,  0.0, -1.0
    };

    extern "C" __global__ __forceinline__
    void sobel_kernel(
        double* buffer,
        const int filter_size,
        double* return_value
    )
    {
        // Accumulated horizontal and vertical Sobel gradients.
        double s_x = 0.0;
        double s_y = 0.0;

        // Gradient magnitude.
        double magnitude;

        // Apply both Sobel operators to the filter window.
        for (int i = 0; i < filter_size; ++i) {
            s_x += buffer[i] * gx[i];
            s_y += buffer[i] * gy[i];
        }

        // Compute the Euclidean magnitude of the Sobel gradient.
        magnitude = __fsqrt_rn(s_x * s_x + s_y * s_y);

        // Clamp the result to the valid 8-bit intensity range.
        if (magnitude > 255.0) {
            magnitude = 255.0;
        }

        // Suppress gradients below the user-supplied threshold.
        if (magnitude > 25) {
            return_value[0] = magnitude;
        }
        else {
            return_value[0] = 0.0;
        }
    }
    ''',
    'sobel_kernel'
)





# ============================================================================
# Prewitt Edge Detection CUDA Kernel
# ============================================================================
#
# Computes the Prewitt gradient magnitude for a filter window.
#
# The kernel applies the horizontal (Gx) and vertical (Gy) Prewitt operators
# to the values supplied by CuPy's generic_filter mechanism. The resulting
# gradient magnitude is used to detect intensity transitions corresponding
# to image edges.
#
# The gradient magnitude is calculated as:
#
#     magnitude = sqrt(s_x^2 + s_y^2)
#
# Values above 255.0 are clamped to the maximum 8-bit intensity. A fixed
# threshold of 12.0 is then applied to suppress weak gradients.
#
# Parameters passed by CuPy's generic_filter:
#
#     buffer
#         Pointer to the filter window values.
#
#     filter_size
#         Number of values contained in the filter window.
#
#     return_value
#         Pointer where the resulting Prewitt magnitude is stored.
#
# Notes
# -----
# The kernel uses the signature required by ``cp.generic_filter``:
#
#     __global__ void func(
#         double *buffer,
#         int filter_size,
#         double *return_value
#     )
#
# The Prewitt operators are stored in CUDA constant memory because their
# coefficients are read-only and reused for every filter operation.
#
# The implementation expects a 3x3 filter window containing 9 values.
# ============================================================================

prewitt_kernel = cp.RawKernel(
    r'''
    // Horizontal Prewitt operator.
    // Detects intensity changes primarily in the horizontal direction.
    __constant__ double gx[9] = {
         1.0,  0.0, -1.0,
         1.0,  0.0, -1.0,
         1.0,  0.0, -1.0
    };

    // Vertical Prewitt operator.
    // Detects intensity changes primarily in the vertical direction.
    __constant__ double gy[9] = {
         1.0,  1.0,  1.0,
         0.0,  0.0,  0.0,
        -1.0, -1.0, -1.0
    };

    extern "C" __global__
    void prewitt_kernel(
        double* buffer,
        int filter_size,
        double* return_value
    )
    {
        // Accumulated horizontal and vertical Prewitt gradients.
        double s_x = 0.0;
        double s_y = 0.0;

        // Resulting gradient magnitude.
        double magnitude = 0.0;

        // Minimum gradient magnitude required to classify a pixel as
        // an edge.
        const double threshold = 12.0;

        // Apply both Prewitt operators to the filter window.
        for (int i = 0; i < filter_size; ++i) {
            s_x += buffer[i] * gx[i];
            s_y += buffer[i] * gy[i];
        }

        // Compute the Euclidean magnitude of the Prewitt gradient.
        magnitude = __fsqrt_rn(s_x * s_x + s_y * s_y);

        // Clamp the result to the valid 8-bit intensity range.
        if (magnitude > 255.0) {
            magnitude = 255.0;
        }

        // Suppress weak gradients and keep only detected edges.
        if (magnitude > threshold) {
            return_value[0] = magnitude;
        }
        else {
            return_value[0] = 0.0;
        }
    }
    ''',
    'prewitt_kernel'
)
# ============================================================================
# Canny Gaussian Smoothing CUDA Kernel
# ============================================================================
#
# Applies a 5x5 Gaussian-like smoothing filter used as the initial
# noise-reduction stage of the Canny edge-detection pipeline.
#
# The filter coefficients are stored in CUDA constant memory and normalized
# by the sum of all coefficients (159). The resulting value is then clamped
# to the valid 8-bit intensity range [0, 255].
#
# Parameters passed by CuPy's generic_filter:
#
#     buffer
#         Pointer to the values contained in the filter window.
#
#     filter_size
#         Number of values in the filter window.
#
#     return_value
#         Pointer where the smoothed pixel value is stored.
#
# Notes
# -----
# The kernel uses the signature required by ``cp.generic_filter``:
#
#     __global__ void func(
#         double *buffer,
#         int filter_size,
#         double *return_value
#     )
#
# The smoothing kernel is:
#
#     2   4   5   4   2
#     4   9  12   9   4
#     5  12  15  12   5
#     4   9  12   9   4
#     2   4   5   4   2
#
# The coefficients sum to 159, which is therefore used to normalize the
# convolution result.
#
# The implementation expects a 5x5 filter window containing 25 values.
# ============================================================================

canny_smooth = cp.RawKernel(
    r'''
    // 5x5 Gaussian-like smoothing kernel.
    //
    // The coefficients are stored in constant memory because they are
    // read-only and reused for every filter operation.
    __constant__ double kernel[5][5] = {
        {2.0,  4.0,  5.0,  4.0,  2.0},
        {4.0,  9.0, 12.0,  9.0,  4.0},
        {5.0, 12.0, 15.0, 12.0,  5.0},
        {4.0,  9.0, 12.0,  9.0,  4.0},
        {2.0,  4.0,  5.0,  4.0,  2.0}
    };

    extern "C" __global__
    void canny_smooth(
        double* buffer,
        int filter_size,
        double* return_value
    )
    {
        // Accumulated weighted pixel value.
        double color = 0.0;

        // Apply the complete 5x5 smoothing kernel.
        for (int i = 0; i < filter_size; ++i) {
            for (int kx = 0; kx < 5; ++kx) {
                for (int ky = 0; ky < 5; ++ky) {
                    color += buffer[i] * kernel[kx][ky] / 159.0;
                }
            }
        }

        // Average the accumulated result over the 25 positions.
        color /= 25.0;

        // Clamp the result to the valid 8-bit intensity range.
        if (color > 255.0) {
            color = 255.0;
        }
        else if (color < 0.0) {
            color = 0.0;
        }

        // Store the smoothed pixel value.
        return_value[0] = color;
    }
    ''',
    'canny_smooth'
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
cpdef object sobel_gpu(object surface_):
    """
    Applies the Sobel edge detection filter to a grayscale image using GPU acceleration.

    This function assumes the input image is **grayscale**, meaning the same intensity 
    is present in all three RGB channels. It applies the Sobel filter using only the red 
    channel (`R`), though the green (`G`) or blue (`B`) channels could also be used. 

    If the input image is not truly grayscale, the Sobel effect may vary slightly because 
    the RGB channels might have different intensities.

    **Processing Details:**
    - Converts the `pygame.Surface` into a 3D array (`H, W, RGB`).
    - Transfers the image data to the GPU using `CuPy`.
    - Applies the Sobel filter using `sobel_cupy()`, which operates on the GPU.
    - Converts the processed GPU array back to a `pygame.Surface`.

    Parameters:
    -----------
    surface_ : pygame.Surface
        A 24-bit or 32-bit `pygame.Surface` representing the input image.

    Returns:
    --------
    pygame.Surface
        A new `pygame.Surface` with the Sobel edge detection effect applied format 24-bit

    Raises:
    -------
    TypeError:
        If `surface_` is not a `pygame.Surface`.
    ValueError:
        If the surface has invalid dimensions or cannot be converted into an array.

    Notes:
    ------
    - The function assumes that `sobel_cupy()` is implemented to process the GPU array.
    - The final image retains the `RGB` format, but only the red channel is modified.
    """

    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            f"Argument `surface_` must be a pygame.Surface, got {type(surface_)}.")

    cdef unsigned char bytesize

    # Get the number of bytes used to represent each surface pixel.
    bytesize = surface_.get_bytesize()

    # Only 24-bit and 32-bit surfaces are supported.
    if bytesize not in (3, 4):
        raise ValueError(
            f"Argument `surface_` must have 3 or 4 bytes per pixel, "
            f"got {bytesize}."
        )


    cdef unsigned char [:, :, :] cpu_array_

    try:
        # Retrieve pixel data as a 3D array (H, W, RGB)
        cpu_array_ = surface_.get_view('3')

    except Exception as e:
        raise ValueError(f"\nCannot reference `surface_` pixels into a 3D array.\n{e}")

    cdef:
        Py_ssize_t w, h

    # Get image dimensions
    w, h = cpu_array_.shape[:2]

    if w < 1 or h < 1:
        raise ValueError(
            "Surface width or height cannot be zero or negative!"
        )

    # Transfer data to GPU (CuPy array)
    gpu_array = cp.asarray(cpu_array_, copy=False)


    # Apply Sobel edge detection on the GPU
    sobel_cupy(gpu_array)


    gpu_array = gpu_array.transpose(1, 0, 2)

    # Convert the processed GPU array back to a Pygame surface
    return frombuffer(
        gpu_array.tobytes(),
        (w, h),
        "RGB")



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
cdef inline void sobel_cupy(object gpu_array_):
    """
    Apply Sobel edge detection to the red channel on the GPU.

    The function applies the predefined ``sobel_kernel`` to the red
    channel of the input CuPy array using
    ``cupyx.scipy.ndimage.generic_filter``. The resulting edge image
    is converted to 8-bit unsigned integers and written to all three
    RGB channels.

    Parameters
    ----------
    gpu_array_ : cupy.ndarray
        A CuPy 3D array containing an RGB image with shape
        ``(height, width, 3)``. The red channel is used as the input
        for Sobel edge detection.

    Returns
    -------
    None
        The input ``gpu_array_`` is modified in-place.

    Notes
    -----
    - Sobel edge detection is applied only to the red channel.
    - The resulting edge image is copied to the red, green, and blue
      channels.
    - The output is converted to ``cp.uint8``.
    - The function uses the predefined ``sobel_kernel``.
    - The input image is expected to contain equivalent grayscale data
      in the red channel when used for grayscale edge detection.
    """

    cdef object r
    cdef object sobel2d_r

    # Extract the red channel used as the input for Sobel edge detection.
    r = gpu_array_[:, :, 0]

    # Apply the 3x3 Sobel filter using CuPy's generic GPU filter.
    # The result is converted to an 8-bit unsigned integer array.
    sobel2d_r = cupyx.scipy.ndimage.generic_filter(
        input=r,
        function=sobel_kernel,
        size=3,
    ).astype(dtype=cp.uint8)

    # Write the Sobel edge image to all three RGB channels.
    gpu_array_[:, :, 0], \
    gpu_array_[:, :, 1], \
    gpu_array_[:, :, 2] = sobel2d_r, sobel2d_r, sobel2d_r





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
cpdef object prewitt_gpu(object surface_):
    """
    Apply Prewitt edge detection to a Pygame surface using GPU acceleration.

    The function exposes the RGB pixel data of the input surface as a 3D
    array, transfers it to GPU memory through CuPy, and applies the
    predefined Prewitt filter to the red channel. The resulting edge
    image is written to all three RGB channels, producing a grayscale
    edge-detection image.

    Parameters
    ----------
    surface_ : pygame.Surface
        The input Pygame surface. The surface must use either 3 or
        4 bytes per pixel. For grayscale edge detection, the RGB
        channels should contain equivalent intensity values.

    Raises
    ------
    TypeError
        If ``surface_`` is not a ``pygame.Surface``.

    ValueError
        If ``surface_`` does not use 3 or 4 bytes per pixel.
        If the surface pixel data cannot be referenced as a 3D array.
        If the surface width or height is less than 1.

    Returns
    -------
    pygame.Surface
        A new 24-bit RGB Pygame surface containing the Prewitt
        edge-detection result.

    Notes
    -----
    - Prewitt edge detection is applied to the red channel.
    - The resulting edge image is written to the R, G, and B channels.
    - The input surface is not modified.
    - A 32-bit input surface is returned as a 24-bit RGB surface.
    - The function uses the predefined Prewitt kernel in ``prewitt_cupy``.
    """

    # Ensure the input is a valid Pygame surface.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            f"Argument `surface_` must be a pygame.Surface, "
            f"got {type(surface_)}."
        )

    cdef unsigned char bytesize

    # Get the number of bytes used to represent each surface pixel.
    bytesize = surface_.get_bytesize()

    # Only 24-bit and 32-bit surfaces are supported.
    if bytesize not in (3, 4):
        raise ValueError(
            f"Argument `surface_` must have 3 or 4 bytes per pixel, "
            f"got {bytesize}."
        )

    cdef unsigned char[:, :, :] rgb_array

    # Obtain a 3D view of the surface's RGB pixel data.
    try:
        rgb_array = surface_.get_view('3')

    except Exception as e:
        raise ValueError(
            f"Cannot reference `surface_` pixels as a 3D array.\n{e}"
        )

    cdef:
        Py_ssize_t w, h

    # Extract the surface dimensions from the RGB pixel view.
    # Pygame exposes this view using the (width, height, channels) layout.
    w, h = (<object>rgb_array).shape[:2]

    # Validate the surface dimensions.
    if w < 1 or h < 1:
        raise ValueError(
            "Surface width or height cannot be zero or negative!"
        )

    # Transfer the surface pixel data to GPU memory.
    gpu_array = cp.asarray(
        rgb_array,
        copy=False
    )

    # Apply Prewitt edge detection to the GPU array.
    prewitt_cupy(
        w,
        h,
        gpu_array
    )

    # Convert from (width, height, channels) to
    # (height, width, channels) for the output buffer.
    gpu_array = gpu_array.transpose(1, 0, 2)

    # Transfer the processed RGB data back to host memory and
    # create a new 24-bit RGB Pygame surface.
    return frombuffer(
        gpu_array.tobytes(),
        (w, h),
        "RGB"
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
cdef inline void prewitt_cupy(
    const Py_ssize_t w,
    const Py_ssize_t h,
    object gpu_array_
):
    """
    Apply Prewitt edge detection to an RGB image on the GPU.

    The Prewitt filter is applied to the red channel of the input
    image. The resulting edge map is then written to all three RGB
    channels.

    Parameters
    ----------
    w : Py_ssize_t
        Width of the image.

    h : Py_ssize_t
        Height of the image.

    gpu_array_ : cupy.ndarray
        A 3D CuPy array containing an RGB image. The expected layout
        is ``(height, width, 3)``. The array is modified in-place.

    Returns
    -------
    None
        The input ``gpu_array_`` is modified in-place.

    Notes
    -----
    - The input array is expected to already reside on the GPU.
    - Prewitt edge detection is applied only to the red channel.
    - The resulting edge map is copied to the red, green, and blue
      channels.
    - The filtered result is converted to ``cp.uint8``.
    - The ``w`` and ``h`` parameters are retained for API consistency
      but are not required by the CuPy filter operation.
    """

    # Extract the red channel used for Prewitt edge detection.
    r = gpu_array_[:, :, 0]

    # Apply the 3x3 Prewitt filter to the red channel.
    prewitt2d_r = cupyx.scipy.ndimage.generic_filter(
        r,
        prewitt_kernel,
        3
    ).astype(dtype=cp.uint8)


    # Write the Prewitt edge image to all three RGB channels.
    gpu_array_[:, :, 0], \
    gpu_array_[:, :, 1], \
    gpu_array_[:, :, 2] = (
        prewitt2d_r,
        prewitt2d_r,
        prewitt2d_r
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
cpdef object canny_gpu(object surface_):
    """
    Apply Canny edge detection to a Pygame surface using GPU acceleration.

    The Canny edge detection algorithm is applied to the red channel of
    the input image. The resulting edge map is written to all three RGB
    channels. For best results, the input image should be grayscale so
    that all RGB channels contain equivalent intensity values.

    Parameters
    ----------
    surface_ : pygame.Surface
        The input Pygame surface. The surface must use either 24-bit
        or 32-bit color depth.

    Returns
    -------
    pygame.Surface
        A new 24-bit RGB Pygame surface containing the Canny edge
        detection result. The input surface is not modified.

    Raises
    ------
    TypeError
        If ``surface_`` is not a ``pygame.Surface``.

    ValueError
        If the surface does not use 3 or 4 bytes per pixel, if its
        pixels cannot be accessed as a 3D array, or if its width or
        height is zero or negative.

    Notes
    -----
    - Canny edge detection is applied to the red channel.
    - The resulting edge map is copied to the red, green, and blue
      channels.
    - A grayscale input image is recommended for consistent results.
    - A 32-bit input surface produces a new 24-bit RGB output surface.
    """

    # Validate the input object before accessing Pygame surface methods.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            f"Argument `surface_` must be a pygame.Surface, "
            f"got {type(surface_)}."
        )

    cdef unsigned char bytesize

    # Get the number of bytes used to represent each pixel.
    bytesize = surface_.get_bytesize()

    # Only 24-bit and 32-bit surfaces are supported.
    if bytesize not in (3, 4):
        raise ValueError(
            f"Argument `surface_` must have 3 or 4 bytes per pixel, "
            f"got {bytesize}."
        )

    # Create a 3D memoryview of the surface pixel data.
    cdef unsigned char [:, :, :] rgb_array

    try:
        rgb_array = surface_.get_view('3')

    except Exception as e:
        raise ValueError(
            "\nCannot reference `surface_` pixels into a 3D array.\n"
            " %s " % e
        )

    # Get the surface dimensions from the 3D pixel array.
    cdef Py_ssize_t w, h
    w, h = (<object>rgb_array).shape[:2]

    # Reject surfaces with invalid dimensions.
    if w < 1 or h < 1:
        raise ValueError(
            f"Surface width and height must be greater than zero! "
            f"Got w={w}, h={h}."
        )

    # Transfer the surface pixel data to the GPU without an unnecessary copy.
    gpu_array = cp.asarray(rgb_array, copy=False)

    # Apply Canny edge detection to the GPU image array.
    canny_cupy(w, h, gpu_array)

    # Transpose from (width, height, channels) to (height, width, channels)
    # for conversion back to a Pygame RGB surface.
    gpu_array = gpu_array.transpose(1, 0, 2)

    # Create and return a new 24-bit RGB Pygame surface.
    return frombuffer(
        gpu_array.tobytes(),
        (w, h),
        "RGB"
    )

# Normalized 5x5 Gaussian smoothing kernel used as the initial
# smoothing stage of the Canny edge-detection pipeline.
#
# The kernel is symmetric around its center and applies stronger
# weighting to pixels near the center of the filter window.
#
# The sum of all coefficients is 256, so multiplying by 1 / 256
# normalizes the kernel and preserves the average image intensity.
#
# The kernel uses float32 values for single-precision GPU processing.

canny_kernel_5x5 = (
    cp.array(
        [
            [2,  4,  5,  4,  2],
            [4,  9, 12,  9,  4],
            [5, 12, 15, 12,  5],
            [4,  9, 12,  9,  4],
            [2,  4,  5,  4,  2]
        ],
        dtype=cp.float32
    )
    * <float>1.0 / <float>256.0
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
cdef inline void canny_cupy(
    const Py_ssize_t w,
    const Py_ssize_t h,
    object gpu_array_
):
    """
    Apply Canny edge detection to an RGB image on the GPU.

    The red channel of the input image is first convolved with the
    predefined 5x5 Canny kernel. A 3x3 Sobel filter is then applied
    to the convolved result to detect and refine image edges. The
    resulting edge map is written to all three RGB channels.

    Parameters
    ----------
    w : Py_ssize_t
        Width of the image.

    h : Py_ssize_t
        Height of the image.

    gpu_array_ : cupy.ndarray
        A 3D CuPy array containing an RGB image. The expected layout
        is ``(height, width, 3)``. The array is modified in-place.

    Returns
    -------
    None
        The input ``gpu_array_`` is modified in-place.

    Notes
    -----
    - The input array is expected to already reside on the GPU.
    - Canny convolution is applied only to the red channel.
    - A 5x5 convolution is followed by a 3x3 Sobel filter.
    - The resulting edge map is converted to ``cp.uint8``.
    - The edge map is copied to the red, green, and blue channels.
    - A grayscale input image is recommended for consistent results.
    - The GPU stream is synchronized before returning.
    """

    # Extract the red channel used for Canny edge detection.
    r = gpu_array_[:, :, 0]

    # Apply the predefined 5x5 Canny convolution kernel.
    r = cupyx.scipy.ndimage.convolve(
        r,
        canny_kernel_5x5,
        mode='constant',
        cval=0.0
    )

    # Apply the 3x3 Sobel filter to refine the detected edges.
    canny2d_r = cupyx.scipy.ndimage.generic_filter(
        r,
        sobel_kernel,
        3
    ).astype(dtype=cp.uint8)

    # Write the resulting edge map to all three RGB channels.
    gpu_array_[:, :, 0], \
    gpu_array_[:, :, 1], \
    gpu_array_[:, :, 2] = (
        canny2d_r,
        canny2d_r,
        canny2d_r
    )



# ============================================================================
# COLOR REDUCTION KERNEL
# ============================================================================
#
# Reduces the number of intensity levels available for each RGB channel.
#
# Each channel is mapped to the nearest quantization level and then scaled
# back to the 0-255 range.
#
# Integer arithmetic is used to avoid floating-point operations:
#
#     level = (channel * color_number + 127) / 255
#     value = level * 255 / color_number
#
# The addition of 127 performs rounding to the nearest integer level.
#
# Parameters
# ----------
# r, g, b : uint8
#     Input RGB channel values in the range [0, 255].
#
# color_number : int16
#     Number of intensity levels used for each RGB channel.
#
# Returns
# -------
# rr, gg, bb : uint8
#     Quantized RGB channel values.
#
# Notes
# -----
# The RGB channels are quantized independently.
# ============================================================================

color_reduction_kernel = cp.ElementwiseKernel(
    'uint8 r, uint8 g, uint8 b, int16 color_number',
    'uint8 rr, uint8 gg, uint8 bb',
    '''
    const int levels = (int)color_number;

    const int qr = ((int)r * levels + 127) / 255;
    const int qg = ((int)g * levels + 127) / 255;
    const int qb = ((int)b * levels + 127) / 255;

    rr = (unsigned char)(qr * 255 / levels);
    gg = (unsigned char)(qg * 255 / levels);
    bb = (unsigned char)(qb * 255 / levels);
    ''',
    'color_reduction_kernel'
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
cpdef object color_reduction_gpu(
    object surface_,
    int color_number=8
):
    """
    Apply GPU-accelerated color quantization to a Pygame surface.

    Each RGB channel is independently reduced to a limited number of
    intensity levels. The `color_number` parameter specifies the number
    of quantization levels available for each individual RGB channel.

    For example, with `color_number=8`, each channel is reduced to
    approximately 8 intensity levels. Since the red, green, and blue
    channels are quantized independently, the theoretical maximum number
    of RGB color combinations is:

        8 ** 3 = 512

    A larger `color_number` produces more available colors and preserves
    more color detail, while a smaller value produces stronger color
    reduction and a more posterized appearance.

    Parameters
    ----------
    surface_ : pygame.Surface
        Input Pygame surface to process. Both 24-bit and 32-bit surfaces
        are supported.

    color_number : int, optional
        Number of quantization levels for each RGB channel.

        For example:

            color_number=2   -> 2 levels per channel
            color_number=4   -> 4 levels per channel
            color_number=8   -> 8 levels per channel
            color_number=16  -> 16 levels per channel

        The theoretical maximum number of RGB color combinations is
        `color_number ** 3`.

        The default value is 8.

    Returns
    -------
    pygame.Surface
        A new 24-bit RGB Pygame surface containing the color-reduced image.

    Raises
    ------
    TypeError
        If `surface_` is not a valid `pygame.Surface` instance.

    ValueError
        If the surface does not use 3 or 4 bytes per pixel, if the surface
        has invalid dimensions, if its pixels cannot be referenced as a
        3-dimensional array, or if `color_number` is less than or equal
        to zero.
    """

    # Validate that the input object is a Pygame Surface.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            f"Argument `surface_` must be a pygame.Surface, "
            f"got {type(surface_)}."
        )

    cdef unsigned char bytesize

    # Get the number of bytes used to represent each pixel.
    bytesize = surface_.get_bytesize()

    # Only 24-bit and 32-bit Pygame surfaces are supported.
    if bytesize not in (3, 4):
        raise ValueError(
            f"Argument `surface_` must have 3 or 4 bytes per pixel, "
            f"got {bytesize}."
        )

    cdef unsigned char[:, :, :] rgb_array

    # Obtain a 3-dimensional view of the surface pixels.
    # The expected layout is width x height x RGB channels.
    try:
        rgb_array = surface_.get_view('3')

    except Exception as e:
        raise ValueError(
            "\nCannot reference `surface_` pixels into a 3D array.\n%s"
            % e
        )

    cdef Py_ssize_t w, h

    # Get the surface dimensions from the pixel array.
    w, h = (<object>rgb_array).shape[:2]

    # Reject surfaces with zero or negative dimensions.
    if w < 1 or h < 1:
        raise ValueError(
            f"Surface width and height must be greater than zero! "
            f"Got w={w}, h={h}."
        )

    # Validate that at least one quantization level is requested
    # for each RGB channel.
    if color_number <= 0:
        raise ValueError(
            f"\nArgument color_number must be greater than 0! "
            f"Got {color_number}."
        )

    # Transfer the surface pixel data to GPU memory without explicitly
    # requesting a copy when the input layout already permits direct use.
    gpu_array = cp.asarray(
        rgb_array,
        copy=False
    )

    # Quantize the RGB channels on the GPU.
    color_reduction_cupy(
        w,
        h,
        gpu_array,
        color_number
    )

    # Convert the array from width x height x RGB to the layout expected
    # by the Pygame surface conversion routine.
    gpu_array = gpu_array.transpose(1, 0, 2)

    # Transfer the processed pixels back to host memory and construct
    # a new 24-bit RGB Pygame surface.
    return frombuffer(
        gpu_array.tobytes(),
        (w, h),
        "RGB"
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
cdef inline void color_reduction_cupy(
    const Py_ssize_t w,
    const Py_ssize_t h,
    object gpu_array_,
    const int color_number
):
    """
    Apply GPU-accelerated color quantization to an RGB image.

    Each RGB channel is quantized independently to a limited number of
    intensity levels. The `color_number` parameter specifies the number
    of quantization levels available for each individual channel.

    For example, when `color_number=8`, the red, green, and blue channels
    are each reduced to approximately 8 intensity levels. This produces
    up to:

        8 ** 3 = 512

    possible RGB color combinations.

    Parameters
    ----------
    w : int
        Image width in pixels.

    h : int
        Image height in pixels.

    gpu_array_ : cupy.ndarray
        3-dimensional CuPy array containing the RGB image data.
        The array must contain three channels representing red, green,
        and blue components.

    color_number : int
        Number of quantization levels for each RGB channel.

        A smaller value produces stronger color reduction, while a larger
        value preserves more color detail. The theoretical maximum number
        of RGB color combinations is `color_number ** 3`.

    Returns
    -------
    None
        The input `gpu_array_` is modified in place.

    Notes
    -----
    The red, green, and blue channels are processed simultaneously by
    `color_reduction_kernel`.

    The kernel operates independently on each pixel and channel, making
    the operation suitable for massively parallel GPU execution.
    """

    # Quantize the red, green, and blue channels independently on the GPU.
    # The three processed channels are written back into the input array,
    # preserving the original array and modifying it in place.
    gpu_array_[:, :, 0], \
    gpu_array_[:, :, 1], \
    gpu_array_[:, :, 2] = color_reduction_kernel(
        gpu_array_[:, :, 0],
        gpu_array_[:, :, 1],
        gpu_array_[:, :, 2],
        color_number
    )






# =============================================================================
# PygameShader - RGB to HSV CUDA Kernel
# =============================================================================
#
# Author      : Yoann Berenguer
# Project     : PygameShader
#
# Description
# -----------
# CUDA kernel for GPU-accelerated RGB -> HSV -> RGB conversion with hue
# rotation.
#
# The kernel reads normalized floating-point RGB components from three GPU
# arrays, converts each pixel to HSV, applies a normalized hue rotation, and
# converts the modified HSV value back to RGB.
#
# RGB input/output
# ----------------
# The RGB components are expected to be stored as float values in the range
# [0.0, 1.0].
#
# Hue rotation
# ------------
# `val` represents one complete hue rotation:
#
#     0.0 ->   0 degrees
#     0.25 -> 90 degrees
#     0.50 -> 180 degrees
#     0.75 -> 270 degrees
#     1.0 -> 360 degrees
#
# Internally, hue is kept in the range [0.0, 6.0) instead of converting it
# to degrees or repeatedly using fmodf(). This reduces arithmetic overhead
# during the RGB -> HSV -> RGB conversion.
#
# Memory
# ------
# The RGB arrays are modified in place. No additional RGB output arrays are
# allocated by the kernel.
#
# Indexing
# --------
# The kernel preserves the PygameShader image indexing convention:
#
#     index = yy * h + xx
#
# Grid and block dimensions are supplied by the caller.
#
# Notes
# -----
# The `val` kernel argument remains a CUDA `double` for compatibility with
# the existing caller. It is converted once per thread to `float`, matching
# the precision used by the rest of the kernel.
# =============================================================================

rgb2hsv_cuda = r'''
    extern "C"

    __global__ __forceinline__ void rgb2hsv(
        float *r,
        float *g,
        float *b,
        const int w,
        const int h,
        const double val
        )
    {
    // Convert the hue rotation value to float because all image calculations
    // in the kernel use single-precision floating-point arithmetic.
    const float val_ = (float)val;

    // Calculate the two-dimensional CUDA thread coordinates.
    const int xx = blockIdx.x * blockDim.x + threadIdx.x;
    const int yy = blockIdx.y * blockDim.y + threadIdx.y;

    // Calculate the linear index of the current pixel.
    const int index = yy * h + xx;

    // Calculate the total number of pixels in the image.
    const int t_max = h * w;

    // Process valid pixel indices.
    if (index > 0 && index < t_max)
    {
        float h_;
        float s;

        // Read the RGB components of the current pixel.
        // RGB values are expected to be normalized to the range [0.0, 1.0].
        const float rr = r[index];
        const float gg = g[index];
        const float bb = b[index];

        // Find the maximum and minimum RGB components.
        // This provides the HSV value and the RGB range required to calculate
        // saturation and hue.
        float mx;
        float mn;

        if (rr > gg)
        {
            mx = rr > bb ? rr : bb;
            mn = gg < bb ? gg : bb;
        }
        else
        {
            mx = gg > bb ? gg : bb;
            mn = rr < bb ? rr : bb;
        }

        // Calculate the difference between the maximum and minimum
        // RGB components.
        const float df = mx - mn;

        // Convert RGB to HSV hue.
        //
        // Hue is kept directly in HSV sector units:
        //
        //     red    -> [0, 1)
        //     green  -> [2, 3)
        //     blue   -> [4, 5)
        //
        // Keeping hue in the [0, 6) range avoids converting to degrees and
        // eliminates the need for fmodf().
        if (df == 0.0f)
        {
            // Zero saturation means that hue is undefined.
            // Use zero for grayscale pixels.
            h_ = 0.0f;
        }
        else
        {
            // Reciprocal of the RGB range used by the hue calculation.
            const float df_ = 1.0f / df;

            if (mx == rr)
            {
                // Red is the dominant RGB component.
                h_ = (gg - bb) * df_;

                // Wrap negative red-sector hue values into [0, 6).
                if (h_ < 0.0f)
                    h_ += 6.0f;
            }
            else if (mx == gg)
            {
                // Green is the dominant RGB component.
                h_ = (bb - rr) * df_ + 2.0f;
            }
            else
            {
                // Blue is the dominant RGB component.
                h_ = (rr - gg) * df_ + 4.0f;
            }
        }

        // Calculate HSV saturation.
        //
        // When the maximum RGB component is zero, saturation is explicitly
        // set to zero to avoid division by zero.
        if (mx == 0.0f)
            s = 0.0f;
        else
            s = df / mx;

        // HSV value is the maximum RGB component.
        const float v = mx;

        // Apply the hue rotation.
        //
        // val_ is normalized to one complete hue rotation, therefore it is
        // multiplied by six to match the internal [0, 6) hue representation.
        h_ += val_ * 6.0f;

        // Wrap the hue after the rotation.
        if (h_ >= 6.0f)
            h_ -= 6.0f;

        // Convert the modified HSV value back to RGB.
        if (s == 0.0f)
        {
            // Grayscale pixels have identical RGB components regardless
            // of their hue.
            r[index] = v;
            g[index] = v;
            b[index] = v;
        }
        else
        {
            // Determine the HSV hue sector.
            //
            // Since h_ is maintained in [0, 6), i is guaranteed to be
            // in the range [0, 5].
            const int i = (int)h_;

            // Fractional position within the current HSV sector.
            const float f = h_ - i;

            // Intermediate RGB values used by the HSV -> RGB conversion.
            const float p = v * (1.0f - s);
            const float q = v * (1.0f - s * f);
            const float t = v * (1.0f - s * (1.0f - f));

            // Select the RGB conversion corresponding to the current
            // hue sector.
            switch (i)
            {
                case 0:
                    r[index] = v;
                    g[index] = t;
                    b[index] = p;
                    break;

                case 1:
                    r[index] = q;
                    g[index] = v;
                    b[index] = p;
                    break;

                case 2:
                    r[index] = p;
                    g[index] = v;
                    b[index] = t;
                    break;

                case 3:
                    r[index] = p;
                    g[index] = q;
                    b[index] = v;
                    break;

                case 4:
                    r[index] = t;
                    g[index] = p;
                    b[index] = v;
                    break;

                case 5:
                    r[index] = v;
                    g[index] = p;
                    b[index] = q;
                    break;
            }
        }
    }
}
'''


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
cpdef object hsv_gpu(
    object surface_,
    const float val_,
    tuple grid_ = None,
    tuple block_ = None
):
    """
    APPLY GPU-ACCELERATED HSV HUE ROTATION TO A PYGAME SURFACE.

    This function applies a hue rotation to a 24-bit or 32-bit Pygame
    surface using a CUDA kernel through CuPy.

    The surface pixels are first exposed as a 3-dimensional RGB memory
    view and transferred to GPU memory as a float32 CuPy array. The RGB
    channels are normalized and processed by `hsv_cupy()`.

    The CUDA kernel converts each pixel from RGB to HSV, modifies the
    hue component using `val_`, and converts the resulting HSV values
    back to RGB.

    The processed image is converted back to 8-bit RGB data and returned
    as a new Pygame surface. The input surface is not modified.

    Parameters:
    -----------
    surface_ : pygame.Surface
        Input Pygame surface containing the source image.
        Surfaces with 3 or 4 bytes per pixel are supported.
        The RGB channels are processed; an alpha channel, when present,
        is not preserved in the returned surface.

    val_ : float
        Normalized hue rotation value in the range [0.0, 1.0].
        The exact angular interpretation of this value is determined by
        the `rgb2hsv` CUDA kernel.

    grid_ : tuple
        CUDA grid dimensions in the format `(x, y)`.
        Both dimensions must be positive integers.

    block_ : tuple
        CUDA block dimensions in the format `(x, y)`.
        Both dimensions must be positive integers and the resulting
        number of threads must comply with the CUDA device limits.

    Returns:
    --------
    pygame.Surface
        A new 24-bit RGB Pygame surface containing the HSV hue-rotated
        image.

    Raises:
    -------
    TypeError
        If `surface_` is not a `pygame.Surface`, or if `grid_` or
        `block_` is not a tuple containing two integers.

    ValueError
        If the surface does not use 3 or 4 bytes per pixel, if `grid_`
        or `block_` is missing or contains invalid dimensions, if the
        surface cannot be exposed as a 3-dimensional RGB array, if the
        surface dimensions are invalid, or if `val_` is outside
        the range [0.0, 1.0].

    Notes:
    ------
    - RGB channel values are converted to float32 before GPU processing.
    - The RGB-to-HSV conversion, hue modification, and HSV-to-RGB
      conversion are performed by the CUDA kernel.
    - The processed image remains in GPU memory until it is converted
      back to Pygame-compatible RGB data.
    - The input `surface_` is not modified.
    """

    # Validate the input object before accessing any Pygame surface methods.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            f"Argument `surface_` must be a pygame.Surface, got {type(surface_)}."
        )

    cdef unsigned char bytesize

    # Get the number of bytes used to represent each surface pixel.
    bytesize = surface_.get_bytesize()

    # Only 24-bit and 32-bit surfaces are supported.
    if bytesize not in (3, 4):
        raise ValueError(
            f"Argument `surface_` must have 3 or 4 bytes per pixel, "
            f"got {bytesize}."
        )

    # CUDA grid dimensions are required and must be a 2D tuple: (x, y).
    if grid_ is None:
        raise ValueError(
            "grid_ cannot be None; expected a tuple of two "
            "positive integers (x, y)."
        )

    if not isinstance(grid_, tuple):
        raise TypeError(
            f"grid_ must be a tuple of two positive integers (x, y), "
            f"got {grid_!r}."
        )

    if len(grid_) != 2:
        raise ValueError(
            f"grid_ must contain exactly two values (x, y), "
            f"got {grid_!r}."
        )

    if not isinstance(grid_[0], int) or not isinstance(grid_[1], int):
        raise TypeError(
            f"grid_ must contain only integers (x, y), "
            f"got {grid_!r}."
        )

    if grid_[0] <= 0 or grid_[1] <= 0:
        raise ValueError(
            f"grid_ values must be greater than zero, "
            f"got {grid_!r}."
        )

    # CUDA block dimensions are required and must be a 2D tuple: (x, y).
    if block_ is None:
        raise ValueError(
            "block_ cannot be None; expected a tuple of two "
            "positive integers (x, y)."
        )

    if not isinstance(block_, tuple):
        raise TypeError(
            f"block_ must be a tuple of two positive integers (x, y), "
            f"got {block_!r}."
        )

    if len(block_) != 2:
        raise ValueError(
            f"block_ must contain exactly two values (x, y), "
            f"got {block_!r}."
        )

    if not isinstance(block_[0], int) or not isinstance(block_[1], int):
        raise TypeError(
            f"block_ must contain only integers (x, y), "
            f"got {block_!r}."
        )

    if block_[0] <= 0 or block_[1] <= 0:
        raise ValueError(
            f"block_ values must be greater than zero, "
            f"got {block_!r}."
        )

    cdef unsigned char[:, :, :] rgb_array

    # Obtain a 3D RGB view of the surface pixels without creating
    # an intermediate Python image array.
    try:
        rgb_array = surface_.get_view('3')

    except Exception as e:
        raise ValueError(
            "\nCannot reference `surface_` pixels into a 3D array.\n"
            " %s " % e
        )

    cdef Py_ssize_t w, h

    # The Pygame 3D view uses the layout (width, height, channels).
    w, h = (<object>rgb_array).shape[:2]

    # Reject surfaces with invalid dimensions.
    if w < 1 or h < 1:
        raise ValueError(
            f"Surface width and height must be greater than zero! "
            f"Got w={w}, h={h}."
        )

    # Validate the normalized hue rotation value.
    if val_ < 0.0 or val_ > 1.0:
        raise ValueError(
            f"Argument `val_` must be in range [0.0 ... 1.0], "
            f"got {val_}."
        )

    # Transfer the RGB pixel data to GPU memory and convert it to
    # float32 for HSV processing.
    gpu_array = cp.asarray(rgb_array, copy=False)
    gpu_array = gpu_array.astype(dtype=cp.float32)

    # Apply the HSV hue rotation using the CUDA kernel.
    hsv_cupy(
        gpu_array,
        grid_,
        block_,
        val_,
        w,
        h
    )

    # Convert the GPU image from (width, height, channels) to
    # (height, width, channels), which matches the byte layout
    # expected when creating the Pygame surface.
    gpu_array = gpu_array.transpose(1, 0, 2)

    # Convert the processed floating-point RGB values back to 8-bit pixels.
    gpu_array = gpu_array.astype(uint8)

    # Transfer the processed RGB data back to CPU memory and create
    # a new 24-bit Pygame surface.
    return frombuffer(
        gpu_array.tobytes(),
        (w, h),
        "RGB"
    )




@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cdef void hsv_cupy(
    object gpu_array,
    tuple grid_,
    tuple block_,
    const float val_,
    const Py_ssize_t w,
    const Py_ssize_t h
):
    """
    APPLY GPU-ACCELERATED HSV HUE ROTATION TO AN RGB IMAGE.

    This function extracts the RGB channels from a CuPy image array,
    normalizes the channel values from [0, 255] to [0.0, 1.0], and
    processes them using the `rgb2hsv` CUDA kernel.

    The CUDA kernel converts each RGB pixel to HSV, applies the requested
    hue rotation, converts the modified HSV values back to RGB, and writes
    the normalized RGB values back into the channel arrays.

    The processed channels are then scaled from [0.0, 1.0] back to
    [0, 255] and written into `gpu_array` in place.

    All image processing is performed on the GPU. No CPU-side image
    transfer is performed by this function.

    Parameters:
    -----------
    gpu_array : object
        CuPy ndarray containing the RGB image in GPU memory.
        Expected shape is `(w, h, 3)` with channels ordered as
        red, green, and blue.

    grid_ : tuple
        CUDA grid dimensions used to launch the kernel.
        Expected format is `(x, y)`.

    block_ : tuple
        CUDA block dimensions used to launch the kernel.
        Expected format is `(x, y)`. The total number of threads in
        the block must comply with the CUDA device limits.

    val_ : float
        Normalized hue rotation value in the range [0.0, 1.0].

        The value is interpreted by the CUDA kernel as a normalized
        hue offset. A value of 0.0 corresponds to no positive hue
        offset, while larger values progressively rotate the hue
        through the HSV color wheel.

    w : Py_ssize_t
        Width of the image.

    h : Py_ssize_t
        Height of the image.

    Returns:
    --------
    None
        The RGB data in `gpu_array` is modified in place.

    Notes:
    ------
    - The input image must contain RGB channels.
    - RGB channel values are normalized to [0.0, 1.0] before
      HSV conversion.
    - The `rgb2hsv` CUDA kernel performs the HSV conversion,
      hue rotation, and conversion back to RGB.
    - The resulting RGB values are scaled back to [0, 255].
    - The function does not explicitly synchronize the CUDA stream.
    """

    # Compile the CUDA module containing the RGB-to-HSV kernel.
    module = cp.RawModule(code=rgb2hsv_cuda)

    # Retrieve the compiled RGB-to-HSV CUDA kernel.
    rgb_to_hsv_ = module.get_function("rgb2hsv")

    # Extract the RGB channels and normalize their values from
    # [0, 255] to [0.0, 1.0] for HSV processing.
    r = gpu_array[:, :, 0] * <float>ONE_255
    g = gpu_array[:, :, 1] * <float>ONE_255
    b = gpu_array[:, :, 2] * <float>ONE_255

    # Launch the CUDA kernel. Each CUDA thread processes one image pixel.
    # The kernel converts RGB to HSV, applies the hue rotation, and
    # converts the result back to normalized RGB.
    rgb_to_hsv_(grid_, block_, (r, g, b, w, h, val_))

    # Scale the processed RGB channels from [0.0, 1.0] back to [0, 255]
    # and write the results into the original GPU image array.
    gpu_array[:, :, 0] = r * <float>255.0
    gpu_array[:, :, 1] = g * <float>255.0
    gpu_array[:, :, 2] = b * <float>255.0



# =============================================================================
# CUDA IMAGE DOWNSCALING KERNEL
# =============================================================================
#
# Maps pixels from a larger source image to a smaller destination image.
# The kernel processes the image independently for each pixel and RGB
# channel using the CUDA X, Y and Z thread dimensions.
#
# X -> horizontal pixel coordinate
# Y -> vertical pixel coordinate
# Z -> RGB channel
#
# The source and destination dimensions are provided through w1/h1 and
# w2/h2 respectively. The scaling factors are calculated from these
# dimensions and used to determine the destination coordinates.
#
# =============================================================================

downscale_kernel = cp.RawKernel(
    r'''

    extern "C"
    __global__ __forceinline__ void downscale_kernel(
        const unsigned char* source, 
        unsigned char * new_array,
        const double w1, 
        const double h1, 
        const double w2, 
        const double h2
        )
    {
        // Calculate the X, Y and channel coordinates of the current thread.
        const int xx = blockIdx.x * blockDim.x + threadIdx.x;
        const int yy = blockIdx.y * blockDim.y + threadIdx.y;
        const int zz = blockIdx.z * blockDim.z + threadIdx.z;

        // Calculate the linear index of the current source pixel/channel.
        const int index = yy * h1 * 3 + xx * 3 + zz;

        // Calculate the corresponding destination index.
        const int index1 = (int)(
            yy * h1 * h2 / h1 * 3 +
            xx * w2 / w1 * 3 +
            zz
        );

        // Calculate the total number of elements in the source and
        // destination RGB arrays.
        const int t_max = h1 * w1 * 3;
        const int t_max_ = h2 * w2 * 3;

        // Process only source indices within the calculated source range.
        if (index >= 0 && index <= t_max){

            // Calculate the horizontal and vertical scaling factors.
            const float fx = (float)(w2 / w1);
            const float fy = (float)(h2 / h1);

            // Convert the linear source index back into a pixel index.
            float ix = (float)index / 3.0f;

            // Recover the source Y coordinate.
            int y = (int)(ix / h1);

            // Recover the source X coordinate.
            int x = (int)ix % (int)h1;

            // Map the source coordinates to the corresponding destination
            // coordinates using the downscaling factors.
            int new_x = (int)(x * fx);
            int new_y = (int)(y * fy);

            // Calculate the linear destination index for the selected
            // destination pixel and RGB channel.
            const int new_index =
                (int)(new_y * 3 * h2) +
                new_x * 3 +
                zz;

            // Copy the source pixel channel to the destination array.
            new_array[index1] = source[index];

        }
    }
    ''',
    'downscale_kernel'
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
cdef tuple mult_downscale_gpu(
    object gpu_array,
    bint x2,
    bint x4,
    bint x8,
    bint x16
):
    """
    Generate selected downscaled versions of a GPU image.

    The input image is independently downscaled on the GPU to the requested
    resolutions. Each output is generated directly from the original image
    using a spatial reduction factor of 2, 4, 8, or 16.

    Parameters
    ----------
    gpu_array : cupy.ndarray
        A 3D CuPy array with shape ``(height, width, 3)`` and dtype
        ``uint8`` containing an RGB image stored in GPU memory.

    x2 : bool
        Generate the image at half the original width and height.

    x4 : bool
        Generate the image at one quarter of the original width and height.

    x8 : bool
        Generate the image at one eighth of the original width and height.

    x16 : bool
        Generate the image at one sixteenth of the original width and height.

    Returns
    -------
    tuple of cupy.ndarray or None
        A four-element tuple containing the requested downscaled images:

        - ``downscale_x2``  : ``(height/2,  width/2,  3)``
        - ``downscale_x4``  : ``(height/4,  width/4,  3)``
        - ``downscale_x8``  : ``(height/8,  width/8,  3)``
        - ``downscale_x16`` : ``(height/16, width/16, 3)``

        An output is ``None`` when its corresponding flag is ``False``.

    Notes
    -----
    Downscaling is performed using :func:`cupyx.scipy.ndimage.zoom` with
    nearest-neighbor interpolation (``order=0``). This preserves the
    original discrete pixel values without calculating interpolated
    colors.

    The height and width are reduced according to the requested scale,
    while the RGB channel dimension remains unchanged.

    Each requested resolution is generated directly from ``gpu_array``.
    This avoids allocating intermediate pyramid levels when they are not
    requested.

    Constant boundary handling is specified with ``mode='constant'`` and
    ``cval=0.0``.
    """

    cdef:
        object downscale_x2 = None
        object downscale_x4 = None
        object downscale_x8 = None
        object downscale_x16 = None

    if x2:
        # Reduce the height and width by half while keeping the RGB channel
        # dimension unchanged.
        downscale_x2 = cupyx.scipy.ndimage.zoom(
            gpu_array,
            (<float>0.5, <float>0.5, 1),
            order=0,
            mode='constant',
            cval=0.0
        )

    if x4:
        # Reduce the height and width to one quarter of the original
        # resolution while keeping the RGB channel dimension unchanged.
        downscale_x4 = cupyx.scipy.ndimage.zoom(
            gpu_array,
            (<float>0.25, <float>0.25, 1),
            order=0,
            mode='constant',
            cval=0.0
        )

    if x8:
        # Reduce the height and width to one eighth of the original
        # resolution while keeping the RGB channel dimension unchanged.
        downscale_x8 = cupyx.scipy.ndimage.zoom(
            gpu_array,
            (<float>0.125, <float>0.125, 1),
            order=0,
            mode='constant',
            cval=0.0
        )

    if x16:
        # Reduce the height and width to one sixteenth of the original
        # resolution while keeping the RGB channel dimension unchanged.
        downscale_x16 = cupyx.scipy.ndimage.zoom(
            gpu_array,
            (<float>0.0625, <float>0.0625, 1),
            order=0,
            mode='constant',
            cval=0.0
        )

    # Return the four requested pyramid levels. Levels that were not
    # requested remain None.
    return downscale_x2, downscale_x4, downscale_x8, downscale_x16





#
# @cython.boundscheck(False)
# @cython.wraparound(False)
# @cython.nonecheck(False)
# @cython.cdivision(True)
# cpdef object zoom_in_gpu(object surface_, int w, int h):
#
#     if not isinstance(surface_, pygame.Surface):
#         raise TypeError('Argument surface_ must be a pygame Surface type got %s' % type(surface_))
#
#     assert w > 0, "Argument w cannot be < 0"
#     assert h > 0, "Argument h cannot be < 0"
#
#     try:
#         gpu_array_ = cp.asarray(surface_.get_view('3'), dtype=cp.uint8)
#
#     except Exception as e:
#         raise ValueError(
#             "\nCannot reference source pixels into a 3d array.\n %s " % e)
#
#     cdef int w0, h0
#     w0, h0 = gpu_array_.shape[0], gpu_array_.shape[1]
#
#     downscale_ = cupyx.scipy.ndimage.zoom(
#         gpu_array_, (<float>w0/<float>w, <float>h0/<float>h, 1), order=0, modes='constant', cval=0.0)
#
#     cp.cuda.Stream.null.synchronize()
#
#     return frombuffer(downscale_.astype(
#         dtype=cp.uint8).transpose(1, 0, 2).tobytes(),
#                       (downscale_.shape[0], downscale_.shape[1]), "RGB")
#
#
# @cython.boundscheck(False)
# @cython.wraparound(False)
# @cython.nonecheck(False)
# @cython.cdivision(True)
# cpdef object upscale_gpu(object surface_, int w, int h):
#
#     if not isinstance(surface_, pygame.Surface):
#         raise TypeError('Argument surface_ must be a pygame Surface type got %s' % type(surface_))
#
#     assert w > 0, "Argument w cannot be < 0"
#     assert h > 0, "Argument h cannot be < 0"
#
#     try:
#         gpu_array_ = cp.asarray(surface_.get_view('3'), dtype=cp.uint8)
#
#     except Exception as e:
#         raise ValueError(
#             "\nCannot reference source pixels into a 3d array.\n %s " % e)
#
#     cdef int w0, h0
#     w0, h0 = gpu_array_.shape[0], gpu_array_.shape[1]
#
#     gpu_array = cp.asarray(gpu_array_, dtype=cp.uint8)
#
#     upscale_array = cupyx.scipy.ndimage.zoom(
#         gpu_array, (<float>w/<float>w0, <float>h/<float>h0, 1), order=0, modes='constant', cval=0.0)
#
#     cp.cuda.Stream.null.synchronize()
#
#     return frombuffer(gpu_array_.astype(dtype=cp.uint8).transpose(1, 0, 2).tobytes(), (w, h), "RGB")




# =============================================================================
# CUDA X2 IMAGE UPSCALING KERNEL
# =============================================================================
#
# Upscales an RGB image by mapping each pixel of the destination image back
# to the corresponding pixel in the source image using nearest-neighbor
# sampling.
#
# The kernel operates on three dimensions:
#
#   X -> pixel position within the image width
#   Y -> pixel position within the image height
#   Z -> RGB channel
#
# The source and destination dimensions are supplied as floating-point values
# so that the scaling factors can be calculated directly inside the kernel.
#
# =============================================================================

upscale_x2 = cp.RawKernel(
    r'''
    extern "C" __global__ __forceinline__
    void upscale_x2(
        const unsigned char* source, 
        unsigned char * new_array,
        const double w1, 
        const double h1, 
        const double w2, 
        const double h2
        )
    {
        // Calculate the X, Y and channel coordinates of the current thread.
        const int xx = blockIdx.x * blockDim.x + threadIdx.x;
        const int yy = blockIdx.y * blockDim.y + threadIdx.y;
        const int zz = blockIdx.z * blockDim.z + threadIdx.z;

        // Calculate the horizontal and vertical scaling factors between
        // the destination image and the source image.
        const float fx = (float)(w1 / w2);
        const float fy = (float)(h1 / h2);

        // Calculate the linear index of the destination pixel/channel.
        const int index = yy * h2 * 3 + xx * 3 + zz ;

        // Convert the destination linear index back into a pixel index.
        const unsigned int ix = (int)(index / 3.0f);

        // Recover the destination Y coordinate from the pixel index.
        const int y = (int)(ix/h2);

        // Recover the destination X coordinate from the pixel index.
        const int x = ix % (int)h2;

        // Map the destination coordinates to the corresponding source
        // coordinates using nearest-neighbor sampling.
        const int new_x = (int)(x * fx);
        const int new_y = (int)(y * fy);

        // Calculate the corresponding linear index in the source image.
        int new_index = (int)((int)(new_y * h1 *3) + (int)(new_x * 3) + zz);

        // Copy the selected source channel to the destination array.
        new_array[index] = source[new_index];

    }
    ''',
    'upscale_x2'
)


# ************************************ BLOOM ***************************************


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
cdef inline void bpf_c(
    object gpu_array_,
    unsigned char threshold_=128
):
    """
    Apply a band-pass filter to an RGB image on the GPU.

    The function extracts the red, green, and blue channels from a 3D
    CuPy RGB array and processes them using the ``bpf_kernel`` CUDA
    kernel. The same threshold value is applied independently to each
    color channel.

    Parameters
    ----------
    gpu_array_ : cupy.ndarray
        A 3D CuPy array with shape ``(height, width, 3)`` representing
        an RGB image stored in GPU memory.

    threshold_ : unsigned char, optional
        Threshold value passed to the BPF kernel. The default value is
        ``128``.

    Notes
    -----
    The red, green, and blue channels are extracted independently from
    ``gpu_array_`` and passed to ``bpf_kernel``.

    The filtered channel arrays returned by ``bpf_kernel`` replace the
    local channel references ``r``, ``g``, and ``b``.

    The function does not explicitly synchronize the CUDA stream.
    CUDA operations are therefore subject to the normal CuPy stream
    execution semantics.
    """

    cdef:
        object r
        object g
        object b

    # Create channel views referencing the red, green, and blue components
    # of the original GPU image.
    r = gpu_array_[:, :, 0]
    g = gpu_array_[:, :, 1]
    b = gpu_array_[:, :, 2]

    # Apply the band-pass filter independently to the three color channels.
    # The threshold is converted to float for the kernel interface.
    gpu_array_[:, :, 0], gpu_array_[:, :, 1], gpu_array_[:, :, 2] = bpf_kernel(
        r,
        g,
        b,
        <float>threshold_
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
cdef inline void gaussian_3x3_c(
    object gpu_array_
):
    """
    Apply a 3x3 Gaussian blur filter to an RGB image on the GPU.

    The function applies a normalized 3x3 Gaussian convolution independently
    to the red, green, and blue channels of a GPU-based RGB image. The
    convolution smooths the image by reducing high-frequency noise and
    fine details.

    Parameters
    ----------
    gpu_array_ : cupy.ndarray
        A 3D CuPy array with shape ``(height, width, 3)`` representing
        an RGB image stored in GPU memory.

    Notes
    -----
    The red, green, and blue channels are extracted independently and
    convolved with ``gaussian_kernel_3x3``.

    The convolution uses nearest-neighbor-independent constant boundary
    handling with ``mode='constant'`` and ``cval=0.0``. Pixels outside
    the image boundaries are therefore treated as zero.

    The convolution results are converted back to ``uint8`` before being
    stored in the corresponding channels of ``gpu_array_``.

    The function does not explicitly synchronize the CUDA stream.
    CUDA operations therefore follow the normal CuPy stream execution
    semantics.
    """

    cdef:
        object r
        object g
        object b

    # Extract views of the individual RGB channels from the GPU image.
    r = gpu_array_[:, :, 0]
    g = gpu_array_[:, :, 1]
    b = gpu_array_[:, :, 2]

    # Apply the normalized 3x3 Gaussian convolution to each channel.
    # The convolution result is converted back to uint8 after filtering.
    gpu_array_[:, :, 0] = cupyx.scipy.ndimage.convolve(
        r,
        gaussian_kernel_3x3,
        mode='constant',
        cval=0.0
    ).astype(cp.uint8)

    gpu_array_[:, :, 1] = cupyx.scipy.ndimage.convolve(
        g,
        gaussian_kernel_3x3,
        mode='constant',
        cval=0.0
    ).astype(cp.uint8)

    gpu_array_[:, :, 2] = cupyx.scipy.ndimage.convolve(
        b,
        gaussian_kernel_3x3,
        mode='constant',
        cval=0.0
    ).astype(cp.uint8)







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
cdef inline void gaussian_5x5_c(
    object gpu_array_
):
    """
    Apply a 5x5 Gaussian blur filter to an RGB image on the GPU.

    The function applies a normalized 5x5 Gaussian convolution independently
    to the red, green, and blue channels of a GPU-based RGB image. The
    Gaussian blur reduces high-frequency noise and fine image details,
    producing a smoother image.

    Parameters
    ----------
    gpu_array_ : cupy.ndarray
        A 3D CuPy array with shape ``(height, width, 3)`` representing
        an RGB image stored in GPU memory. The filtered channels are
        written back into this array in-place.

    Notes
    -----
    The predefined ``gaussian_kernel_5x5`` kernel is applied independently
    to each RGB channel.

    The convolution uses ``mode='constant'`` with ``cval=0.0``. Pixels
    outside the image boundaries are therefore treated as zero during
    convolution.

    The convolution results are converted to ``uint8`` before being
    written back to the corresponding channels of ``gpu_array_``.

    The function does not explicitly synchronize the CUDA stream.
    CUDA operations therefore follow the normal CuPy stream execution
    semantics.
    """

    cdef:
        object r
        object g
        object b

    # Extract views of the individual red, green, and blue channels.
    r = gpu_array_[:, :, 0]
    g = gpu_array_[:, :, 1]
    b = gpu_array_[:, :, 2]

    # Apply the normalized 5x5 Gaussian convolution to each channel.
    # The filtered results are converted to uint8 and written directly
    # back into the corresponding channels of the original GPU image.
    gpu_array_[:, :, 0] = cupyx.scipy.ndimage.convolve(
        r,
        gaussian_kernel_5x5,
        mode='constant',
        cval=0.0
    ).astype(cp.uint8)

    gpu_array_[:, :, 1] = cupyx.scipy.ndimage.convolve(
        g,
        gaussian_kernel_5x5,
        mode='constant',
        cval=0.0
    ).astype(cp.uint8)

    gpu_array_[:, :, 2] = cupyx.scipy.ndimage.convolve(
        b,
        gaussian_kernel_5x5,
        mode='constant',
        cval=0.0
    ).astype(cp.uint8)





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
cdef inline upscale_c(
    object gpu_array_,
    Py_ssize_t new_width,
    Py_ssize_t new_height,
    unsigned char order_=0
):
    """
    Upscale a GPU-based RGB image using interpolation.

    The image is resized to the requested dimensions using
    ``cupyx.scipy.ndimage.zoom``. The interpolation method is selected
    through the ``order_`` parameter.

    Parameters
    ----------
    gpu_array_ : cupy.ndarray
        A 3D CuPy array with shape ``(height, width, 3)`` and dtype
        ``uint8`` representing an RGB image stored in GPU memory.

    new_width : int
        Desired width of the output image.

    new_height : int
        Desired height of the output image.

    order_ : unsigned char, optional
        Interpolation order passed to ``cupyx.scipy.ndimage.zoom``.
        The default is ``0`` for nearest-neighbor interpolation.

        Common values are:

        - ``0`` : nearest-neighbor interpolation
        - ``1`` : linear interpolation
        - ``3`` : cubic interpolation

    Returns
    -------
    cupy.ndarray
        The resized GPU image.

    Notes
    -----
    The input array must have dtype ``uint8``.

    The first two zoom factors control the spatial scaling and the third
    factor is ``1``, leaving the RGB channel dimension unchanged.

    Constant boundary handling is used with ``mode='constant'`` and
    ``cval=0.0``.
    """

    # Ensure the input image uses the expected uint8 data type.
    if gpu_array_.dtype != cupy.uint8:
        raise TypeError(
            f"Argument `gpu_array_` datatype must be uint8, "
            f"got {gpu_array_.dtype}."
        )

    cdef:
        Py_ssize_t w1
        Py_ssize_t h1


    # Extract the original image dimensions used to calculate the
    # spatial zoom factors.
    w1, h1 = gpu_array_.shape[:2]

    if w1 == 0 or h1 == 0:
        raise ValueError(
            f"Input image dimensions must be greater than zero! "
            f"Got width={w1}, height={h1}."
        )

    # Resize the image on the GPU using the requested interpolation order.
    # The third zoom factor remains 1 so that the RGB channel dimension
    # is not resized.
    upscale_array = cupyx.scipy.ndimage.zoom(
        gpu_array_,
        (new_width / w1, new_height / h1, 1),
        order=order_,
        mode='constant',
        cval=0.0
    )

    # Return the resized image stored in GPU memory.
    return upscale_array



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
cpdef object bloom_gpu(
    object surface_,
    unsigned char threshold_=128,
    bint fast_=True,
    unsigned int flag_=pygame.BLEND_RGB_ADD,
    unsigned short int factor_=0
):
    """
    Apply a GPU-accelerated bloom effect to a Pygame surface.

    The bloom effect isolates bright regions of the image using a
    bright-pass filter, applies Gaussian blur to the extracted regions,
    upscales the blurred images to the original resolution, and blends
    the resulting layers back onto a copy of the input surface.

    Multiple image resolutions are processed to produce the bloom effect.
    In fast mode, only the selected lower-resolution layers are intended
    to be processed. In normal mode, all available downscaled layers are
    processed and blended.

    Parameters
    ----------
    surface_ : pygame.Surface
        The input Pygame surface. The surface must use either a 24-bit
        RGB format or a 32-bit RGBA format.

    threshold_ : unsigned char, optional
        Brightness threshold used by the bright-pass filter.
        Pixels below the threshold are suppressed, while brighter pixels
        contribute to the bloom effect.

        The valid range is ``0`` to ``255``.
        Default is ``128``.

    fast_ : bool, optional
        Selects the number of bloom layers to process.

        ``True``
            Process fewer downscaled layers to reduce GPU and CPU work.

        ``False``
            Process the available x2, x4, x8, and x16 layers to produce
            a more detailed multi-resolution bloom effect.

        Default is ``True``.

    flag_ : unsigned int, optional
        Pygame blending flag intended for combining the bloom layers with
        the original surface.

        The default value is ``pygame.BLEND_RGB_ADD``.

        Note
        ----
        The current implementation uses ``BLEND_RGB_ADD`` directly when
        blending the processed layers. The ``flag_`` argument is therefore
        not currently used.

    factor_ : unsigned short int, optional
        Initial downscaling factor applied to the input surface before
        transferring the image to the GPU.

        The value must be in the range ``0`` to ``4`` and is used as a
        bit-shift when calculating the initial reduced dimensions:

        - ``0`` : no initial reduction
        - ``1`` : divide each dimension by 2
        - ``2`` : divide each dimension by 4
        - ``3`` : divide each dimension by 8
        - ``4`` : divide each dimension by 16

        Default is ``0``.

    Returns
    -------
    pygame.Surface
        A copy of the input surface with the generated bloom layers
        additively blended onto it.

    Raises
    ------
    TypeError
        If ``surface_`` is not a ``pygame.Surface``.

    ValueError
        If the surface is not a 24-bit or 32-bit surface.

    ValueError
        If ``factor_`` is greater than ``4``.

    ValueError
        If the resulting image is too small to generate the required
        downscaled bloom levels.

    Notes
    -----
    Each requested downscaled image is generated from the original GPU
    image rather than from the previously downscaled image.

    Each bloom layer follows this processing sequence:

    ``downscale -> bright-pass filter -> Gaussian blur -> upscale``

    The processed layers are then converted back to Pygame surfaces and
    additively blended onto a copy of the original surface.
    """

    # Validate the input object before accessing Pygame surface methods.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            "\nArgument surface_ must be a pygame.Surface "
            "type, got %s " % type(surface_)
        )

    # Pygame reports the pixel format as the number of bytes used by
    # each pixel. Only 24-bit RGB and 32-bit RGBA surfaces are supported.
    if surface_.get_bytesize() not in (3, 4):
        raise ValueError(
            f"Surface must be 24-bit or 32-bit! "
            f"Got {surface_.get_bytesize()} bytes per pixel."
        )

    # The initial reduction uses a bit shift, so factor_ must not exceed 4.
    if factor_ > 4:
        raise ValueError(
            f"factor_ must be less than or equal to 4! Got {factor_}."
        )


    # Preserve the original image so that the bloom layers can be blended
    # onto a separate surface without modifying the input surface directly.
    surface_copy = surface_.copy()

    # Reduce the working surface before transferring its pixels to the GPU.
    # A right shift by factor_ is equivalent to integer division by 2**factor_.
    surface_ = smoothscale(
        surface_,
        (
            surface_.get_width() >> factor_,
            surface_.get_height() >> factor_
        )
    )

    cdef:
        Py_ssize_t w, h

    # Store the original surface dimensions. These dimensions are used
    # later when the processed bloom layers are upscaled.
    w = surface_.get_width()
    h = surface_.get_height()

    cdef unsigned char[:, :, :] rgb_array

    try:
        # Obtain a 3D RGB view of the reduced Pygame surface.
        rgb_array = pixels3d(surface_)

    except Exception as e:
        # Convert failures from pixels3d() into a descriptive ValueError
        # while preserving the original exception as the cause.
        raise ValueError(
            f"Unable to obtain a 3D RGB pixel array from the surface: {e}"
        ) from e

    # Create a CuPy view of the Pygame pixel data without explicitly
    # requesting another host-side copy.
    gpu_array_ = cp.asarray(rgb_array, copy=False)

    cdef:
        Py_ssize_t w2, h2, w4, h4, w8, h8, w16, h16
        bint x2 = False
        bint x4 = False
        bint x8 = False
        bint x16 = False

    # Calculate the dimensions of the four bloom resolutions.
    #
    # Each resolution is calculated independently from the original
    # dimensions rather than from the preceding resolution.
    w2, h2 = w >> 1, h >> 1
    w4, h4 = w2 >> 1, h2 >> 1
    w8, h8 = w4 >> 1, h4 >> 1
    w16, h16 = w8 >> 1, h8 >> 1

    # The x16 level is the smallest resolution required by the bloom
    # pipeline. Reject images that become zero-sized at this level.
    if w16 == 0 or h16 == 0:
        raise ValueError(
            "\nImage too small to be processed.\n"
            "Increase the image size or decrease the downscaling factor.\n"
            f"Current factor: {factor_}"
        )

    cdef:
        object scale_x2
        object scale_x4
        object scale_x8
        object scale_x16

    # In fast mode, select only the lower-resolution bloom layers.
    if fast_:
        x2, x4, x8, x16 = False, True, False, True

    # Enable each resolution that has a non-zero width and height.
    # This assignment currently replaces the selection made above.
    x2, x4, x8, x16 = w2 > 0, w4 > 0, w8 > 0, w16 > 0

    if not (x2 and x4 and x8 and x16):
        return surface_copy

    # Generate the requested resolutions directly from the original
    # GPU image. Each output is independent of the other resolutions.
    scale_x2, scale_x4, scale_x8, scale_x16 = mult_downscale_gpu(
        gpu_array_,
        x2,
        x4,
        x8,
        x16
    )

    # Initialize the Pygame surfaces that will contain the processed
    # bloom layers. Unused layers remain None.
    cdef:
        object s2 = None
        object s4 = None
        object s8 = None
        object s16 = None

    if x2:
        # Extract bright pixels from the x2 image.
        bpf_c(scale_x2, threshold_=threshold_)

        # Blur the bright regions using a 3x3 Gaussian filter.
        gaussian_3x3_c(scale_x2)

        # Upscale the blurred GPU image to the original surface dimensions
        # and convert it back into a Pygame surface.
        s2 = make_surface(
            upscale_c(scale_x2, w, h, order_=1).get(),
        )

    if x4:
        # Extract bright pixels and blur the x4 bloom layer.
        bpf_c(scale_x4, threshold_=threshold_)
        gaussian_3x3_c(scale_x4)

        # Restore the layer to the original image dimensions.
        s4 = make_surface(
            upscale_c(scale_x4, w, h, order_=1).get()
        )

    if x8:
        # Extract bright pixels and blur the x8 bloom layer.
        bpf_c(scale_x8, threshold_=threshold_)
        gaussian_3x3_c(scale_x8)

        # Restore the layer to the original image dimensions.
        s8 = make_surface(
            upscale_c(scale_x8, w, h, order_=1).get(),
        )

    if x16:
        # Extract bright pixels and blur the x16 bloom layer.
        bpf_c(scale_x16, threshold_=threshold_)
        gaussian_3x3_c(scale_x16)

        # Restore the layer to the original image dimensions.
        s16 = make_surface(
            upscale_c(scale_x16, w, h, order_=1).get()
        )

    del rgb_array

    # Blend the processed bloom layers additively onto the preserved
    # copy of the original surface.
    if fast_:

        surface_.blit(
            s4,
            (0, 0),
            special_flags=flag_
        )


        surface_.blit(
            s16,
            (0, 0),
            special_flags=flag_
        )

    else:
        # Normal mode combines all available resolutions to produce
        # a multi-scale bloom effect.

        surface_.blit(
            s2,
            (0, 0),
            special_flags=flag_
        )

        surface_.blit(
            s4,
            (0, 0),
            special_flags=flag_
        )

        surface_.blit(
            s8,
            (0, 0),
            special_flags=flag_
        )

        surface_.blit(
            s16,
            (0, 0),
            special_flags=flag_
        )

    surface_copy = smoothscale(
        surface_,
        (w << factor_, h << factor_)
        )

    # Return the original image with the generated bloom effect applied.
    return surface_copy




@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cpdef bloom_array(
    object gpu_array_,
    unsigned int threshold_ = 128,
    bint fast_              = True,
    int flag_               = pygame.BLEND_RGB_ADD,
    object mask_                   = None
):
    """
    Apply a Bloom Effect to an Image Represented as a GPU Array.

    This function performs a bloom effect on a given `gpu_array_`, which represents an image on the GPU.
    The process involves:
    - Downscaling the image into progressively smaller versions (x2, x4, x8, x16).
    - Applying a bright-pass filter to isolate high-intensity pixels.
    - Blurring the bright regions to create a glow effect.
    - Upscaling and blending the processed images to achieve the final bloom effect.

    Parameters:
    -----------
    gpu_array_ : cupy.ndarray (dtype=uint8)
        A 3D array representing the image in GPU memory. Must have dtype `cupy.uint8`.

    threshold_ : int, optional (default=128)
        The brightness threshold for the bright-pass filter. Pixels above this value contribute to bloom.
        Must be within [0, 255].

    fast_ : bool, optional (default=True)
        - When `True`, only the lowest-resolution downsample (x16) is used, reducing processing time.
        - When `False`, multiple levels (x2, x4, x8, x16) are blended for a richer bloom effect.

    flag_ : int, optional (default=pygame.BLEND_RGB_ADD)
        The blending mode used when merging the bloom effect layers.

    mask_ : optional (default=None)
        Unused parameter, reserved for future implementations.

    Returns:
    --------
    tuple of pygame.Surface
        The processed bloom effect surfaces at different downscaling levels (s2, s4, s8, s16).
        If `fast_` is enabled, only `s16` is used.

    """

    # Ensure the input array is of type uint8
    assert gpu_array_.dtype == cupy.uint8, (
        "\nArgument gpu_array_ datatype must be uint8, got %s " % gpu_array_.dtype
    )

    # Initialize image dimensions for different downscaling levels
    cdef:
        int w1, h1, w2, h2, w4, h4, w8, h8, w16, h16
        bint x2, x4, x8, x16 = False

    # Get the original image dimensions
    w1, h1 = gpu_array_.shape[0], gpu_array_.shape[1]

    # Compute the dimensions for progressively downsampled versions
    w2, h2 = w1 >> 1, h1 >> 1
    w4, h4 = w2 >> 1, h2 >> 1
    w8, h8 = w4 >> 1, h4 >> 1
    w16, h16 = w8 >> 1, h8 >> 1

    # Ensure the image is large enough for processing
    if w16 == 0 or h16 == 0:
        raise ValueError(
            "\nImage cannot be processed. Increase the size of the image."
        )

    # Allocate GPU memory for downsampled images
    cdef:
        scale_x2 = cp.empty((w2, h2, 3), cp.uint8)
        scale_x4 = cp.empty((w4, h4, 3), cp.uint8)
        scale_x8 = cp.empty((w8, h8, 3), cp.uint8)
        scale_x16 = cp.empty((w16, h16, 3), cp.uint8)

    # Determine which downscaling levels are available
    x2, x4, x8, x16 = w2 > 0, w4 > 0, w8 > 0, w16 > 0

    # If the smallest required downscale cannot be performed, return
    if not x2:
        return

    # In fast mode, only the x16 level is processed
    if fast_:
        x2, x4, x8 = False, False, False

    # Perform multi-resolution downscaling on the GPU
    scale_x2, scale_x4, scale_x8, scale_x16 = mult_downscale_gpu(gpu_array_, x2, x4, x8, x16)

    # Ensure GPU processing is completed before proceeding
    cp.cuda.Stream.null.synchronize()

    s2, s4, s8, s16 = None, None, None, None

    # Process downscaled images to apply bright-pass filter and Gaussian blur
    if x2:
        bpf_c(scale_x2, threshold_=threshold_)
        gaussian_3x3_c(scale_x2)
        s2 = make_surface(upscale_c(scale_x2, w1, h1, order_=0).get())

    if x4:
        bpf_c(scale_x4, threshold_=threshold_)
        gaussian_3x3_c(scale_x4)
        s4 = make_surface(upscale_c(scale_x4, w1, h1, order_=0).get())

    if x8:
        bpf_c(scale_x8, threshold_=threshold_)
        gaussian_3x3_c(scale_x8)
        s8 = make_surface(upscale_c(scale_x8, w1, h1, order_=1).get())

    if x16:
        bpf_c(scale_x16, threshold_=threshold_)
        gaussian_3x3_c(scale_x16)
        s16 = make_surface(upscale_c(scale_x16, w1, h1, order_=1).get())

    # Synchronize GPU operations before returning
    cp.cuda.Stream.null.synchronize()

    return s2, s4, s8, s16

# --------------------------------------- CARTOON EFFECT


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
cpdef cartoon_gpu(
    object surface_,
    unsigned char sobel_threshold_ = 128,
    unsigned char median_kernel_   = 3,
    unsigned int color_ = 8,
    bint contour_        = False,
    unsigned char flag_  = BLEND_RGB_ADD
):
    """
    Apply a cartoon effect to a given surface using GPU acceleration.

    This function processes an image to generate a cartoon-like effect by applying 
    edge detection, median filtering, and color quantization. The effect can also 
    include contour outlining if enabled.

    Compatible with 24-bit and 32-bit image formats.

    Parameters:
    -----------
    :param surface_: pygame.Surface
        The input image surface to be processed.

    :param sobel_threshold_: int, optional (default=128)
        The threshold value for the Sobel edge detection filter.

    :param median_kernel_: int, optional (default=2)
        Kernel size for median filtering (used to reduce noise while preserving edges).

    :param color_: int, optional (default=8)
        Number of maximum colors to be used in the cartoon effect (color reduction).

    :param contour_: bool, optional (default=False)
        Whether to draw contours on the edges detected in the image.

    :param flag_: int, optional (default=BLEND_RGB_ADD)
        Blending mode used to combine the effect with the original image.
        Options include:
        - `BLEND_RGB_ADD` (default)
        - `BLEND_RGB_SUB`
        - `BLEND_RGB_MULT`
        - `BLEND_RGB_MAX`
        - `BLEND_RGB_MIN`
    
    Returns:
    --------
    :return: pygame.Surface
        The transformed surface with the cartoon effect applied.

    """

    # Call the CuPy-based implementation for GPU-accelerated processing
    return cartoon_cupy(surface_, sobel_threshold_, median_kernel_, color_, contour_, flag_)



# Gaussian kernel 5x5
k = cp.array([[2, 4, 5, 4, 2, ],
              [4, 9, 12, 9, 4],
              [5, 12, 15, 12, 5],
              [4, 9, 12, 9, 4],
              [2, 4, 5, 4, 2]], dtype=cp.float32) * <float>1.0 / <float>256.0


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
cdef inline void canny_cupy_c(object gpu_array_):
    """
    APPLY CANNY EDGE DETECTION TO A GPU IMAGE ARRAY.

    The first channel of the input CuPy array is processed using a convolution
    kernel followed by a 2D Sobel filter. The resulting edge magnitude is
    converted to uint8 and written to all three image channels, producing a
    grayscale edge image.

    Parameters:
        gpu_array_ (cupy.ndarray):
            Three-dimensional GPU image array with the shape
            (height, width, channels). The first channel (index 0) is used
            as the input for the edge detection process.

    Notes:
        The processed edge image is written back to all three channels of
        `gpu_array_`:

            gpu_array_[:, :, 0]
            gpu_array_[:, :, 1]
            gpu_array_[:, :, 2]

        The operation is performed in-place on the input GPU array.
    """

    cdef object r

    # Convolve the first image channel with the predefined kernel.
    # Constant padding with a value of zero is used at the image boundaries.
    r = cupyx.scipy.ndimage.convolve(
        gpu_array_[:, :, 0],
        k,
        mode='constant',
        cval=0.0
    )

    cdef object sobel2d_r

    # Apply the 2D Sobel filter to calculate the local edge magnitude.
    # Convert the resulting array to uint8 for storage in the image channels.
    sobel2d_r = cupyx.scipy.ndimage.generic_filter(
        r,
        sobel_kernel,
        3
    ).astype(dtype=cp.uint8)

    # Copy the edge result into the R, G, and B channels.
    # Using the same result for each channel produces a grayscale edge image.
    gpu_array_[:, :, 0], \
    gpu_array_[:, :, 1], \
    gpu_array_[:, :, 2] = sobel2d_r, sobel2d_r, sobel2d_r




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
cdef inline void sobel_cupy_c(object gpu_array_):
    """
    APPLY SOBEL EDGE DETECTION TO A GPU IMAGE ARRAY.

    The first channel of the input CuPy array is processed using a predefined
    2D Sobel filter. The resulting edge magnitude is converted to uint8 and
    written to all three image channels, producing a grayscale edge image.

    Parameters:
        gpu_array_ (cupy.ndarray):
            Three-dimensional GPU image array with the shape
            (height, width, channels). The first channel (index 0) is used
            as the input for the Sobel edge detection.

    Notes:
        The processed Sobel result is written back to all three channels
        of `gpu_array_`:

            gpu_array_[:, :, 0]
            gpu_array_[:, :, 1]
            gpu_array_[:, :, 2]

        The operation modifies the input GPU array in-place.
    """

    cdef object sobel2d_r

    # Apply the predefined 2D Sobel filter to the first image channel.
    # The resulting gradient magnitude is converted to uint8 for image storage.
    sobel2d_r = cupyx.scipy.ndimage.generic_filter(
        gpu_array_[:, :, 0],
        sobel_kernel,
        3
    ).astype(dtype=cp.uint8)

    # Copy the Sobel edge result into the R, G, and B channels.
    # Using the same result for each channel produces a grayscale edge image.
    gpu_array_[:, :, 0], \
    gpu_array_[:, :, 1], \
    gpu_array_[:, :, 2] = sobel2d_r, sobel2d_r, sobel2d_r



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
cdef void median_cupy_c(
    object gpu_array_,
    unsigned char size_=5
):
    """
    APPLY A MEDIAN FILTER TO THE RGB CHANNELS OF A GPU IMAGE ARRAY.

    The median filter is applied independently to the red, green, and blue
    channels of the input CuPy array. Median filtering reduces local image
    noise while preserving edges better than linear smoothing filters.

    Parameters:
        gpu_array_ (cupy.ndarray):
            Three-dimensional GPU image array with the shape
            (height, width, channels). The median filter is applied
            independently to the first three channels (R, G, B).

        size_ (unsigned int):
            Size of the median filter window. The default value is 5.

    Notes:
        The operation modifies `gpu_array_` in-place. The alpha channel,
        if present, is not modified.
    """

    # Apply the median filter independently to the red channel.
    gpu_array_[:, :, 0] = cupyx.scipy.ndimage.median_filter(
        gpu_array_[:, :, 0],
        size_
    )

    # Apply the median filter independently to the green channel.
    gpu_array_[:, :, 1] = cupyx.scipy.ndimage.median_filter(
        gpu_array_[:, :, 1],
        size_
    )

    # Apply the median filter independently to the blue channel.
    gpu_array_[:, :, 2] = cupyx.scipy.ndimage.median_filter(
        gpu_array_[:, :, 2],
        size_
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
cdef inline object color_reduction_cupy_c(
    object gpu_array_,
    int color_number
):
    """
    REDUCE THE NUMBER OF COLORS IN A GPU IMAGE ARRAY.

    Applies the predefined color reduction CUDA kernel to the RGB channels
    of the input CuPy array. The kernel reduces the color depth according
    to the specified number of colors while processing the image directly
    on the GPU.

    Parameters:
        gpu_array_ (cupy.ndarray):
            Three-dimensional GPU image array with the shape
            (height, width, 3), containing RGB pixel data.

        color_number (int):
            Number of colors used by the color reduction algorithm.

    Returns:
        cupy.ndarray:
            The input GPU array with reduced color information.
            The operation updates the RGB channels of `gpu_array_`.
    """

    # Apply the color reduction CUDA kernel to the RGB channels.
    # A block size of 1024 threads is used for GPU kernel execution.
    gpu_array_[:, :, 0], \
    gpu_array_[:, :, 1], \
    gpu_array_[:, :, 2] = color_reduction_kernel(
        gpu_array_[:, :, 0],  # Red channel
        gpu_array_[:, :, 1],  # Green channel
        gpu_array_[:, :, 2],  # Blue channel
        color_number,          # Target color count
        block_size=1024        # CUDA block size
    )

    # Return the modified GPU image array.
    return gpu_array_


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
cdef object cartoon_cupy(
    object surface_,
    unsigned char sobel_threshold_,
    unsigned char median_kernel_,
    unsigned int color_,
    bint contour_,
    unsigned char flag_
):


    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            f"surface_ must be a pygame.Surface, got {type(surface_).__name__}"
        )

    cdef unsigned char bytesize

    # Get the number of bytes used to represent each pixel.
    bytesize = surface_.get_bytesize()

    # Only 24-bit and 32-bit surfaces are supported.
    if bytesize not in (3, 4):
        raise ValueError(
            f"Argument `surface_` must have 3 or 4 bytes per pixel, "
            f"got {bytesize}."
        )


    cdef Py_ssize_t w, h

    w, h = surface_.get_size()

    # Reject surfaces with invalid dimensions.
    if w < 1 or h < 1:
        raise ValueError(
            f"Surface width and height must be greater than zero! "
            f"Got w={w}, h={h}."
        )

    if median_kernel_ not in (3, 5, 7, 9, 11):
        raise ValueError(
            f"median_kernel_ must be one of (3, 5, 7, 9, 11), got {median_kernel_}"
        )

    cdef unsigned char [:, :, :] cpu_array_

    try:
        # Convert the pygame surface to a 3D array (for RGB channels).
        cpu_array_ = surface_.get_view('3')

    except Exception as e:
        raise ValueError("\nCannot reference source pixels into a 3D array.\n %s " % e)

    try:
        # Convert the CPU array to a GPU array using CuPy.
        gpu_array_ = cp.asarray(cpu_array_, copy=False)

    except Exception as e:
        raise ValueError("\nCannot reference source pixels into a 3D array.\n %s " % e)

    # Create a copy of the GPU array for processing
    gpu_array_copy = gpu_array_.copy()


    w, h = gpu_array_.shape[0], gpu_array_.shape[1]

    # FIRST BRANCH: Apply edge detection and possibly Sobel filter

    # Perform Canny edge detection (in-place modification of the GPU array)
    canny_cupy_c(gpu_array_)

    # Optionally apply Sobel edge detection if contour_ is True
    if contour_:
        sobel_cupy_c(gpu_array_)

    # SECOND BRANCH: Apply median filter and color reduction

    # Apply a median filter to smooth the image (in-place modification on the copy)
    median_cupy_c(
        gpu_array_copy,
        median_kernel_
    )

    # Reduce the number of unique colors in the image (in-place modification)
    gpu_array_copy = color_reduction_cupy_c(
        gpu_array_copy,
        color_
    )

    gpu_array_copy = gpu_array_copy.astype(dtype=cp.uint8)
    gpu_array_copy = gpu_array_copy.transpose(1, 0, 2)

    # Convert the processed GPU array back into a pygame surface and transpose the channels for correct orientation
    surface_ = frombuffer(
        gpu_array_copy.tobytes(),
        (w, h),
        "RGB"
    )

    gpu_array_ = gpu_array_.astype(dtype=cp.uint8)
    gpu_array_ = gpu_array_.transpose(1, 0, 2)

    # BLEND both the edge-detected and smoothed color-reduced versions of the image
    surf = frombuffer(
        gpu_array_.tobytes(),
        (w, h),
        "RGB"
    )

    # Perform the blending based on the specified flag (e.g., add, subtract, multiply, etc.)
    surface_.blit(
        surf, (0, 0),
        special_flags=flag_
    )

    # Return the final surface with the cartoon effect applied
    return surface_



alpha_blending_kernel = cp.ElementwiseKernel(
    'uint8 sr, uint8 sg, uint8 sb, uint8 sa, '
    'uint8 dr, uint8 dg, uint8 db, uint8 da, '
    'float32 percentage',
    'uint8 out_r, uint8 out_g, uint8 out_b, uint8 out_a',
    r'''
    const unsigned char alpha =
        (unsigned char)(sa * percentage);

    const unsigned char inv_alpha = alpha ^ 0xff;

    out_r = (sr * alpha + dr * inv_alpha + 127) >> 8;
    out_g = (sg * alpha + dg * inv_alpha + 127) >> 8;
    out_b = (sb * alpha + db * inv_alpha + 127) >> 8;

    out_a = alpha + ((da * inv_alpha + 127) >> 8);
    ''',
    'alpha_blending_kernel'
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
cpdef object blending_gpu(
    object source_,
    object destination_,
    const float percentage_
):

    if not isinstance(source_, pygame.Surface):
        raise TypeError(
            f"source_ must be a pygame.Surface, got {type(source_).__name__}"
        )

    if not isinstance(destination_, pygame.Surface):
        raise TypeError(
            f"destination_ must be a pygame.Surface, got {type(destination_).__name__}"
        )


    if source_.get_bytesize() != 4:
        raise ValueError(
            f"Argument `source_` must have 4 bytes per pixel, "
            f"got {source_.get_bytesize()}."
        )

    if destination_.get_bytesize() != 4:
        raise ValueError(
            f"Argument `destination_` must have 4 bytes per pixel, "
            f"got {destination_.get_bytesize()}."
        )

    if percentage_ < 0.0 or percentage_ > 100.0:
        raise ValueError(
            f"percentage_ must be between 0.0 and 100.0, got {percentage_}."
        )

    cdef:
        Py_ssize_t w, h

    w, h = source_.get_width(), source_.get_height()


    cdef unsigned char [::1] source_array

    try:

        source_array = source_.get_buffer()

    except Exception as e:
        raise ValueError("\nCannot reference source pixels into a 3d array.\n %s " % e)

    cdef object src_cupy

    src_cupy = cupy.asarray(source_array, copy=False, order='C')
    src_cupy = src_cupy.reshape(w, h, 4)

    cdef unsigned char [::1] destination_array

    try:

        destination_array = destination_.get_buffer()

    except Exception as e:
        raise ValueError("\nCannot reference destination pixels into a 3d array.\n %s " % e)

    cdef object dst_cupy

    dst_cupy = cupy.asarray(destination_array, copy=False, order='C')
    dst_cupy = dst_cupy.reshape(w, h, 4)

    cdef:
        out = cp.empty((w, h, 4), cp.uint8, order='C')
        object src_r, src_g, src_b, src_a
        object dst_r, dst_g, dst_b, dst_a

    src_r = src_cupy[:, :, 2]
    src_g = src_cupy[:, :, 1]
    src_b = src_cupy[:, :, 0]
    src_a = src_cupy[:, :, 3]

    dst_r = dst_cupy[:, :, 2]
    dst_g = dst_cupy[:, :, 1]
    dst_b = dst_cupy[:, :, 0]
    dst_a = dst_cupy[:, :, 3]

    (
        out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3]
    ) = alpha_blending_kernel(
        src_r, src_g, src_b, src_a,
        dst_r, dst_g, dst_b, dst_a,
        percentage_ * 0.01
    )

    return frombuffer(
        out.tobytes(),
        (w, h),
        "RGBA").convert_alpha()





# =============================================================================
# GPU SHARPENING FILTER KERNELS
# =============================================================================
#
# Two CUDA sharpening kernels are provided for sharpen_gpu():
#
#     sharpen_kernel_hard
#         Strong 3x3 sharpening intended for a single filtering pass.
#
#     sharpen_kernel_soft
#         Weaker 3x3 sharpening intended for multiple filtering passes.
#
# Both kernels use cupyx.scipy.ndimage.generic_filter() and therefore follow
# the CUDA function signature required by generic_filter():
#
#     __global__ void func(
#         double* buffer,
#         int filter_size,
#         double* return_value
#     )
#
# The buffer contains the values from the current filter footprint.
# For a 3x3 filter, the footprint contains 9 values.
#
# The hard sharpening kernel uses:
#
#      0  -1   0
#     -1   5  -1
#      0  -1   0
#
# The soft sharpening kernel uses:
#
#       0   -0.25   0
#     -0.25  2    -0.25
#       0   -0.25   0
#
# Both kernels have coefficients that sum to 1, preserving the overall
# brightness of the image while increasing local contrast around edges.
#
# The calculated pixel value is clamped to the valid 8-bit range [0 ... 255].
# =============================================================================


# Strong 3x3 sharpening kernel.
#
# This kernel provides a stronger edge-enhancement effect and is intended
# for a single sharpening pass.
sharpen_kernel_hard = cp.RawKernel(
    '''
    extern "C"

    // Store the fixed sharpening coefficients in CUDA constant memory.
    // The coefficients form a 3x3 cross-shaped sharpening kernel.
    __constant__ float kernel[9] = {
         0, -1,  0,
        -1,  5, -1,
         0, -1,  0
    };

    // CUDA kernel used by cupyx.scipy.ndimage.generic_filter().
    //
    // buffer:
    //     Values contained in the current filter footprint.
    //
    // filter_size:
    //     Size of the filter footprint.
    //
    // return_value:
    //     Output location where the filtered pixel value is written.
    __global__ __forceinline__ void sharpen_kernel_hard(
        double* buffer,
        int filter_size,
        double* return_value
        )
    {
    // Accumulate the weighted contribution from the filter footprint.
    double color=0;

    // Apply the sharpening coefficients to the input values.
    for (int i=0; i<filter_size; ++i){
        color += buffer[i] * kernel[i];

    }

    // Clamp the result to the valid unsigned 8-bit pixel range.
    if (color > 255.0f) {color = 255.0f;}
    else if (color < 0.0f) {color = 0.0;}

    // Return the filtered pixel value to generic_filter().
    return_value[0] = color;

    }
    ''',
    'sharpen_kernel_hard'
)


# Soft 3x3 sharpening kernel.
#
# This kernel applies a weaker sharpening operation and is intended for
# repeated filtering passes. The reduced neighbour coefficients help limit
# the accumulation of excessive sharpening and edge artifacts.
sharpen_kernel_soft = cp.RawKernel(
    '''
    extern "C"

    // Store the fixed sharpening coefficients in CUDA constant memory.
    // The smaller negative neighbour coefficients produce a softer result.
    __constant__ float kernel[9] = {
         0.0f, -0.25f,  0.0f,
        -0.25f,  2.0f, -0.25f,
         0.0f, -0.25f,  0.0f
        };

    // CUDA kernel used by cupyx.scipy.ndimage.generic_filter().
    __global__ __forceinline__ void sharpen_kernel_soft(
        double* buffer,
        int filter_size,
        double* return_value
        )
    {
    // Accumulate the weighted contribution from the filter footprint.
    double color=0;

    // Apply the sharpening coefficients to the input values.
    for (int i=0; i<filter_size; ++i){
        color += buffer[i] * kernel[i];

    }

    // Clamp the result to the valid unsigned 8-bit pixel range.
    if (color > 255.0f) {color = 255.0f;}
    else if (color < 0.0f) {color = 0.0;}

    // Return the filtered pixel value to generic_filter().
    return_value[0] = color;

    }
    ''',
    'sharpen_kernel_soft'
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
cpdef object sharpen_gpu(
    object surface_,
    unsigned char repeat = 1
):
    """
    Apply a GPU-accelerated 3x3 sharpening filter to a pygame.Surface.

    The function obtains a 3D RGB view of the input pygame surface and
    creates a CuPy array from the surface pixel data. The red, green, and
    blue channels are processed independently using
    ``cupyx.scipy.ndimage.generic_filter()`` and the predefined sharpening
    kernel.

    The sharpening kernel is selected according to the requested number of
    passes. A stronger kernel is used for a single pass, while a softer
    kernel is used when multiple passes are requested to reduce excessive
    sharpening and image degradation.

    Each sharpening pass processes all three RGB channels independently.
    The filtered result is converted to 8-bit unsigned integer values and
    stored back into the corresponding channel of the GPU array.

    Parameters
    ----------
    surface_ : pygame.Surface
        Input pygame surface containing the RGB image to sharpen.

    repeat : unsigned char, default=1
        Number of times the sharpening filter is applied.

        The value must be in the range ``[1 ... 10]``. A single pass uses
        the stronger sharpening kernel. Multiple passes use the softer
        sharpening kernel to reduce the accumulation of excessive sharpening
        artifacts.

    Returns
    -------
    pygame.Surface
        A new 24-bit RGB pygame.Surface containing the sharpened image.

    Raises
    ------
    TypeError
        If ``surface_`` is not a pygame.Surface instance.

    ValueError
        If ``repeat`` is greater than 10 or equal to zero.

        Also raised if the RGB pixel data cannot be referenced as a 3D array
        or if the surface has zero width or height.

    Notes
    -----
    The sharpening operation is performed independently on the red, green,
    and blue channels.

    The input pygame surface is not modified directly. Its RGB pixel view is
    used to create the CuPy processing array, and the filtered result is used
    to construct the returned pygame.Surface.

    The source array has the shape ``(w, h, 3)``. After processing, it is
    transposed to ``(h, w, 3)`` before conversion to bytes for
    ``pygame.image.frombuffer()``.

    A maximum of 10 sharpening passes is allowed to prevent excessive image
    degradation caused by repeatedly applying the filter.
    """

    # Ensure the input is a valid pygame.Surface object.
    # A TypeError is raised explicitly instead of using assert so that the
    # validation remains active when Python is executed with optimization.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            "\nArgument surface_ must be a pygame.Surface type, got %s " % type(surface_)
        )

    # Limit the number of sharpening passes to prevent excessive image
    # degradation from repeated filtering.
    if repeat > 10:
        raise ValueError(
            "Argument repeat must be <= 10, got %s" % repeat
        )

    # At least one sharpening pass is required.
    # The valid range for repeat is therefore [1 ... 10].
    if repeat == 0:
        raise ValueError(
            "Argument repeat must be included in [1 ... 10], got %s" % repeat
        )

    # Declare a typed 3D memoryview used to access the RGB pixel data of
    # the pygame surface without creating an intermediate Python array.
    cdef unsigned char [:, :, :] cpu_array_

    # Try to obtain a 3D RGB view of the surface pixel data.
    # The '3' view exposes the individual color components of the surface.
    try:
        cpu_array_ = surface_.get_view('3')

    except Exception as e:
        # Convert any failure to obtain the pixel view into a ValueError
        # containing the original exception information.
        raise ValueError("\nCannot reference source pixels into a 3d array.\n %s " % e)

    # Store the width and height obtained from the first two dimensions
    # of the RGB memoryview.
    cdef:
        Py_ssize_t w, h

    w, h = cpu_array_.shape[0], cpu_array_.shape[1]

    # A surface with either dimension equal to zero cannot be processed.
    if w == 0 or h == 0:
        raise ValueError("Surface width and height cannot be null!")

    # Create a CuPy array referencing the existing CPU pixel data.
    # The image data is then available for GPU processing.
    gpu_array_ = cp.asarray(cpu_array_, copy=False)

    # Select the sharpening kernel according to the requested number of
    # passes. A stronger kernel is used for one pass, while the softer
    # kernel is used for multiple passes to limit image degradation.
    cdef object sharpen_kernel
    sharpen_kernel = sharpen_kernel_soft if repeat > 1 else sharpen_kernel_hard

    # Apply the sharpening filter repeatedly according to the requested
    # number of passes.
    #
    # Each RGB channel is processed independently. The result of each pass
    # is written back into the corresponding channel of gpu_array_, allowing
    # the next pass to operate on the previously sharpened image.
    for i in range(repeat):

        # Apply the sharpening filter to the red channel and convert the
        # resulting values back to unsigned 8-bit RGB pixel values.
        gpu_array_[:, :, 0] = cupyx.scipy.ndimage.generic_filter(
            gpu_array_[:, :, 0], sharpen_kernel, 3).astype(dtype=cp.uint8)

        # Apply the sharpening filter to the green channel.
        gpu_array_[:, :, 1] = cupyx.scipy.ndimage.generic_filter(
            gpu_array_[:, :, 1], sharpen_kernel, 3).astype(dtype=cp.uint8)

        # Apply the sharpening filter to the blue channel.
        gpu_array_[:, :, 2] = cupyx.scipy.ndimage.generic_filter(
            gpu_array_[:, :, 2], sharpen_kernel, 3).astype(dtype=cp.uint8)

    # Transpose the processed RGB array from (w, h, 3) to (h, w, 3).
    # This produces the pixel layout expected by pygame.image.frombuffer().
    gpu_array_ = gpu_array_.transpose(1, 0, 2)

    # Convert the processed GPU array into a byte string suitable for
    # pygame.image.frombuffer().
    #
    # The resulting byte buffer contains the sharpened RGB pixels and is
    # used to create a new 24-bit pygame surface with the original
    # width and height.
    return frombuffer(gpu_array_.tobytes(), (w, h), "RGB")






"""
CUDA RIPPLE KERNEL
==================

This CUDA kernel performs one simulation step of a 2D ripple height field and
uses the resulting displacement to distort an RGB texture.

The kernel is compiled with CuPy's ``RawKernel`` interface and executed with a
two-dimensional CUDA grid.

GPU THREAD MAPPING
------------------

Each CUDA thread processes one logical pixel:

    i = x coordinate
    j = y coordinate

The CUDA thread coordinates are calculated from the block and thread indices:

    i = blockIdx.x * blockDim.x + threadIdx.x
    j = blockIdx.y * blockDim.y + threadIdx.y

The simulation arrays use the logical shape:

    (w, h)

while the RGB image arrays use:

    (w, h, 3)

The kernel converts these two-dimensional coordinates into linear memory
indexes.

HEIGHT-FIELD SIMULATION
-----------------------

The ripple state is stored in two floating-point arrays:

    current_
    previous_

``previous_`` contains the previous ripple state and ``current_`` receives the
newly calculated state.

For each pixel, the kernel reads the four neighbouring values:

    top
    bottom
    left
    right

The neighbour values are combined to produce the next wave value:

    data = (left + right + top + bottom) * 0.5

The current state is then subtracted:

    data = data - current_[index]

Finally, ``dispersion`` is applied as a damping factor:

    data = data - (data * dispersion)

The resulting value is stored in ``current_``.

TEXTURE DISTORTION
------------------

The calculated wave value is also used to generate a texture displacement
factor:

    data = 1.0 - data * visual_distortion

The image centre is calculated using half of the width and height.

The current pixel position is then scaled around this centre according to the
wave displacement. This produces a radial-style distortion of the source
texture.

RGB OUTPUT
----------

The distorted texture coordinates are converted into a linear RGB offset.

Each pixel contains three consecutive bytes:

    red
    green
    blue

The three source bytes are copied into ``bck_array`` using ``memcpy()``.

GPU MEMORY LAYOUT
-----------------

The height-field arrays use:

    (w, h)

Therefore, a linear index is calculated as:

    index = j * h + i

The RGB arrays use:

    (w, h, 3)

Therefore, the RGB pixel index is calculated as:

    index1 = j * h * 3 + i * 3

This allows each CUDA thread to locate its corresponding pixel directly in
global GPU memory.

BOUNDARY HANDLING
-----------------

The kernel checks the neighbouring indexes before reading them.

When a neighbour would fall outside the valid array range, the corresponding
value is set to zero.

This prevents invalid memory accesses at the edges of the simulation.

PARAMETERS
----------

current_
    GPU array containing the current ripple state. The calculated state is
    written back into this array.

previous_
    GPU array containing the previous ripple state used as the source for the
    four-neighbour stencil.

bck_array
    GPU RGB output buffer receiving the distorted texture.

texture_array_
    GPU RGB source texture.

w
    Width of the simulation/image.

h
    Height of the simulation/image.

dispersion
    Controls damping of the simulated ripple.

visual_distortion
    Controls the strength of the visual texture displacement.

The kernel therefore combines simulation and rendering into a single GPU
operation:

    previous ripple state
            |
            v
    four-neighbour stencil
            |
            v
    wave displacement
            |
            +----------------+
            |                |
            v                v
      current_ state    texture distortion
                             |
                             v
                       RGB texture lookup
                             |
                             v
                       bck_array output
"""
ripple_kernel = cp.RawKernel(
    r'''
    extern "C" __global__ __forceinline__

    void ripple_kernel(
        float * current_, 
        const float * previous_, 
        unsigned char * bck_array, 
        const unsigned char * texture_array_,    
        const int w, 
        const int h,
        const double dispersion,
        const double visual_distortion
        )
    {
        // Calculate the two-dimensional pixel coordinate handled by this
        // CUDA thread.
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        int j = blockIdx.y * blockDim.y + threadIdx.y;

        // Linear index for the floating-point ripple arrays with logical
        // shape (w, h).
        const int index = j * h + i;

        // Linear index for the RGB arrays with logical shape (w, h, 3).
        // Three consecutive bytes represent the red, green, and blue channels.
        const int index1 = j * h * 3 + i * 3;

        // Total number of elements in the two-dimensional ripple arrays.
        const int t_max = w * h;

        // Total number of bytes/elements in the three-channel RGB arrays.
        const int t_max_ = w * h * 3;


        // Four-neighbour values used by the ripple stencil.
        float left = 0.0f;
        float right = 0.0f; 
        float top = 0.0f; 
        float bottom = 0.0f;

        // Temporary value containing the current wave displacement.
        float data = 0.0f;

        // Limit processing to valid array indexes.
        if (index> 0 && index < t_max){


            // Read the value above the current element.
            //
            // The first row has no valid element above it, so the top
            // contribution remains zero.
            if ((index - h) < 0) {
                top = 0.0f;
            }
            else {
                top = previous_[index - h];
            }

            // Read the value below the current element.
            //
            // When the calculated position is outside the simulation range,
            // the bottom contribution remains zero.
            if ((index + h) > t_max) {
                bottom = 0.0f; 
            } 
              else {
                bottom = previous_[index + h];
            }


            // Read the neighbouring value on the left/right side of the
            // current linear position.
            if ((index - 1) < 0) {
                right = 0.0f;
            }
            else {
                right = previous_[index - 1];
            }

            // Read the neighbouring value on the opposite horizontal side.
            if ((index + 1) > t_max) {
                left = 0.0f; 
            } 
            else {
                left = previous_[index + 1];
            }


            // Calculate the combined contribution of the four neighbouring
            // wave values.
            data = (left + right + top + bottom) * 0.5f; 

            // Subtract the existing current state to obtain the new wave
            // displacement.
            data = data - current_[index];

            // Apply the dispersion/damping coefficient.
            //
            // A portion of the displacement is removed at every simulation
            // step, causing the ripple to gradually lose energy.
            data = data - (data * dispersion);

            // Store the newly calculated ripple state.
            current_[index] = data;


            // Convert the simulated wave displacement into a visual texture
            // distortion factor.
            data = 1.0f - data * visual_distortion;

            // Calculate the centre of the image using integer division by two.
            const int w2 = w >> 1;
            const int h2 = h >> 1;

            // Calculate the displaced texture X coordinate.
            //
            // The coordinate is calculated relative to the image centre and
            // then scaled according to the ripple displacement.
            const int a = fmaxf((int)(((i - w2) * data) + w2) % h, 0.0f);              // texture index (x)

            // Calculate the displaced texture Y coordinate.
            const int b = fmaxf((int)(((j - h2) * data) + h2) % w, 0.0f);              // texture index (y)

            // Convert the displaced texture coordinate into a linear RGB
            // memory offset.
            const int ind = b * h * 3 + a * 3;

            // Copy the complete RGB pixel from the source texture into the
            // output buffer.
            //
            // Three consecutive bytes are copied:
            //
            //     red
            //     green
            //     blue
            memcpy(&bck_array[index1], &texture_array_[ind], 3);

            // Equivalent individual channel operations:
            //
            // bck_array[index1       ] = texture_array_[ind       ];    // red
            // bck_array[(index1 + 1) ] = texture_array_[(ind + 1) ];    // green 
            // bck_array[(index1 + 2) ] = texture_array_[(ind + 2) ];    // blue


        }
    }
    ''',
    'ripple_kernel'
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
cpdef tuple ripple_effect_gpu(
    tuple grid,                    # CUDA grid dimensions: (grid_x, grid_y)
    tuple block,                   # CUDA block dimensions: (block_x, block_y)
    const Py_ssize_t w,            # Texture width
    const Py_ssize_t h,            # Texture height
    object previous,               # CuPy float32 ripple buffer
    object current,                # CuPy float32 ripple buffer
    object texture_array,          # CuPy uint8 RGB source texture
    object background_array,        # CuPy uint8 RGB destination texture
    const float dispersion,
    const float visual_distortion
):
    """
    Apply one GPU-accelerated water ripple simulation step to an RGB texture.

    This function launches ``ripple_kernel`` on the CUDA device. The kernel
    updates the ripple height field stored in ``current`` using the previous
    simulation state stored in ``previous``. The resulting height variation
    is then used to displace the coordinates of ``texture_array`` and write
    the distorted RGB image into ``background_array``.

    All image and simulation buffers are CuPy arrays located in GPU memory.
    They are passed directly to the CUDA kernel without copying their data
    back to host memory. This keeps the ripple simulation entirely on the
    GPU.

    The function itself does not perform the ripple calculations. It prepares
    the kernel arguments and launches ``ripple_kernel`` with the supplied
    CUDA grid and block configuration.

    Parameters
    ----------
    grid : tuple
        CUDA grid dimensions used to launch ``ripple_kernel``.
        The tuple specifies the number of CUDA blocks in each dimension.

    block : tuple
        CUDA block dimensions used to launch ``ripple_kernel``.
        The tuple specifies the number of CUDA threads in each block
        dimension.

    w : Py_ssize_t
        Width of the texture and ripple simulation buffers.

    h : Py_ssize_t
        Height of the texture and ripple simulation buffers.

    previous : object
        CuPy array containing the previous ripple simulation state.
        Expected shape is ``(w, h)`` with dtype ``cupy.float32``.

    current : object
        CuPy array containing the current ripple simulation state.
        Expected shape is ``(w, h)`` with dtype ``cupy.float32``.

    texture_array : object
        CuPy array containing the original RGB texture used as the source
        image for the displacement operation.
        Expected shape is ``(w, h, 3)`` with dtype ``cupy.uint8``.

    background_array : object
        CuPy array receiving the RGB texture after the ripple displacement.
        Expected shape is ``(w, h, 3)`` with dtype ``cupy.uint8``.

    dispersion : float
        Ripple damping coefficient passed directly to ``ripple_kernel``.
        This controls how much energy is removed from the simulated wave
        during each iteration.

    visual_distortion : float
        Texture displacement coefficient passed directly to
        ``ripple_kernel``. This controls how strongly the ripple height field
        modifies the texture coordinates.

    Returns
    -------
    tuple
        A tuple containing ``previous`` and ``current``.

        The returned objects are the same CuPy arrays supplied to the
        function. No new ripple-state arrays are allocated by this function.

    Notes
    -----
    ``grid`` and ``block`` must be compatible with the dimensions of the
    processed texture and with the CUDA kernel launch configuration.

    The CUDA kernel operates directly on GPU memory. The source texture in
    ``texture_array`` is used as the input image and is not modified by this
    function.

    The distorted RGB image is written to ``background_array``.

    The CUDA kernel is launched asynchronously according to the normal CUDA
    execution model. This function does not explicitly synchronize the CUDA
    device before returning.

    The returned ripple-state buffers allow the caller to continue the
    simulation and exchange their roles between successive ripple steps.

    Examples
    --------
    Create a CUDA launch configuration and initialize the ripple buffers::

        grid, block = grid_block(w, h)

        previous, current = ripple_effect_gpu(
            grid,
            block,
            w,
            h,
            previous,
            current,
            texture_array,
            background_array
        )
    """

    # Launch the CUDA ripple kernel.
    #
    # The current and previous ripple-state buffers are passed to the kernel
    # together with the destination and source RGB images.
    #
    # The kernel performs two operations on the GPU:
    #
    # 1. Updates the ripple height field using the neighbouring values from
    #    the previous simulation state.
    #
    # 2. Uses the resulting displacement to sample texture_array and writes
    #    the displaced RGB pixels into background_array.
    #
    # dispersion and visual_distortion control the physical damping and
    # visual texture displacement respectively.


    ripple_kernel(
        grid,
        block,
        (
            current,
            previous,
            background_array,
            texture_array,
            w,
            h,
            dispersion,
            visual_distortion
        )
    )

    # Return the ripple-state buffers so the caller can continue the
    # simulation on the next iteration.
    #
    # No GPU-to-CPU transfer is performed here. The returned objects remain
    # CuPy arrays referencing the existing GPU memory.

    return previous, current


"""
PygameShader GPU SHARPEN KERNEL
================================

This CUDA kernel implements a GPU-accelerated image sharpening filter using
a 5-point convolution stencil.

The kernel processes one RGB pixel per CUDA thread. For each pixel, the
red, green, and blue channels are calculated independently from the current
pixel and its four direct neighbours:

                    -1
              -1     5     -1
                    -1

The convolution can be expressed as:

    sharpened_pixel =
        -top
        -left
        +center * 5
        -right
        -bottom

This is a high-frequency enhancement filter. The centre pixel is amplified
while the surrounding pixels are subtracted, increasing local contrast and
making edges appear sharper.

Memory layout
-------------
The kernel assumes the image data is stored as a flattened RGB array with
logical shape:

    (w, h, 3)

The indexing follows the same layout used by the other PygameShader GPU
kernels:

    index  = j * h + i
    index1 = j * (h * 3) + i * 3

where:

    i -> horizontal pixel coordinate
    j -> vertical pixel coordinate

For an RGB pixel:

    index1     -> red
    index1 + 1 -> green
    index1 + 2 -> blue

The ``previous_`` buffer is used as the source image while ``current_`` is
used as the destination image. Reading exclusively from ``previous_`` and
writing to ``current_`` prevents a thread from modifying source values that
are still required by neighbouring threads.

Boundary handling
-----------------
The kernel only performs the convolution when the flattened index and the
corresponding RGB row offsets satisfy the existing boundary conditions.

Pixels that do not satisfy these conditions are not processed by the
convolution and therefore retain their existing value in ``current_``.

Value clamping
--------------
After convolution, each RGB component is limited to the valid 8-bit image
range:

    0 <= channel <= 255

Although the convolution is performed using ``float`` values, the result
therefore remains suitable for an 8-bit RGB image.

CUDA execution
--------------
Each CUDA thread calculates the position of one image pixel from:

    blockIdx
    blockDim
    threadIdx

The kernel is normally launched with a 2D CUDA grid and 2D CUDA blocks so
that the GPU can process many image pixels simultaneously.
"""

sharpen1_kernel = cp.RawKernel(
    r'''
    extern "C" __global__ __forceinline__

    void sharpen1_kernel(
        float * current_, 
        float * previous_, 
        const int w, 
        const int h
        )
    {
        // Calculate the horizontal and vertical coordinates of the pixel
        // handled by this CUDA thread.
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        const int j = blockIdx.y * blockDim.y + threadIdx.y;

        // Number of bytes/elements occupied by one complete RGB row.
        // Each pixel contains three float values: R, G and B.
        const int col = h * 3;

        // Flattened index for the logical array shape (w, h).
        const int index = j * h + i;

        // Flattened RGB index for the logical array shape (w, h, 3).
        // index1 points to the red component of the current pixel.
        //
        //     index1     -> red
        //     index1 + 1 -> green
        //     index1 + 2 -> blue
        const int index1 = j * col + i * 3;

        // Maximum number of elements for the logical array shape (w, h).
        const int t_max = w * h;

        // Maximum number of elements for the logical RGB array (w, h, 3).
        const int t_max_ = w * col;

        // Accumulators for the sharpened RGB components.
        float red   = 0.0f;
        float green = 0.0f;
        float blue  = 0.0f;

        // Limit processing to valid flattened pixel indexes.
        if (index > 0 && index < t_max){

            // Ensure that the pixel has a valid RGB row above and below it
            // before accessing the neighbouring rows.
            if ((index1 - col> 0) && (index1 + col < t_max_)) {

                // Apply the 5-point sharpening stencil to the red channel.
                //
                //             -1
                //       -1     5     -1
                //             -1
                red = 
                            -previous_[index1 - col          ] +                               
                            -previous_[index1 - 3            ] +          
                             previous_[index1                ] * 5.0f  +          
                            -previous_[index1 + 3            ] +                           
                            -previous_[index1 + col          ];          

                // Apply the same sharpening stencil to the green channel.
                // The +1 offset selects the green component of each RGB pixel.
                green =  
                            -previous_[index1 - col  + 1     ] +                                 
                            -previous_[index1 - 2            ] +         
                             previous_[index1 + 1            ] * 5.0f  +          
                            -previous_[index1 + 4            ] +                           
                            -previous_[index1 + col + 1      ];        

                // Apply the same sharpening stencil to the blue channel.
                // The +2 offset selects the blue component of each RGB pixel.
                blue =         
                            -previous_[index1 - col + 2     ] +                                  
                            -previous_[index1 - 1           ] +          
                             previous_[index1 + 2           ] * 5.0f  +          
                            -previous_[index1 + 5           ] +                         
                            -previous_[index1 + col + 2     ];                     
            } 
            // Clamp the sharpened red component to the valid 8-bit range.
            if (red > 255) { red = 255; } 
            if (red < 0) { red = 0; }

            // Clamp the sharpened green component to the valid 8-bit range.
            if (green > 255) { green = 255; } 
            if (green < 0) { green = 0; }

            // Clamp the sharpened blue component to the valid 8-bit range.
            if (blue > 255) { blue = 255; } 
            if (blue < 0) { blue = 0; }

            // Store the sharpened RGB components in the destination buffer.
            current_[ index1     ] = red;
            current_[ index1 + 1 ] = green;
            current_[ index1 + 2 ] = blue;

        }
    }
    ''',
    'sharpen1_kernel'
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
cpdef object sharpen1_gpu(
    object surface_,
    tuple grid_,
    tuple block_
):
    """
    Sharpen a pygame.Surface using a custom CUDA RawKernel.

    This function applies a 5-point sharpening convolution directly on the
    GPU. The image is first obtained as a 3-dimensional RGB memoryview and
    transferred to a CuPy array. The source data is converted to float32
    before being processed by ``sharpen1_kernel``.

    The CUDA kernel processes the red, green, and blue channels independently
    using the following 5-point sharpening stencil::

                         -1
                   -1     5     -1
                         -1

    For each RGB component, the result is calculated as::

        result = -top - left + (center * 5) - right - bottom

    The result is then clamped by the CUDA kernel to the valid 8-bit image
    range [0, 255].

    Border pixels are not processed by the sharpening convolution because
    they do not have all four required neighbouring pixels. Since the
    destination buffer is allocated with ``cupy.empty()``, border values
    that are not written by the kernel are not explicitly initialized.

    Array layout
    ------------
    The source and destination arrays use the logical shape::

        (w, h, 3)

    where each pixel contains three consecutive floating-point values::

        index1     -> red
        index1 + 1 -> green
        index1 + 2 -> blue

    The CUDA kernel uses the supplied ``grid_`` and ``block_`` dimensions
    to determine which image pixel is processed by each CUDA thread.

    Parameters
    ----------
    surface_ : pygame.Surface
        Source pygame surface containing the RGB image to sharpen.

    grid_ : tuple
        CUDA grid dimensions used to launch the RawKernel. The dimensions
        must provide sufficient coverage for the image dimensions.

    block_ : tuple
        CUDA block dimensions used to launch the RawKernel. The total number
        of threads in one block is ``block_x * block_y`` and must remain
        within the CUDA hardware limit.

    Returns
    -------
    pygame.Surface
        A new pygame.Surface containing the sharpened RGB image.

    Raises
    ------
    TypeError
        If ``surface_`` is not a ``pygame.Surface``.

    ValueError
        If the surface pixels cannot be referenced as a 3-dimensional array,
        or if the surface width or height is zero.
    """

    cdef:
        Py_ssize_t w, h

    w, h  = validate_cuda_parameters(
            surface_,
            block_,
            grid_
        )

    # Create a 3-dimensional memoryview referencing the surface RGB pixels.
    # The view uses the logical layout (w, h, 3).
    cdef unsigned char [:, :, :] cpu_array_

    try:
        cpu_array_ = surface_.get_view('3')

    except Exception as e:
        raise ValueError("\nCannot reference source pixels into a 3d array.\n %s " % e)

    # Create a CuPy array referencing the source pixel data without
    # requesting an additional copy at this stage.
    gpu_array_ = cp.asarray(cpu_array_, copy=False)

    gpu_array_ = cp.ascontiguousarray(gpu_array_)

    # Allocate the destination RGB image on the GPU as float32.
    # The sharpening RawKernel performs its calculations using float values.
    cdef destination = cupy.empty((w, h, 3), cp.float32, order='C')

    destination[...] = gpu_array_

    # Launch the CUDA sharpening kernel.
    #
    # The source image is converted to float32 before being passed to the
    # kernel. Each CUDA thread processes one RGB pixel.
    sharpen1_kernel(
        grid_,
        block_,
        (destination,
         gpu_array_.astype(dtype=cp.float32),
         w,
         h)
    )

    # Convert the CUDA result from (w, h, 3) to (h, w, 3), matching the
    # orientation expected by pygame.image.frombuffer().
    destination = destination.transpose(1, 0, 2)

    destination = destination.astype(dtype=cupy.uint8)

    # Convert the float32 RGB data back to uint8, transfer it to the host,
    # and construct the resulting pygame RGB surface.
    return frombuffer(
        destination.tobytes(),
        (w, h),
        "RGB"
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
cpdef object mirroring_gpu(
    object surface_,
    tuple grid_,
    tuple block_,
    bint format_ = 0
):
    """
    APPLY A MIRRORING EFFECT TO A PYGAME SURFACE USING GPU ACCELERATION.

    This function converts the pixel data of a Pygame surface into a 3D
    memory view, transfers the pixel array to GPU memory, and applies the
    mirroring effect using a CUDA kernel.

    The input surface must use either 24-bit RGB or 32-bit RGB/RGBA pixel
    data. The CUDA execution configuration is specified through the grid
    and block dimensions.

    Parameters
    ----------
    surface_ : pygame.Surface
        Source Pygame surface whose pixels will be mirrored.

    grid_ : tuple
        CUDA grid dimensions specified as ``(x, y)``.

    block_ : tuple
        CUDA block dimensions specified as ``(x, y)``.

    format_ : bool, optional
        Selects the pixel format handling used by the GPU implementation.
        The default value is ``False``.

    Returns
    -------
    object
        A Pygame surface containing the mirrored image.

    Raises
    ------
    TypeError
        If ``surface_`` is not a Pygame surface, or if ``grid_`` or
        ``block_`` is not a tuple containing two elements.

    ValueError
        If the surface does not use 3 or 4 bytes per pixel, if ``grid_``
        or ``block_`` is ``None``, if the surface pixel buffer cannot be
        referenced as a 3D array, or if the surface has zero width or height.
    """

    cdef Py_ssize_t w, h

    w, h = validate_cuda_parameters(
            surface_,
            block_,
            grid_
        )

    cdef unsigned char [:, :, :] cpu_array_

    try:
        # Expose the surface pixels as a 3D memory view without copying.
        cpu_array_ = surface_.get_view('3')

    except Exception as e:
        raise ValueError(
            "\nCannot reference `surface_` pixels into a 3D array.\n%s" % e
        )


    # Reject surfaces with an empty pixel buffer.
    if w == 0 or h == 0:
        raise ValueError(
            f"Surface dimensions cannot be zero, got ({w}, {h})."
        )

    # Transfer the pixel array to GPU memory and apply the mirroring effect.
    return mirroring_cupy(
        w,
        h,
        cp.asarray(cpu_array_),
        grid_,
        block_,
        format_
    )




mirror_kernel = cp.RawKernel(
    r'''
    extern "C" __global__ __forceinline__

    void mirror_kernel(
        float * current_,
        const float * previous_,
        const int w,
        const int h,
        bool format
        )
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        const int j = blockIdx.y * blockDim.y + threadIdx.y;

        /*
         * The input and output arrays use the project-specific layout:
         *
         *     (w, h, 3)
         *
         * The first image dimension is addressed by j and the second
         * dimension is addressed by i.
         *
         * Three consecutive values represent RGB.
         */
        const int col = h * 3;

        /*
         * Stop threads outside the logical image dimensions.
         */
        if (i >= h || j >= w)
            return;

        /*
         * Source pixel index.
         */
        const int source_index = j * col + i * 3;

        const float red   = previous_[source_index];
        const float green = previous_[source_index + 1];
        const float blue  = previous_[source_index + 2];

        /*
         * format == 1
         *
         * Fold the image along the i/h axis.
         *
         * Each pair of source pixels is represented by one output pixel:
         *
         *     0,1 -> 0
         *     2,3 -> 1
         *     4,5 -> 2
         *
         * The result is then duplicated symmetrically around the centre.
         *
         * The original implementation allowed several threads to write
         * the same destination pixel. This version assigns one thread to
         * each destination position, removing that CUDA data race.
         */
        if (format == 1)
        {
            /*
             * Only the first half of the source threads performs the
             * destination writes. This gives every output pixel exactly
             * one writer.
             */
            if (i < ((h + 1) >> 1))
            {
                const int source_i = i << 1;

                if (source_i < h)
                {
                    const int source_index =
                        j * col + source_i * 3;

                    const float red   = previous_[source_index];
                    const float green = previous_[source_index + 1];
                    const float blue  = previous_[source_index + 2];

                    const int x2 = i;
                    const int x3 = h - i - 1;

                    const int destination_index_1 =
                        j * col + x2 * 3;

                    const int destination_index_2 =
                        j * col + x3 * 3;

                    current_[destination_index_1]     = red;
                    current_[destination_index_1 + 1] = green;
                    current_[destination_index_1 + 2] = blue;

                    current_[destination_index_2]     = red;
                    current_[destination_index_2 + 1] = green;
                    current_[destination_index_2 + 2] = blue;
                }
            }
        }

        /*
         * format == 0
         *
         * Same folded/duplicated operation, but along the j/w axis.
         *
         * Source pairs are mapped as:
         *
         *     0,1 -> 0
         *     2,3 -> 1
         *     4,5 -> 2
         *
         * and duplicated symmetrically around the centre.
         */
        if (format == 0)
        {
            /*
             * Only the first half of the source threads performs the
             * destination writes. This guarantees one writer per output
             * position.
             */
            if (j < ((w + 1) >> 1))
            {
                const int source_j = j << 1;

                if (source_j < w)
                {
                    const int source_index =
                        source_j * col + i * 3;

                    const float red   = previous_[source_index];
                    const float green = previous_[source_index + 1];
                    const float blue  = previous_[source_index + 2];

                    const int x2 = j;
                    const int x3 = w - j - 1;

                    const int destination_index_1 =
                        x2 * col + i * 3;

                    const int destination_index_2 =
                        x3 * col + i * 3;

                    current_[destination_index_1]     = red;
                    current_[destination_index_1 + 1] = green;
                    current_[destination_index_1 + 2] = blue;

                    current_[destination_index_2]     = red;
                    current_[destination_index_2 + 1] = green;
                    current_[destination_index_2 + 2] = blue;
                }
            }
        }
    }
    ''',
    'mirror_kernel'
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
cdef inline mirroring_cupy(
    const Py_ssize_t w,
    const Py_ssize_t h,
    object gpu_array_,
    tuple grid_,
    tuple block_,
    bint format_=0
):
    """
    Apply a GPU-accelerated mirror effect to an RGB image using CuPy.

    The input image is processed by the ``mirror_kernel`` CUDA kernel.
    The source array is converted to ``float32`` and made C-contiguous
    before being passed to the kernel.

    The CUDA kernel processes the image using the supplied CUDA grid and
    block configuration. The ``format_`` flag selects the direction of the
    mirror operation.

    The GPU arrays use the logical shape::

        (w, h, 3)

    where each pixel contains three consecutive RGB components::

        index + 0 -> red
        index + 1 -> green
        index + 2 -> blue

    After the CUDA operation, the destination array is converted from
    ``float32`` back to ``uint8`` and transposed from ``(w, h, 3)`` to
    ``(h, w, 3)``. This orientation is required by the final
    ``pygame.image.frombuffer()`` call.

    Parameters
    ----------
    w : Py_ssize_t
        Width of the image.

    h : Py_ssize_t
        Height of the image.

    gpu_array_ : cupy.ndarray
        Input RGB image stored on the GPU. The expected image contains
        three channels per pixel.

    grid_ : tuple
        CUDA grid dimensions used to launch ``mirror_kernel``.
        The dimensions must provide sufficient coverage for the image.

    block_ : tuple
        CUDA block dimensions used to launch ``mirror_kernel``.
        The total number of threads per block is::

            block_x * block_y

        and must remain within the CUDA device limit.

    format_ : bint, optional
        Selects the mirror orientation.

        ``0``
            Horizontal mirroring.

        ``1``
            Vertical mirroring.

        Default is ``0``.

    Returns
    -------
    pygame.Surface
        A new 24-bit RGB pygame surface containing the mirrored image.

    Notes
    -----
    A new ``float32`` destination array is allocated on the GPU.

    The source array is explicitly converted to ``float32`` because the
    CUDA kernel operates on floating-point image data.

    ``cupy.ascontiguousarray()`` ensures that the source buffer has a
    C-contiguous memory layout before it is passed to the CUDA kernel.

    The destination is converted back to ``uint8`` after the kernel has
    completed. The final array is transposed to the orientation expected
    by ``pygame.image.frombuffer()``.
    """

    # Allocate the GPU destination buffer.
    #
    # The array uses the logical layout (w, h, 3) and float32 elements,
    # matching the data type expected by the CUDA mirror kernel.
    destination = cupy.empty((w, h, 3), cupy.float32, order='C')

    # Convert the source image from its original data type to float32.
    # This matches the data type used by the CUDA kernel.
    gpu_array_ = gpu_array_.astype(dtype=cp.float32)

    # Ensure that the source image is stored in C-contiguous memory.
    # This provides a predictable linear memory layout for the CUDA kernel.
    gpu_array_ = cupy.ascontiguousarray(gpu_array_)

    # Launch the CUDA mirror kernel.
    #
    # Each CUDA thread processes image data according to the supplied
    # grid and block configuration. The format_ argument determines the
    # mirror orientation.
    mirror_kernel(
        grid_,
        block_,
        (destination,
         gpu_array_,
         w,
         h,
         format_)
    )

    # Convert the floating-point GPU result back to 8-bit RGB values.
    destination = destination.astype(dtype=cupy.uint8)

    # Transpose the array from (w, h, 3) to (h, w, 3).
    # pygame.image.frombuffer() expects the image dimensions in (w, h)
    # while the underlying RGB buffer is arranged in the corresponding
    # pygame-compatible orientation.
    destination = destination.transpose(1, 0, 2)

    # Transfer the GPU buffer to host memory and create a 24-bit RGB
    # pygame.Surface from the resulting byte buffer.
    return frombuffer(
        destination.tobytes(),
        (w, h),
        "RGB"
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
cpdef object saturation_gpu(
    object surface_,
    tuple grid_,
    tuple block_,
    float val_ = 1.0
):
    """
    Adjust the saturation of a Pygame surface using GPU acceleration.

    The source image is accessed through Pygame's 3D pixel buffer and
    transferred to a CuPy array. The image is then processed on the GPU
    by ``saturation_kernel`` through ``saturation_cupy``.

    The saturation adjustment is performed in HSV colour space. The
    RGB image is converted to HSV on the GPU, the saturation component
    is modified by ``val_``, and the result is converted back to RGB.

    The output is returned as a 24-bit RGB ``pygame.Surface``.

    :param surface_:
        Source image. Must be a ``pygame.Surface`` containing a pixel
        buffer that can be referenced through ``get_view('3')``.

    :param grid_:
        CUDA grid dimensions used by the saturation kernel.
        The grid must provide sufficient threads to process the complete
        image.

    :param block_:
        CUDA thread-block dimensions used by the saturation kernel.
        The total number of threads in a block is
        ``block_x * block_y`` and must comply with the CUDA hardware
        limits.

    :param val_:
        Saturation adjustment value in the range ``[-1.0, 1.0]``.

        ``-1.0`` completely removes saturation and produces grayscale.

        ``0.0`` leaves the saturation unchanged.

        ``1.0`` increases saturation to the maximum allowed value.

    :return:
        A 24-bit RGB ``pygame.Surface`` containing the adjusted image.

    :raises TypeError:
        If ``surface_`` is not a ``pygame.Surface``.

    :raises ValueError:
        If the surface pixel buffer cannot be referenced as a 3D array,
        if the surface width or height is zero, or if ``val_`` is outside
        the valid range ``[-1.0, 1.0]``.
    """

    cdef Py_ssize_t w, h

    w, h = validate_cuda_parameters(
        surface_,
        block_,
        grid_
    )

    # Create a typed 3D memoryview referencing the surface pixels.
    #
    # The expected layout is:
    #
    #     (width, height, 3)
    #
    # where the three channels represent RGB.
    cdef unsigned char [:, :, :] cpu_array_

    try:
        cpu_array_ = surface_.get_view('3')

    except Exception as e:
        # get_view('3') can fail when the surface pixel format or
        # memory layout cannot be represented by the requested view.
        raise ValueError(
            "\nCannot reference `surface_` "
            "pixels into a 3d array.\n %s " % e
        )


    # Validate the saturation adjustment before performing any GPU work.
    if val_ < -1.0 or val_ > 1.0:
        raise ValueError(
            f"\nArgument `val_` must be in "
            f"range [-1.0 ... 1.0] got {val_}."
        )

    cdef object gpu_array

    # Transfer the surface pixel buffer to GPU memory.
    gpu_array = cp.asarray(cpu_array_)

    # Ensure that the GPU array uses contiguous C-order memory before
    # it is passed to the CUDA kernel.
    gpu_array = cp.ascontiguousarray(gpu_array)

    # Perform the saturation adjustment on the GPU and return the
    # resulting 24-bit RGB Pygame surface.
    return saturation_cupy(
        w,
        h,
        gpu_array,
        grid_,
        block_,
        val_
    )



# =============================================================================
# CUDA SATURATION KERNEL
# =============================================================================
#
# Applies a saturation adjustment to an RGB image on the GPU.
#
# The kernel processes one RGB pixel per CUDA thread. The input RGB values
# are converted from the 0-255 range to the normalized [0.0, 1.0] range,
# converted from RGB to HSV, adjusted through the HSV saturation component,
# and finally converted back from HSV to RGB.
#
# Saturation adjustment:
#
#     val_ < 0.0
#         Reduces saturation and moves the colour toward grayscale.
#
#     val_ == 0.0
#         Leaves the original saturation unchanged.
#
#     val_ > 0.0
#         Increases saturation up to the maximum value of 1.0.
#
# The RGB -> HSV -> RGB conversion is performed entirely inside the CUDA
# kernel, avoiding additional CPU-side image processing.
#
# Array layout
# -----------
# The image uses the project's internal (width, height, channels) layout:
#
#     (width, height, 3)
#
# Three consecutive values represent one RGB pixel:
#
#     index1      -> red
#     index1 + 1  -> green
#     index1 + 2  -> blue
#
# The CUDA indexing follows the same convention used by the other GPU
# effects in PygameShader:
#
#     i -> image width coordinate
#     j -> image height coordinate
#
# The linear pixel index is:
#
#     index = j * height + i
#
# and the RGB byte/element index is:
#
#     index1 = j * height * 3 + i * 3
#
# The output values are stored in the destination array in the 0-255 range.
# =============================================================================

saturation_kernel = cp.RawKernel(

    r'''
    extern "C" __global__ __forceinline__

    void saturation_kernel(
        const float * source,
        float * destination,
        const int width,
        const int height,
        const double val_)
    {
        /*
         * Calculate the pixel coordinates handled by this CUDA thread.
         */
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        int j = blockIdx.y * blockDim.y + threadIdx.y;

        /*
         * Calculate the linear pixel index and the RGB array index.
         *
         * index  -> one RGB pixel
         * index1 -> first channel of the RGB pixel
         */
        const int index  = j * height + i;
        const int index1 = j * height * 3 + i * 3;

        /*
         * Total number of pixels in the image.
         */
        const int t_max = width * height;

        /*
         * HSV components.
         *
         * h -> hue
         * s -> saturation
         * v -> value
         */
        float h, s, v;

        /*
         * Integer HSV sector index.
         */
        int ii = 0;

        /*
         * Temporary values used during HSV -> RGB conversion.
         */
        float f, p, q, t;

        /*
         * Maximum and minimum RGB components.
         */
        float mx, mn;

        /*
         * RGB components.
         */
        float red   = 0.0f;
        float green = 0.0f;
        float blue  = 0.0f;

        /*
         * Process only valid pixel indexes.
         */
        if (index > 0 && index < t_max) {

            /*
             * Read the RGB channels and normalize them from
             * [0, 255] to [0.0, 1.0].
             */
            red   = source[index1    ] / 255.0f;
            green = source[index1 + 1] / 255.0f;
            blue  = source[index1 + 2] / 255.0f;

            /*
             * Find the maximum and minimum RGB components.
             *
             * The maximum value becomes the HSV value component.
             * The difference between maximum and minimum is used to
             * calculate the saturation and hue.
             */
            if (red > green) {
                if (red > blue) {
                    mx = red;

                    if (blue > green) {
                        mn = green;
                    }
                    else {
                        mn = blue;
                    }
                }
                else {
                    mx = blue;

                    if (blue > green) {
                        mn = green;
                    }
                    else {
                        mn = blue;
                    }
                }
            }
            else {
                if (green > blue) {
                    mx = green;

                    if (blue > red) {
                        mn = red;
                    }
                    else {
                        mn = blue;
                    }
                }
                else {
                    mx = blue;

                    if (blue > red) {
                        mn = red;
                    }
                    else {
                        mn = blue;
                    }
                }
            }

            /*
             * Calculate the difference between the maximum and minimum
             * RGB components.
             *
             * df_ is the reciprocal of df and is used by the hue
             * calculation to avoid repeated division.
             */
            float df = mx - mn;
            float df_ = 1.0f / df;

            /*
             * Calculate the HSV hue.
             *
             * Hue is initially represented in degrees in the range
             * [0, 360), then normalized to [0.0, 1.0] below.
             */
            if (mx == mn) {
                h = 0.0;
            }
            else if (mx == red) {
                h = (float)fmodf(
                    60.0f * ((green - blue) * df_) + 360.0,
                    360
                );
            }
            else if (mx == green) {
                h = (float)fmodf(
                    60.0f * ((blue - red) * df_) + 120.0,
                    360
                );
            }
            else if (mx == blue) {
                h = (float)fmodf(
                    60.0f * ((red - green) * df_) + 240.0,
                    360
                );
            }

            /*
             * Calculate HSV saturation.
             *
             * When the maximum RGB component is zero, saturation is
             * defined as zero to avoid division by zero.
             */
            if (mx == 0.0) {
                s = 0.0;
            }
            else {
                s = df / mx;
            }

            /*
             * The HSV value component is the maximum RGB component.
             */
            v = mx;

            /*
             * Normalize hue from degrees to the range [0.0, 1.0].
             */
            h = h * 1.0f / 360.0f;

            /*
             * Apply the requested saturation adjustment.
             *
             * The result is clamped to the valid HSV saturation range
             * [0.0, 1.0].
             */
            s = fmaxf(s + (float)val_, 0.0f);
            s = fminf(s, 1.0f);

            /*
             * Convert the modified HSV colour back to RGB.
             *
             * A saturation value of zero produces a grayscale colour,
             * where all three RGB channels are equal to the value
             * component.
             */
            if (s == 0.0) {
                destination[index1    ] = v;
                destination[index1 + 1] = v;
                destination[index1 + 2] = v;
            }
            else {

                /*
                 * Determine the HSV colour sector.
                 *
                 * The hue range [0.0, 1.0] is divided into six sectors.
                 */
                ii = (int)(h * 6.0f);

                /*
                 * Fractional position inside the current HSV sector.
                 */
                f = (h * 6.0f) - ii;

                /*
                 * Intermediate RGB values used during HSV -> RGB
                 * conversion.
                 */
                p = v * (1.0f - s);
                q = v * (1.0f - s * f);
                t = v * (1.0f - s * (1.0f - f));

                /*
                 * Keep the sector index inside the six HSV sectors.
                 */
                ii = ii % 6;

                /*
                 * Convert the HSV colour to RGB according to its
                 * current hue sector.
                 */
                switch(ii) {

                    case 0:
                        destination[index1    ] = v;
                        destination[index1 + 1] = t;
                        destination[index1 + 2] = p;
                        break;

                    case 1:
                        destination[index1    ] = q;
                        destination[index1 + 1] = v;
                        destination[index1 + 2] = p;
                        break;

                    case 2:
                        destination[index1    ] = p;
                        destination[index1 + 1] = v;
                        destination[index1 + 2] = t;
                        break;

                    case 3:
                        destination[index1    ] = p;
                        destination[index1 + 1] = q;
                        destination[index1 + 2] = v;
                        break;

                    case 4:
                        destination[index1    ] = t;
                        destination[index1 + 1] = p;
                        destination[index1 + 2] = v;
                        break;

                    case 5:
                        destination[index1    ] = v;
                        destination[index1 + 1] = p;
                        destination[index1 + 2] = q;
                        break;

                    /*
                     * Fall back to the original RGB values if the
                     * calculated HSV sector is outside the expected
                     * range.
                     */
                    default:
                        destination[index1    ] = red;
                        destination[index1 + 1] = green;
                        destination[index1 + 2] = blue;
                }
            }

            /*
             * Convert the normalized RGB result from [0.0, 1.0]
             * back to the image range [0, 255].
             *
             * Each channel is limited to a maximum of 255.
             */
            destination[index1    ] =
                fminf(destination[index1    ] * 255.0f, 255.0f);

            destination[index1 + 1] =
                fminf(destination[index1 + 1] * 255.0f, 255.0f);

            destination[index1 + 2] =
                fminf(destination[index1 + 2] * 255.0f, 255.0f);

        } // if (index > 0 && index < t_max)

    } // saturation_kernel
    ''',
    'saturation_kernel'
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
cdef inline object saturation_cupy(
    const Py_ssize_t w,
    const Py_ssize_t h,
    cupy_array,
    tuple grid_,
    tuple block_,
    float val_ = 1.0
):
    """
    Apply a GPU-accelerated saturation adjustment to an RGB image.

    The image is processed by the ``saturation_kernel`` CUDA kernel.
    The input image is first converted to ``float32`` and a separate
    destination buffer is allocated on the GPU. The CUDA kernel then
    processes the RGB channels in parallel.

    The saturation adjustment is controlled by ``val_``:

        ``-1.0``  Completely desaturated.
        `` 0.0``  No saturation change.
        `` 1.0``  Maximum saturation adjustment.

    The input and destination CuPy arrays use the internal image layout
    ``(w, h, 3)``. The three channels are stored consecutively as
    red, green and blue values.

    After GPU processing, the destination array is converted from
    ``float32`` to ``uint8``, transposed to ``(h, w, 3)``, and converted
    into a 24-bit RGB Pygame surface using ``frombuffer``.

    :param w:
        Image width in pixels.

    :param h:
        Image height in pixels.

    :param cupy_array:
        Input image stored as a CuPy array. The expected internal layout
        is ``(w, h, 3)``. The array is converted to ``float32`` before
        being passed to the CUDA kernel.

    :param grid_:
        CUDA grid dimensions used to launch ``saturation_kernel``.
        The grid must provide sufficient threads to process the complete
        image.

    :param block_:
        CUDA thread-block dimensions used to launch
        ``saturation_kernel``. The total number of threads in a block is
        ``block_x * block_y`` and must comply with the CUDA hardware
        limits.

    :param val_:
        Saturation adjustment factor. A value of ``0.0`` leaves the
        saturation unchanged, while negative values reduce saturation
        and positive values increase it.

    :return:
        A Pygame surface containing the processed image in 24-bit RGB
        format with dimensions ``(w, h)``.
    """

    # Allocate a separate float32 destination buffer on the GPU.
    # The C-order layout matches the internal (w, h, 3) image layout
    # expected by the CUDA kernel.
    destination = cupy.empty(
        (w, h, 3),
        dtype=cupy.float32,
        order='C'
    )

    # Convert the input image to float32 for the saturation calculation.
    # The conversion keeps the input data on the GPU when cupy_array is
    # already a CuPy array.
    cupy_array = cupy_array.astype(cupy.float32)

    # Initialize the destination buffer with the source image.
    # The CUDA kernel subsequently modifies the saturation of these pixels.
    destination[...] = cupy_array

    # Launch the CUDA saturation kernel.
    #
    # The kernel receives the source array, destination array, image
    # dimensions and saturation adjustment value.
    saturation_kernel(
        grid_,
        block_,
        (
            cupy_array,
            destination,
            w,
            h,
            val_
        )
    )

    # Convert the floating-point result back to 8-bit RGB values.
    destination = destination.astype(cp.uint8)

    # Transpose the internal GPU layout from (w, h, 3) to (h, w, 3),
    # which is the memory layout expected by pygame.image.frombuffer().
    destination = destination.transpose(1, 0, 2)

    # Convert the contiguous byte representation into a 24-bit RGB
    # Pygame surface.
    return frombuffer(
        destination.tobytes(),
        (w, h),
        "RGB"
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
cpdef object bilateral_gpu(
    object surface_,
    const unsigned int kernel_size_
):
    """
    Apply a bilateral filter to a 24-bit or 32-bit Pygame surface
    using GPU acceleration.

    The source surface is accessed through Pygame's 3D pixel buffer and
    transferred to a contiguous CuPy array. The image is then processed
    on the GPU by ``bilateral_cupy``.

    The bilateral filter is applied independently to the red, green and
    blue channels. It performs edge-preserving smoothing by considering
    both the spatial distance between neighbouring pixels and their
    intensity differences.

    The bilateral filtering operation is performed by the custom
    ``bilateral_kernel`` through CuPy's
    ``cupyx.scipy.ndimage.generic_filter``.

    :param surface_:
        Input image. Must be a ``pygame.Surface`` with a 24-bit or
        32-bit pixel format.

    :param kernel_size_:
        Size of the filtering neighbourhood used by the bilateral
        filter. The value must be greater than zero.

    :return:
        A new 24-bit RGB ``pygame.Surface`` containing the filtered image.

    :raises TypeError:
        If ``surface_`` is not a ``pygame.Surface``.

    :raises ValueError:
        If the surface does not use a 24-bit or 32-bit pixel format,
        if its width or height is zero, if its pixels cannot be
        referenced through a 3D buffer, or if ``kernel_size_`` is
        less than or equal to zero.
    """

    # Validate the input object before accessing its pixel buffer.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            f"\nArgument `surface_` must be a "
            f"pygame.Surface type, got {type(surface_)}."
        )

    # The bilateral filter supports 24-bit RGB and 32-bit RGB/RGBA
    # Pygame surfaces.
    if surface_.get_bytesize() not in (3, 4):
        raise ValueError(
            "\nArgument `surface_` must have a 24-bit or 32-bit pixel format, "
            "got bytesize=%s." % surface_.get_bytesize()
        )

    if kernel_size_ < 3:
        raise ValueError(
            "\nArgument `kernel_size_` must be >= 3, got %s." % kernel_size_
        )

    if kernel_size_ > 15:
        raise ValueError(
            "\nArgument `kernel_size_` must be <= 15, got %s." % kernel_size_
        )

    if kernel_size_ % 2 == 0:
        raise ValueError(
            "\nArgument `kernel_size_` must be an odd value, got %s." % kernel_size_
        )


    # Create a typed 3D memoryview referencing the surface pixels.
    #
    # The Pygame pixel buffer is represented using the internal
    # (width, height, channels) layout.
    cdef unsigned char [:, :, :] cpu_array_

    try:
        cpu_array_ = surface_.get_view('3')

    except Exception as e:
        # Report a clear error if the surface cannot be exposed as a
        # three-dimensional pixel buffer.
        raise ValueError(
            "\nCannot reference `surface_` pixels into a 3d array.\n %s " % e
        )

    cdef:
        Py_ssize_t w, h

    # Retrieve the image dimensions from the 3D pixel buffer.
    w, h = (<object>cpu_array_).shape[:2]

    # Reject empty surfaces before allocating GPU memory.
    if w == 0 or h == 0:
        raise ValueError("Surface `w` or `h` cannot be null!")

    # The bilateral filter requires a positive kernel size.
    if kernel_size_ <= 0:
        raise ValueError(
            "\nArgument `kernel_size_` must be greater than 0, "
            "got %s." % kernel_size_
        )

    cdef object cupy_array

    # Transfer the surface pixel data to GPU memory.
    cupy_array = cp.asarray(cpu_array_)

    # Ensure that the GPU array uses contiguous C-order memory before
    # it is passed to the bilateral filtering function.
    cupy_array = cp.ascontiguousarray(cupy_array)

    # Apply the bilateral filter on the GPU and return the resulting
    # 24-bit RGB Pygame surface.
    return bilateral_cupy(
        w,
        h,
        cupy_array,
        kernel_size_
    )



# =============================================================================
# CUDA BILATERAL FILTER KERNEL
# =============================================================================
#
# Performs one bilateral-filter calculation for a single image value.
#
# The kernel is designed for use with:
#
#     cupyx.scipy.ndimage.generic_filter()
#
# ``source`` contains the local neighbourhood supplied by generic_filter().
# ``filter_size`` specifies the number of values in that neighbourhood.
# ``destination`` receives the resulting filtered value.
#
# The bilateral filter combines two Gaussian weighting functions:
#
# 1. Spatial weighting
#    ------------------
#    ``sigma_s2`` controls the influence of neighbouring pixels according
#    to their distance from the centre of the filtering neighbourhood.
#
# 2. Range/intensity weighting
#    --------------------------
#    ``sigma_i2`` controls the influence of neighbouring pixels according
#    to their intensity difference from the centre pixel.
#
# A neighbouring value therefore contributes according to both its spatial
# distance and its intensity difference from the centre value.
#
# The RGB channels are processed independently by ``bilateral_cupy``.
#
# The filtered result is clamped to the valid 8-bit image range [0, 255].
# =============================================================================

bilateral_kernel = cp.RawKernel(
    '''
    extern "C" __global__ __forceinline__

    void bilateral_kernel(
        const double* source,
        int filter_size,
        double* destination)
    {
        /*
         * sigma_i controls the intensity/range component of the
         * bilateral filter.
         *
         * The value represents the squared range standard deviation
         * multiplied by two.
         */
        const float sigma_i2 = 80.0f * 80.0f * 2.0f;

        /*
         * sigma_s controls the spatial component of the bilateral
         * filter.
         *
         * The value represents the squared spatial standard deviation
         * multiplied by two.
         */
        const float sigma_s2 = 16.0f * 16.0f * 2.0f;

        /*
         * Accumulated weighted intensity.
         */
        double ir = 0.0;

        /*
         * Accumulated bilateral weight.
         */
        float wpr = 0.0f;

        /*
         * Current neighbouring intensity value.
         */
        double r = 0.0;

        /*
         * Spatial distance from the centre of the neighbourhood.
         */
        float dist = 0.0f;

        /*
         * Spatial Gaussian weight.
         */
        float gs = 0.0f;

        /*
         * Intensity difference between the neighbouring value and
         * the centre value.
         */
        float vr = 0.0f;

        /*
         * Combined range and spatial Gaussian weight.
         */
        float wr = 0.0f;

        /*
         * Mathematical constant PI.
         */
        const float p = 3.14159265f;

        /*
         * Calculate the width of the square neighbourhood.
         *
         * For example:
         *
         *     filter_size = 9  -> k2 = 3
         *     filter_size = 25 -> k2 = 5
         *     filter_size = 49 -> k2 = 7
         */
        const int k2 = (int)__fsqrt_rn((float)filter_size);

        /*
         * Centre coordinate of the square neighbourhood.
         *
         * For an odd-sized kernel:
         *
         *     k2 = 3 -> center = 1
         *     k2 = 5 -> center = 2
         *     k2 = 7 -> center = 3
         */
        const int center = k2 >> 1;

        /*
         * Linear index into the local neighbourhood.
         */
        int a = 0;

        /*
         * Iterate over the complete square neighbourhood.
         */
        for (int ky = 0; ky < k2; ++ky)
        {
            for (int kx = 0; kx < k2; ++kx)
            {
                /*
                 * Calculate the horizontal and vertical distance from
                 * the centre of the neighbourhood.
                 */
                const int dx = kx - center;
                const int dy = ky - center;

                /*
                 * Calculate the Euclidean distance from the centre.
                 *
                 * The previous implementation measured the distance
                 * from the top-left corner (0, 0). The corrected version
                 * measures it from the actual neighbourhood centre.
                 */
                dist = __fsqrt_rn(
                    (float)(dx * dx + dy * dy)
                );

                /*
                 * Calculate the spatial Gaussian weight.
                 *
                 * The centre pixel has dist == 0 and therefore receives
                 * the maximum spatial weight.
                 */
                gs =
                    ((float)1.0 / (p * sigma_s2)) *
                    __expf(
                        -(dist * dist) / sigma_s2
                    );

                /*
                 * Read the current neighbouring intensity.
                 */
                r = source[a];

                /*
                 * Calculate the intensity difference between the
                 * neighbouring value and the centre value.
                 */
                vr = r - (float)source[filter_size >> 1];

                /*
                 * Calculate the range/intensity Gaussian weight.
                 *
                 * Pixels with intensity values close to the centre
                 * receive a higher weight.
                 */
                wr =
                    ((float)1.0 / (p * sigma_i2)) *
                    __expf(
                        -(vr * vr) / sigma_i2
                    );

                /*
                 * Combine the spatial and intensity weights.
                 */
                wr = wr * gs;

                /*
                 * Accumulate the weighted intensity and total weight.
                 */
                ir = ir + r * wr;
                wpr = wpr + wr;

                /*
                 * Advance to the next neighbourhood value.
                 */
                a += 1;
            }
        }

       

        /*
         * Normalize the weighted intensity by the accumulated weight.
         */
        ir = ir / wpr;

        /*
         * Clamp the result to the valid 8-bit image range.
         */
        if (ir > 255.0) {
            ir = 255.0;
        }

        if (ir < 0.0) {
            ir = 0.0;
        }

        /*
         * Store the filtered value.
         */
        destination[0] = ir;


    } // bilateral_kernel

    ''',
    'bilateral_kernel'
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
cdef inline object bilateral_cupy(
    const Py_ssize_t w,
    const Py_ssize_t h,
    object gpu_array_,
    const unsigned int kernel_size_
):
    """
    Apply a bilateral filter to an RGB image using CuPy.

    The function applies the bilateral filter independently to the red,
    green and blue channels of the input image. The filtering operation
    is performed on the GPU using ``cupyx.scipy.ndimage.generic_filter``
    and the custom ``bilateral_kernel``.

    A bilateral filter smooths neighbouring pixels while preserving
    image edges by taking the intensity difference between neighbouring
    pixels into account during the filtering operation.

    The input CuPy array uses the internal PygameShader image layout:

        ``(w, h, 3)``

    where the last dimension contains the RGB channels. Each channel is
    converted to ``float32`` before being passed to the filtering kernel.
    The filtered result is converted back to ``uint8`` and written into
    the corresponding channel of the input array.

    Before creating the Pygame surface, the array is transposed from
    ``(w, h, 3)`` to ``(h, w, 3)`` to match the layout expected by
    ``frombuffer``.

    :param w:
        Width of the image in pixels.

    :param h:
        Height of the image in pixels.

    :param gpu_array_:
        Input RGB image stored as a CuPy array with shape
        ``(w, h, 3)``.

    :param kernel_size_:
        Size of the bilateral filtering neighbourhood. The value
        determines the dimensions of the neighbourhood passed to
        ``generic_filter``.

    :return:
        A 24-bit RGB ``pygame.Surface`` containing the filtered image.
    """

    cdef:
        object r
        object g
        object b

    # Extract the red, green and blue channels from the GPU image.
    #
    # Each channel is converted to float32 because the bilateral filter
    # performs floating-point calculations.
    r = gpu_array_[:, :, 0].astype(dtype=cupy.float32)
    g = gpu_array_[:, :, 1].astype(dtype=cupy.float32)
    b = gpu_array_[:, :, 2].astype(dtype=cupy.float32)

    # Apply the bilateral filter independently to the red channel.
    #
    # The filtered floating-point result is converted back to uint8
    # before being stored in the destination image.
    gpu_array_[:, :, 0] = cupyx.scipy.ndimage.generic_filter(
        r,
        bilateral_kernel,
        kernel_size_
    ).astype(dtype=cp.uint8)

    # Apply the bilateral filter to the green channel.
    gpu_array_[:, :, 1] = cupyx.scipy.ndimage.generic_filter(
        g,
        bilateral_kernel,
        kernel_size_
    ).astype(dtype=cp.uint8)

    # Apply the bilateral filter to the blue channel.
    gpu_array_[:, :, 2] = cupyx.scipy.ndimage.generic_filter(
        b,
        bilateral_kernel,
        kernel_size_
    ).astype(dtype=cp.uint8)

    # Transpose the internal image layout from (w, h, 3) to (h, w, 3).
    # This produces the memory layout required by frombuffer().
    gpu_array_ = gpu_array_.transpose(1, 0, 2)

    # Convert the GPU image to a byte buffer and create the final
    # 24-bit RGB Pygame surface.
    return frombuffer(
        gpu_array_.tobytes(),
        (w, h),
        "RGB"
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
cpdef object emboss3x3_gpu(object surface_):
    """
    Apply a 3x3 emboss convolution to a 24-bit or 32-bit Pygame surface.

    The source pixels are accessed through a 3D Pygame buffer and
    transferred to a contiguous CuPy array on the GPU. The image is
    then processed by ``emboss3x3_cupy()``.

    The emboss convolution kernel is:

        [-2.0, -1.0,  0.0]
        [-1.0,  1.0,  1.0]
        [ 0.0,  1.0,  2.0]

    Each RGB channel is processed independently.

    The input surface must use a 24-bit or 32-bit pixel format.
    The resulting image is returned as a new 24-bit Pygame surface.

    :param surface_: pygame.Surface
        Pygame surface containing the source image.

    :return: pygame.Surface
        A new 24-bit Pygame surface containing the embossed image.

    :raises TypeError:
        If ``surface_`` is not a ``pygame.Surface``.

    :raises ValueError:
        If the surface does not use a 24-bit or 32-bit pixel format,
        if its pixel data cannot be accessed through a 3D buffer, or
        if its width or height is zero.
    """

    # Verify that the input object is a Pygame surface before attempting
    # to access its pixel buffer.
    if not isinstance(surface_, pygame.Surface):
        raise TypeError(
            f"\nArgument `surface_` must be a "
            f"pygame.Surface type, got {type(surface_)}."
        )

    # Retrieve the number of bytes used by each pixel.
    #
    # The GPU implementation supports RGB surfaces with 3 bytes per pixel
    # and RGBA surfaces with 4 bytes per pixel.
    cdef unsigned char bytesize = surface_.get_bytesize()

    # Reject pixel formats that cannot be represented by the expected
    # 3-channel Pygame buffer.
    if bytesize not in (3, 4):
        raise ValueError(
            f"Argument `surface_` must have 3 or 4 bytes per pixel, "
            f"got {bytesize}."
        )

    # Typed memoryview referencing the source surface pixel buffer.
    cdef unsigned char [:, :, :] cpu_array_

    try:
        # Request a 3D view of the surface pixels.
        #
        # The resulting view provides access to the RGB channels without
        # first creating a separate Python-side pixel array.
        cpu_array_ = surface_.get_view('3')

    except Exception as e:
        # Convert any buffer-access failure into a clear ValueError.
        raise ValueError(
            "\nCannot reference `surface_` pixels into a 3d array.\n %s " % e
        )

    cdef:
        Py_ssize_t w, h

    # Retrieve the image dimensions from the pixel buffer.
    #
    # The first two dimensions correspond to the Pygame surface layout
    # used by this implementation.
    w, h = (<object>cpu_array_).shape[:2]

    # Reject empty surfaces because there are no pixels to process.
    if w == 0 or h == 0:
        raise ValueError(
            "Surface `w` and `h` cannot be null!"
        )

    cdef object cupy_array

    # Create a CuPy array referencing/converting the source pixel data
    # for GPU processing.
    cupy_array = cp.asarray(cpu_array_)

    # Ensure that the GPU array uses contiguous memory before passing it
    # to the CUDA processing function.
    cupy_array = cp.ascontiguousarray(cupy_array)

    # Apply the 3x3 emboss convolution on the GPU and return the
    # resulting 24-bit Pygame surface.
    return emboss3x3_cupy(
        w,
        h,
        cupy_array
    )




# =============================================================================
# CUDA 3x3 EMBOSS CONVOLUTION KERNEL
# =============================================================================
#
# Applies a 3x3 emboss convolution to a single image value.
#
# The kernel is designed for use with:
#
#     cupyx.scipy.ndimage.generic_filter()
#
# The generic filter supplies the 3x3 neighbourhood through ``buffer``.
# The convolution result is written to ``return_value[0]``.
#
# The emboss convolution matrix is:
#
#     [-2.0, -1.0,  0.0]
#     [-1.0,  1.0,  1.0]
#     [ 0.0,  1.0,  2.0]
#
# The nine neighbourhood values are multiplied by the corresponding
# kernel coefficients and accumulated into ``color``.
#
# The resulting value is clamped to the valid 8-bit image range [0, 255]
# before being returned to generic_filter().
#
# ``buffer`` contains the local 3x3 neighbourhood:
#
#     buffer[0] ... buffer[8]
#
# and ``filter_size`` is provided by generic_filter(). The current
# implementation explicitly processes nine values because the emboss
# kernel is fixed at 3x3.
#
# =============================================================================

emboss_kernel = cp.RawKernel(
    r'''
    extern "C" __global__ __forceinline__

    /*
     * Constant 3x3 emboss convolution kernel.
     *
     * The values correspond to the following matrix:
     *
     *     [-2.0, -1.0,  0.0]
     *     [-1.0,  1.0,  1.0]
     *     [ 0.0,  1.0,  2.0]
     *
     * Constant memory is appropriate because the kernel coefficients
     * are read-only and shared by all kernel invocations.
     */
    __constant__ double k[9] = {
        -2.0, -1.0,  0.0,
        -1.0,  1.0,  1.0,
         0.0,  1.0,  2.0
    };

    /*
     * Calculate one 3x3 emboss-filtered image value.
     *
     * ``buffer`` contains the local neighbourhood supplied by
     * cupyx.scipy.ndimage.generic_filter().
     *
     * ``filter_size`` contains the size information supplied by
     * generic_filter(). The current emboss operation uses a fixed
     * 3x3 kernel and therefore processes nine values.
     *
     * ``return_value`` receives the resulting filtered value.
     */
    void emboss_kernel(
        const double* buffer,
        int filter_size,
        double* return_value)
    {
        /*
         * Accumulated convolution result.
         */
        float color = 0.0;

        /*
         * Apply the 3x3 emboss kernel to the nine values in the
         * supplied neighbourhood.
         */
        for (int i = 0; i < 9; ++i)
        {
            color += (float)buffer[i] * (float)k[i];
        }

        /*
         * Clamp the convolution result to the valid 8-bit image
         * intensity range.
         */
        if (color > 255.0f)
        {
            color = 255.0f;
        }

        if (color < 0.0f)
        {
            color = 0.0f;
        }

        /*
         * Return the filtered value to generic_filter().
         */
        return_value[0] = (double)color;
    }
    ''',
    'emboss_kernel'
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
cdef inline object emboss3x3_cupy(
    const Py_ssize_t w,
    const Py_ssize_t h,
    object gpu_array_
):
    """
    Apply a 3x3 emboss convolution to an RGB image using CuPy.

    The emboss effect is calculated independently for the red, green,
    and blue channels using ``cupyx.scipy.ndimage.generic_filter()``.

    The 3x3 emboss convolution kernel is:

        [-2.0, -1.0,  0.0]
        [-1.0,  1.0,  1.0]
        [ 0.0,  1.0,  2.0]

    The input image uses the internal PygameShader array layout:

        (w, h, 3)

    where:

        axis 0 = width
        axis 1 = height
        axis 2 = RGB channel

    Therefore, the three channels are accessed as:

        gpu_array_[:, :, 0]  # Red
        gpu_array_[:, :, 1]  # Green
        gpu_array_[:, :, 2]  # Blue

    The input GPU array is converted to ``float32`` before convolution.
    Each RGB channel is filtered independently and the resulting values
    are converted back to ``uint8``.

    The 3x3 convolution is applied to every pixel, including border
    pixels. ``generic_filter()`` uses its default ``reflect`` boundary
    mode, so pixels outside the image boundary are generated by
    reflecting the available pixels.

    After processing, the array is transposed:

        (w, h, 3) -> (h, w, 3)

    The resulting ``(h, w, 3)`` array is converted to bytes and passed
    to ``pygame.image.frombuffer()`` with the image size ``(w, h)``.

    The resulting image is returned as a 24-bit RGB Pygame surface.

    :param w: Py_ssize_t
        Width of the image.

    :param h: Py_ssize_t
        Height of the image.

    :param gpu_array_: cupy.ndarray
        3D CuPy array with shape ``(w, h, 3)``.

    :return: pygame.Surface
        A new 24-bit RGB Pygame surface containing the embossed image.
    """

    # References to the individual RGB channels.
    cdef object r, g, b

    # Extract the individual RGB channels.
    #
    # Each channel has shape:
    #
    #     (w, h)
    r = gpu_array_[:, :, 0].astype(dtype=cupy.float32)
    g = gpu_array_[:, :, 1].astype(dtype=cupy.float32)
    b = gpu_array_[:, :, 2].astype(dtype=cupy.float32)

    # Apply the 3x3 emboss convolution to the red channel.
    #
    # The input and output channel arrays both have shape (w, h).
    # Border pixels are processed using generic_filter()'s default
    # "reflect" boundary behavior.
    gpu_array_[:, :, 0] = cupyx.scipy.ndimage.generic_filter(
        r,
        emboss_kernel,
        3
    ).astype(dtype=cp.uint8)

    # Apply the 3x3 emboss convolution to the green channel.
    gpu_array_[:, :, 1] = cupyx.scipy.ndimage.generic_filter(
        g,
        emboss_kernel,
        3
    ).astype(dtype=cp.uint8)

    # Apply the 3x3 emboss convolution to the blue channel.
    gpu_array_[:, :, 2] = cupyx.scipy.ndimage.generic_filter(
        b,
        emboss_kernel,
        3
    ).astype(dtype=cp.uint8)

    # Convert the internal image layout:
    #
    #     (w, h, 3)
    #
    # to the layout required by frombuffer():
    #
    #     (h, w, 3)
    #
    # The RGB channel remains axis 2.
    gpu_array_ = gpu_array_.transpose(1, 0, 2)

    # Convert the (h, w, 3) RGB array to bytes and create the
    # final 24-bit Pygame surface with dimensions (w, h).
    return frombuffer(
        gpu_array_.tobytes(),
        (w, h),
        "RGB"
    )



# ---------------------------------------- LIGHT ---------------------------------------------------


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
cpdef tuple area24_gpu(
    const int x,
    const int y,
    object rgb_array,
    object mask_alpha,
    float intensity=<float>1.0,
    color=cupy.asarray(
        [128.0, 128.0, 128.0],
        dtype=cupy.float32,
        order='C'
    )
):
    """
    Apply an intensity-scaled alpha mask to a local RGB image area
    using GPU acceleration.

    The function extracts an area from ``rgb_array`` centred around
    the coordinates ``(x, y)`` and applies the corresponding region
    of ``mask_alpha`` to the RGB channels.

    The input RGB array uses the layout:

        (height, width, 3)

    where:

        axis 0 = Y / height
        axis 1 = X / width
        axis 2 = RGB channel

    The alpha mask uses the layout:

        (height, width)

    The mask values are multiplied by ``ONE_255 * intensity`` to
    produce an intensity factor. This factor is then multiplied
    independently with each RGB channel.

    The resulting RGB values are limited to the valid 8-bit range
    [0, 255] and converted to ``uint8``.

    The requested mask area is automatically clipped when the
    coordinates ``(x, y)`` are close to an image boundary. Only the
    portion of the mask that fits inside ``rgb_array`` is processed.

    If ``x`` or ``y`` is outside the source image, an empty
    ``pygame.Surface`` with ``SRCALPHA`` is returned.

    The ``color`` argument is currently not used by the implementation.

    :param x: int
        X-coordinate of the centre of the requested area.

    :param y: int
        Y-coordinate of the centre of the requested area.

    :param rgb_array: cupy.ndarray
        3D CuPy array containing the source RGB image in
        ``(height, width, 3)`` layout.

    :param mask_alpha: cupy.ndarray
        2D CuPy array containing the alpha/intensity mask.

    :param intensity: float
        Scaling factor applied to the mask.
        The current implementation requires ``intensity > 0.0``.
        Default is ``1.0``.

    :param color: cupy.ndarray
        Three-element RGB color array.
        The parameter is currently retained for API compatibility
        but is not used by the current implementation.

    :return: tuple
        Returns ``(surface, width, height)``.

        ``surface`` is a 24-bit RGB Pygame surface containing the
        processed area.

        The returned dimensions correspond to the actual clipped
        area processed from the source image.

    :raises TypeError:
        If ``rgb_array`` or ``mask_alpha`` is not a CuPy ndarray.

    :raises ValueError:
        If ``intensity`` is less than or equal to zero, or if the
        dimensions of the supplied arrays cannot be determined.
    """

    # Validate the source RGB array.
    if not isinstance(rgb_array, cupy.ndarray):
        raise TypeError(
            f"Argument `rgb_array` must be type cupy.ndarray "
            f"got {type(rgb_array)}."
        )

    # Validate the alpha mask array.
    if not isinstance(mask_alpha, cupy.ndarray):
        raise TypeError(
            f"Argument `mask_alpha` must be type cupy.ndarray "
            f"got {type(mask_alpha)}."
        )

    # The current implementation requires a strictly positive
    # intensity value.
    if intensity <= 0.0:
        raise ValueError(
            f"\nIntensity value cannot be < 0.0 got {intensity}"
        )

    cdef Py_ssize_t w, h, lx, ly, ax, ay

    try:
        # Retrieve the source image dimensions.
        #
        # rgb_array uses:
        #
        #     axis 0 = height
        #     axis 1 = width
        #     axis 2 = RGB
        #
        # Therefore w and h follow the existing implementation's
        # variable naming and are taken directly from shape[:2].
        w, h = rgb_array.shape[:2]

    except (ValueError, AttributeError) as e:
        raise ValueError(
            '\nArray `rgb_array` shapes not understood.'
        )

    try:
        # Retrieve the alpha mask dimensions.
        ax, ay = (<object>mask_alpha).shape[:2]

    except (ValueError, pygame.error) as e:
        raise ValueError(
            '\nArray `mask_alpha` shapes not understood.'
        )

    # If the requested position is outside the source image,
    # return an empty transparent Pygame surface.
    if (x < 0) or (x > w - 1) or (y < 0) or (y > h - 1):
        return Surface((ax, ay), SRCALPHA), ax, ay

    # The current intensity validation above rejects zero, so this
    # condition is retained from the original implementation.
    if intensity == 0.0:
        return Surface((ax, ay), SRCALPHA), ax, ay

    # Calculate half the mask dimensions.
    #
    # These values determine how far the mask extends around the
    # requested position.
    lx = ax >> 1
    ly = ay >> 1

    cdef:
        Py_ssize_t w_low = lx
        Py_ssize_t w_high = lx
        Py_ssize_t h_low = ly
        Py_ssize_t h_high = ly

    cdef object rgb, alpha

    # Allocate temporary GPU arrays for the selected RGB and alpha
    # regions. These arrays are subsequently replaced by views into
    # the source arrays.
    rgb = cupy.empty(
        (ax, ay, 3),
        cupy.uint8,
        order='C'
    )

    alpha = cupy.empty(
        (ax, ay),
        cupy.uint8,
        order='C'
    )

    # Clip the horizontal mask extent when the requested position
    # approaches the left or right image boundary.
    if x < lx:
        w_low = x
    elif x > w - lx:
        w_high = w - x

    # Clip the vertical mask extent when the requested position
    # approaches the top or bottom image boundary.
    if y < ly:
        h_low = y
    elif y > h - ly:
        h_high = h - y

    # Extract the portion of the RGB image that overlaps the mask.
    #
    # The source RGB array is indexed as:
    #
    #     [Y, X, RGB]
    #
    # The resulting view contains only the area that can be processed.
    rgb = rgb_array[
        y - h_low:y + h_high,
        x - w_low:x + w_high,
        :
    ]

    # Extract the corresponding portion of the alpha mask.
    alpha = mask_alpha[
        ly - h_low:ly + h_high,
        lx - w_low:lx + w_high
    ]

    # Retrieve the actual dimensions of the clipped RGB region.
    ax, ay = rgb.shape[:2]

    # Allocate the final 8-bit RGB output array.
    new_array = cupy.empty(
        (ax, ay, 3),
        cupy.uint8,
        order='C'
    )

    # Convert the uint8 alpha mask into a floating-point intensity
    # factor. ONE_255 converts the mask into the normalized range
    # used by the intensity calculation.
    f = cupy.multiply(
        alpha,
        <float>ONE_255 * intensity,
        dtype=cupy.float32
    )


    # Apply the mask independently to the red channel.
    new_array[:, :, 0] = cupy.minimum(
        rgb[:, :, 0] * f,
        255
    ).astype(dtype=cupy.uint8)

    # Apply the mask independently to the green channel.
    new_array[:, :, 1] = cupy.minimum(
        rgb[:, :, 1] * f,
        255
    ).astype(dtype=cupy.uint8)

    # Apply the mask independently to the blue channel.
    new_array[:, :, 2] = cupy.minimum(
        rgb[:, :, 2] * f,
        255
    ).astype(dtype=cupy.uint8)

    # Convert the contiguous RGB array to bytes and create a
    # 24-bit Pygame surface.
    #
    # The array shape is (ax, ay, 3), while frombuffer() receives
    # the surface dimensions as (ay, ax).
    surface = pygame.image.frombuffer(
        new_array.tobytes(),
        (ay, ax),
        "RGB"
    )

    # Return the generated surface together with its actual
    # processed dimensions.
    return surface, ay, ax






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
cpdef object brightness_gpu(
    object surface_,
    const float brightness_factor,
    tuple grid_,
    tuple block_
):
    """
    Adjusts the brightness of a pygame.Surface using GPU acceleration.

    The input surface must use either 24-bit or 32-bit pixel data. Its pixel
    data is exposed through a 3-dimensional pygame buffer, transferred to a
    CuPy array, converted to single-precision floating-point values, and
    processed by the CUDA brightness kernel.

    The brightness adjustment is performed in the HSL color space. The
    brightness factor modifies the lightness component while preserving
    hue and saturation for chromatic pixels. Achromatic pixels are processed
    directly by the CUDA kernel.

    The brightness factor is limited to the range [-1.0, 1.0]:

        -1.0 : maximum decrease in lightness
         0.0 : no brightness adjustment
        +1.0 : maximum increase in lightness

    :param surface_:
        pygame.Surface; The input image to process.
        The surface must use 3 or 4 bytes per pixel.

    :param brightness_factor:
        float; Amount by which the image lightness is adjusted.
        The valid range is [-1.0, 1.0].

    :param grid_:
        tuple; CUDA grid dimensions used to launch the brightness kernel.

    :param block_:
        tuple; CUDA block dimensions used to launch the brightness kernel.

    :return:
        pygame.Surface; The brightness-adjusted image returned by the
        GPU processing pipeline.

    :raises TypeError:
        If `surface_` is not a pygame.Surface.

    :raises ValueError:
        If the surface does not use 3 or 4 bytes per pixel, if its pixel
        buffer cannot be exposed as a 3-dimensional array, if its width
        or height is zero, or if `brightness_factor` is outside
        the range [-1.0, 1.0].
    """

    cdef Py_ssize_t w, h

    w, h = validate_cuda_parameters(
        surface_,
        block_,
        grid_
    )

    # Validate the brightness adjustment range.
    if brightness_factor < -1.0 or brightness_factor > 1.0:
        raise ValueError(
            f"brightness_factor must be between -1.0 and 1.0, "
            f"got {brightness_factor}."
        )

    cdef unsigned char [:, :, :] cpu_array_

    # Obtain a 3-dimensional writable view of the surface pixel data.
    # The view provides direct access to the underlying pygame surface.
    try:
        cpu_array_ = surface_.get_view('3')

    except Exception as e:
        raise ValueError(
            "\nCannot reference `surface_` pixels into a 3d array.\n %s " % e
        )


    # Validate the brightness adjustment range.
    if brightness_factor<-1 or brightness_factor>1.0:
        raise ValueError(f"\nArgument `brightness_factor` "
                         f"must be in range [-1.0 ... 1.0] got %{brightness_factor}.")

    cdef object cupy_array

    # Create a CuPy array from the CPU pixel buffer.
    cupy_array = cp.asarray(cpu_array_)

    # Ensure that the GPU array uses contiguous memory before processing.
    cupy_array = cp.ascontiguousarray(cupy_array)

    # Convert the pixel data to float32 and launch the GPU brightness
    # processing function using the requested CUDA grid and block sizes.
    return brightness_cupy(
        cupy_array.astype(dtype=cp.float32),
        grid_,
        block_,
        brightness_factor,
        w,
        h
    )

brightness_cuda = r'''
    /*
     * PygameShader CUDA Brightness Processing
     * =======================================
     *
     * This CUDA module provides GPU-accelerated brightness adjustment using
     * the HSL (Hue, Saturation, Lightness) color model.
     *
     * The RGB input channels are stored as floating-point values and are
     * converted to HSL before the lightness component is modified.
     *
     * Hue and saturation are preserved while the lightness value is adjusted.
     *
     * Achromatic pixels, where the red, green, and blue components are equal,
     * are handled separately because their RGB value can be adjusted directly
     * without performing an RGB-to-HSL-to-RGB conversion.
     *
     * The module contains helper functions for:
     *
     *     fmax_rgb_value()
     *         Returns the maximum value among three RGB components.
     *
     *     fmin_rgb_value()
     *         Returns the minimum value among three RGB components.
     *
     *     hue_to_rgb()
     *         Converts a normalized HSL hue component to an RGB component.
     *
     *     struct_rgb_to_hsl()
     *         Converts an RGB color to HSL.
     *
     *     struct_hsl_to_rgb()
     *         Converts an HSL color back to RGB.
     *
     *     brightness()
     *         Adjusts the lightness of each pixel on the GPU.
     */
    
    
    /*
     * HSL color structure.
     *
     * The structure stores:
     *
     *     h : hue
     *     s : saturation
     *     l : lightness
     */
    struct hsl{
        float h;    // hue
        float s;    // saturation
        float l;    // value
    };
    
    
    /*
     * RGB color structure.
     *
     * The structure stores the red, green, and blue components of a color.
     */
    struct rgb{
        float r;
        float g;
        float b;
    };
    
    
    /*
     * Returns the maximum value among three RGB components.
     *
     * This function is used during RGB-to-HSL conversion to determine the
     * maximum RGB channel.
     */
    __device__ __forceinline__ float fmax_rgb_value(const float red, const float green, const float blue);
    
    
    /*
     * Returns the minimum value among three RGB components.
     *
     * This function is used during RGB-to-HSL conversion to determine the
     * minimum RGB channel.
     */
    __device__ __forceinline__ float fmin_rgb_value(const float red, const float green, const float blue);
    
    
    /*
     * Converts a normalized hue value into an RGB component.
     *
     * m1 and m2 define the lower and upper interpolation limits used by
     * the HSL-to-RGB conversion.
     *
     * The hue value is wrapped into the [0.0, 1.0) range before calculating
     * the corresponding RGB component.
     */
    __device__ __forceinline__ float hue_to_rgb(const float m1, const float m2, float h);
    
    
    /*
     * Converts an RGB color to HSL.
     *
     * The RGB components are used to calculate the minimum and maximum
     * channel values, the color difference, lightness, saturation, and hue.
     *
     * Achromatic colors have no defined hue or saturation, so both values
     * are set to zero when all RGB components are equal.
     */
    __device__ __forceinline__ struct hsl struct_rgb_to_hsl(const float r, const float g, const float b);
    
    
    /*
     * Converts an HSL color to RGB.
     *
     * The hue, saturation, and lightness components are converted back into
     * red, green, and blue components.
     *
     * Achromatic colors are handled directly because their three RGB
     * components are equal to the lightness value.
     */
    __device__ __forceinline__ struct rgb struct_hsl_to_rgb(const float h, const float s, const float l);
    
    
    /*
     * Returns the maximum value among three RGB components.
     *
     * fmaxf() is used for single-precision floating-point values.
     */
    __device__ __forceinline__ float fmax_rgb_value(
        const float red,
        const float green,
        const float blue)
    {
        return fmaxf(fmaxf(red, green), blue);
    }
    
    
    /*
     * Returns the minimum value among three RGB components.
     *
     * fminf() is used for single-precision floating-point values.
     */
    __device__ __forceinline__ float fmin_rgb_value(
        const float red,
        const float green,
        const float blue)
    {
        return fminf(fminf(red, green), blue);
    }
    
    
    /*
     * Converts a normalized hue value into an RGB component.
     *
     * The hue is first wrapped into the [0.0, 1.0) range. The function then
     * evaluates the appropriate section of the HSL hue curve and interpolates
     * between m1 and m2 to obtain the RGB component.
     */
    __device__ __forceinline__ float hue_to_rgb(
        const float m1,
        const float m2,
        float h)
    {
        // Wrap the hue value into the normalized [0.0, 1.0) range.
        h -= floorf(h);
    
        // Interpolate through the first section of the hue curve.
        if (h < 1.0f / 6.0f)
            return m1 + (m2 - m1) * h * 6.0f;
    
        // Return the upper interpolation value.
        if (h < 0.5f)
            return m2;
    
        // Interpolate through the third section of the hue curve.
        if (h < 2.0f / 3.0f)
            return m1 + (m2 - m1) * (2.0f / 3.0f - h) * 6.0f;
    
        // Return the lower interpolation value.
        return m1;
    }
    
    
    /*
     * Converts an RGB color to HSL.
     *
     * The RGB components are expected to use normalized floating-point values.
     *
     * The function determines the maximum and minimum RGB components and uses
     * their difference to calculate saturation and hue.
     *
     * Lightness is calculated as the midpoint between the maximum and minimum
     * RGB components.
     */
    __device__ __forceinline__ struct hsl struct_rgb_to_hsl(
        const float r,
        const float g,
        const float b)
    {
        struct hsl hsl_;
    
        // Determine the maximum and minimum RGB channel values.
        const float cmax = fmax_rgb_value(r, g, b);
        const float cmin = fmin_rgb_value(r, g, b);
    
        // Calculate the difference between the maximum and minimum values.
        const float delta = cmax - cmin;
    
        // Calculate HSL lightness.
        const float l = (cmax + cmin) * 0.5f;
    
        // An achromatic color has no hue or saturation.
        if (delta == 0.0f)
        {
            hsl_.h = 0.0f;
            hsl_.s = 0.0f;
            hsl_.l = l;
    
            return hsl_;
        }
    
        float h;
    
        // Calculate hue when red is the dominant RGB component.
        if (cmax == r)
        {
            h = (g - b) / delta;
    
            // Wrap negative hue values into the positive hue range.
            if (h < 0.0f)
            {
                h += 6.0f;
            }
        }
    
        // Calculate hue when green is the dominant RGB component.
        else if (cmax == g)
        {
            h = ((b - r) / delta) + 2.0f;
        }
    
        // Calculate hue when blue is the dominant RGB component.
        else
        {
            h = ((r - g) / delta) + 4.0f;
        }
    
        // Convert hue from the [0.0, 6.0) range to [0.0, 1.0).
        h *= 1.0f / 6.0f;
    
        // Calculate saturation according to the lightness value.
        const float s = (l <= 0.5f)
            ? delta / (cmax + cmin)
            : delta / (2.0f - cmax - cmin);
    
        // Store the resulting HSL components.
        hsl_.h = h;
        hsl_.s = s;
        hsl_.l = l;
    
        return hsl_;
    }
    
    
    /*
     * Converts an HSL color to RGB.
     *
     * When saturation is zero, the color is achromatic and all RGB components
     * are equal to the lightness value.
     *
     * For chromatic colors, m1 and m2 define the interpolation limits used
     * by hue_to_rgb() to reconstruct the three RGB components.
     */
    __device__ __forceinline__ struct rgb struct_hsl_to_rgb(
        const float h,
        const float s,
        const float l)
    {
        struct rgb rgb_;
    
        // A saturation of zero represents a grayscale color.
        if (s == 0.0f)
        {
            rgb_.r = l;
            rgb_.g = l;
            rgb_.b = l;
            return rgb_;
        }
    
        // Calculate the upper interpolation boundary.
        const float m2 = (l <= 0.5f)
            ? l * (1.0f + s)
            : l + s - l * s;
    
        // Calculate the lower interpolation boundary.
        const float m1 = 2.0f * l - m2;
    
        // Convert the hue into the red, green, and blue components.
        rgb_.r = hue_to_rgb(m1, m2, h + 1.0f / 3.0f);
        rgb_.g = hue_to_rgb(m1, m2, h);
        rgb_.b = hue_to_rgb(m1, m2, h - 1.0f / 3.0f);
    
        return rgb_;
    }
    
    
    /*
     * Adjusts the brightness of an RGB image using HSL lightness.
     *
     * Each CUDA thread processes one pixel from the three RGB channel arrays.
     *
     * The RGB color is converted to HSL, the lightness component is modified
     * by val_, and the resulting HSL color is converted back to RGB.
     *
     * Achromatic pixels, where R == G == B, are optimized by modifying their
     * RGB value directly. This avoids the RGB-to-HSL-to-RGB conversion because
     * their hue and saturation do not contain useful color information.
     *
     * Parameters:
     *
     *     r     : red channel
     *     g     : green channel
     *     b     : blue channel
     *     w     : image width
     *     h     : image height
     *     val_  : brightness adjustment value
     */
    extern "C"  __global__ __forceinline__ void brightness(
        float * r, 
        float * g, 
        float * b, 
        int w, 
        int h, 
        const double val_
        )
    { 
        // Calculate the two-dimensional coordinates of the current CUDA thread.
        const int xx = blockIdx.x * blockDim.x + threadIdx.x;     
        const int yy = blockIdx.y * blockDim.y + threadIdx.y;
    
        // Index value of the current pixel.
        const int index = yy * h + xx;
    
        // Total number of elements in one RGB channel.
        const int t_max = h * w;
    
        // Process the pixel only when its linear index is inside the buffer.
        if (index > 0 && index < t_max) 
        {     
            // Read the RGB components of the current pixel.
            const float rr = r[index];
            const float gg = g[index];
            const float bb = b[index];
    
            /*
             * Check for an achromatic pixel.
             *
             * When R, G, and B are identical, the pixel has zero saturation.
             * Its brightness can therefore be adjusted directly without the
             * more expensive RGB-to-HSL-to-RGB conversion.
             */
            if (rr == gg && gg == bb)
            {
                // Apply the brightness adjustment and clamp the result.
                const float value = fminf(fmaxf(rr + val_, 0.0f), 1.0f);
    
                // Store the adjusted grayscale value in all three channels.
                r[index] = value;
                g[index] = value;
                b[index] = value;
            }
    
            /*
             * Process chromatic pixels through the HSL color model.
             */
            else {
                // Convert the RGB color to HSL.
                struct hsl hsl_ = struct_rgb_to_hsl(rr, gg, bb);
    
                // Adjust the HSL lightness component.
                hsl_.l += val_;
    
                // Clamp the modified lightness to the supported range.
                hsl_.l = max(hsl_.l, -1.0f);
                hsl_.l = min(hsl_.l, 1.0f);
    
                // Convert the modified HSL color back to RGB.
                const struct rgb rgb_ = struct_hsl_to_rgb(hsl_.h, hsl_.s, hsl_.l); 
    
                // Store the resulting RGB components.
                r[index] = rgb_.r;
                g[index] = rgb_.g;
                b[index] = rgb_.b;
            }
        }    
    }
'''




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
cdef inline object brightness_cupy(
    object cupy_array,
    tuple grid_,
    tuple block_,
    const float brightness_factor,
    const Py_ssize_t w,
    const Py_ssize_t h
):
    """
    Applies a brightness adjustment to an RGB image using GPU acceleration.

    The RGB channels are first normalized from the `[0, 255]` range to
    `[0.0, 1.0]`. The normalized channels are passed independently to
    the CUDA brightness kernel, which performs the brightness adjustment
    in HSL color space.

    After the CUDA operation, the channels are written back into the
    CuPy image array, converted from the normalized `[0.0, 1.0]` range
    back to `[0, 255]`, converted to 8-bit unsigned integers, and
    transposed to the memory layout expected by `frombuffer()`.

    :param cupy_array:
        cupy.ndarray; A 3D RGB image array with shape `(w, h, 3)`.
        Pixel components are expected to use the `[0, 255]` range.

    :param grid_:
        tuple (int, int); CUDA grid dimensions.
        Defines the number of CUDA thread blocks used to process the image.

    :param block_:
        tuple (int, int); CUDA block dimensions.
        Defines the number of CUDA threads contained in each block.

    :param brightness_factor:
        float; Brightness adjustment applied by the CUDA kernel.
        The value is passed directly to the kernel, where it modifies
        the HSL lightness component.

    :param w:
        int; Width of the image.

    :param h:
        int; Height of the image.

    :return:
        pygame.Surface; A new RGB surface containing the brightness-adjusted image.

    :raises ValueError:
        If `w` or `h` is non-positive.

    :raises ValueError:
        If `brightness_factor` is outside the supported brightness range.
    """

    # Compile the CUDA source code and create the CUDA module.
    module = cp.RawModule(code=brightness_cuda)

    # Retrieve the compiled `brightness` CUDA kernel.
    bright = module.get_function("brightness")

    cdef:
        object r, g, b

    # Extract each RGB channel from the CuPy image array.
    # The multiplication converts the channel values from the
    # [0, 255] range to normalized floating-point values in [0.0, 1.0].
    r = (cupy_array[:, :, 0] * <float>ONE_255)
    g = (cupy_array[:, :, 1] * <float>ONE_255)
    b = (cupy_array[:, :, 2] * <float>ONE_255)

    # Launch the CUDA brightness kernel.
    # Each RGB channel is passed as a separate GPU array together
    # with the image dimensions and brightness adjustment factor.
    bright(
        grid_,
        block_,
        (r, g, b, w, h, brightness_factor)
    )

    # Store the processed RGB channels back into the original
    # CuPy image array.
    cupy_array[:, :, 0] = r
    cupy_array[:, :, 1] = g
    cupy_array[:, :, 2] = b

    # Convert the normalized floating-point RGB values from
    # [0.0, 1.0] back to the standard [0, 255] pixel range.
    cupy_array *= <float> 255.0

    # Convert the processed image to 8-bit unsigned integers,
    # which is the standard representation used for RGB pixels.
    cupy_array = cupy_array.astype(cp.uint8)

    # Transpose the image from (w, h, 3) to (h, w, 3).
    # This produces the layout expected by the buffer-to-surface conversion.
    cupy_array = cupy_array.transpose(1, 0, 2)

    # Transfer the GPU array to a byte representation and create
    # a new RGB Pygame surface from the resulting pixel buffer.
    return frombuffer(
        cupy_array.tobytes(),
        (w, h),
        "RGB"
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
cpdef object hsl_gpu(
    object surface_,
    const float val_,
    tuple grid_  = None,
    tuple block_ = None
):
    """
    APPLY A GPU-ACCELERATED HUE ROTATION TO A PYGAME SURFACE.

    This function applies a hue rotation to a 24-bit or 32-bit RGB pygame
    surface using a CUDA kernel through CuPy.

    The surface pixels are first exposed as a 3-dimensional RGB memory view
    and transferred to GPU memory as a float32 CuPy array. The RGB channels
    are then processed by `hsl_cupy()`, which converts each pixel to HSL,
    applies the requested hue rotation, and converts the result back to RGB.

    After GPU processing, the image is converted back to uint8 RGB data and
    returned as a new pygame.Surface.

    The input surface itself is not modified.

    :param surface_:
        pygame.Surface containing the source RGB image. Only 24-bit and
        32-bit surfaces are supported.

    :param val_:
        Float value representing the hue rotation in normalized HSL units.
        The valid range is [0.0, 1.0], where 1.0 represents a complete
        360-degree hue rotation.

    :param grid_:
        Tuple containing the CUDA grid dimensions, expressed as
        (grid_y, grid_x).

    :param block_:
        Tuple containing the CUDA block dimensions, expressed as
        (block_y, block_x).

    :return:
        A new pygame.Surface containing the hue-rotated RGB image.

    :raises TypeError:
        If `surface_` is not a pygame.Surface.

    :raises ValueError:
        If the surface is not 24-bit or 32-bit, if the surface dimensions
        are invalid, if its pixels cannot be exposed as a 3-dimensional
        RGB array, or if `val_` is outside the [0.0, 1.0] range.
    """

    cdef Py_ssize_t w, h

    w, h = validate_cuda_parameters(
        surface_,
        block_,
        grid_
    )

    cdef unsigned char[:, :, :] rgb_array

    # Obtain a 3-dimensional view of the surface pixel data.
    # The view exposes the RGB channels without creating a CPU-side copy.
    try:
        rgb_array = surface_.get_view('3')

    except Exception as e:
        raise ValueError(
            "\nCannot reference `surface_` pixels into a 3D array.\n %s " % e
        )

    # Reject surfaces with invalid dimensions.
    if w < 1 or h < 1:
        raise ValueError(
            f"Surface width and height must be greater than zero! "
            f"Got w={w}, h={h}."
        )

    # Validate the normalized hue rotation value.
    if val_ < 0.0 or val_ > 1.0:
        raise ValueError(
            f"Argument `val_` must be in range [0.0 ... 1.0], got {val_}."
        )

    # Transfer the RGB pixel data to GPU memory and convert it to float32.
    # Float32 is used because the HSL calculations operate on normalized
    # floating-point RGB values.
    gpu_array = cp.asarray(rgb_array, copy=False)
    gpu_array = gpu_array.astype(dtype=cp.float32)

    # Apply the hue rotation directly to the GPU image.
    hsl_cupy(
        gpu_array,
        grid_,
        block_,
        val_,
        w,
        h
    )

    # Transpose the processed image back to the pygame surface layout.
    gpu_array = gpu_array.transpose(1, 0, 2)

    # Convert the normalized floating-point RGB values back to 8-bit pixels.
    gpu_array = gpu_array.astype(uint8)

    # Convert the processed GPU array into CPU pixel data and construct
    # a new RGB pygame.Surface from the resulting buffer.
    return frombuffer(
        gpu_array.tobytes(),
        (w, h),
        "RGB"
    )





rgb2hsl_cuda = r'''
    /*
     * PygameShader CUDA Brightness Processing
     * =======================================
     *
     * This CUDA module provides GPU-accelerated brightness adjustment using
     * the HSL (Hue, Saturation, Lightness) color model.
     *
     * The RGB input channels are stored as floating-point values and are
     * converted to HSL before the lightness component is modified.
     *
     * Hue and saturation are preserved while the lightness value is adjusted.
     *
     * Achromatic pixels, where the red, green, and blue components are equal,
     * are handled separately because their RGB value can be adjusted directly
     * without performing an RGB-to-HSL-to-RGB conversion.
     *
     * The module contains helper functions for:
     *
     *     fmax_rgb_value()
     *         Returns the maximum value among three RGB components.
     *
     *     fmin_rgb_value()
     *         Returns the minimum value among three RGB components.
     *
     *     hue_to_rgb()
     *         Converts a normalized HSL hue component to an RGB component.
     *
     *     struct_rgb_to_hsl()
     *         Converts an RGB color to HSL.
     *
     *     struct_hsl_to_rgb()
     *         Converts an HSL color back to RGB.
     *
     *     rgb2hsl()
     *         Adjusts the lightness of each pixel on the GPU.
     */


    /*
     * HSL color structure.
     *
     * The structure stores:
     *
     *     h : hue
     *     s : saturation
     *     l : lightness
     */
    struct hsl{
        float h;    // hue
        float s;    // saturation
        float l;    // value
    };


    /*
     * RGB color structure.
     *
     * The structure stores the red, green, and blue components of a color.
     */
    struct rgb{
        float r;
        float g;
        float b;
    };


    /*
     * Returns the maximum value among three RGB components.
     *
     * This function is used during RGB-to-HSL conversion to determine the
     * maximum RGB channel.
     */
    __device__ __forceinline__ float fmax_rgb_value(const float red, const float green, const float blue);


    /*
     * Returns the minimum value among three RGB components.
     *
     * This function is used during RGB-to-HSL conversion to determine the
     * minimum RGB channel.
     */
    __device__ __forceinline__ float fmin_rgb_value(const float red, const float green, const float blue);


    /*
     * Converts a normalized hue value into an RGB component.
     *
     * m1 and m2 define the lower and upper interpolation limits used by
     * the HSL-to-RGB conversion.
     *
     * The hue value is wrapped into the [0.0, 1.0) range before calculating
     * the corresponding RGB component.
     */
    __device__ __forceinline__ float hue_to_rgb(const float m1, const float m2, float h);


    /*
     * Converts an RGB color to HSL.
     *
     * The RGB components are used to calculate the minimum and maximum
     * channel values, the color difference, lightness, saturation, and hue.
     *
     * Achromatic colors have no defined hue or saturation, so both values
     * are set to zero when all RGB components are equal.
     */
    __device__ __forceinline__ struct hsl struct_rgb_to_hsl(const float r, const float g, const float b);


    /*
     * Converts an HSL color to RGB.
     *
     * The hue, saturation, and lightness components are converted back into
     * red, green, and blue components.
     *
     * Achromatic colors are handled directly because their three RGB
     * components are equal to the lightness value.
     */
    __device__ __forceinline__ struct rgb struct_hsl_to_rgb(const float h, const float s, const float l);


    /*
     * Returns the maximum value among three RGB components.
     *
     * fmaxf() is used for single-precision floating-point values.
     */
    __device__ __forceinline__ float fmax_rgb_value(
        const float red,
        const float green,
        const float blue)
    {
        return fmaxf(fmaxf(red, green), blue);
    }


    /*
     * Returns the minimum value among three RGB components.
     *
     * fminf() is used for single-precision floating-point values.
     */
    __device__ __forceinline__ float fmin_rgb_value(
        const float red,
        const float green,
        const float blue)
    {
        return fminf(fminf(red, green), blue);
    }


    /*
     * Converts a normalized hue value into an RGB component.
     *
     * The hue is first wrapped into the [0.0, 1.0) range. The function then
     * evaluates the appropriate section of the HSL hue curve and interpolates
     * between m1 and m2 to obtain the RGB component.
     */
    __device__ __forceinline__ float hue_to_rgb(
        const float m1,
        const float m2,
        float h)
    {
        // Wrap the hue value into the normalized [0.0, 1.0) range.
        h -= floorf(h);

        // Interpolate through the first section of the hue curve.
        if (h < 1.0f / 6.0f)
            return m1 + (m2 - m1) * h * 6.0f;

        // Return the upper interpolation value.
        if (h < 0.5f)
            return m2;

        // Interpolate through the third section of the hue curve.
        if (h < 2.0f / 3.0f)
            return m1 + (m2 - m1) * (2.0f / 3.0f - h) * 6.0f;

        // Return the lower interpolation value.
        return m1;
    }


    /*
     * Converts an RGB color to HSL.
     *
     * The RGB components are expected to use normalized floating-point values.
     *
     * The function determines the maximum and minimum RGB components and uses
     * their difference to calculate saturation and hue.
     *
     * Lightness is calculated as the midpoint between the maximum and minimum
     * RGB components.
     */
    __device__ __forceinline__ struct hsl struct_rgb_to_hsl(
        const float r,
        const float g,
        const float b)
    {
        struct hsl hsl_;

        // Determine the maximum and minimum RGB channel values.
        const float cmax = fmax_rgb_value(r, g, b);
        const float cmin = fmin_rgb_value(r, g, b);

        // Calculate the difference between the maximum and minimum values.
        const float delta = cmax - cmin;

        // Calculate HSL lightness.
        const float l = (cmax + cmin) * 0.5f;

        // An achromatic color has no hue or saturation.
        if (delta == 0.0f)
        {
            hsl_.h = 0.0f;
            hsl_.s = 0.0f;
            hsl_.l = l;

            return hsl_;
        }

        float h;

        // Calculate hue when red is the dominant RGB component.
        if (cmax == r)
        {
            h = (g - b) / delta;

            // Wrap negative hue values into the positive hue range.
            if (h < 0.0f)
            {
                h += 6.0f;
            }
        }

        // Calculate hue when green is the dominant RGB component.
        else if (cmax == g)
        {
            h = ((b - r) / delta) + 2.0f;
        }

        // Calculate hue when blue is the dominant RGB component.
        else
        {
            h = ((r - g) / delta) + 4.0f;
        }

        // Convert hue from the [0.0, 6.0) range to [0.0, 1.0).
        h *= 1.0f / 6.0f;

        // Calculate saturation according to the lightness value.
        const float s = (l <= 0.5f)
            ? delta / (cmax + cmin)
            : delta / (2.0f - cmax - cmin);

        // Store the resulting HSL components.
        hsl_.h = h;
        hsl_.s = s;
        hsl_.l = l;

        return hsl_;
    }


    /*
     * Converts an HSL color to RGB.
     *
     * When saturation is zero, the color is achromatic and all RGB components
     * are equal to the lightness value.
     *
     * For chromatic colors, m1 and m2 define the interpolation limits used
     * by hue_to_rgb() to reconstruct the three RGB components.
     */
    __device__ __forceinline__ struct rgb struct_hsl_to_rgb(
        const float h,
        const float s,
        const float l)
    {
        struct rgb rgb_;

        // A saturation of zero represents a grayscale color.
        if (s == 0.0f)
        {
            rgb_.r = l;
            rgb_.g = l;
            rgb_.b = l;
            return rgb_;
        }

        // Calculate the upper interpolation boundary.
        const float m2 = (l <= 0.5f)
            ? l * (1.0f + s)
            : l + s - l * s;

        // Calculate the lower interpolation boundary.
        const float m1 = 2.0f * l - m2;

        // Convert the hue into the red, green, and blue components.
        rgb_.r = hue_to_rgb(m1, m2, h + 1.0f / 3.0f);
        rgb_.g = hue_to_rgb(m1, m2, h);
        rgb_.b = hue_to_rgb(m1, m2, h - 1.0f / 3.0f);

        return rgb_;
    }


    extern "C"  __global__ void rgb2hsl(
        float * r, 
        float * g, 
        float * b, 
        const int w, 
        const int h, 
        const double val_
        )
    {
        
        const int xx = blockIdx.x * blockDim.x + threadIdx.x;
        const int yy = blockIdx.y * blockDim.y + threadIdx.y;

        // Index value of the current_ pixel
        const int index = yy * h + xx;
        const int t_max = h * w;

        struct hsl hsl_;
        struct rgb rgb_;
        
        if (index > 0 && index < t_max) {

            float rr = r[index] ;
            float gg = g[index] ;
            float bb = b[index] ;

            hsl_ = struct_rgb_to_hsl(rr, gg, bb);
            rgb_ = struct_hsl_to_rgb(hsl_.h + val_, hsl_.s, hsl_.l);

            r[index] = rgb_.r ;
            g[index] = rgb_.g ;
            b[index] = rgb_.b ;
        }
    }
'''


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
cdef inline void hsl_cupy(
    object gpu_array,          # CuPy ndarray (w, h, 3); RGB image stored in GPU memory
    tuple grid_,               # CUDA grid dimensions (grid_y, grid_x)
    tuple block_,              # CUDA block dimensions (block_y, block_x)
    const float val_,          # Hue rotation value
    const Py_ssize_t w,        # Image width
    const Py_ssize_t h         # Image height
):
    """
    APPLY HUE ROTATION TO AN RGB IMAGE USING A CUDA KERNEL.

    This function extracts the three RGB channels from a CuPy image array,
    normalizes their values from the [0, 255] range to [0.0, 1.0], and passes
    them to the `rgb2hsl` CUDA kernel.

    The CUDA kernel converts each RGB pixel to HSL, applies the requested
    hue rotation specified by `val_`, converts the modified HSL values back
    to RGB, and writes the normalized RGB values back into the channel arrays.

    The processed RGB channels are then scaled from [0.0, 1.0] back to the
    [0, 255] range and written into the original GPU image array.

    The image data remains in GPU memory throughout the operation. No CPU
    transfer is performed by this function.

    :param gpu_array:
        CuPy ndarray containing the RGB image in GPU memory.
        Expected shape is (w, h, 3), with the three channels ordered as
        red, green, and blue.

    :param grid_:
        Tuple containing the CUDA grid dimensions, expressed as
        (grid_y, grid_x).

    :param block_:
        Tuple containing the CUDA block dimensions, expressed as
        (block_y, block_x).

    :param val_:
        Float value controlling the hue rotation applied by the CUDA kernel.
        Hue is represented internally in the normalized [0.0, 1.0] range.

    :param w:
        Width of the image in pixels.

    :param h:
        Height of the image in pixels.

    :return:
        None. The input `gpu_array` is modified in place.
    """

    # Compile the CUDA module containing the RGB-to-HSL conversion kernel.
    module = cp.RawModule(code=rgb2hsl_cuda)

    # Retrieve the compiled CUDA kernel used to process the RGB channels.
    rgb_to_hsl_ = module.get_function("rgb2hsl")

    cdef object r, g, b
    # Extract the RGB channels and normalize their values from [0, 255]
    # to the [0.0, 1.0] range required by the HSL conversion.
    r = gpu_array[:, :, 0] * <float> ONE_255
    g = gpu_array[:, :, 1] * <float> ONE_255
    b = gpu_array[:, :, 2] * <float> ONE_255

    # Execute the CUDA kernel. Each GPU thread processes one image pixel,
    # converts RGB to HSL, applies the hue rotation, and converts the result
    # back to normalized RGB values.
    rgb_to_hsl_(
        grid_,
        block_,
        (r, g, b, w, h, val_)
    )

    # Scale the processed RGB channels from [0.0, 1.0] back to [0, 255]
    # and write the results directly into the original GPU image array.
    gpu_array[:, :, 0] = r * <float> 255.0
    gpu_array[:, :, 1] = g * <float> 255.0
    gpu_array[:, :, 2] = b * <float> 255.0






def generate_blue_noise(
    size=64,
    seed=12345
):
    """
    Generate a tileable blue-noise threshold map.

    Parameters
    ----------
    size : int
        Width and height of the square noise map.

    seed : int
        Random seed used to generate the initial white-noise field.

    Returns
    -------
    numpy.ndarray
        A uint8 array of shape (size, size) containing blue-noise
        threshold values in the range [0, 255].

    Notes
    -----
    The map is generated in the frequency domain. The FFT is periodic,
    therefore the resulting texture is inherently tileable.

    Low spatial frequencies are suppressed while higher frequencies
    are emphasized. The final field is rank-ordered so that the
    threshold values are approximately uniformly distributed.
    """

    rng = numpy.random.default_rng(seed)

    # Generate the initial white-noise field.
    noise = rng.standard_normal(
        (size, size)
    )

    # Transform the noise into the frequency domain.
    spectrum = numpy.fft.fft2(noise)

    # Generate the periodic frequency coordinates.
    fy = numpy.fft.fftfreq(size)
    fx = numpy.fft.fftfreq(size)

    fx, fy = numpy.meshgrid(
        fx,
        fy
    )

    # Calculate radial spatial frequency.
    radius = numpy.sqrt(
        fx * fx +
        fy * fy
    )

    # Avoid the DC component.
    radius[0, 0] = 0.0

    # Blue-noise spectrum.
    #
    # White noise has approximately constant spectral energy.
    # Multiplying by sqrt(radius) increases high-frequency energy
    # relative to low-frequency energy.
    filter_ = numpy.sqrt(radius)

    # Completely suppress the DC component.
    filter_[0, 0] = 0.0

    # Apply the frequency-domain filter.
    spectrum *= filter_

    # Transform back into the spatial domain.
    blue = numpy.fft.ifft2(
        spectrum
    ).real

    # Normalize the field.
    blue -= blue.min()

    maximum = blue.max()

    if maximum > 0.0:
        blue /= maximum

    # Rank-order the pixels.
    #
    # This produces a uniform distribution of threshold values while
    # preserving the spatial ordering of the blue-noise field.
    order = numpy.argsort(
        blue.ravel()
    )

    ranks = numpy.empty_like(
        order
    )

    ranks[order] = numpy.arange(
        order.size
    )

    ranks = ranks.reshape(
        (size, size)
    )

    # Convert 4096 ranks into 256 threshold levels.
    blue_noise = (
        ranks.astype(numpy.uint32) * 256 // ranks.size
    ).astype(numpy.uint8)

    return blue_noise



# ============================================================================
# GPU Blue-Noise Ordered Dithering Kernel
#
# Applies a precomputed blue-noise threshold map to an RGB image.
#
# Each CUDA thread processes one image pixel independently. The blue-noise
# threshold map is tiled across the image and used as an ordered threshold
# for each RGB channel.
#
# Parameters
# ----------
# destination : float*
#     RGB image stored in GPU memory. Pixel values are expected in the
#     range [0, 255].
#
# blue_noise : unsigned char*
#     Precomputed blue-noise threshold map containing values in the
#     range [0, 255].
#
# w : int
#     Image width in pixels.
#
# h : int
#     Image height in pixels.
#
# noise_w : int
#     Width of the blue-noise threshold map.
#
# noise_h : int
#     Height of the blue-noise threshold map.
#
# Notes
# -----
# The image is addressed using the PygameShader [width, height, channels]
# convention used by this kernel.
#
# The blue-noise texture is expected to be a contiguous 2D array using
# the same [width, height] memory convention.
#
# Unlike error-diffusion dithering, this algorithm contains no dependencies
# between neighboring pixels and is therefore safe to execute fully in
# parallel on the GPU.
# ============================================================================

blue_noise_dithering_kernel = cp.RawKernel(
    r'''
    extern "C"

    /*
     * Apply blue-noise ordered dithering to an RGB image.
     *
     * Each CUDA thread processes exactly one pixel independently.
     */
    __global__ __forceinline__ void blue_noise_dithering_kernel(
        float * destination,
        const unsigned char * blue_noise,
        const int w,
        const int h,
        const int noise_w,
        const int noise_h
        )
    {
        // Calculate the image pixel coordinates.
        const int i = blockIdx.x * blockDim.x + threadIdx.x;  // X
        const int j = blockIdx.y * blockDim.y + threadIdx.y;  // Y

        // Ignore threads outside the image boundaries.
        if (i >= w || j >= h)
            return;

        // Calculate the RGB address of the current pixel.
        // PygameShader layout: [width][height][channels].
        const int index = i * w * 3 + j * 3;

        // Tile the blue-noise threshold map across the image.
        const int bx = i % noise_w;
        const int by = j % noise_h;

        // Calculate the blue-noise lookup address.
        const int noise_index = bx * noise_h + by;

        // Read the precomputed blue-noise threshold.
        const unsigned char noise_value = blue_noise[noise_index];

        // Convert the threshold to float for comparison with the image data.
        const float threshold = (float)noise_value;

        // Read the RGB channels.
        const float red   = destination[index];
        const float green = destination[index + 1];
        const float blue  = destination[index + 2];

        // Apply blue-noise thresholding independently to the red channel.
        destination[index] =
            red >= threshold ? 255.0f : 0.0f;

        // Apply blue-noise thresholding independently to the green channel.
        destination[index + 1] =
            green >= threshold ? 255.0f : 0.0f;

        // Apply blue-noise thresholding independently to the blue channel.
        destination[index + 2] =
            blue >= threshold ? 255.0f : 0.0f;
    }
    ''',
    'blue_noise_dithering_kernel'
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
cpdef object blue_noise_dithering_gpu(
    object surface_,
    tuple grid_,
    tuple block_,
    const unsigned char[:, :] blue_noise
):
    """
    Apply blue-noise ordered dithering to a Pygame surface using CUDA.

    The input surface pixels are transferred to GPU memory, processed by
    the blue-noise dithering kernel, and converted back into a Pygame RGB
    surface.

    Parameters
    ----------
    surface_ : pygame.Surface
        Source Pygame surface containing the RGB pixel data to process.

    grid_ : tuple
        CUDA grid dimensions as (grid_x, grid_y).

    block_ : tuple
        CUDA thread-block dimensions as (block_x, block_y).

    blue_noise : const unsigned char[:, :]
        Two-dimensional square blue-noise threshold map used by the CUDA
        kernel to determine the dithering threshold for each pixel.

    Returns
    -------
    pygame.Surface
        A new Pygame surface containing the blue-noise dithered RGB image.

    Raises
    ------
    ValueError
        If the CUDA parameters or Pygame pixel view cannot be created, or
        if the blue-noise map is not square.
    """

    cdef Py_ssize_t w, h

    # Validate the Pygame surface and CUDA execution parameters, and
    # retrieve the image dimensions.
    w, h = validate_cuda_parameters(
            surface_,
            block_,
            grid_
        )

    cdef unsigned char [:, :, :] cpu_array

    try:
        # Create a 3D memory view exposing the surface pixel data.
        cpu_array = pixels3d(surface_)

    except Exception as e:
        # Report failures while creating the pixel view and preserve
        # the original exception as the cause.
        raise ValueError(
            f"Cannot create a 3D pixel array from `surface_`: {e}"
        ) from e

    cdef unsigned int x, y

    # Get the width and height of the blue-noise map.
    x, y = blue_noise.shape[:2]

    # Validate that the blue-noise map is square so that the same
    # dimension can be used for both X and Y coordinate wrapping.
    if x != y:
        raise ValueError(
            f"Argument `blue_noise` must be a square 2-dimensional array, "
            f"got shape {blue_noise.shape}."
        )

    # Transfer the blue-noise map to GPU memory so that it can be
    # accessed directly by the CUDA kernel.
    blue_noise_cupy = cupy.asarray(
        blue_noise,
        copy=False
    )

    blue_noise_cupy = cupy.ascontiguousarray(
        blue_noise_cupy
    )

    cdef object gpu_array

    # Transfer the CPU pixel view to GPU memory without requesting
    # an unnecessary copy at this stage.
    gpu_array = cupy.asarray(cpu_array, copy=False)

    # Ensure that the GPU pixel array has a contiguous memory layout
    # required for efficient access by the CUDA kernel.
    gpu_array = cupy.ascontiguousarray(gpu_array)

    # Convert the 8-bit pixel values to float32 for processing by
    # the CUDA dithering kernel.
    gpu_array = (gpu_array).astype(cp.float32)

    # Execute the CUDA blue-noise dithering kernel.
    #
    # The grid and block dimensions use the same X/Y ordering as the
    # thread coordinates calculated inside the CUDA kernel.
    blue_noise_dithering_kernel(
        (grid_[0], grid_[1]),
        (block_[0], block_[1]),
        (
            gpu_array,
            blue_noise_cupy,
            w,
            h,
            x,
            y
        )
    )

    # Convert the processed pixel values back to 8-bit unsigned integers.
    gpu_array = (gpu_array).astype(cp.uint8)

    # Reorder the array dimensions to match the layout expected by
    # Pygame when constructing the RGB surface.
    gpu_array = gpu_array.transpose(1, 0, 2)

    # Convert the processed GPU pixel data into a new Pygame RGB surface.
    return frombuffer(
        gpu_array.tobytes(),
        (w, h),
        "RGB"
    )






# ============================================================================
# GPU Bayer Ordered Dithering Kernel
#
# Applies a 4x4 Bayer ordered-dithering pattern independently to the
# red, green, and blue channels of an RGB image stored in GPU memory.
#
# The kernel is fully parallel: each CUDA thread processes exactly one
# image pixel and does not depend on the result of any other thread.
#
# The Bayer threshold matrix is periodically tiled across the image using
# bitwise masking, avoiding the need for modulo operations.
#
# Parameters
# ----------
# destination : float*
#     Pointer to the RGB image stored in GPU memory.
#
# w : int
#     Image width in pixels.
#
# h : int
#     Image height in pixels.
#
# Notes
# -----
# The image is addressed using the PygameShader [width, height, channels]
# indexing convention used by this kernel.
#
# Each RGB channel is quantized independently to either 0 or 255 according
# to its corresponding Bayer threshold.
#
# The 4x4 Bayer matrix provides 16 ordered threshold levels distributed
# spatially across the image.
# ============================================================================

bayer_dithering_kernel = cp.RawKernel(
    r'''
    extern "C"

    /*
     * Apply 4x4 Bayer ordered dithering to an RGB image.
     *
     * Each CUDA thread processes one pixel independently.
     */
    __global__ __forceinline__ void bayer_dithering_kernel(
        float * destination,
        const int w,
        const int h
        )
    {
        // Calculate the pixel coordinates from the CUDA block and thread IDs.
        const int i = blockIdx.x * blockDim.x + threadIdx.x;  // X
        const int j = blockIdx.y * blockDim.y + threadIdx.y;  // Y

        // Ignore CUDA threads that fall outside the image dimensions.
        if (i >= w || j >= h)
            return;

        // Calculate the linear RGB address of the current pixel.
        // Layout used by PygameShader: [width][height][channels].
        const int index = i * w * 3 + j * 3;

        // 4x4 Bayer threshold matrix.
        //
        // The matrix is tiled repeatedly across the image:
        //
        //     0   8   2  10
        //    12   4  14   6
        //     3  11   1   9
        //    15   7  13   5
        //
        // Y corresponds to the matrix row.
        // X corresponds to the matrix column.
        const unsigned char bayer4[16] = {
             0,  8,  2, 10,
            12,  4, 14,  6,
             3, 11,  1,  9,
            15,  7, 13,  5
        };

        // Map the image coordinates to the corresponding 4x4 matrix position.
        // Bitwise AND is used because the matrix dimensions are powers of two.
        const int bx = i & 3;
        const int by = j & 3;

        // Retrieve the Bayer threshold for the current pixel.
        const unsigned char bayer = bayer4[by * 4 + bx];

        // Convert the Bayer matrix value to an 8-bit intensity threshold.
        // Adding 0.5 places the threshold at the center of each quantization
        // interval before scaling it to the 0-255 intensity range.
        const float threshold = ((float)bayer + 0.5f) * 16.0f;

        // Read the current RGB components.
        const float red   = destination[index];
        const float green = destination[index + 1];
        const float blue  = destination[index + 2];

        // Apply the Bayer threshold independently to the red channel.
        destination[index] =
            red >= threshold ? 255.0f : 0.0f;

        // Apply the Bayer threshold independently to the green channel.
        destination[index + 1] =
            green >= threshold ? 255.0f : 0.0f;

        // Apply the Bayer threshold independently to the blue channel.
        destination[index + 2] =
            blue >= threshold ? 255.0f : 0.0f;
    }
    ''',
    'bayer_dithering_kernel'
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
# ============================================================================
# GPU Bayer Ordered Dithering
#
# Apply Bayer ordered dithering to a Pygame surface using a CUDA kernel.
#
# The surface pixels are first exposed as a 3D CPU memory view, transferred
# to GPU memory as a contiguous CuPy array, and converted to float32 for
# CUDA processing. The Bayer dithering kernel then processes the image
# independently on the GPU.
#
# After processing, the GPU array is converted back to uint8, reordered
# to match the expected Pygame surface layout, and returned as a new
# RGB pygame.Surface object.
#
# Parameters
# ----------
# surface_ : pygame.Surface
#     Source Pygame surface containing the image to be dithered.
#
# grid_ : tuple
#     CUDA grid dimensions expressed as (x, y).
#
# block_ : tuple
#     CUDA thread-block dimensions expressed as (x, y).
#
# Returns
# -------
# pygame.Surface
#     A new RGB surface containing the Bayer-dithered image.
#
# Raises
# ------
# TypeError
#     Raised when the surface, grid, or block parameters are invalid.
#
# ValueError
#     Raised when the surface pixel data cannot be exposed as a 3D array.
# ============================================================================

cpdef object bayer_dithering_gpu(
    object surface_,
    tuple grid_,
    tuple block_
):
    """
    Apply 4x4 Bayer ordered dithering to a Pygame surface using CUDA.

    Parameters
    ----------
    surface_ : pygame.Surface
        Source Pygame surface containing the image to process.

    grid_ : tuple
        CUDA grid dimensions expressed as (x, y).

    block_ : tuple
        CUDA thread-block dimensions expressed as (x, y).

    Returns
    -------
    pygame.Surface
        A new RGB Pygame surface containing the dithered image.

    Raises
    ------
    TypeError
        Raised when the supplied surface, grid, or block parameters
        are invalid.

    ValueError
        Raised when the Pygame surface pixels cannot be referenced
        as a 3D array.

    Notes
    -----
    The source pixels are referenced through a Pygame 3D pixel view,
    transferred to GPU memory using CuPy, and converted to float32
    before execution of the Bayer CUDA kernel.

    The processed GPU array is converted back to uint8 and transposed
    before being converted into an RGB Pygame surface.
    """

    cdef Py_ssize_t w, h

    # Validate the Pygame surface and CUDA execution parameters, and
    # retrieve the image dimensions.
    w, h = validate_cuda_parameters(
            surface_,
            block_,
            grid_
        )

    cdef unsigned char [:, :, :] cpu_array

    try:
        # Create a 3D NumPy view of the surface pixel data.
        cpu_array = pixels3d(surface_)

    except Exception as e:
        # Report failures while attempting to expose the surface pixels
        # through a 3D memory view, while preserving the original exception.
        raise ValueError(
            f"Cannot create a 3D pixel array from `surface_`: {e}"
        ) from e

    cdef object gpu_array

    # Transfer the CPU pixel view to GPU memory without requesting
    # an unnecessary copy at this stage.
    gpu_array = cupy.asarray(cpu_array, copy=False)

    # Ensure that the GPU array uses a contiguous memory layout required
    # by the CUDA kernel.
    gpu_array = cupy.ascontiguousarray(gpu_array)

    # Convert the 8-bit pixel values to float32 for processing by
    # the CUDA dithering kernel.
    gpu_array = (gpu_array).astype(cp.float32)

    # Execute the CUDA Bayer dithering kernel.
    #
    # The grid and block dimensions are supplied in the same X/Y order
    # used when calculating the CUDA thread coordinates.
    bayer_dithering_kernel(
        (grid_[0], grid_[1]),    # Grid size
        (block_[0], block_[1]),  # Block size
        (
            gpu_array,
            w,
            h
        )  # Arguments passed to the kernel
    )

    # Convert the processed image back to 8-bit unsigned integer pixels.
    gpu_array = (gpu_array).astype(cp.uint8)

    # Reorder the dimensions to match the memory layout expected when
    # constructing the Pygame RGB surface.
    gpu_array = gpu_array.transpose(1, 0, 2)

    # Convert the processed CuPy array into a Pygame RGB surface.
    return frombuffer(
        gpu_array.tobytes(),
        (w, h),
        "RGB"
    )


# -------------------------------------------------------------------------------------------------------------------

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
cpdef inline object fisheye_gpu(
    object surface_,
    const float focal,
    const float focal_texture,
    tuple grid_,
    tuple block_
):
    """
    Apply a GPU-accelerated fisheye distortion to a Pygame surface.

    The surface pixel data is exposed through a 3-dimensional RGB view,
    transferred to GPU memory as a CuPy array, and made contiguous before
    being processed by the CUDA fisheye kernel.

    The CUDA kernel calculates the radial distance of each pixel from the
    image center, applies the fisheye transformation controlled by `focal`
    and `focal_texture`, and samples the corresponding RGB pixel from the
    source image.

    Parameters
    ----------
    surface_ : pygame.Surface
        Input Pygame surface. Both 24-bit and 32-bit surfaces are supported.
        The RGB channels are accessed through a 3-dimensional pixel view.

    focal : float
        Controls the strength of the radial fisheye distortion. Increasing
        this value increases the radial displacement applied by the
        transformation.

        Positive values are recommended. The useful range depends on
        `focal_texture` and the desired amount of distortion.

    focal_texture : float
        Scales the radial position produced by the fisheye transformation.
        Increasing this value causes the transformed coordinates to reach
        the normalized texture boundary more quickly.

        Positive values are recommended. The useful range depends on
        `focal` and the desired amount of image coverage.

    grid_ : tuple
        CUDA grid dimensions used to distribute the image-processing
        workload across the GPU.

    block_ : tuple
        CUDA block dimensions specifying the number of CUDA threads
        assigned to each CUDA block. The total number of threads must
        comply with the maximum supported by the GPU.

    Returns
    -------
    pygame.Surface
        A new 24-bit RGB Pygame surface containing the fisheye-transformed
        image.

    Raises
    ------
    TypeError
        If `surface_` is not a valid `pygame.Surface` instance.

    ValueError
        If the surface does not use 3 or 4 bytes per pixel, or if its
        pixel data cannot be accessed as a 3-dimensional array.

    Notes
    -----
    The input surface itself is not modified directly.

    `get_view('3')` exposes the surface pixels through a 3-dimensional
    memoryview. The resulting data is converted to a CuPy array and made
    contiguous before being passed to the CUDA kernel.

    The `grid_` and `block_` parameters determine the CUDA kernel launch
    configuration and should be selected according to the image dimensions
    and GPU capabilities.
    """

    validate_cuda_parameters(
        surface_,
        block_,
        grid_
    )

    cdef unsigned char[:, :, :] rgb_array

    try:
        # Obtain a 3-dimensional view of the surface RGB pixel data.
        # This exposes the existing pixel buffer without explicitly
        # creating a separate host-side copy.
        rgb_array = surface_.get_view('3')

    except Exception as e:
        # Convert any failure to obtain the 3D pixel view into a
        # descriptive ValueError.
        raise ValueError(
            "\nCannot reference `surface_` pixels into a 3D array.\n%s"
            % e
        )

    # Create a CuPy array from the surface pixel view.
    # No explicit copy is requested at this stage.
    gpu_array = cupy.asarray(
        rgb_array,
        copy=False
    )

    # Ensure that the GPU array uses contiguous memory before it is
    # passed to the CUDA kernel.
    gpu_array = cp.ascontiguousarray(gpu_array)

    # Execute the fisheye transformation on the GPU.
    # The CUDA launch configuration and distortion parameters are
    # forwarded to the lower-level CuPy implementation.
    return fisheye_cupy(
        gpu_array,
        focal,
        focal_texture,
        grid_,
        block_
    )


# ============================================================================
# FISHEYE CUDA KERNEL
# ============================================================================
#
# Applies a radial fisheye distortion to an RGB image directly on the GPU.
#
# The kernel:
#   1. Converts each pixel position to normalized coordinates centered
#      around the image origin.
#   2. Computes the normalized radial distance from the image center.
#   3. Applies the fisheye radial transformation controlled by `focal`
#      and `focal_texture`.
#   4. Converts the transformed coordinates back to image coordinates.
#   5. Copies the corresponding RGB pixel from the source image.
#
# The image uses the project's (width, height, channels) memory layout.
# Consequently, the linear pixel index is calculated as:
#
#     index = y * height + x
#
# and the RGB byte index as:
#
#     index * 3
#
# `memcpy()` is used to copy the three RGB bytes of a pixel, while
# `memset()` clears pixels outside the valid fisheye unit circle.
#
# ============================================================================
fisheye_kernel = cp.RawKernel(
    r'''
    extern "C" __global__ __forceinline__

    void fisheye_kernel(
        unsigned char *destination,
        const unsigned char *source,
        const int w,
        const int h,
        const double focal,
        const double focal_texture)
    {
        // Calculate the CUDA thread coordinates.
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        const int j = blockIdx.y * blockDim.y + threadIdx.y;

        // Calculate the linear pixel index using the project's
        // (width, height) memory layout.
        const int index = j * h + i;
        const int t_max = w * h;

        // Half-width and half-height used to convert between
        // normalized coordinates and pixel coordinates.
        const float w2 = w * 0.5f;
        const float h2 = h * 0.5f;

        // Ensure that the current thread corresponds to a valid pixel.
        if (index > 0 && index < t_max)
        {
            // Convert the pixel position to normalized coordinates
            // centered around the image origin.
            const float nx = j * (2.0f / (float)w) - 1.0f;
            const float ny = i * (2.0f / (float)h) - 1.0f;

            // Calculate the squared radial distance from the image center.
            const float r2 = nx * nx + ny * ny;

            // The fisheye equation contains sqrt(1 - r2), therefore
            // only pixels inside the normalized unit circle are valid.
            if (r2 <= 1.0f)
            {
                // Calculate the radial distance from the image center.
                const float r = __fsqrt_rn(r2);

                // Apply the fisheye radial transformation.
                const float nr = (
                    r * (float)focal
                    + 1.0f
                    - __fsqrt_rn(1.0f - r2)
                ) * (float)focal_texture;

                // Process the pixel only when the transformed radial
                // coordinate remains inside the normalized image.
                if (nr <= 1.0f)
                {
                    int x2;
                    int y2;

                    // Avoid division by zero at the image center.
                    if (r > 0.0f)
                    {
                        // Convert the transformed radial distance into
                        // a scaling factor for the normalized coordinates.
                        const float scale = nr / r;

                        // Convert the transformed normalized coordinates
                        // back to pixel coordinates.
                        x2 = (int)(
                            nx * scale * w2
                            + w2
                        );

                        y2 = (int)(
                            ny * scale * h2
                            + h2
                        );
                    }
                    else
                    {
                        // The center of the image maps to itself.
                        x2 = (int)w2;
                        y2 = (int)h2;
                    }

                    // Calculate the RGB byte index of the destination pixel.
                    const int index1 = index * 3;

                    // Calculate the RGB byte index of the transformed
                    // source pixel using the project's memory layout.
                    const int index2 = x2 * h * 3 + y2 * 3;

                    // Copy the three RGB bytes in a single operation.
                    memcpy(
                        &destination[index1],
                        &source[index2],
                        3
                    );

                    /*
                    Equivalent per-channel copy:

                    destination[index1]     = source[index2];
                    destination[index1 + 1] = source[index2 + 1];
                    destination[index1 + 2] = source[index2 + 2];
                    */
                }
            }
            else
            {
                // Pixels outside the normalized fisheye circle are
                // cleared to black.
                memset(
                    &destination[index * 3],
                    0,
                    3
                );
            }
        }
    }
    ''',
    'fisheye_kernel'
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
cdef inline object fisheye_cupy(
    object gpu_array,           # cupy.ndarray; input RGB image stored on the GPU
    const float focal,          # Focal parameter controlling radial distortion strength
    const float focal_texture,  # Texture scaling factor applied to the radial displacement
    tuple grid_,                # CUDA grid dimensions
    tuple block_                # CUDA block dimensions
):
    """
    Apply a fisheye lens distortion to a GPU image using a CUDA kernel.

    The input image is processed directly on the GPU using the
    :class:`cupy.RawKernel` ``fisheye_kernel``. Each CUDA thread processes
    one pixel and calculates a normalized radial displacement from the
    image center. The resulting coordinates are used to sample the source
    image and produce the fisheye-distorted image.

    Parameters
    ----------
    gpu_array : cupy.ndarray
        Input RGB image stored on the GPU. The expected layout is
        ``(width, height, 3)``.

    focal : float
        Controls the strength of the radial fisheye distortion. Increasing
        this value increases the radial displacement applied to the image.

    focal_texture : float
        Scales the resulting radial coordinate used for texture sampling.
        Increasing this value increases the amount of radial displacement
        and can cause more pixels to fall outside the valid sampling area.

    grid_ : tuple
        CUDA grid dimensions used when launching the fisheye kernel.

    block_ : tuple
        CUDA block dimensions used when launching the fisheye kernel.
        The total number of threads in a CUDA block must not exceed the
        hardware limit.

    Returns
    -------
    pygame.Surface
        A new 24-bit RGB pygame surface containing the fisheye-distorted
        image.

    Raises
    ------
    ValueError
        If the input GPU array does not have a valid image shape or if
        the operation fails during processing.

    Notes
    -----
    The source GPU array is preserved because the destination array is
    created as a copy before launching the CUDA kernel.

    The CUDA kernel operates on the image using the project's
    ``(width, height, channels)`` memory layout. The processed array is
    transposed before being converted back to a pygame surface.

    The conversion to ``tobytes()`` transfers the processed image from
    GPU memory to host memory before creating the pygame surface.
    """

    cdef:
        Py_ssize_t w, h

    # Extract the width and height from the GPU image array.
    w, h = (<object>gpu_array).shape[:2]

    destination = cp.ascontiguousarray(
        cp.empty_like(gpu_array)
    )


    # Launch the CUDA fisheye kernel.
    # Each CUDA thread processes a pixel and calculates its corresponding
    # source position according to the fisheye transformation.
    fisheye_kernel(
        grid_,
        block_,
        (
            destination,
            gpu_array,
            w,
            h,
            focal,
            focal_texture
        )
    )

    # Convert the CUDA kernel output from the internal
    # (width, height, channels) layout to (height, width, channels),
    # which is required by the pygame surface conversion.
    destination = destination.transpose(1, 0, 2)

    # Transfer the processed image to host memory and create
    # a new 24-bit RGB pygame surface.
    return frombuffer(
        destination.tobytes(),
        (w, h),
        "RGB"
    )




# ---------------------------------------------------------------------------------------------------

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
cpdef inline object swirl_gpu(
    object surface_,                  # pygame.Surface; input image
    const float rad,                   # Float; rotation angle in radians
    tuple grid_,                       # Tuple; CUDA grid size (grid_y, grid_x)
    tuple block_,                      # Tuple; CUDA block size (block_y, block_x)
    const unsigned int centre_x,       # Integer; x-coordinate of the swirl center
    const unsigned int centre_y        # Integer; y-coordinate of the swirl center
):
    """
    Apply a GPU-accelerated swirl distortion effect to a pygame.Surface.

    The input pygame.Surface is exposed as a 3-dimensional pixel array and
    transferred to GPU memory as a contiguous CuPy array. The swirl
    transformation is then performed by ``swirl_cupy()``, which applies a
    radial rotation around the specified center coordinates.

    The amount of distortion is controlled by ``rad``. Pixels farther from
    the specified center are rotated according to the swirl transformation,
    producing a circular twisting effect around that point.

    Parameters
    ----------
    surface_ : pygame.Surface
        Input pygame surface containing the image to process. Only surfaces
        using 3 or 4 bytes per pixel are supported.

    rad : float
        Swirl rotation angle in radians. Controls the intensity of the
        distortion applied around the swirl center.

    grid_ : tuple
        CUDA grid dimensions passed to the GPU kernel. The expected
        configuration is ``(grid_y, grid_x)``.

    block_ : tuple
        CUDA thread-block dimensions passed to the GPU kernel. The expected
        configuration is ``(block_y, block_x)``. The total number of threads
        in a CUDA block must comply with the device limits.

    centre_x : unsigned int
        X-coordinate of the swirl center in the image.

    centre_y : unsigned int
        Y-coordinate of the swirl center in the image.

    Returns
    -------
    object
        A pygame-compatible image result returned by ``swirl_cupy()`` after
        the swirl transformation has been applied.

    Raises
    ------
    TypeError
        If ``surface_`` is not a ``pygame.Surface`` instance.

    ValueError
        If the surface does not use 3 or 4 bytes per pixel, or if its pixel
        data cannot be referenced as a 3-dimensional array.

    Notes
    -----
    The surface pixel data is first exposed through ``get_view('3')`` and
    converted to a CuPy array. ``cupy.ascontiguousarray()`` ensures that the
    resulting GPU array has contiguous memory before it is passed to
    ``swirl_cupy()``.

    The actual swirl transformation is performed on the GPU by
    ``swirl_cupy()``.
    """

    validate_cuda_parameters(
        surface_,
        block_,
        grid_
    )


    cdef unsigned char [:, :, :] cpu_array

    try:

        # Obtain a direct reference to the surface pixel data as a
        # three-dimensional memoryview.
        cpu_array = surface_.get_view('3')

    except Exception as e:
        raise ValueError(
            "\nCannot reference `surface_` "
            "pixels into a 3D array.\n %s " % e
        )

    # Convert the CPU pixel array to a CuPy array on the GPU.
    cupy_array = cupy.asarray(cpu_array)

    # Apply the swirl transformation using the GPU implementation.
    return swirl_cupy(
        cupy_array,
        rad,
        grid_,
        block_,
        centre_x,
        centre_y
    )



"""
CUDA kernel for applying a radial swirl distortion to a 24-bit RGB image.

The kernel transforms each destination pixel by rotating its position around
a specified swirl center. The rotation angle increases with the squared
distance from the center, producing a progressively stronger distortion
toward the outside of the image.

The source and destination images are represented as three-channel unsigned
byte arrays. The kernel uses the current non-contiguous memory layout where
the pixel indices are calculated using ``h`` as the stride between the first
and second dimensions.

The sine and cosine of the rotation angle are calculated simultaneously
using CUDA's ``sincosf()`` function to reduce the cost of evaluating the two
trigonometric functions independently.

Parameters
----------
destination : unsigned char *
    Pointer to the destination RGB image buffer.

source : const unsigned char *
    Pointer to the source RGB image buffer.

rad : double
    Swirl intensity used to calculate the rotation angle. Larger values
    produce a stronger swirl distortion.

w : int
    Width of the image in pixels.

h : int
    Height of the image in pixels.

x : double
    Horizontal position of the swirl center expressed as a normalized
    coordinate relative to the image width.

y : double
    Vertical position of the swirl center expressed as a normalized
    coordinate relative to the image height.

Notes
-----
The kernel uses squared radial distance rather than Euclidean distance.
Consequently, the rotation angle increases quadratically with the distance
from the swirl center.

The kernel processes three RGB channels per pixel and does not modify an
alpha channel.
"""

swirl_kernel = cp.RawKernel(
    r'''

    extern "C" __global__ __forceinline__

    void swirl_kernel(
        unsigned char * destination,
        const unsigned char * source,
        const double rad_double,
        const int w,
        const int h,
        const double x_double,
        const double y_double
        )
    {
        
        const float rad = (float)rad_double;
        const float x = (float)x_double;
        const float y = (float)y_double;
         
        // Calculate the X and Y coordinates handled by this CUDA thread.
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        const int j = blockIdx.y * blockDim.y + threadIdx.y;

        // Calculate the 2D pixel index using the current memory layout.
        const int index = j * h + i;

        // Calculate the corresponding 3-channel RGB destination index.
        const int index1 = j * h * 3 + i * 3;

        // Calculate the total number of pixels in the image.
        const int t_max = w * h;

        // Ignore threads outside the valid pixel range.
        if (index < t_max)
        {
            // Convert the normalized swirl-center coordinates into
            // pixel coordinates.
            const float columns = (float)x * (float)w;
            const float rows = (float)y * (float)h;

            // Calculate the maximum squared distance used to normalize
            // the radial swirl intensity.
            const float r_max = columns * columns +
                                rows * rows;

            // Calculate the horizontal and vertical displacement of
            // the current pixel relative to the swirl center.
            const float di = (float)j - columns;
            const float dj = (float)i - rows;

            // Calculate the squared radial distance from the swirl center.
            const float r = di * di + dj * dj;

            // Calculate the rotation angle. Using squared distance causes
            // the rotation to increase quadratically with the radius.
            const float an = (float)rad * r / r_max;

            // Calculate the sine and cosine of the rotation angle
            // simultaneously for improved trigonometric efficiency.
            float c1;
            float c2;

            sincosf(an, &c2, &c1);

            // Rotate the current pixel coordinates around the swirl center.
            const int diffx = (int)(
                di * c1 -
                dj * c2 +
                columns
            );

            const int diffy = (int)(
                di * c2 +
                dj * c1 +
                rows
            );

            // Verify that the transformed source coordinate is inside
            // the image boundaries.
            if (
                diffx >= 0 &&
                diffx < w &&
                diffy >= 0 &&
                diffy < h
            )
            {
                // Calculate the RGB source index using the current
                // memory layout.
                const int index2 =
                    diffx * h * 3 +
                    diffy * 3;

                // Copy the red channel.
                destination[index1 + 0] = source[index2 + 0];

                // Copy the green channel.
                destination[index1 + 1] = source[index2 + 1];

                // Copy the blue channel.
                destination[index1 + 2] = source[index2 + 2];
            }
        }
    }
    ''',
    'swirl_kernel'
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
cdef inline object swirl_cupy(
    object gpu_array,                  # CuPy ndarray; input image in GPU memory
    const float rad,                   # Float; swirl intensity
    tuple grid_,                       # CUDA grid dimensions
    tuple block_,                      # CUDA block dimensions
    const unsigned int centre_x,       # Integer; X-coordinate of swirl center
    const unsigned int centre_y        # Integer; Y-coordinate of swirl center
):
    """
    Apply a GPU-accelerated swirl distortion to an RGB image.

    The function allocates a destination image on the GPU, launches the
    ``swirl_kernel`` CUDA kernel, and converts the processed GPU data back
    into a pygame-compatible RGB surface.

    The swirl center is specified in pixel coordinates by ``centre_x`` and
    ``centre_y``. These coordinates are normalized by the input dimensions
    before being passed to the CUDA kernel. The kernel then converts the
    normalized coordinates back to pixel coordinates when calculating the
    swirl transformation.

    Parameters
    ----------
    gpu_array : cupy.ndarray
        Input RGB image stored in GPU memory. The expected array shape is
        ``(width, height, 3)`` and the expected data type is ``uint8``.

    rad : float
        Swirl intensity expressed as a rotation factor. Larger values
        produce a stronger radial distortion.

    grid_ : tuple
        CUDA grid dimensions used when launching ``swirl_kernel``.

    block_ : tuple
        CUDA thread-block dimensions used when launching ``swirl_kernel``.

    centre_x : unsigned int
        X-coordinate of the swirl center in pixels.

    centre_y : unsigned int
        Y-coordinate of the swirl center in pixels.

    Returns
    -------
    object
        A pygame-compatible RGB image containing the processed result.

    Raises
    ------
    ValueError
        If the input image width or height is zero.

    Notes
    -----
    The destination array is initially allocated with shape
    ``(width, height, 3)`` to match the indexing convention used by the
    CUDA kernel.

    After kernel execution, the destination array is transposed from
    ``(width, height, 3)`` to ``(height, width, 3)`` before its raw RGB
    data is converted into a pygame-compatible image.

    The actual pixel transformation is performed entirely on the GPU by
    ``swirl_kernel``.
    """

    cdef:
        Py_ssize_t w, h  # Input image dimensions

    # Extract the first two dimensions from the input GPU array.
    # The current PygameShader convention treats these as width and height.
    w, h = (<object>gpu_array).shape[:2]

    # Prevent invalid CUDA operations and invalid image creation when
    # either image dimension is zero.
    if w == 0 or h == 0:
        raise ValueError(
            "Surface `w` or `h` cannot be zero!"
        )

    # Allocate an empty RGB destination image directly in GPU memory.
    # The array uses the same (width, height, channels) layout expected
    # by the CUDA kernel.
    destination = cupy.zeros(
        (w, h, 3),
        dtype=cupy.uint8
    )

    # Launch the CUDA swirl kernel.
    #
    # The swirl center is converted from pixel coordinates to normalized
    # coordinates before being passed to the kernel.
    swirl_kernel(
        grid_,
        block_,
        (
            destination,
            gpu_array,
            rad,
            w,
            h,
            <float>centre_x / <float>w,
            <float>centre_y / <float>h
        )
    )

    # Transpose the processed image so that the memory layout matches
    # the expected (height, width, channels) representation used when
    # constructing the final RGB image.
    destination = destination.transpose(1, 0, 2)

    # Convert the GPU image to raw RGB bytes and create a pygame-compatible
    # image using the original width and height.
    return frombuffer(
        destination.tobytes(),
        (w, h),
        "RGB"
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
cpdef inline object wave_gpu(
    object surface_,
    const float rad_,
    const int size_,
    tuple grid_,
    tuple block_
):
    """
    APPLY A GPU-ACCELERATED WAVE DISTORTION TO A PYGAME SURFACE.

    This function applies a continuously variable wave distortion to a
    pygame.Surface using GPU acceleration through CuPy.

    The input surface pixels are exposed as a 3-dimensional memory view,
    transferred to GPU memory as a CuPy array, and then processed by
    `wave_cupy()`. The resulting pygame.Surface contains the distorted image.

    The wave phase is controlled by `rad_`. Changing this value between
    successive calls produces an animated wave effect.

    The final image can optionally be enlarged slightly to hide the texture
    wrap-around visible along the left and bottom borders when the wave
    displacement samples pixels outside the original image boundaries.

    :param surface_:
        pygame.Surface containing the source image. Only 24-bit and 32-bit
        surfaces are supported.

    :param rad_:
        Float value representing the wave phase or angle in radians.
        Incrementing this value over time produces an animated wave effect.

    :param size_:
        Integer controlling the wave displacement size. For a realistic wave
        effect, values below 15 are recommended.

    :param grid_:
        Tuple containing the CUDA grid dimensions, typically expressed as
        (grid_y, grid_x). The grid configuration must be compatible with the
        dimensions of the processed image and the CUDA block configuration.

    :param block_:
        Tuple containing the CUDA block dimensions, typically expressed as
        (block_y, block_x). The product of block_y and block_x must not exceed
        the maximum number of threads supported by the CUDA device.
        For example, (32, 32) uses 1024 threads per block.

    :return:
        A pygame.Surface containing the GPU-generated wave distortion.
    """

    validate_cuda_parameters(
        surface_,
        block_,
        grid_
    )

    cdef unsigned char[:, :, :] cpu_array

    # Create a 3-dimensional memory view of the surface pixels.
    # The resulting array exposes the image data as:
    #     height x width x channels
    try:
        cpu_array = surface_.get_view('3')

    except Exception as e:
        raise ValueError(
            "\nCannot reference `surface_` "
            "pixels into a 3d array.\n %s " % e
        )

    cdef object cupy_array

    # Transfer the CPU pixel array to GPU memory as a CuPy ndarray.
    cupy_array = cupy.asarray(cpu_array)

    # Apply the wave distortion on the GPU and return the resulting surface.
    return wave_cupy(
        cupy_array,
        rad_,
        size_,
        grid_,
        block_
    )




wave_kernel = cp.RawKernel(
    '''
    /*
    PYGAMESHADER GPU WAVE KERNEL

    Apply a sinusoidal wave distortion to a 24-bit RGB image directly on
    the GPU.

    Each CUDA thread processes one pixel. The thread coordinates are used
    to calculate independent horizontal and vertical sinusoidal offsets.
    The displaced coordinates are then converted into source-image indices
    and the corresponding RGB pixel is copied to the destination image.

    The wave phase is controlled by `rad`, while `size` controls the
    displacement/frequency of the wave.

    The source and destination images use the PygameShader image layout:

        [width, height, RGB]

    with three bytes per pixel.

    The modulo operation applied to the source index provides texture
    wrapping when the calculated wave coordinates extend beyond the
    original image boundaries.

    CUDA optimizations used by this kernel:

        - One CUDA thread processes one image pixel.
        - `__sinf()` is used for fast single-precision sine calculations.
        - RGB data is copied using a 3-byte `memcpy`.
        - Source data is declared `const` because it is read-only.
    */

    extern "C" __global__ __forceinline__
    void wave_kernel(
        unsigned char *destination,
        const unsigned char *source,
        const double rad_double,
        const int size,
        const int w,
        const int h
    )
    {
        /*
        Calculate the pixel coordinates handled by this CUDA thread.

        The X dimension addresses the first image dimension and the Y
        dimension addresses the second image dimension according to the
        PygameShader [width, height, channels] layout.
        */
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        const int j = blockIdx.y * blockDim.y + threadIdx.y;

        /*
        Convert the phase value to single precision because the wave
        calculation uses the single-precision __sinf() intrinsic.
        */
        const float rad = (float)rad_double;

        /*
        Ignore CUDA threads that fall outside the image dimensions.
        */
        if (i < h && j < w)
        {
            /*
            Calculate the spatial frequency of the wave.

            The value is based on the square of the requested wave size.
            */
            const float factor = 1.0f / (size * size);

            /*
            Calculate the displaced source coordinates.

            Each coordinate receives a sinusoidal displacement based on
            its position. __sinf() provides a fast single-precision sine
            calculation suitable for this visual image effect.
            */
            const int x_pos =
                i + size +
                (int)(__sinf(rad + i * factor) * size);

            const int y_pos =
                j + size +
                (int)(__sinf(rad + j * factor) * size);

            /*
            Calculate the destination pixel offset.

            Each RGB pixel contains three consecutive bytes.
            */
            const int index1 = j * h * 3 + i * 3;

            /*
            Calculate the source pixel offset.

            The modulo operation wraps the calculated source position
            around the image buffer when the wave displacement moves
            outside the original image boundaries.
            */
            const int index2 =
                (y_pos * h * 3 + x_pos * 3) % (w * h * 3);

            /*
            Copy the three RGB bytes from the displaced source pixel
            to the destination pixel.
            */
            memcpy(
                &destination[index1],
                &source[index2],
                3
            );

            /*
            Equivalent explicit RGB copy:

            destination[index1 + 0] = source[index2 + 0];
            destination[index1 + 1] = source[index2 + 1];
            destination[index1 + 2] = source[index2 + 2];
            */
        }
    }
    ''',
    'wave_kernel'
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
cdef inline object wave_cupy(
    object gpu_array,      # CuPy ndarray; input image stored in GPU memory
    const float rad_,      # Float; wave phase or intensity in radians
    const int size_,       # Integer; wave frequency or displacement interval
    tuple grid_,           # CUDA grid dimensions (grid_y, grid_x)
    tuple block_           # CUDA block dimensions (block_y, block_x)
):
    """
    APPLY A WAVE DISTORTION EFFECT TO A GPU-RESIDENT IMAGE.

    This function applies a sinusoidal wave distortion to an image using
    GPU acceleration. The image is processed by the custom CUDA kernel
    `wave_kernel`, which performs the pixel displacement directly in GPU
    memory.

    The wave effect modifies the image coordinates according to a
    sinusoidal transformation. The phase or intensity of the effect is
    controlled by `rad_`, while `size_` controls the spatial frequency
    or displacement interval of the wave.

    The processed image is copied back from GPU memory and converted into
    a pygame.Surface-compatible RGB image.

    Parameters:
        gpu_array (cupy.ndarray):
            Input image stored in GPU memory. The expected array shape is
            (width, height, 3), with an unsigned 8-bit integer data type.

        rad_ (float):
            Wave phase or intensity expressed in radians. Changing this
            value between successive calls can produce an animated wave
            effect.

        size_ (int):
            Controls the spatial frequency or displacement interval of the
            wave effect. Smaller values produce more closely spaced waves.

        grid_ (tuple):
            CUDA grid dimensions expressed as (grid_y, grid_x). These
            dimensions determine how the CUDA blocks are distributed
            across the image.

        block_ (tuple):
            CUDA block dimensions expressed as (block_y, block_x). These
            dimensions determine the number of threads assigned to each
            CUDA block.

    Returns:
        pygame.Surface:
            A new RGB pygame.Surface containing the wave-distorted image.

    Raises:
        ValueError:
            If the input image has a zero width or height.

    Notes:
        - The image is processed entirely on the GPU until the final
          conversion back to a pygame.Surface.
        - The CUDA kernel writes the processed pixels into `destination`.
        - The output array is transposed before conversion to account for
          the expected pygame.Surface pixel layout.
        - The output image uses three 8-bit channels (RGB).
        - The CUDA grid and block dimensions should be compatible with
          the image dimensions and the target GPU.
        - The returned image may exhibit texture wrap-around at the
          image borders, depending on the displacement performed by
          the CUDA kernel.
    """

    cdef:
        Py_ssize_t w, h  # Image width and height

    # Extract the first two dimensions of the input GPU array.
    # The expected input layout is (width, height, channels).
    w, h = (<object>gpu_array).shape[:2]

    # Validate that the input image has non-zero dimensions.
    if w == 0 or h == 0:
        raise ValueError(
            f"Input image dimensions must be greater than zero, "
            f"got width={w}, height={h}."
        )

    cdef object destination

    # Allocate an empty RGB image in GPU memory.
    #
    # The destination has the same spatial dimensions as the input
    # and contains three unsigned 8-bit color channels.
    #
    # C-order storage is used for contiguous memory allocation.
    destination = cupy.empty(
        (w, h, 3),
        dtype=cupy.uint8,
        order='C'
    )

    # Launch the CUDA kernel to apply the wave distortion.
    #
    # The kernel receives the destination and source GPU arrays,
    # the wave parameters, and the image dimensions.
    wave_kernel(
        grid_,
        block_,
        (
            destination,
            gpu_array,
            rad_,
            size_,
            w,
            h
        )
    )

    # Transpose the processed image to match the pixel layout expected
    # by pygame.image.frombuffer().
    #
    # The channel axis remains unchanged.
    destination = destination.transpose(1, 0, 2)

    # Convert the GPU image into a contiguous byte representation and
    # create a new RGB pygame.Surface from the resulting pixel data.
    #
    # The conversion transfers the processed image from GPU memory
    # back to CPU memory.
    return frombuffer(
        destination.tobytes(),
        (w, h),
        "RGB"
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
cpdef inline object chromatic_gpu(
    object surface_,
    unsigned int delta_x,
    unsigned int delta_y,
    tuple grid_,
    tuple block_,
    float zoom = 0.999,
    float fx = 0.05
):
    """
    Applies a CUDA-accelerated chromatic displacement effect to a Pygame surface.

    The effect creates color separation by applying horizontal and vertical
    displacement to the RGB channels. The displacement strength is controlled
    by `delta_x`, `delta_y`, and `fx`, while `zoom` controls the scale of the
    processed image.

    The input surface is exposed as a 3D pixel array and converted to a CuPy
    array stored in GPU memory. The actual chromatic transformation is then
    performed by the CUDA processing function `chromatic_cupy()`.

    Both 24-bit and 32-bit Pygame surfaces are accepted. The resulting image
    is returned in the RGB format produced by the GPU processing pipeline.

    :param surface_:
        pygame.Surface; Input surface to be processed.
        Must use 3 or 4 bytes per pixel.

    :param delta_x:
        unsigned int; Horizontal displacement applied to the chromatic effect.
        The value is normalized to the image width before GPU processing.

    :param delta_y:
        unsigned int; Vertical displacement applied to the chromatic effect.
        The value is normalized to the image height before GPU processing.

    :param grid_:
        tuple (int, int); CUDA grid dimensions.
        Defines the number of thread blocks used for parallel processing.

    :param block_:
        tuple (int, int); CUDA block dimensions.
        Defines the number of CUDA threads contained in each block.
        The product `block_x * block_y` must not exceed the CUDA device
        limit for threads per block.

    :param zoom:
        float; Zoom factor controlling the scale of the processed image.
        Must be greater than `0.0` and less than or equal to `1.0`.
        The default value is `0.999`.

    :param fx:
        float; Chromatic displacement intensity.
        Controls the strength of the RGB channel separation.
        Must be within the range `[0.0, 0.2]`.
        The default value is `0.05`.

    :return:
        pygame.Surface; A 24-bit RGB surface containing the processed image.

    :raises TypeError:
        If `surface_` is not a `pygame.Surface`.

    :raises ValueError:
        If the surface does not use 3 or 4 bytes per pixel.

    :raises ValueError:
        If the surface width or height is zero.

    :raises ValueError:
        If `delta_x` or `delta_y` is negative.

    :raises ValueError:
        If `zoom` is outside the range `(0.0, 1.0]`.

    :raises ValueError:
        If `fx` is outside the range `[0.0, 0.2]`.

    :raises ValueError:
        If the surface pixel data cannot be exposed as a 3D array.
    """

    # Retrieve the width and height of the input surface.
    cdef Py_ssize_t w, h

    w, h = validate_cuda_parameters(
        surface_,
        block_,
        grid_
    )

    # Validate the displacement values before normalizing them
    # against the corresponding image dimensions.
    if delta_x < 0 or delta_y < 0:
        raise ValueError("Arguments `delta_x` and `delta_y` must be >= 0")

    # Wrap the displacement values to the image dimensions.
    # This keeps the displacement coordinates within the valid image range.
    delta_x %= w
    delta_y %= h

    # Validate the zoom factor used by the GPU transformation.
    if zoom <= 0.0 or zoom > 1.0:
        raise ValueError("Argument `zoom` must be in the range ]0.0, 1.0]")

    # Validate the chromatic effect intensity.
    if not (0.0 <= fx <= 0.2):
        raise ValueError("Argument `fx` must be in range [0.0, 0.2]")

    # Declare a 3D typed memoryview used to reference the Pygame
    # surface pixel data directly.
    cdef unsigned char [:, :, :] cpu_array

    try:
        # Expose the surface pixels as a three-dimensional RGB array.
        # The resulting view is used as the source for the GPU transfer.
        cpu_array = surface_.get_view('3')

    except Exception as e:
        # Convert failures when obtaining the pixel view into a
        # descriptive ValueError.
        raise ValueError("\nCannot reference source pixels into a 3D array.\n %s " % e)

    # Convert the surface pixel data into a CuPy array for GPU processing.
    gpu_array = cupy.asarray(cpu_array)

    # Execute the CUDA-accelerated chromatic displacement effect.
    # The normalized displacement values, zoom factor, and chromatic
    # intensity are passed to the GPU processing function.
    return chromatic_cupy(
        gpu_array,
        grid_,
        block_,
        delta_x,
        delta_y,
        zoom,
        fx
    )


"""
PygameShader CUDA CHROMATIC KERNEL
==================================

This CUDA kernel applies a chromatic displacement effect to an RGB image.

Each CUDA thread processes one output pixel. The red, green, and blue channels
are sampled from different positions in the source image. The amount of
displacement is controlled by ``fx``, while ``zoom`` controls the overall
radial scaling of the sampled coordinates.

The displacement is calculated relative to the supplied ``delta_x`` and
``delta_y`` coordinates. Each color channel uses a different scaling factor:

    Red   = zoom - fx
    Green = zoom - 2 * fx
    Blue  = zoom - 3 * fx

This produces a chromatic aberration effect in which the individual RGB
channels are spatially separated.

The kernel is optimized by avoiding the trigonometric and square-root
operations used by a conventional polar-coordinate implementation.
Originally, the transformation could be expressed using:

    cos(theta) * distance = nx
    sin(theta) * distance = ny

Consequently, ``atan2f()``, ``cosf()``, ``sinf()``, and ``sqrtf()`` are not
required. The transformed coordinates can be calculated directly by scaling
``nx`` and ``ny``.

The kernel uses one CUDA thread per image pixel and writes the three output
channels directly into the destination buffer.

Parameters
----------
destination:
    Pointer to the output RGB image stored as unsigned 8-bit values.

source:
    Pointer to the input RGB image stored as unsigned 8-bit values.

w:
    Image width used by the coordinate transformation.

h:
    Image height used by the coordinate transformation.

delta_x:
    Horizontal displacement reference position.

delta_y:
    Vertical displacement reference position.

zoom:
    Overall radial scaling factor.

fx:
    Chromatic displacement intensity.

Notes
-----
The image indexing follows the PygameShader GPU image representation used by
this kernel. The indexing is intentionally kept in the ``(w, h, 3)`` layout
expected by the surrounding PygameShader GPU pipeline.
"""

chromatic_kernel = cp.RawKernel(

    '''

    extern "C"

    __global__ __forceinline__ void chromatic_kernel(
        unsigned char * destination,
        const unsigned char * source,
        const int w,
        const int h,
        const int delta_x,
        const int delta_y,
        const double zoom,
        const double fx
        )
    {
        // Calculate the horizontal and vertical coordinates of this CUDA
        // thread within the image.
        const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned int j = blockIdx.y * blockDim.y + threadIdx.y;

        // Discard threads outside the valid image dimensions.
        if (i >= h || j >= w)
            return;

        // Calculate the base RGB index of the current output pixel.
        //
        // The kernel uses the PygameShader (w, h, 3) indexing convention.
        const int index1 = j * h * 3 + i * 3;

        // Normalize the horizontal and vertical displacement values relative
        // to the corresponding image dimensions.
        const float dw = (float)delta_x / (float)w;
        const float dh = (float)delta_y / (float)h;

        // Calculate the normalized position of the current pixel relative
        // to the chromatic displacement center.
        const float nx = (float)i / (float)h - dh;
        const float ny = (float)j / (float)w - dw;

        // Convert the kernel parameters to single precision for the
        // calculations performed by the pixel transformation.
        const float zoomf = (float)zoom;
        const float fxf = (float)fx;

        /*
         * The original polar-coordinate calculation can be expressed as:
         *
         *     cos(theta) * dist == nx
         *     sin(theta) * dist == ny
         *
         * Therefore atan2f(), cosf(), sinf() and sqrtf() are unnecessary.
         * Directly scaling nx and ny avoids these relatively expensive
         * mathematical operations for every CUDA thread.
         */

        // Calculate the individual radial scaling factors used for the
        // red, green, and blue channels.
        const float scale_r = zoomf - fxf;
        const float scale_g = zoomf - fxf * 2.0f;
        const float scale_b = zoomf - fxf * 3.0f;

        /*
         * Red channel
         *
         * The red channel uses the smallest chromatic displacement.
         */

        // Calculate the transformed normalized coordinates for red.
        const float red_x = nx * scale_r;
        const float red_y = ny * scale_r;

        // Convert the transformed normalized coordinates back to image
        // coordinates.
        const int red_j = (int)((red_y + dw) * (float)w);
        const int red_i = (int)((red_x + dh) * (float)h);

        // Calculate the source buffer index for the red channel.
        const int r = red_j * h * 3 + red_i * 3 + 0;


        /*
         * Green channel
         *
         * The green channel uses twice the chromatic displacement applied
         * to the red channel.
         */

        // Calculate the transformed normalized coordinates for green.
        const float green_x = nx * scale_g;
        const float green_y = ny * scale_g;

        // Convert the transformed normalized coordinates back to image
        // coordinates.
        const int green_j = (int)((green_y + dw) * (float)w);
        const int green_i = (int)((green_x + dh) * (float)h);

        // Calculate the source buffer index for the green channel.
        const int g = green_j * h * 3 + green_i * 3 + 1;



        /*
         * Blue channel
         *
         * The blue channel uses the largest chromatic displacement.
         */

        // Calculate the transformed normalized coordinates for blue.
        const float blue_x = nx * scale_b;
        const float blue_y = ny * scale_b;

        // Convert the transformed normalized coordinates back to image
        // coordinates.
        const int blue_j = (int)((blue_y + dw) * (float)w);
        const int blue_i = (int)((blue_x + dh) * (float)h);

        // Calculate the source buffer index for the blue channel.
        const int b = blue_j * h * 3 + blue_i * 3 + 2;

        // Copy the independently displaced RGB channels from the source
        // image into the corresponding channels of the output pixel.
        destination[index1 + 0] = source[r];
        destination[index1 + 1] = source[g];
        destination[index1 + 2] = source[b];

    }

    ''',
    'chromatic_kernel'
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
cdef inline object chromatic_cupy(
    object gpu_array,
    tuple grid_,
    tuple block_,
    unsigned int delta_x,
    unsigned int delta_y,
    float zoom = <float>1.0,
    float fx = <float>0.05
):
    """
    Apply a chromatic displacement effect to a CuPy GPU image.

    The input image is processed by ``chromatic_kernel`` using CUDA. The
    kernel separates the RGB channels according to the specified horizontal
    and vertical displacement values, producing a chromatic aberration effect.

    The processed GPU array is transposed from the internal ``(w, h, 3)``
    representation to ``(h, w, 3)`` before being converted into a 24-bit
    RGB Pygame surface.

    :param gpu_array:
        CuPy ndarray containing the input RGB image in GPU memory.
        The array must provide a 3D image representation with three color
        channels.

    :param grid_:
        Tuple containing the CUDA grid dimensions used to launch the kernel.

    :param block_:
        Tuple containing the CUDA block dimensions used to launch the kernel.
        The block dimensions must comply with the CUDA hardware limits.

    :param delta_x:
        Unsigned horizontal displacement applied by the chromatic effect.
        Increasing this value increases the horizontal separation between
        the displaced color channels.

    :param delta_y:
        Unsigned vertical displacement applied by the chromatic effect.
        Increasing this value increases the vertical separation between
        the displaced color channels.

    :param zoom:
        Zoom/scaling factor passed to the CUDA kernel.
        The default value is ``1.0``.

    :param fx:
        Chromatic displacement intensity passed to the CUDA kernel.
        The default value is ``0.05``.

    :return:
        A 24-bit RGB Pygame surface containing the processed image.

    :raises ValueError:
        If the input GPU array does not provide a valid image shape.

    :raises ValueError:
        If ``zoom`` or ``fx`` is outside the valid range expected by the
        calling function.
    """

    cdef:
        # Image dimensions extracted from the GPU array.
        Py_ssize_t w, h

    # Read the first two dimensions of the GPU image.
    #
    # PygameShader internally uses the (width, height, channels)
    # representation for this GPU processing path.
    w, h = (<object>gpu_array).shape[:2]

    cdef object destination

    # Allocate an empty uint8 RGB destination array in contiguous C order.
    #
    # The destination uses the same (w, h, 3) layout expected by the CUDA
    # kernel. The kernel writes the chromatically displaced pixels directly
    # into this GPU array.
    destination = cupy.zeros((w, h, 3), dtype=cupy.uint8, order='C')

    # Execute the CUDA chromatic displacement kernel.
    #
    # The source image, destination image, dimensions, displacement values,
    # zoom factor, and chromatic intensity are passed directly to the kernel.
    chromatic_kernel(
        grid_,
        block_,
        (destination, gpu_array, w, h, delta_x, delta_y, zoom, fx)
    )

    # Convert the GPU result into a 24-bit RGB Pygame surface.
    #
    # The CUDA array uses (w, h, 3), while Pygame's frombuffer() expects the
    # image data in (h, w, 3) order. The transpose is therefore performed
    # before converting the GPU data to bytes.
    return frombuffer(
        destination.transpose(1, 0, 2).tobytes(),
        (w, h),
        "RGB"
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
cpdef inline object rgb_split_gpu(
    object surface_,   # Pygame surface containing the input image
    float delta_x,  # Horizontal displacement applied to the RGB channels
    float delta_y,  # Vertical displacement applied to the RGB channels
    tuple grid_,    # CUDA grid dimensions
    tuple block_    # CUDA block dimensions
):
    """
    Apply an RGB channel split effect to a Pygame surface using GPU acceleration.

    The input surface is converted to a 3-dimensional pixel buffer and transferred
    to the GPU through CuPy. A CUDA kernel then applies independent spatial
    displacements to the color channels, producing a chromatic aberration or
    RGB-split effect.

    Parameters
    ----------
    surface_ : pygame.Surface
        Input Pygame surface. Only 24-bit RGB and 32-bit RGBA surfaces are
        supported.

    delta_x : float
        Horizontal displacement applied to the color channels in pixels.
        Must be greater than zero.

    delta_y : float
        Vertical displacement applied to the color channels in pixels.
        Must be greater than zero.

    grid_ : tuple
        CUDA grid dimensions used to launch the GPU kernel.

    block_ : tuple
        CUDA block dimensions used to launch the GPU kernel.

    Returns
    -------
    pygame.Surface
        A new Pygame surface containing the RGB split effect.

    Raises
    ------
    TypeError
        If `surface_` is not a :class:`pygame.Surface`.

    ValueError
        If the input surface does not use 3 or 4 bytes per pixel.

    ValueError
        If the input surface has a zero width or height.

    ValueError
        If `delta_x` or `delta_y` is less than or equal to zero.

    ValueError
        If the surface pixel buffer cannot be accessed as a 3-dimensional
        array.

    Notes
    -----
    The RGB split effect shifts color information spatially between the
    individual channels. This produces a chromatic displacement commonly used
    for glitch, distortion, and chromatic aberration effects.

    The displacement values are reduced modulo the original image dimensions
    before being passed to the CUDA implementation. This keeps the resulting
    offsets within the valid image bounds.

    The CUDA grid and block dimensions should be selected according to the
    image dimensions and the target GPU.
    """

    cdef Py_ssize_t prev_w, prev_h

    prev_w, prev_h = validate_cuda_parameters(
        surface_,
        block_,
        grid_
    )

    # The RGB split requires a positive displacement. Reject zero and
    # negative values before modifying the displacement parameters.
    if delta_x <= 0 or delta_y <= 0:
        raise ValueError(
            "Arguments `delta_x` and `delta_y` must be greater than 0."
        )

    # Reduce the displacement values to the dimensions of the source
    # image. This prevents offsets larger than the corresponding image
    # dimension from being passed to the CUDA kernel.
    delta_x %= prev_w
    delta_y %= prev_h

    # Obtain a 3-dimensional view of the surface pixels.
    #
    # The resulting memory view has the logical layout:
    #
    #     [height, width, channel]
    #
    # with the final axis representing the individual color channels.
    cdef unsigned char[:, :, :] cpu_array

    try:
        cpu_array = surface_.get_view('3')

    except Exception as e:
        # Convert the low-level buffer access failure into a more
        # descriptive error for the caller.
        raise ValueError(
            f"\nCannot reference `surface_` pixels into a 3D array.\n{e}"
        )

    # Wrap the Pygame pixel buffer as a CuPy array so that the pixel
    # processing can be performed directly by the CUDA implementation.
    cupy_array = cupy.asarray(cpu_array, copy=False)

    # Execute the RGB split CUDA implementation.
    #
    # The original dimensions are passed separately because the CuPy
    # implementation uses them when calculating source and destination
    # pixel coordinates.
    return rgb_split_cupy(
        cupy_array,
        prev_w,
        prev_h,
        grid_,
        block_,
        delta_x,
        delta_y
    )



"""
PygameShader RGB SPLIT CUDA KERNEL
==================================

This module defines the CUDA kernel used by the GPU-accelerated RGB split
effect.

The kernel processes an RGB image stored as a contiguous three-channel
unsigned 8-bit buffer. Each CUDA thread is responsible for one destination
pixel and independently samples the red, green, and blue channels from
different source coordinates.

The progressively increasing displacement applied to the three channels
produces a chromatic aberration or RGB split effect:

    Red   -> 1x displacement
    Green -> 2x displacement
    Blue  -> 3x displacement

Indexing
--------

The kernel intentionally uses the following image indexing convention:

    [width, height, channels]

where:

    i -> width  (X coordinate)
    j -> height (Y coordinate)
    channel -> RGB component

For a three-channel RGB image, the linear pixel offset is calculated as:

    j * width * 3 + i * 3 + channel

The kernel uses separate source coordinates for each RGB channel. The
coordinates are converted to integers before calculating the corresponding
linear memory offsets.

CUDA Execution
--------------

The image is processed using a two-dimensional CUDA grid. Each thread
calculates its own X/Y pixel coordinates from:

    blockIdx
    blockDim
    threadIdx

Threads outside the destination image are discarded before any pixel
processing is performed.

Parameters
----------

destination : unsigned char *
    Output RGB image buffer.

source : const unsigned char *
    Input RGB image buffer.

w : int
    Source image dimension supplied to the kernel.

h : int
    Source image width used to calculate the destination row stride.

ww : int
    Destination image height used for the Y-coordinate bounds check.

hh : int
    Destination image width used for the X-coordinate bounds check and
    source row stride.

delta_x : double
    Vertical displacement applied to the RGB channels.

delta_y : double
    Horizontal displacement applied to the RGB channels.

Notes
-----

The source coordinates generated by the kernel must remain inside the valid
source image boundaries. The displacement values are therefore expected to
be constrained by the calling function before the kernel is launched.

The kernel operates directly on unsigned 8-bit RGB data and does not perform
any color-space conversion.

Designed for PygameShader GPU image-processing operations.
"""
rgb_split_kernel = cp.RawKernel(

    r'''
    extern "C" __global__ __forceinline__

    void rgb_split_kernel(
        unsigned char * destination,
        const unsigned char * source,
        const int w,
        const int h,
        const int ww,
        const int hh,
        const double delta_x,
        const double delta_y
        )
    {
        /*
         * Compute the pixel coordinates handled by this CUDA thread.
         *
         * The indexing convention used by this kernel is:
         *
         *     i -> width  (X)
         *     j -> height (Y)
         *
         * The image is therefore treated as:
         *
         *     [width, height, channels]
         */
        const unsigned int i =
            blockIdx.x * blockDim.x + threadIdx.x;

        const unsigned int j =
            blockIdx.y * blockDim.y + threadIdx.y;

        /*
         * Stop threads that fall outside the destination image.
         *
         * `hh` represents the width and `ww` represents the height
         * according to the indexing convention used by this kernel.
         */
        if (i >= hh || j >= ww)
            return;
        
        const float delta_xf = (float)delta_x;
        const float delta_yf = (float)delta_y;
        
        /*
         * Calculate the destination pixel offset.
         *
         * Each pixel contains three consecutive bytes:
         *
         *     R -> +0
         *     G -> +1
         *     B -> +2
         *
         * The second dimension therefore has a stride of `h * 3`.
         */
        const int destination_index =
            j * h * 3 + i * 3;

        /*
         * Calculate the source coordinates for each color channel.
         *
         * Each channel receives a progressively larger displacement:
         *
         *     Red   -> 1x displacement
         *     Green -> 2x displacement
         *     Blue  -> 3x displacement
         *
         * The coordinates are converted to integers before calculating
         * the linear source offset, matching the original implementation.
         */
        const int r_x = (int)(i + delta_yf);
        const int r_y = (int)(j + delta_xf);

        const int g_x = (int)(i + delta_yf * 2.0f);
        const int g_y = (int)(j + delta_xf * 2.0f);

        const int b_x = (int)(i + delta_yf * 3.0f);
        const int b_y = (int)(j + delta_xf * 3.0f);

        /*
         * Convert the source coordinates into linear RGB offsets.
         *
         * The source image uses the same [width, height, channels]
         * indexing convention as the destination.
         */
        const int r =
            r_y * hh * 3 +
            r_x * 3;

        const int g =
            g_y * hh * 3 +
            g_x * 3 +
            1;

        const int b =
            b_y * hh * 3 +
            b_x * 3 +
            2;

        /*
         * Copy one channel from each displaced source position.
         *
         * Combining the three independently displaced channels produces
         * the RGB split / chromatic aberration effect.
         */
        destination[destination_index + 0] = source[r];
        destination[destination_index + 1] = source[g];
        destination[destination_index + 2] = source[b];
    }
    ''',

    'rgb_split_kernel'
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
cdef inline object rgb_split_cupy(
    object gpu_array,             # CuPy array containing the source image
    const Py_ssize_t prev_w,      # Original image width
    const Py_ssize_t prev_h,      # Original image height
    tuple grid_,                  # CUDA grid dimensions
    tuple block_,                 # CUDA block dimensions
    const float delta_x,          # Horizontal RGB displacement
    const float delta_y           # Vertical RGB displacement
):
    """
    Apply an RGB split effect to an image using a CUDA kernel.

    The input image is processed entirely on the GPU. Each color channel is
    spatially displaced according to `delta_x` and `delta_y`, producing a
    chromatic aberration or RGB-split effect.

    Parameters
    ----------
    gpu_array : cupy.ndarray
        CuPy array containing the source image. The expected layout is
        ``(height, width, channels)`` with an 8-bit unsigned integer
        data type.

    prev_w : Py_ssize_t
        Width of the original image in pixels. This value determines the
        width of the destination image and is passed to the CUDA kernel.

    prev_h : Py_ssize_t
        Height of the original image in pixels. This value determines the
        height of the destination image and is passed to the CUDA kernel.

    grid_ : tuple
        CUDA grid dimensions used to launch the RGB split kernel.

    block_ : tuple
        CUDA block dimensions used to launch the RGB split kernel.

    delta_x : float
        Horizontal displacement applied to the RGB channels.

    delta_y : float
        Vertical displacement applied to the RGB channels.

    Returns
    -------
    pygame.Surface
        A new 24-bit RGB Pygame surface containing the RGB split effect.

    Raises
    ------
    ValueError
        If the input image has a zero width or height.

    Notes
    -----
    The source dimensions are obtained directly from `gpu_array`, while
    `prev_w` and `prev_h` define the dimensions of the destination buffer.

    The destination array is allocated in C-contiguous order
    (``order='C'``) to provide a contiguous memory layout suitable for
    CUDA processing.

    After the CUDA kernel completes, the destination array is transposed
    from ``(width, height, channels)`` to ``(height, width, channels)``
    before being converted into a Pygame RGB surface.

    The final conversion uses ``pygame.image.frombuffer`` through the
    imported `frombuffer` function.
    """

    cdef:
        Py_ssize_t w, h

    # Retrieve the dimensions of the input CuPy array.
    #
    # The first two dimensions represent the spatial dimensions of the
    # image. The channel dimension is not required here because the
    # CUDA kernel operates on the expected RGB layout.
    w, h = (<object>gpu_array).shape[:2]

    # Reject empty images before allocating the destination buffer or
    # launching the CUDA kernel.
    if w == 0 or h == 0:
        raise ValueError(
            "Input image width (`w`) or height (`h`) cannot be zero!"
        )

    cdef object destination

    # Allocate the destination image on the GPU.
    #
    # The destination uses the original image dimensions and three
    # 8-bit channels for RGB data. C-contiguous storage is requested
    # because the CUDA kernel expects a contiguous pixel buffer.
    destination = cupy.empty(
        (prev_w, prev_h, 3),
        dtype=cupy.uint8,
        order='C'
    )

    # Launch the CUDA RGB split kernel.
    #
    # The source and destination arrays are processed on the GPU.
    # Both the original dimensions and the actual source dimensions
    # are supplied so that the kernel can calculate the appropriate
    # source and destination coordinates.
    rgb_split_kernel(
        grid_,
        block_,
        (
            destination,
            gpu_array,
            prev_w,
            prev_h,
            w,
            h,
            delta_x,
            delta_y
        )
    )

    # Reorder the destination dimensions from:
    #
    #     (width, height, channels)
    #
    # to:
    #
    #     (height, width, channels)
    #
    # which is the conventional layout expected when constructing
    # the Pygame surface.
    destination = destination.transpose(1, 0, 2)

    # Convert the GPU result into a contiguous byte representation and
    # create a 24-bit RGB Pygame surface from the resulting pixel data.
    return frombuffer(
        destination.tobytes(),
        (prev_w, prev_h),
        "RGB"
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
cpdef inline object zoom_gpu(
    object surface_,
    unsigned int centre_x,
    unsigned int centre_y,
    tuple grid_,
    tuple block_,
    float zoom = <float>1.0
):
    """
    Applies a CUDA-accelerated zoom transformation to a Pygame surface.

    The surface pixel data is exposed as a 3D RGB array and transferred to
    GPU memory using CuPy. The CUDA zoom kernel processes the image in
    parallel, using `(centre_x, centre_y)` as the focal point of the
    transformation.

    The zoom factor controls the distance of each output pixel from the
    specified centre. A value of `1.0` leaves the scale unchanged, while
    smaller positive values move pixels toward the zoom centre.

    The function accepts both 24-bit and 32-bit Pygame surfaces. The
    resulting image is returned as a 24-bit RGB Pygame surface.

    :param surface_:
        pygame.Surface; Input surface to be processed.
        Must use 3 or 4 bytes per pixel.

    :param centre_x:
        unsigned int; Horizontal coordinate of the zoom centre.
        The value is normalized to the image width before being passed
        to the CUDA kernel.

    :param centre_y:
        unsigned int; Vertical coordinate of the zoom centre.
        The value is normalized to the image height before being passed
        to the CUDA kernel.

    :param grid_:
        tuple (int, int); CUDA grid dimensions.
        Defines the number of thread blocks used for parallel processing.

    :param block_:
        tuple (int, int); CUDA block dimensions.
        Defines the number of CUDA threads contained in each block.
        The product `block_x * block_y` must not exceed the CUDA
        maximum number of threads per block.

    :param zoom:
        float; Zoom factor controlling the scaling transformation.
        Must be greater than `0.0` and less than or equal to `1.0`.
        A value of `1.0` produces no scaling, while smaller positive
        values increase the zoom effect.

    :return:
        pygame.Surface; A new 24-bit RGB surface containing the
        zoom-transformed image.

    :raises TypeError:
        If `surface_` is not a `pygame.Surface`.

    :raises ValueError:
        If the surface does not use 3 or 4 bytes per pixel.

    :raises ValueError:
        If the surface width or height is zero.

    :raises ValueError:
        If `zoom` is outside the range `(0.0, 1.0]`.

    :raises ValueError:
        If the surface pixel data cannot be exposed as a 3D array.
    """

    # Retrieve the surface dimensions.
    cdef Py_ssize_t w, h

    w, h = validate_cuda_parameters(
        surface_,
        block_,
        grid_
    )

    # Validate the zoom factor before launching the CUDA operation.
    # Zero or negative values are invalid, while values greater than
    # one are outside the supported zoom range.
    if zoom <= 0.0 or zoom > 1.0:
        raise ValueError("Argument `zoom` must be in range (0.0, 1.0].")

    # Validate the zoom centre coordinates.
    if centre_x < 0 or centre_y < 0:
        raise ValueError("Arguments `centre_x` and `centre_y` must be >= 0.")

    # Wrap the zoom centre coordinates to the image dimensions.
    # This keeps the focal point inside the valid image coordinate range.
    centre_x %= w
    centre_y %= h

    # Declare a 3D memoryview used to reference the Pygame surface pixels.
    cdef unsigned char [:, :, :] rgb_array

    try:
        # Obtain a direct reference to the surface pixel data as a
        # three-dimensional array containing the RGB channels.
        rgb_array = surface_.get_view('3')

    except Exception as e:
        # Convert failures when accessing the surface pixels into a
        # clear ValueError describing the failed operation.
        raise ValueError(f"Cannot reference `surface_` pixels into a 3D array.\n{e}")

    cdef object cupy_array

    # Create a CuPy array referencing the existing pixel data without
    # explicitly requesting a copy.
    cupy_array = cupy.asarray(rgb_array, copy=False)

    # Ensure the GPU array uses contiguous memory before it is passed
    # to the CUDA kernel.
    cupy_array = cupy.ascontiguousarray(cupy_array)

    # Execute the CUDA zoom transformation using the specified grid,
    # block dimensions, focal point, and zoom factor.
    return zoom_cupy(
        cupy_array,
        grid_,
        block_,
        centre_x,
        centre_y,
        zoom
    )



"""
PygameShader CUDA ZOOM KERNEL
=============================

This CUDA kernel applies a zoom transformation to an RGB image stored in
GPU memory.

The kernel processes one output pixel per CUDA thread. Each thread computes
the position of its output pixel relative to the specified zoom centre and
uses the zoom factor to determine the corresponding source pixel.

The image uses the PygameShader `(w, h, 3)` indexing convention. The RGB
pixel address is calculated as:

    index = y * h * 3 + x * 3

The zoom transformation was optimized to remove the expensive trigonometric
operations used by the original implementation.

The original implementation calculated:

    theta    = atan2f(ny, nx)
    dist     = sqrtf(nx * nx + ny * ny)
    new_dist = dist * zoom

and then reconstructed the transformed coordinates using:

    sinf(theta) * new_dist
    cosf(theta) * new_dist

Using the identities:

    sin(theta) * dist = ny
    cos(theta) * dist = nx

the transformation can instead be expressed directly as:

    ny * zoom
    nx * zoom

This eliminates the per-pixel calls to `atan2f()`, `sinf()`, `cosf()`,
and `sqrtf()`, significantly reducing the computational cost of the
zoom transformation.

CUDA execution
--------------

The image is divided into a two-dimensional CUDA grid. Each thread obtains
its pixel coordinates from `blockIdx`, `blockDim`, and `threadIdx`.

The kernel reads RGB data from `source` and writes the transformed RGB
pixel to `destination`.

The source and destination arrays are separate buffers, so the kernel does
not require synchronization between threads.
"""

zoom_kernel = cp.RawKernel(

    '''

    extern "C"

    __global__ __forceinline__ void zoom_kernel(
        unsigned char * destination,
        const unsigned char * source,
        const int w,
        const int h,
        const int centre_x,
        const int centre_y,
        const double zoom)
    {
        // Calculate the horizontal pixel coordinate handled by this thread.
        const unsigned int i =
            blockIdx.x * blockDim.x + threadIdx.x;

        // Calculate the vertical pixel coordinate handled by this thread.
        const unsigned int j =
            blockIdx.y * blockDim.y + threadIdx.y;

        // Calculate the destination RGB byte offset using the
        // PygameShader image indexing convention.
        const int index1 =
            j * h * 3 + i * 3;

        // Normalize the horizontal zoom centre relative to the image width.
        const float dw =
            (float)centre_x / (float)w;

        // Normalize the vertical zoom centre relative to the image height.
        const float dh =
            (float)centre_y / (float)h;

        // Calculate the normalized horizontal distance of the current
        // pixel from the zoom centre.
        const float nx =
            (float)i / (float)h - dh;

        // Calculate the normalized vertical distance of the current
        // pixel from the zoom centre.
        const float ny =
            (float)j / (float)w - dw;

        /*
         * The original algorithm computes:
         *
         *     theta    = atan2f(ny, nx)
         *     dist     = sqrtf(nx * nx + ny * ny)
         *     new_dist = dist * zoom
         *
         * and then:
         *
         *     sin(theta) * new_dist
         *     cos(theta) * new_dist
         *
         * Because:
         *
         *     sin(theta) * dist = ny
         *     cos(theta) * dist = nx
         *
         * the trigonometric transformation can be reduced directly to:
         *
         *     ny * zoom
         *     nx * zoom
         *
         * This eliminates atan2f(), sinf(), cosf(), and sqrtf() from
         * the per-pixel calculation.
         */

        // Apply the zoom factor to the normalized horizontal coordinate.
        const float scaled_nx =
            nx * (float)zoom;

        // Apply the zoom factor to the normalized vertical coordinate.
        const float scaled_ny =
            ny * (float)zoom;

        // Convert the transformed normalized vertical coordinate back
        // to the source image coordinate.
        const int new_j =
            (int)((scaled_ny + dw) * (float)w);

        // Convert the transformed normalized horizontal coordinate back
        // to the source image coordinate.
        const int new_i =
            (int)((scaled_nx + dh) * (float)h);

        // Process only threads corresponding to valid output coordinates.
        if (i < h && j < w) {

            // Calculate the source RGB byte offset corresponding to
            // the transformed coordinates.
            const int ind =
                new_j * h * 3 + new_i * 3;

            /*
            // Copy the red channel.
            destination[index1 + 0] = source[ind];

            // Copy the green channel.
            destination[index1 + 1] = source[ind + 1];

            // Copy the blue channel.
            destination[index1 + 2] = source[ind + 2];
            */
            memcpy(&destination[index1], &source[ind], 3);
            
        }
    }

    ''',
    'zoom_kernel'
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
cdef inline object zoom_cupy(
    object cupy_array,
    tuple grid_,
    tuple block_,
    const unsigned int centre_x,
    const unsigned int centre_y,
    float zoom = <float>0.99999
):
    """
    Applies a CUDA-accelerated zoom transformation to an RGB image.

    The input image is stored in GPU memory as a CuPy array. A separate
    destination array is created from the source array and passed to the
    CUDA zoom kernel. Each CUDA thread processes one output pixel and
    calculates the corresponding source position relative to
    `(centre_x, centre_y)`.

    The zoom kernel uses a direct coordinate transformation without
    trigonometric functions. The transformed image is returned as a
    24-bit RGB Pygame surface after the GPU processing is complete.

    :param cupy_array:
        cupy.ndarray; Input RGB image stored in GPU memory.
        The array must contain three color channels and use the
        `(w, h, 3)` layout expected by the CUDA kernel.

    :param grid_:
        tuple (int, int); CUDA grid dimensions.
        Defines the number of thread blocks used to process the image.

    :param block_:
        tuple (int, int); CUDA block dimensions.
        Defines the number of CUDA threads contained in each block.
        The product `block_x * block_y` must not exceed the maximum
        number of threads supported by the CUDA device.

    :param centre_x:
        unsigned int; Horizontal coordinate of the zoom centre.
        Defines the focal point around which the image is transformed.

    :param centre_y:
        unsigned int; Vertical coordinate of the zoom centre.
        Defines the focal point around which the image is transformed.

    :param zoom:
        float; Zoom factor controlling the scale of the transformation.
        Must be greater than `0.0` and less than or equal to `1.0`.
        A value of `1.0` preserves the original scale, while smaller
        positive values increase the zoom effect.
        The default value is `0.99999`.

    :return:
        pygame.Surface; A new 24-bit RGB surface containing the
        zoom-transformed image.

    :raises ValueError:
        If `cupy_array` does not contain a valid image shape.

    :raises ValueError:
        If `centre_x` or `centre_y` is outside the image dimensions.

    :raises ValueError:
        If `zoom` is outside the range `(0.0, 1.0]`.
    """

    cdef:
        Py_ssize_t w, h

    # Retrieve the image dimensions from the first two axes of the
    # CuPy array. These dimensions are passed directly to the CUDA kernel.
    w, h = (<object>cupy_array).shape[:2]

    # Allocate a separate destination array on the GPU.
    # Keeping source and destination separate allows each CUDA thread
    # to read the original image while writing its transformed pixel.
    # destination = cupy.empty((w, h, 3), dtype=cupy.uint8)
    cdef object destination

    destination = cupy_array.copy()

    # Launch the CUDA zoom kernel.
    # `cupy_array` provides the source pixels and `destination`
    # receives the transformed RGB image.
    zoom_kernel(
        grid_,
        block_,
        (destination, cupy_array, w, h, centre_x, centre_y, zoom)
    )

    # Transpose the processed image from the internal `(w, h, 3)`
    # layout to `(h, w, 3)`, which is required by `frombuffer()`.
    destination = destination.transpose(1, 0, 2)

    # Convert the GPU image to a byte buffer and construct a new
    # 24-bit RGB Pygame surface from the processed pixel data.
    return frombuffer(
        destination.tobytes(),
        (w, h),
        "RGB"
    )

# ---------------------------------------------------------------------------------------------------------------



@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cdef tuple wavelength_mapper(
    const unsigned int wavelength_min,  # Minimum wavelength value (in nanometers)
    const unsigned int wavelength_max   # Maximum wavelength value (in nanometers)
):
    """
    Generate an RGB color mapping for a range of wavelengths.

    This function maps wavelengths in the visible spectrum to their corresponding RGB values.
    It creates a lookup table for converting specific wavelengths into their approximate colors.

    Parameters:
    wavelength_min (unsigned int): The minimum wavelength (e.g., 380 nm for violet).
    wavelength_max (unsigned int): The maximum wavelength (e.g., 700 nm for red).

    Returns:
    tuple:
        - redmap_array (numpy.ndarray): A (wavelength_range, 3) array of uint8 values,
          where each row represents an (R, G, B) color corresponding to a wavelength.
        - f_redmap (float): A scaling factor used for mapping color intensity.

    Notes:
    - Wavelengths are expected in the visible light spectrum (approximately 380–700 nm).
    - Uses the `wavelength_to_rgb` function to determine RGB values per wavelength.
    - The returned array can be used for visualization or color mapping in simulations.
    """

    cdef:
        rgb_color_int rgb_c  # Struct to hold RGB values for a wavelength
        int i  # Loop variable

    # Calculate the range of wavelengths
    cdef Py_ssize_t wavelength_range = wavelength_max - wavelength_min

    # Pre-allocate the redmap_array as a NumPy array of shape (wavelength_range, 3)
    REDMAP = numpy.zeros((wavelength_range, 3), dtype=numpy.uint8)

    # Initialize an empty list to store RGB values for each wavelength
    REDMAP = [x for x in range(wavelength_min, wavelength_max)]

    cdef int n = 0
    for i in range(wavelength_min, wavelength_max):
        # Convert the wavelength to an RGB color
        rgb_c = wavelength_to_rgb(i, 1.0)  # 1.0 represents full intensity
        REDMAP[n] = (rgb_c.r, rgb_c.g, rgb_c.b)
        n += 1

    # Compute a normalization factor for mapping wavelength range to RGB values
    cdef float f_redmap = (wavelength_range - 1.0) / (255.0 * 3.0)

    # Create a NumPy array to store the RGB values
    cdef unsigned char[:, ::1] redmap_array = numpy.zeros((wavelength_range, 3), numpy.uint8)

    # Populate the array with the calculated RGB values
    i = 0
    for t in REDMAP:
        redmap_array[i, 0] = t[0]  # Red channel
        redmap_array[i, 1] = t[1]  # Green channel
        redmap_array[i, 2] = t[2]  # Blue channel
        i += 1

    # Return the generated RGB color map and the normalization factor
    return redmap_array, f_redmap





# Visible wavelength ranges used to build the RGB wavelength maps.
#
# Violet: 380-450 nm (approximately 688-789 THz)
# Blue:   450-495 nm
# Green:  495-570 nm
# Yellow: 570-590 nm
# Orange: 590-620 nm
# Red:    620-750 nm (approximately 400-484 THz)
#
# Generate the wavelength-to-RGB lookup maps used by the CUDA kernels.
# Each map contains the RGB representation of wavelengths within the
# corresponding spectral range. The returned frequency factor is used
# by the GPU kernel to convert the accumulated pixel intensity into
# an index into the selected wavelength map.

redmap_array, f_redmap = wavelength_mapper(620, 750)
greenmap_array, f_greenmap = wavelength_mapper(495, 570)
bluemap_array, f_bluemap = wavelength_mapper(450, 495)
heatmap_array, f_heatmap = wavelength_mapper(450, 720)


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
cpdef object wavelength_colorize_gpu(
    object surface_,
    tuple grid_,
    tuple block_,
    unsigned short int layer_=0
):
    """
    Apply a wavelength-based RGB color map to a Pygame surface using CUDA.

    The surface pixels are exposed as a 3D memory view and transferred to
    GPU memory. The selected wavelength map is then applied by the CUDA
    kernel according to the accumulated RGB intensity of each pixel.

    Parameters
    ----------
    surface_ : pygame.Surface
        Source Pygame surface containing the RGB pixel data.

    grid_ : tuple
        CUDA grid dimensions.

    block_ : tuple
        CUDA thread-block dimensions.

    layer_ : unsigned short int, optional
        Selects the wavelength map to use:

            0 -> red wavelength range
            1 -> green wavelength range
            2 -> blue wavelength range

        Defaults to 0.

    Returns
    -------
    pygame.Surface
        A new RGB Pygame surface containing the wavelength-mapped image.

    Raises
    ------
    ValueError
        Raised when the surface pixels cannot be exposed through a 3D
        memory view.
    """

    # Validate the Pygame surface and CUDA execution parameters.
    validate_cuda_parameters(
        surface_,
        block_,
        grid_
    )

    cdef unsigned char [:, :, :] cpu_array

    try:
        # Obtain a 3D view of the Pygame surface pixel data.
        cpu_array = surface_.get_view('3')

    except Exception as e:
        # Report failures while exposing the surface pixels through a
        # 3D memory view and preserve the original error information.
        raise ValueError(
            "\nCannot reference `surface_` pixels into a 3d array.\n %s " % e
        )

    cdef object gpu_array

    # Transfer the surface pixel data to GPU memory.
    gpu_array = cupy.asarray(cpu_array)

    # Apply the selected wavelength map on the GPU and construct the
    # resulting Pygame surface.
    return wavelength_colorize_cupy(
        gpu_array,
        grid_,
        block_,
        layer_
    )


# =============================================================================
# CUDA WAVELENGTH MAPPING KERNEL
# =============================================================================
#
# Converts the accumulated RGB intensity of each source pixel into an index
# into a wavelength-to-RGB lookup table.
#
# Each CUDA thread processes one pixel. The three RGB channels are summed
# to obtain a scalar intensity value. This value is multiplied by the map
# scaling factor and used to select the corresponding RGB color from the
# wavelength map.
#
# The selected wavelength color replaces the original RGB pixel.
#
# =============================================================================

wavelength_map_kernel = cp.RawKernel(

    '''
    extern "C"

    __global__ __forceinline__ void wavelength_map_kernel(
        unsigned char * destination,
        const unsigned char * source,
        const unsigned char * map,
        const double map_c,
        const int w,
        const int h
        )
    {
        // Calculate the X and Y coordinates of the current CUDA thread.
        const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned int j = blockIdx.y * blockDim.y + threadIdx.y;

        // Calculate the linear RGB index of the current pixel.
        const int index1 = j * h * 3 + i * 3;

        // Calculate the combined intensity of the three RGB channels.
        const unsigned int s =
            source[index1 + 0] +
            source[index1 + 1] +
            source[index1 + 2];

        // Convert the accumulated intensity into an index within the
        // selected wavelength lookup map.
        const unsigned int index =
            (unsigned int)((float)s * map_c);

        // Process only threads corresponding to valid image coordinates.
        if (i < h && j < w) {

            // Replace the source RGB channels with the RGB color
            // stored at the selected wavelength-map position.
            destination[index1 + 0] =
                (unsigned char)map[index * 3 + 0];

            destination[index1 + 1] =
                (unsigned char)map[index * 3 + 1];

            destination[index1 + 2] =
                (unsigned char)map[index * 3 + 2];
        }
    }
    ''',
    'wavelength_map_kernel'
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
cdef inline object wavelength_colorize_cupy(
    object gpu_array,
    tuple grid_,
    tuple block_,
    unsigned short int layer_
):
    """
    Apply a selected wavelength lookup map to a GPU image.

    The function allocates a destination RGB array on the GPU, selects
    the wavelength map associated with `layer_`, executes the CUDA
    wavelength mapping kernel, and converts the resulting image into
    a Pygame RGB surface.

    Parameters
    ----------
    gpu_array : cupy.ndarray
        Source RGB image stored in GPU memory.

    grid_ : tuple
        CUDA grid dimensions.

    block_ : tuple
        CUDA thread-block dimensions.

    layer_ : unsigned short int
        Wavelength map selection:
        0 for red, 1 for green, and 2 for blue.

    Returns
    -------
    pygame.Surface
        RGB Pygame surface containing the wavelength-mapped image.
    """

    cdef:
        Py_ssize_t w, h

    # Retrieve the width and height of the GPU image.
    w, h = (<object>gpu_array).shape[:2]

    # Allocate an RGB destination array on the GPU.
    destination = cupy.zeros(
        (w, h, 3),
        dtype=cupy.uint8
    )

    cdef float f_map

    # Select the wavelength lookup map and its scaling factor according
    # to the requested layer.
    if layer_ == 0:
        array_, f_map = redmap_array, f_redmap

    if layer_ == 1:
        array_, f_map = greenmap_array, f_greenmap

    if layer_ == 2:
        array_, f_map = bluemap_array, f_bluemap

    # Execute the CUDA wavelength mapping kernel.
    wavelength_map_kernel(
        grid_,
        block_,
        (
            destination,
            gpu_array,
            cupy.asarray(array_),
            f_map,
            w,
            h
        )
    )

    # Reorder the GPU array dimensions to match the Pygame surface
    # memory layout expected by frombuffer().
    destination = destination.transpose(1, 0, 2)

    # Convert the GPU RGB data into a Pygame surface.
    return frombuffer(
        destination.tobytes(),
        (w, h),
        "RGB"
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
cpdef inline object heatmap_gpu(
    object surface_,
    tuple grid_,
    tuple block_,
    bint invert_=False
):
    """
    Apply a heatmap effect to a Pygame surface using GPU acceleration.

    The pixel data of the input surface is exposed as a 3-dimensional
    memory view and converted to a CuPy array for GPU processing. The
    heatmap transformation is performed by a CUDA kernel and the resulting
    RGB data is returned as a new Pygame surface.

    Parameters
    ----------
    surface_ : pygame.Surface
        Input Pygame surface to process. Only surfaces using 3 bytes per
        pixel (24-bit RGB) or 4 bytes per pixel (32-bit RGBA) are supported.

    grid_ : tuple
        CUDA grid dimensions used to launch the heatmap kernel.

    block_ : tuple
        CUDA block dimensions used to launch the heatmap kernel.

    invert_ : bint, optional
        If `True`, reverse the heatmap color mapping. If `False`, use the
        normal heatmap color mapping. Defaults to `False`.

    Returns
    -------
    pygame.Surface
        A new Pygame surface containing the heatmap-transformed image.

    Raises
    ------
    TypeError
        If `surface_` is not a :class:`pygame.Surface`.

    ValueError
        If `surface_` does not use 3 or 4 bytes per pixel.

    ValueError
        If the surface width or height is zero.

    ValueError
        If the surface pixel buffer cannot be accessed as a 3-dimensional
        array.

    Notes
    -----
    The original surface is not modified directly by this function.
    Its pixel buffer is exposed to CuPy for GPU processing and the
    processed result is returned as a new Pygame surface.

    The CUDA grid and block dimensions should be selected according to
    the dimensions of the input image and the capabilities of the
    target GPU.
    """


    validate_cuda_parameters(
            surface_,
            block_,
            grid_
        )

    cdef unsigned char[:, :, :] rgb_array

    # Obtain a 3-dimensional view of the surface pixel buffer.
    #
    # The memory view provides direct access to the underlying Pygame
    # pixel data without first creating a separate Python image object.
    try:
        rgb_array = surface_.get_view('3')

    except Exception as e:
        raise ValueError(
            f"\nCannot reference `surface_` pixels "
            f"into a 3D array.\n{e}"
        )

    cdef object cupy_array

    # Expose the pixel buffer to CuPy for GPU processing.
    #
    # `copy=False` requests that CuPy avoid creating an unnecessary
    # host-side copy when possible.
    cupy_array = cupy.asarray(rgb_array, copy=False)

    # Apply the heatmap transformation on the GPU and return the
    # resulting Pygame surface.
    return heatmap_cupy(
        cupy_array,
        rgb_array,
        grid_,
        block_,
        invert_
    )




"""
PygameShader HEATMAP CUDA KERNEL
================================

This CUDA kernel applies a heatmap color mapping to an RGB image.

Each CUDA thread processes one pixel. The intensity of the pixel is
calculated from the sum of its three RGB channels and used as an index
into a three-channel heatmap lookup table.

The kernel intentionally uses the project's width/height indexing
convention:

    i -> width  (X coordinate)
    j -> height (Y coordinate)

The linear RGB pixel offset is therefore:

    j * h * 3 + i * 3

where `h` represents the width/stride dimension used by the kernel.

Heatmap Mapping
---------------

For each pixel:

    intensity = R + G + B

The intensity is multiplied by `map_c` to obtain an index into the
heatmap lookup table:

    map_index = intensity * map_c

Each heatmap entry contains three consecutive unsigned 8-bit values:

    map[index * 3 + 0]
    map[index * 3 + 1]
    map[index * 3 + 2]

When `invert` is disabled, the heatmap channels are written in reverse
order. When `invert` is enabled, the heatmap channels are written in
their original order.

CUDA Execution
--------------

The image is processed independently on a per-pixel basis. No thread
requires data produced by another thread, so synchronization between
threads is not required.

Threads outside the image dimensions return immediately before accessing
the source or destination buffers.
"""

heatmap_kernel = cp.RawKernel(

    r'''
    extern "C" __global__ __forceinline__

    void heatmap_kernel(
        unsigned char * destination,
        const unsigned char * source,
        const unsigned char * map,
        const double map_c,
        const bool invert,
        const int w,
        const int h
        )
    {
        /*
         * Calculate the pixel coordinates handled by this CUDA thread.
         *
         * The indexing convention is:
         *
         *     i -> width  (X)
         *     j -> height (Y)
         */
        const unsigned int i =
            blockIdx.x * blockDim.x + threadIdx.x;

        const unsigned int j =
            blockIdx.y * blockDim.y + threadIdx.y;

        /*
         * Discard threads outside the image boundaries before accessing
         * the source or destination buffers.
         */
        if (i >= h || j >= w)
            return;

        /*
         * Calculate the linear RGB offset for the current pixel.
         *
         * Each pixel contains three consecutive bytes:
         *
         *     R -> +0
         *     G -> +1
         *     B -> +2
         */
        const int index1 =
            j * h * 3 + i * 3;

        /*
         * Calculate the pixel intensity from the three RGB channels.
         *
         * Each channel is an unsigned byte, so the maximum possible
         * sum is:
         *
         *     255 + 255 + 255 = 765
         */
        const unsigned int intensity =
            (unsigned int)source[index1 + 0] +
            (unsigned int)source[index1 + 1] +
            (unsigned int)source[index1 + 2];

        /*
         * Convert the RGB intensity into a heatmap lookup-table index.
         *
         * `map_c` scales the intensity into the valid range of the
         * heatmap lookup table.
         */
        const unsigned int map_index =
            (unsigned int)((double)intensity * map_c);

        /*
         * Each heatmap entry contains three consecutive RGB values.
         * Calculate the beginning of the selected entry once.
         */
        const unsigned int map_offset =
            map_index * 3;

        /*
         * Write the selected heatmap color to the destination.
         *
         * With inversion enabled, the heatmap channels are copied
         * directly. Otherwise, the channel order is reversed.
         */
        if (invert)
        {
            memcpy(&destination[index1], &map[map_offset], 3); 
            /*
            destination[index1 + 0] = map[map_offset + 0];
            destination[index1 + 1] = map[map_offset + 1];
            destination[index1 + 2] = map[map_offset + 2];
            */
        }
        else
        {
                
            destination[index1 + 0] = map[map_offset + 2];
            destination[index1 + 1] = map[map_offset + 1];
            destination[index1 + 2] = map[map_offset + 0];
       
        }
    }
    ''',

    'heatmap_kernel'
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
cdef inline object heatmap_cupy(
    object gpu_array,
    rgb_array,
    tuple grid_,
    tuple block_,
    const bint invert_
):
    """
    Apply a heatmap effect to an image using GPU acceleration.

    The input image is processed on the GPU using a CUDA heatmap kernel.
    A temporary RGB destination array is allocated on the GPU and populated
    from the source image according to the configured heatmap mapping.

    The processed GPU image is then converted to a contiguous byte buffer
    and used to create a new 24-bit RGB Pygame surface.

    Parameters
    ----------
    gpu_array : cupy.ndarray
        CuPy array containing the source image. The first two dimensions
        follow the width/height indexing convention used by the GPU
        implementation, and the third dimension contains the RGB channels.

    rgb_array : unsigned char[:, :, :]
        3-dimensional memory view of the original RGB pixel data.

        This argument is retained for interface compatibility with the
        calling function. It is not modified by this function.

    grid_ : tuple
        CUDA grid dimensions used to launch the heatmap kernel.

    block_ : tuple
        CUDA block dimensions used to launch the heatmap kernel.

    invert_ : bint
        If `True`, reverse the heatmap channel mapping. If `False`, use
        the normal heatmap channel mapping.

    Returns
    -------
    pygame.Surface
        A new 24-bit RGB Pygame surface containing the heatmap effect.

    Notes
    -----
    The heatmap transformation is performed entirely on the GPU.

    The destination buffer is allocated using C-contiguous memory layout.
    After the CUDA kernel completes, the destination dimensions are
    transposed to the layout expected by the Pygame `frombuffer()` call.

    The original `gpu_array` and `rgb_array` are not modified by this
    function.
    """

    cdef Py_ssize_t w, h

    # Retrieve the first two dimensions of the GPU image.
    #
    # The GPU implementation intentionally uses the project's
    # width/height indexing convention.
    w, h = (<object>gpu_array).shape[:2]

    # Allocate an uninitialized RGB destination buffer on the GPU.
    #
    # The CUDA kernel writes all three channels of every valid output
    # pixel, so zero-initialization is unnecessary.
    destination = cupy.empty(
        (w, h, 3),
        dtype=cupy.uint8,
        order='C'
    )

    # Convert the heatmap lookup table to a CuPy array so that the
    # CUDA kernel can access it directly from GPU memory.
    heatmap_gpu = cupy.asarray(heatmap_array, copy=False)

    # Launch the CUDA heatmap kernel.
    #
    # The kernel reads the source image from `gpu_array`, calculates
    # the intensity of each pixel, maps that intensity through the
    # heatmap lookup table, and stores the resulting RGB values in
    # `destination`.
    heatmap_kernel(
        grid_,
        block_,
        (
            destination,
            gpu_array,
            heatmap_gpu,
            f_heatmap,
            int(invert_),
            w,
            h
        )
    )

    # Transpose the destination so that the resulting buffer has the
    # dimension ordering expected by the Pygame RGB surface constructor.
    #
    # GPU processing:
    #
    #     (w, h, 3)
    #
    # Pygame buffer:
    #
    #     (h, w, 3)
    destination = destination.transpose(1, 0, 2)

    # Convert the GPU image to a contiguous host-side byte buffer and
    # construct a new 24-bit RGB Pygame surface from the pixel data.
    return frombuffer(
        destination.tobytes(),
        (w, h),
        "RGB"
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
cpdef void heatmap_gpu_inplace(
    object surface_,
    tuple grid_,
    tuple block_,
    bint invert_=False
):
    """
    Apply a heatmap effect to a Pygame surface in place using GPU acceleration.

    The pixel data of `surface_` is accessed as a 3-dimensional RGB array and
    exposed to CuPy for GPU processing. The heatmap transformation is then
    applied directly to the existing pixel buffer, so no new Pygame surface
    is returned.

    Parameters
    ----------
    surface_ : pygame.Surface
        Pygame surface to process. The surface must use either 3 bytes per
        pixel (24-bit RGB) or 4 bytes per pixel (32-bit RGBA).

    grid_ : tuple
        CUDA grid dimensions used to launch the GPU kernel.

    block_ : tuple
        CUDA block dimensions used to launch the GPU kernel.

    invert_ : bool, optional
        If `True`, invert the heatmap mapping. The default is `False`.

    Returns
    -------
    None
        The function modifies `surface_` directly and does not return a
        value.

    Raises
    ------
    TypeError
        If `surface_` is not a :class:`pygame.Surface`.

    ValueError
        If `surface_` does not use 3 or 4 bytes per pixel.

    ValueError
        If the surface width or height is zero.

    ValueError
        If the surface pixel buffer cannot be accessed as a 3-dimensional
        array.

    Notes
    -----
    The Pygame surface pixel buffer is accessed through `pixels3d()`.
    The resulting memory view is exposed to CuPy without explicitly
    duplicating the pixel data.

    The heatmap operation is performed in place, allowing the modified
    GPU data to be reflected directly in the original Pygame surface.
    """

    validate_cuda_parameters(
         surface_,
         block_,
         grid_
     )

    cdef unsigned char[:, :, :] rgb_array

    # Obtain a 3-dimensional view of the surface pixel buffer.
    #
    # pixels3d() provides direct access to the underlying Pygame pixel
    # memory, allowing the GPU operation to update the original surface.
    try:
        rgb_array = pixels3d(surface_)

    except Exception as e:
        raise ValueError(
            f"\nCannot reference `surface_` pixels into a 3D array.\n{e}"
        )

    # Expose the Pygame pixel buffer to CuPy without requesting an
    # additional copy. The resulting CuPy array is used by the GPU
    # implementation while `rgb_array` retains access to the original
    # surface memory.
    cupy_array = cupy.asarray(rgb_array, copy=False)

    # Apply the heatmap transformation using the GPU implementation.
    #
    # `rgb_array` is retained by the call so that the modified data can
    # be synchronized with the original Pygame surface.
    heatmap_cupy_inplace(
        cupy_array,
        rgb_array,
        grid_,
        block_,
        invert_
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
cdef inline void heatmap_cupy_inplace(
    object gpu_array,
    rgb_array,
    tuple grid_,
    tuple block_,
    const bint invert_
):
    """
    Apply a heatmap effect using GPU acceleration and update an RGB array
    in place.

    The input image is processed on the GPU using a CUDA kernel. A temporary
    CuPy destination array is allocated for the processed image, after which
    the individual RGB channels are copied back to `rgb_array`.

    Parameters
    ----------
    gpu_array : cupy.ndarray
        CuPy array containing the input image on the GPU. The first two
        dimensions represent the image dimensions and the third dimension
        contains the three RGB channels.

    rgb_array : unsigned char[:, :, :]
        Writable 3-dimensional memory view containing the original RGB pixel
        data. The processed RGB channels are copied back into this array,
        modifying the underlying image data in place.

    grid_ : tuple
        CUDA grid dimensions used to launch the heatmap kernel.

    block_ : tuple
        CUDA block dimensions used to launch the heatmap kernel.

    invert_ : bint
        If `True`, reverse the heatmap mapping. If `False`, apply the
        standard heatmap mapping.

    Returns
    -------
    None
        The function modifies `rgb_array` in place and does not return a
        value.

    Notes
    -----
    The heatmap transformation itself is performed on the GPU.

    A temporary GPU destination array is used because the CUDA kernel reads
    from `gpu_array` while writing the processed pixels to `destination`.

    After GPU processing has completed, each RGB channel is transferred back
    to the host individually using `.get()` and written into `rgb_array`.

    This function is intended to be used with a writable RGB memory view
    backed by a Pygame surface.
    """

    cdef Py_ssize_t w, h

    # Retrieve the dimensions of the GPU image.
    #
    # The image is represented using the project's width/height indexing
    # convention, with the first two dimensions corresponding to the
    # dimensions passed to the CUDA kernel.
    w, h = (<object>gpu_array).shape[:2]

    # Allocate a temporary GPU destination buffer for the processed image.
    #
    # The buffer contains three unsigned 8-bit channels for RGB data and
    # uses C-contiguous memory layout for efficient CUDA access.
    destination = cupy.empty(
        (w, h, 3),
        dtype=cupy.uint8,
        order='C'
    )

    # Convert the heatmap lookup data to a CuPy array so that it can be
    # accessed directly by the CUDA kernel.
    heatmap_gpu = cupy.asarray(heatmap_array)

    # Launch the CUDA heatmap kernel.
    #
    # The kernel reads the original GPU image from `gpu_array`, applies
    # the heatmap mapping, and writes the resulting RGB pixels into
    # `destination`.
    heatmap_kernel(
        grid_,
        block_,
        (
            destination,
            gpu_array,
            heatmap_gpu,
            f_heatmap,
            int(invert_),
            w,
            h
        )
    )

    # Copy the processed RGB channels from GPU memory back into the
    # writable host-side RGB array.
    #
    # Each `.get()` transfers one complete channel from GPU memory to
    # host memory. Assigning the result to `rgb_array` updates the
    # underlying image buffer in place.
    rgb_array[:, :, 0] = destination[:, :, 0].get()
    rgb_array[:, :, 1] = destination[:, :, 1].get()
    rgb_array[:, :, 2] = destination[:, :, 2].get()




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
cpdef inline predator_gpu(
    object surface_,
    tuple grid_,
    tuple block_,
    unsigned int bloom_smooth    = 50,
    unsigned int bloom_threshold = 50,
    bint inv_colormap            = False,
    int blend                    = pygame.BLEND_RGB_ADD,
    bint bloom_flag              = pygame.BLEND_RGB_ADD
):
    """
    Applies a predator vision effect using GPU acceleration.

    Parameters:
    surface_ (pygame.Surface): The input surface to process.
    grid_ (tuple): Grid dimensions for CUDA kernel execution.
    block_ (tuple): Block dimensions for CUDA kernel execution.
    bloom_smooth (unsigned int, optional): Smoothing factor for bloom effect. Default is 50.
    bloom_threshold (unsigned int, optional): Intensity threshold for bloom effect. Default is 50.
    inv_colormap (bint, optional): Whether to invert the colormap. Default is False.
    blend (int, optional): Blending mode for final rendering. Default is pygame.BLEND_RGB_ADD.
    bloom_flag (bint, optional): Flag to enable bloom effect. Default is pygame.BLEND_RGB_ADD.

    Returns:
    pygame.Surface: Processed surface with the applied predator vision effect.
    """

    cdef Py_ssize_t w, h

    w, h = validate_cuda_parameters(
            surface_,
            block_,
            grid_
        )

    # Apply bloom effect for enhanced lighting and visibility
    shader_bloom_fast1(
        surface_,
        smooth_=bloom_smooth,
        threshold_=bloom_threshold,
        flag_=bloom_flag,
        saturation_=True
    )

    cdef unsigned char [:, :, :] cpu_array

    try:
        # Obtain a 3D pixel view of the surface
        cpu_array = surface_.get_view('3')

    except Exception as e:
        raise ValueError(
            "\nCannot reference source pixels into a 3D array.\n %s " % e
        )

    gpu_array = cupy.asarray(cpu_array)  # Convert to a CuPy GPU array

    # Create a copy of the GPU array to preserve the original data
    gpu_array_copy = gpu_array.copy()
    
    # Apply Sobel edge detection on the copied array
    # sobel_cupy(w, h, gpu_array_copy)

    # Convert the original GPU array to grayscale for further processing
    grayscale_bt709_cupy(gpu_array)

    # Apply a heatmap effect to highlight edges and features
    heatmap_cupy_inplace(
        gpu_array,
        cpu_array,
        grid_,
        block_,
        invert_=inv_colormap
    )

    gpu_array_copy = gpu_array_copy.transpose(1, 0, 2)

    # Convert processed GPU array back to a pygame surface
    surf = frombuffer(
        gpu_array_copy.tobytes(),
        (w, h),
        "RGB"
    )
    
    # Clean up allocated GPU memory
    del gpu_array_copy
    del cpu_array

    # Blend the processed surface onto the original
    surface_.blit(
        surf,
        (0, 0),
        special_flags=blend
    )
    
    return surface_.convert()


# -------------------------------------------------------------------------------------------------------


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
cpdef inline object downscale_surface_gpu(
    object surface_,
    tuple grid_,
    tuple block_,
    const int new_width,
    const int new_height
):
    """
    Downscale a Pygame surface using the GPU.

    The surface pixel data is exposed as a 3D memory view, transferred to
    GPU memory as a contiguous CuPy array, and passed to the GPU downscaling
    function.

    Parameters
    ----------
    surface_ : pygame.Surface
        Source Pygame surface to downscale.

    grid_ : tuple
        CUDA grid dimensions as (grid_x, grid_y).

    block_ : tuple
        CUDA thread-block dimensions as (block_x, block_y).

    new_width : int
        Requested width of the output surface. Must be between 1 and the
        source surface width.

    new_height : int
        Requested height of the output surface. Must be between 1 and the
        source surface height.

    Returns
    -------
    pygame.Surface
        The downscaled Pygame surface returned by the GPU processing
        function.

    Raises
    ------
    ValueError
        If the requested dimensions are outside the source surface bounds,
        or if the surface pixels cannot be exposed as a 3D array.
    """

    cdef Py_ssize_t w, h

    # Validate the Pygame surface and CUDA execution parameters, and
    # retrieve the source surface dimensions.
    w, h = validate_cuda_parameters(
            surface_,
            block_,
            grid_
        )

    # Validate that the requested width is within the source image bounds.
    if new_width > w or new_width < 1:
        raise ValueError(
            f"Argument `new_width` must be between 1 and {w}, "
            f"got {new_width}."
        )

    # Validate that the requested height is within the source image bounds.
    if new_height > h or new_height < 1:
        raise ValueError(
            f"Argument `new_height` must be between 1 and {h}, "
            f"got {new_height}."
        )

    cdef unsigned char [:, :, :] cpu_array

    try:
        # Obtain a 3D memory view exposing the surface pixel data.
        cpu_array = surface_.get_view('3')

    except Exception as e:
        # Report failures when attempting to expose the surface pixels
        # through a 3D memory view while preserving the original exception.
        raise ValueError(
            "\nCannot reference `surface_` "
            "pixels into a 3D array.\n %s " % e
        )

    cdef object gpu_array

    # Transfer the surface pixel data to GPU memory without requesting
    # an unnecessary copy at this stage.
    gpu_array = cupy.asarray(cpu_array, copy=False)

    # Ensure that the GPU array uses a contiguous memory layout required
    # by the CUDA processing function.
    gpu_array = cupy.ascontiguousarray(gpu_array)

    # Pass the GPU pixel array and the requested output dimensions to the
    # GPU downscaling function.
    return downscale_surface_cupy(
        gpu_array,
        grid_,
        block_,
        new_width,
        new_height
    )



# =============================================================================
# CUDA SURFACE DOWNSCALING KERNEL
# =============================================================================
#
# Downscales an RGB image using nearest-neighbor sampling.
#
# Each CUDA thread processes one RGB pixel. The source and destination
# coordinates are calculated using the same indexing scheme used by the
# original implementation.
#
# The kernel avoids temporary per-thread RGB storage and unnecessary
# calculations to reduce instruction and register usage.
#
# =============================================================================

downscale_surface_kernel = cp.RawKernel(
    r'''
    extern "C"

    __global__ __forceinline__ void downscale_surface_kernel(
        unsigned char * destination,
        const unsigned char * source,
        const int w,
        const int h,
        const int w2,
        const int h2
        )
    {
        // Calculate the horizontal and vertical CUDA thread coordinates.
        const unsigned int i =
            blockIdx.x * blockDim.x + threadIdx.x;

        const unsigned int j =
            blockIdx.y * blockDim.y + threadIdx.y;

        // Calculate the vertical scaling ratio.
        const float rj = (float)h2 / (float)h;

        // Calculate the source pixel index.
        const int index1 =
            j * h * 3 +
            i * 3;

        // Calculate the corresponding destination pixel index.
        const int index2 =
            (int)(j * rj) * h2 * 3 +
            (int)(i * rj) * 3;

        // Process only valid image coordinates.
        if (i < h && j < w) {

            // Copy the RGB channels directly from the source
            // to the destination without temporary storage.
            destination[index1 + 0] = source[index2 + 0];
            destination[index1 + 1] = source[index2 + 1];
            destination[index1 + 2] = source[index2 + 2];
        }
    }
    ''',
    'downscale_surface_kernel'
)


@cython.binding(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
@cython.profile(False)
@cython.initializedcheck(False)
@cython.exceptval(check=False)
cdef inline downscale_surface_cupy(
    object gpu_array,
    tuple grid_,
    tuple block_,
    const int w2,
    const int h2
):

    cdef:
        Py_ssize_t w, h

    # Get the width and height of the input image
    w, h = gpu_array.shape[:2]

    # Create an empty destination array on the GPU for the downscaled image
    destination = cupy.zeros((w2, h2, 3), dtype=cupy.uint8)
    destination = cupy.ascontiguousarray(destination)

    # Launch the CUDA kernel to perform the downscaling operation
    downscale_surface_kernel(
        grid_,
        block_,
        (
            destination,
            gpu_array,
            w2,
            h2,
            w,
            h
        )
    )

    destination = destination.transpose(1, 0, 2)

    # Convert the resulting GPU array to an RGB byte buffer and return it
    return frombuffer(
        destination.tobytes(),
        (w2, h2),
        "RGB"
    )














