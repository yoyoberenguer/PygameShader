# encoding: utf-8

from multiprocessing import cpu_count

# -----------------------------------------------------------------------------
# PyPI upload target
# -----------------------------------------------------------------------------
# Select the package repository used by the upload script.
#
# True  : upload to TestPyPI (https://test.pypi.org/).
# False : upload to the Python Package Index (https://pypi.org/).
#
# Type    : bool
# Default : True
# -----------------------------------------------------------------------------
TEST_VERSION: bool = False

# -----------------------------------------------------------------------------
# Thread configuration
# -----------------------------------------------------------------------------
# MIN number of worker threads available to CPU shader functions.
#
# Type    : int
# Default : 1
# Valid   : 1 or greater
# -----------------------------------------------------------------------------
MIN_THREAD_NUMBER: int = 1

# -----------------------------------------------------------------------------
# OpenMP configuration
# -----------------------------------------------------------------------------
# Enable or disable OpenMP parallel execution for CPU shader functions.
#
# When enabled (default), shader functions that support OpenMP execute across
# multiple CPU threads. When disabled, all shader functions run on a single
# thread.
#
# Type    : bool
# Default : True
# -----------------------------------------------------------------------------
OPENMP: bool = True

# -----------------------------------------------------------------------------
# OpenMP compiler option
# -----------------------------------------------------------------------------
# Compiler flag used to enable OpenMP support when building C/Cython extensions.
#
# Common values:
#     "-fopenmp"       : Full OpenMP support.
#     "-fopenmp-simd"  : Enable SIMD directives only.
#
# This setting is intended for advanced users who need to customize compiler
# options for specific toolchains or OpenMP implementations.
#
# Type    : str
# Default : "-fopenmp"
# -----------------------------------------------------------------------------
OPENMP_PROC: str = "-fopenmp"

# -----------------------------------------------------------------------------
# Test package version
# -----------------------------------------------------------------------------
# Version identifier used when building and uploading releases to TestPyPI.
#
# The version must conform to PEP 440 and should be incremented before each
# upload, as TestPyPI does not allow an existing version to be overwritten.
#
# Type    : str
# Default : "1.0.34"
# -----------------------------------------------------------------------------
__TVERSION__: str = "1.0.37"

# -----------------------------------------------------------------------------
# Production package version
# -----------------------------------------------------------------------------
# Version identifier used when building and uploading releases to PyPI.
#
# The version must conform to PEP 440 and should be incremented for each
# production release.
#
# Type    : str
# Default : "1.0.12"
# -----------------------------------------------------------------------------
__VERSION__: str = "1.0.12"

# -----------------------------------------------------------------------------
# Cython compilation language
# -----------------------------------------------------------------------------
# Programming language used to compile generated Cython extension modules.
#
# Supported values:
#     "c"   : compile using C.
#     "c++" : compile using C++ (default).
#
# Type    : str
# Default : "c++"
# -----------------------------------------------------------------------------
LANGUAGE: str = "c++"

# -----------------------------------------------------------------------------
# Package version selection
# -----------------------------------------------------------------------------
# Use the TestPyPI version when building a test release.
# Otherwise, keep the production version defined in __VERSION__.
# -----------------------------------------------------------------------------
if TEST_VERSION:
    __VERSION__: str = __TVERSION__


# -----------------------------------------------------------------------------
# Thread count configuration
# -----------------------------------------------------------------------------
# Set the default thread count to the number of available CPU cores.
#
# If the CPU core count cannot be determined, keep the previously configured
# THREAD_NUMBER value.
# -----------------------------------------------------------------------------
try:
    THREAD_NUMBER: int = cpu_count()

except Exception:
    pass