# encoding: utf-8

"""
Setup.py file

Configure the project, build the package and upload the package to PYPI


python_version setup.py sdist bdist_wheel (to include the source)

[TEST PYPI]
%python3_13% -m twine check dist/*
python -m twine upload --repository testpypi dist/*
$env:TWINE_USERNAME = "__token__"
$env:TWINE_PASSWORD = "pypi-YOUR_TESTPYPI_TOKEN"
python -m twine upload --repository testpypi dist/*
repository = https://test.pypi.org/

[PRODUCTION]
repository = https://upload.pypi.org/legacy/
"""
# twine upload --repository testpypi dist/*
# twine upload --repository pypi dist/pygameshader-1.0.xx* --verbose

# Look for PygameShader on TestPyPI.
# Also look on official PyPI for its dependencies, including NumPy.
# %pip3_14% install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ pygameshader==1.0.37
# %pip3_14% install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/  --upgrade pygameshader[gpu]==1.0.37

# dependency inspection Verify the published metadata
# You can inspect what pip believes PygameShader requires:
# %pip3_14% install --dry-run --report install-report.json --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ pygameshader==1.0.35

# python -m pip install --upgrade --only-binary=:all: fastrlock

from Cython.Build import cythonize
import setuptools
from setuptools import Extension
import platform
import warnings
import sys
import subprocess
import shutil
import re
import msvcrt
import os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from config import THREAD_NUMBER, OPENMP, OPENMP_PROC, LANGUAGE, __VERSION__, TEST_VERSION

try:
    import Cython
except ImportError:
    raise ImportError("\n<Cython> library is missing on your system."
                      "\nTry: \n   C:\\pip install Cython")

try:
    import numpy
except ImportError:
    raise ImportError("\n<numpy> library is missing on your system."
                      "\nTry: \n   C:\\pip install numpy")

import os

os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"

try:
    import pygame
except ImportError:
    raise ImportError("\n<pygame> library is missing on your system."
                      "\nTry: \n   C:\\pip install pygame")


def cuda_compiler_version() -> tuple:
    """
    Retrieves the CUDA compiler release and build information using nvcc.

    **Returns:**
        tuple:
            (release, build) if nvcc is available.
            (None, None) otherwise.
    """
    nvcc = shutil.which("nvcc")

    if nvcc is None:
        return None, None

    try:
        result = subprocess.run(
            [nvcc, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True
        )

        release = re.search(r"release\s+([\d.]+)", result.stdout)
        build = re.search(r"Build\s+(.+)", result.stdout)

        return (
            release.group(1) if release else None,
            build.group(1).strip() if build else None
        )

    except (OSError, subprocess.SubprocessError):
        return None, None


def nvidia_driver() -> bool:
    """
    Checks whether an NVIDIA GPU driver is installed and accessible.

    Uses the NVIDIA System Management Interface (nvidia-smi) utility
    to query the NVIDIA driver and determine whether an NVIDIA GPU
    is detected by the operating system.

    **Returns:**
        bool:
            True if the NVIDIA driver is accessible and an NVIDIA GPU
            is detected.
            False if the driver is missing, inaccessible, or no NVIDIA
            GPU is detected.

    **Notes:**
        - Requires the NVIDIA driver and the ``nvidia-smi`` utility.
        - Does not verify CUDA runtime compatibility.
        - Does not guarantee that CuPy can initialize CUDA successfully.
        - Works on Windows and Linux systems with NVIDIA drivers.
    """

    executable = shutil.which("nvidia-smi")

    if executable is None:
        print("NVIDIA driver not detected.")
        return False

    try:
        result = subprocess.run(
            [executable],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False
        )

        if result.returncode == 0:
            print("NVIDIA GPU detected.")
            return True

    except (OSError, subprocess.SubprocessError) as e:
        print(f"NVIDIA driver detection failed: {e}")

    print("NVIDIA GPU unavailable. Using CPU implementation.")
    return False


def cuda_available():
    """
    Checks whether CuPy is installed and CUDA GPU acceleration is available.

    Attempts to import CuPy and queries the CUDA runtime to determine
    whether a compatible NVIDIA GPU and CUDA driver are accessible.

    If CuPy is not installed, CUDA is unavailable, or CUDA initialization
    fails, the function prints an appropriate diagnostic message and
    returns False.

    This function is intended for optional GPU initialization, allowing
    applications to fall back to CPU implementations when CUDA is
    unavailable.

    **Returns:**
        bool:
            True if CuPy is installed and CUDA is available.
            False if CuPy is missing, CUDA is unavailable, or an
            initialization error occurs.

    **Raises:**
        No exceptions are propagated. All exceptions are caught internally.

    **Notes:**
        - Does not require CUDA to be available to execute.
        - Requires a compatible NVIDIA GPU and driver for GPU acceleration.
        - Does not guarantee that every CuPy operation will succeed.
        - Recommended to call once during package initialization rather
          than repeatedly inside performance-critical functions.
    """

    try:
        import cupy

        available = cupy.cuda.is_available()

        if not available:
            print("\n** CUDA is not available on this system **")

        return available

    except ImportError:
        print("\n** CUPY is not installed on your system **")
        return False

    except Exception as e:
        print(f"\n** CUDA initialization failed: {e} **")
        return False


# Initialize CUDA-related configuration variables.
__CUDA = None
__CUDA_VERSION = None
__CUDA_RELEASE = None

# Check whether CuPy can access CUDA.
__CUPY = cuda_available()

if __CUPY:
    import cupy

# Check whether an NVIDIA GPU driver is installed and accessible.
__CUDA = nvidia_driver()

# Retrieve the CUDA compiler version and release information.
if __CUDA:
    __CUDA_VERSION, __CUDA_RELEASE = cuda_compiler_version()

# print(sys.copyright)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ImportWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# version 1.0.1 Yank, latest version 1.0.9
# pypitest latest version 1.0.29

# -----------------------------------------------------------------------------
# Python version compatibility
# -----------------------------------------------------------------------------
# Additional linker arguments passed during extension module compilation.
ext_link_args = ""

# Maximum supported Python minor version (exclusive).
# Example: 14 means Python 3.6 through 3.13 are supported.
max_supported_minor = 16

# Human-readable Python version requirement description.
py_requires = (
    f"PygameShader requires Python 3.6 to 3.{max_supported_minor - 1}"
)

# List of supported Python minor versions.
# Extend this list when adding support for newer Python releases.
supported_minor_versions = list(range(6, max_supported_minor))

# -----------------------------------------------------------------------------
# Python interpreter version detection
# -----------------------------------------------------------------------------
# Retrieve the running Python major and minor version numbers.
# Exit if the interpreter does not expose the expected version information.
# -----------------------------------------------------------------------------
if hasattr(sys, 'version_info'):

    try:
        # Ensure the Python version object provides major and minor attributes.
        if not hasattr(sys.version_info, "major") \
                or not hasattr(sys.version_info, "minor"):
            raise AttributeError

        # Store the interpreter version components for compatibility checks.
        py_major_ver = sys.version_info.major
        py_minor_ver = sys.version_info.minor

    except AttributeError:
        # Abort if Python version information cannot be determined.
        raise SystemExit(py_requires)

else:
    # Abort if the Python runtime does not provide version information.
    raise SystemExit(py_requires)

# -----------------------------------------------------------------------------
# Python version compatibility check
# -----------------------------------------------------------------------------
# Verify that the running interpreter matches the supported Python versions.
# The package currently supports Python 3.x versions listed in
# 'supported_minor_versions'.
# -----------------------------------------------------------------------------
if py_major_ver != 3 or py_minor_ver not in supported_minor_versions:
    raise SystemExit(
        "PygameShader supports Python 3.6 to 3.%s; got Python %s.%s"
        % (
            max_supported_minor - 1,
            py_major_ver,
            py_minor_ver
        )
    )

# -----------------------------------------------------------------------------
# Platform architecture detection
# -----------------------------------------------------------------------------
# Retrieve the system architecture information from the platform module.
# The returned tuple contains:
#     - architecture bit size (e.g. "64bit")
#     - executable format information (e.g. "ELF", "WindowsPE")
# -----------------------------------------------------------------------------
if hasattr(platform, "architecture"):

    arch = platform.architecture()

    # Validate that platform.architecture() returned the expected tuple format.
    if isinstance(arch, tuple):
        proc_arch_bits = arch[0].upper()
        proc_arch_type = arch[1].upper()

    else:
        raise AttributeError(
            "platform.architecture() returned an unexpected value."
        )

else:
    raise AttributeError(
        "Platform module does not provide the 'architecture' attribute."
    )

# -----------------------------------------------------------------------------
# Platform information detection
# -----------------------------------------------------------------------------
# Retrieve basic system information used for platform-specific configuration.
#
# machine_type : CPU architecture identifier (e.g. "AMD64", "X86_64")
# plat         : Full platform description string
#                (e.g. "WINDOWS-10-10.0.19041-SP0")
# system       : Operating system name (e.g. "Windows", "Linux", "Darwin")
# -----------------------------------------------------------------------------
machine_type, plat, system = None, None, None

# Retrieve the machine architecture type.
if hasattr(platform, "machine"):
    machine_type = platform.machine().upper()
else:
    raise AttributeError(
        "The 'platform' module does not provide the 'machine' attribute."
    )

# Retrieve the full platform description.
if hasattr(platform, "platform"):
    plat = platform.platform().upper()
else:
    raise AttributeError(
        "The 'platform' module does not provide the 'platform' attribute."
    )

# Retrieve the operating system name.
if hasattr(platform, "system"):
    system = platform.system()
else:
    raise AttributeError(
        "The 'platform' module does not provide the 'system' attribute."
    )

# -----------------------------------------------------------------------------
# Operating system metadata
# -----------------------------------------------------------------------------
# Initialize platform-specific information used for system identification.
#
# release     : OS release identifier (e.g. "10")
# versioninfo : Detailed OS version information (e.g. "10.0.19041")
# machine     : Machine architecture or identifier (e.g. "AMD64")
# ptype       : Additional platform classification information
#               (e.g. service pack or build details)
# -----------------------------------------------------------------------------
release = None
versioninfo = None
machine = None
ptype = None

# -----------------------------------------------------------------------------
# Windows platform detection and compiler configuration
# -----------------------------------------------------------------------------
# Retrieve Windows version metadata and configure MSVC compiler options.
# -----------------------------------------------------------------------------

if plat.startswith("WINDOWS"):

    # Retrieve Windows version information:
    # release     : Windows release identifier (e.g. "10")
    # versioninfo : Full Windows version string (e.g. "10.0.19041")
    # machine     : Architecture identifier
    # ptype       : Additional platform information (e.g. service pack)
    if hasattr(platform, "win32_ver"):

        win_ver = platform.win32_ver()

        if isinstance(win_ver, tuple):

            # Validate the returned tuple contains the expected fields.
            if len(win_ver) >= 3:
                release, versioninfo, machine = win_ver[:3]
                ptype = win_ver[3] if len(win_ver) > 3 else None

            else:
                raise ValueError(
                    "platform.win32_ver() returned fewer than 3 values."
                )

        else:
            raise TypeError(
                "platform.win32_ver() must return a tuple."
            )

    else:
        raise AttributeError(
            "The 'platform' module does not provide the 'win32_ver' attribute."
        )

    # MSVC compiler options for Windows extension builds.
    ext_compile_args = [

        # Enable OpenMP support.
        # Allows the use of OpenMP directives for parallel execution.
        # Added only when OPENMP is enabled.
        "/openmp" if OPENMP else "",

        # Enable automatic loop parallelization.
        # Allows the compiler to analyze and parallelize suitable loops.
        # Note: This option is primarily associated with Intel compilers and may
        # not be supported by all MSVC versions.
        "/Qpar",

        # Use an aggressive floating-point optimization model.
        # Improves performance by allowing relaxed IEEE floating-point rules.
        # May produce slightly different numerical results.
        "/fp:fast",

        # Optimize generated code for execution speed.
        # Enables compiler optimizations such as inlining, code motion, and
        # loop optimizations.
        "/O2",

        # Omit frame pointers where possible.
        # Reduces overhead and may improve performance.
        # Note: This can make debugging and stack tracing more difficult.
        "/Oy",

        # Favor execution speed over code size.
        # Generates faster code at the expense of potentially larger binaries.
        "/Ot",

        # Compiler warning level.
        # Level 1 enables basic compiler warnings.
        # Higher levels provide more detailed diagnostics.
        "/W1",

        # Compile using the C++17 language standard.
        # Enables C++17 language features for extension modules.
        # /std:c++14   → C++14
        # /std:c++17   → C++17
        # /std:c++20   → C++20
        # /std:c++latest → latest supported C++ features
        "/std:c++latest",

        # Enable auto-vectorization.
        # Allows the compiler to use SIMD instructions where possible.
        # "/arch:AVX2",

        # Enable whole program optimization.
        # Allows cross-module optimization.
        "/GL",

        # Enable function-level linking.
        # Removes unused code during linking.
        "/Gy",
        # Enable intrinsic functions.
        # Replaces some function calls with CPU instructions.
        "/Oi"

    ]


# -----------------------------------------------------------------------------
# Linux platform detection and compiler configuration
# -----------------------------------------------------------------------------
# Retrieve Linux system metadata and configure GCC/Clang compiler options.
# -----------------------------------------------------------------------------

elif plat.startswith("LINUX"):

    # Retrieve libc information:
    # release     : libc implementation name
    # versioninfo : libc version
    # machine     : architecture identifier (if provided)
    if hasattr(platform, "libc_ver"):

        libc_info = platform.libc_ver()

        if len(libc_info) == 3:
            release, versioninfo, machine = libc_info

    # Configure compiler options with or without OpenMP support.
    if OPENMP:

        ext_compile_args = [
            "-DPLATFORM=linux",

            # Select target architecture.
            "-march=i686" if proc_arch_bits == "32BIT" else "-march=x86-64",

            # Generate 32-bit or 64-bit binaries.
            "-m32" if proc_arch_bits == "32BIT" else "-m64",

            # Enable high-level compiler optimizations.
            "-O3",

            # Enable fast floating-point optimizations.
            "-ffast-math",

            # Increase compiler variable tracking limit for large builds.
            "--param=max-vartrack-size=1500000",

            # Enable compiler warnings.
            "-Wall",

            # Enable OpenMP support.
            OPENMP_PROC,

            # Link statically where supported.
            "-static"
        ]

        # OpenMP runtime linker option.
        ext_link_args = [OPENMP_PROC]

    else:

        ext_compile_args = [
            "-DPLATFORM=linux",

            # Select target architecture.
            "-march=i686" if proc_arch_bits == "32BIT" else "-march=x86-64",

            # Generate 32-bit or 64-bit binaries.
            "-m32" if proc_arch_bits == "32BIT" else "-m64",

            # Enable high-level compiler optimizations.
            "-O3",

            # Enable fast floating-point optimizations.
            "-ffast-math",

            # Enable compiler warnings.
            "-Wall",

            # Link statically where supported.
            "-static",

            # Increase compiler variable tracking limit for large builds.
            "--param=max-vartrack-size=1500000"
        ]

        ext_link_args = ""


# -----------------------------------------------------------------------------
# macOS platform detection and compiler configuration
# -----------------------------------------------------------------------------
# Retrieve macOS version metadata and configure Clang compiler options.
# -----------------------------------------------------------------------------

elif plat.startswith("MACOS") or plat.startswith("DARWIN"):

    # Retrieve macOS version information:
    # release     : macOS release version
    # versioninfo : detailed macOS version information
    # machine     : architecture identifier
    if hasattr(platform, "mac_ver"):

        mac_info = platform.mac_ver()

        if len(mac_info) == 3:
            release, versioninfo, machine = mac_info

    # Configure compiler options with optional OpenMP support.
    if OPENMP:

        ext_compile_args = [

            # Identify target platform.
            "-DPLATFORM=Darwin",

            # Select target architecture.
            "-march=i686" if proc_arch_bits == "32BIT" else "-march=x86-64",

            # Generate 32-bit or 64-bit binaries.
            "-m32" if proc_arch_bits == "32BIT" else "-m64",

            # Enable high-level optimization.
            "-O3",

            # Enable fast floating-point optimizations.
            "-ffast-math",

            # Enable compiler warnings.
            "-Wall",

            # Enable OpenMP support.
            OPENMP_PROC
        ]

        # OpenMP runtime linker option.
        ext_link_args = [OPENMP_PROC]

    else:

        ext_compile_args = [

            # Identify target platform.
            "-DPLATFORM=Darwin",

            # Select target architecture.
            "-march=i686" if proc_arch_bits == "32BIT" else "-march=x86-64",

            # Generate 32-bit or 64-bit binaries.
            "-m32" if proc_arch_bits == "32BIT" else "-m64",

            # Enable high-level optimization.
            "-O3",

            # Enable fast floating-point optimizations.
            "-ffast-math",

            # Enable compiler warnings.
            "-Wall"
        ]

        ext_link_args = ""

# -----------------------------------------------------------------------------
# Unsupported platform
# -----------------------------------------------------------------------------
# Abort the build if the current operating system is not supported.
# -----------------------------------------------------------------------------

else:
    print("\n" + "=" * 70)
    print("SYSTEM IDENTIFICATION")
    print("=" * 70)

    print(f"{'SYSTEM':<24}: {system}")
    print(f"{'SYSTEM VERBOSE':<24}: {plat}")
    print(f"{'SYSTEM VERSION':<24}: {release or 'Undetermined'}")
    print(f"{'ARCHITECTURE':<24}: {proc_arch_bits}")

    raise ValueError(
        "PygameShader can only be built on Windows, Linux, or macOS."
    )

# -----------------------------------------------------------------------------
# Build configuration summary
# -----------------------------------------------------------------------------
# Display detected system information, compiler settings, and build options.
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("COMPILATION CONFIGURATION")
print("=" * 70)

print(f"{'SYSTEM':<24}: {system}")
print(f"{'SYSTEM VERBOSE':<24}: {plat}")
print(f"{'SYSTEM VERSION':<24}: {release or 'Undetermined'}")
print(f"{'ARCHITECTURE':<24}: {proc_arch_bits}")
print(f"{'LANGUAGE':<24}: {LANGUAGE}")
print(f"{'COMPILER FLAGS':<24}: {ext_compile_args}")
print(f"{'LINKER FLAGS':<24}: {ext_link_args or 'None'}")

print(f"{'OPENMP':<24}: {'Enabled' if OPENMP else 'Disabled'}")
print(f"{'OPENMP FLAG':<24}: {OPENMP_PROC if OPENMP else f'{OPENMP_PROC} (ignored)'}")

if OPENMP:
    print(f"{'MAX THREADS':<24}: {THREAD_NUMBER}")

# -----------------------------------------------------------------------------
# Python build environment
# -----------------------------------------------------------------------------
# Display the Python interpreter and installed dependency versions.
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("PYTHON BUILD ENVIRONMENT")
print("=" * 70)

print(f"{'PYTHON VERSION':<24}: {sys.version.split()[0]}")
print(f"{'SETUPTOOLS VERSION':<24}: {setuptools.__version__}")
print(f"{'CYTHON VERSION':<24}: {Cython.__version__}")
print(f"{'NUMPY VERSION':<24}: {numpy.__version__}")
print(f"{'PYGAME VERSION':<24}: {pygame.__version__}")

# -----------------------------------------------------------------------------
# GPU environment
# -----------------------------------------------------------------------------
# Display CuPy, NVIDIA driver, and CUDA Toolkit information.
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("GPU ENVIRONMENT")
print("=" * 70)

print(f"{'CUPY':<24}: {'Available' if __CUPY else 'Unavailable'}")

if __CUPY:
    print(f"{'CUPY VERSION':<24}: {cupy.__version__}")

print(f"{'NVIDIA DRIVER':<24}: {'Detected' if __CUDA else 'Not detected'}")

if __CUDA:
    print(f"{'CUDA TOOLKIT RELEASE':<24}: {__CUDA_RELEASE or 'Undetermined'}")
    print(f"{'CUDA COMPILER BUILD':<24}: {__CUDA_VERSION or 'Undetermined'}")
else:
    print(f"{'CUDA TOOLKIT':<24}: Not checked (no NVIDIA driver detected)")

# -----------------------------------------------------------------------------
# SDL environment
# -----------------------------------------------------------------------------
# Display the SDL version used by Pygame.
# -----------------------------------------------------------------------------

try:
    sdl_version = ".".join(map(str, pygame.version.SDL))
    print(f"{'SDL VERSION':<24}: {sdl_version}")
except (AttributeError, TypeError):
    print(f"{'SDL VERSION':<24}: Undetermined")

# -----------------------------------------------------------------------------
# PygameShader version
# -----------------------------------------------------------------------------
# Identify the package version being compiled.
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)

if TEST_VERSION:
    print(f"BUILDING PYGAMESHADER TEST VERSION: {__VERSION__}")
else:
    print(f"BUILDING PYGAMESHADER VERSION: {__VERSION__}")

print("=" * 70)

# -----------------------------------------------------------------------------
# GPU installation information
# -----------------------------------------------------------------------------

print(
    "\nGPU SHADERS INFORMATION\n"
    "To use PygameShader GPU shaders, CuPy and a compatible NVIDIA CUDA\n"
    "environment must be available.\n\n"
    "The CUDA Toolkit compiler (nvcc) is required when compiling custom\n"
    "CUDA code, but is not necessarily required for normal CuPy execution.\n\n"
    "For installation instructions, visit:\n"
    "https://docs.cupy.dev/en/stable/install.html\n\n"
    "To check the installed CUDA compiler version, run:\n"
    "nvcc --version\n"
)

if os.environ.get("CI") != "true":

    print("Ready to start PygameShader compilation.")
    input("Press CTRL+C to abort or ENTER to continue.")

    try:
        input()
    except KeyboardInterrupt:
        print("\nCompilation cancelled by user.")
        raise SystemExit(1)

print("\nStarting compilation...\n")

setuptools.setup(
    name="pygameshader",
    version=__VERSION__,
    author="Yoann Berenguer",
    author_email="yoyoberenguer@hotmail.com",
    description="Pygame effects for 2D video game and arcade game",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yoyoberenguer/PygameShader",

    # -------------------------------------------------------------------------
    # Package configuration
    # -------------------------------------------------------------------------

    packages=["PygameShader"],

    # -------------------------------------------------------------------------
    # Cython extensions
    # -------------------------------------------------------------------------

    ext_modules=cythonize(
        module_list=[
            Extension(
                "PygameShader.shader",
                ["PygameShader/shader.pyx"],
                include_dirs=[numpy.get_include()],
                extra_compile_args=ext_compile_args,
                extra_link_args=ext_link_args,
                language=LANGUAGE,
                define_macros=[
                    ("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")
                ],
            ),
            Extension(
                "PygameShader.misc",
                ["PygameShader/misc.pyx"],
                include_dirs=[numpy.get_include()],
                extra_compile_args=ext_compile_args,
                extra_link_args=ext_link_args,
                language=LANGUAGE,
                define_macros=[
                    ("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")
                ],
            ),
            Extension(
                "PygameShader.gaussianBlur5x5",
                ["PygameShader/gaussianBlur5x5.pyx"],
                include_dirs=[numpy.get_include()],
                extra_compile_args=ext_compile_args,
                extra_link_args=ext_link_args,
                language=LANGUAGE,
                define_macros=[
                    ("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")
                ],
            ),
            Extension(
                "PygameShader.Palette",
                ["PygameShader/Palette.pyx"],
                include_dirs=[numpy.get_include()],
                extra_compile_args=ext_compile_args,
                extra_link_args=ext_link_args,
                language=LANGUAGE,
                define_macros=[
                    ("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")
                ],
            ),
            Extension(
                "PygameShader.shader_gpu",
                ["PygameShader/shader_gpu.pyx"],
                include_dirs=[numpy.get_include()],
                extra_compile_args=ext_compile_args,
                extra_link_args=ext_link_args,
                language=LANGUAGE,
                define_macros=[
                    ("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")
                ],
            ),
            Extension(
                "PygameShader.BurstSurface",
                ["PygameShader/BurstSurface.pyx"],
                include_dirs=[numpy.get_include()],
                extra_compile_args=ext_compile_args,
                extra_link_args=ext_link_args,
                language=LANGUAGE,
                define_macros=[
                    ("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")
                ],
            ),
            Extension(
                "PygameShader.BlendFlags",
                ["PygameShader/BlendFlags.pyx"],
                include_dirs=[numpy.get_include()],
                extra_compile_args=ext_compile_args,
                extra_link_args=ext_link_args,
                language=LANGUAGE,
                define_macros=[
                    ("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")
                ],
            ),
            Extension(
                "PygameShader.Sprites",
                ["PygameShader/Sprites.pyx"],
                include_dirs=[numpy.get_include()],
                extra_compile_args=ext_compile_args,
                extra_link_args=ext_link_args,
                language=LANGUAGE,
                define_macros=[
                    ("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")
                ],
            ),
            Extension(
                "PygameShader.PygameTools",
                ["PygameShader/PygameTools.pyx"],
                include_dirs=[numpy.get_include()],
                extra_compile_args=ext_compile_args,
                extra_link_args=ext_link_args,
                language=LANGUAGE,
                define_macros=[
                    ("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")
                ],
            ),
            Extension(
                "PygameShader.RGBConvert",
                ["PygameShader/RGBConvert.pyx"],
                include_dirs=[numpy.get_include()],
                extra_compile_args=ext_compile_args,
                extra_link_args=ext_link_args,
                language=LANGUAGE,
                define_macros=[
                    ("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")
                ],
            ),
            Extension(
                "PygameShader.Fire",
                ["PygameShader/Fire.pyx"],
                include_dirs=[numpy.get_include()],
                extra_compile_args=ext_compile_args,
                extra_link_args=ext_link_args,
                language=LANGUAGE,
                define_macros=[
                    ("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")
                ],
            ),
            Extension(
                "PygameShader.diags",
                ["PygameShader/diags.pyx"],
                include_dirs=[numpy.get_include()],
                extra_compile_args=ext_compile_args,
                extra_link_args=ext_link_args,
                language=LANGUAGE,
                define_macros=[
                    ("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")
                ],
            ),

            # Optional extension:
            # Extension(
            #     "PygameShader.SpriteSheet",
            #     ["PygameShader/SpriteSheet.pyx"],
            #     extra_compile_args=ext_compile_args,
            #     extra_link_args=ext_link_args,
            #     language=LANGUAGE,
            #     define_macros=[
            #         ("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")
            #     ],
            # ),
        ],
        quiet=True,
    ),

    include_dirs=[numpy.get_include()],
    license="GPL-3.0-only",

    # -------------------------------------------------------------------------
    # Package classifiers
    # -------------------------------------------------------------------------

    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "Intended Audience :: End Users/Desktop",
        "Operating System :: Microsoft :: Windows",
        "Operating System :: POSIX :: Linux",
        "Operating System :: POSIX",
        "Operating System :: MacOS",
        "Programming Language :: Cython",
        "Programming Language :: C",
        "Programming Language :: C++",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Programming Language :: Python :: 3.15",
        "Topic :: Software Development :: Libraries :: pygame",
        "Topic :: Software Development :: Build Tools",
    ],

    # -------------------------------------------------------------------------
    # Runtime dependencies
    # -------------------------------------------------------------------------

    install_requires=[
        "numpy>=2.5.5",
        "pygame-ce>=2.5.8"
    ],

    extras_require={
        "gpu": [
            "cupy-cuda12x>=14.2.0"
        ]
    },


    python_requires=">=3.14",
    platforms=["Windows"],
    include_package_data=True,

    # -------------------------------------------------------------------------
    # Additional package files
    # -------------------------------------------------------------------------

    data_files=[
        (
            "./lib/site-packages/PygameShader",
            [
                "LICENSE",
                "MANIFEST.in",
                "pyproject.toml",
                "README.md",
                "PygameShaderLogo512x341.png",
                "requirements.txt",
                "PygameShader/__init__.py",
                "PygameShader/__init__.pxd",
                "PygameShader/Dithering.py",
                "PygameShader/setup_shader.py",
                "PygameShader/BlendFlags.pxd",
                "PygameShader/BlendFlags.pyx",
                "PygameShader/shader.pyx",
                "PygameShader/shader.pxd",
                "PygameShader/misc.pyx",
                "PygameShader/misc.pxd",
                "PygameShader/gaussianBlur5x5.pyx",
                "PygameShader/gaussianBlur5x5.pxd",
                "PygameShader/Palette.pyx",
                "PygameShader/Palette.pxd",
                "PygameShader/PygameTools.pyx",
                "PygameShader/PygameTools.pxd",
                "PygameShader/shader_gpu.pyx",
                "PygameShader/shader_gpu.pxd",
                "PygameShader/config.py",
                "PygameShader/BurstSurface.pxd",
                "PygameShader/BurstSurface.pyx",
                "PygameShader/Sprites.pxd",
                "PygameShader/Sprites.pyx",
                "PygameShader/RGBConvert.pyx",
                "PygameShader/RGBConvert.pxd",
                "PygameShader/Fire.pyx",
                "PygameShader/Fire.pxd",
                "PygameShader/diags.pyx",
                "PygameShader/diags.pxd",
            ],
        ),
        (
            "./lib/site-packages/PygameShader/Include",
            [
                "PygameShader/Include/Shaderlib.c",
                "PygameShader/Include/median_histogram.c",
            ],
        ),
        (
            "./lib/site-packages/PygameShader/tests",
            [
                "PygameShader/tests/test_shader.py",
                "PygameShader/tests/__init__.py",
            ],
        ),
        (
            "./lib/site-packages/PygameShader/Assets",
            [
                "PygameShader/Assets/Aliens.jpg",
                "PygameShader/Assets/alpha.png",
                "PygameShader/Assets/Aura3.png",
                "PygameShader/Assets/background.jpg",
                "PygameShader/Assets/background.webp",
                "PygameShader/Assets/background2.jpg",
                "PygameShader/Assets/Bokeh__Lens_Dirt_38.jpg",
                "PygameShader/Assets/Bokeh__Lens_Dirt_46.jpg",
                "PygameShader/Assets/Bokeh__Lens_Dirt_50.jpg",
                "PygameShader/Assets/Bokeh__Lens_Dirt_54.jpg",
                "PygameShader/Assets/Bokeh__Lens_Dirt_67.jpg",
                "PygameShader/Assets/Bokeh__Lens_Dirt_9.jpg",
                "PygameShader/Assets/city.jpg",
                "PygameShader/Assets/ES_WaterDrip1.wav",
                "PygameShader/Assets/ES_WaterDrip2.wav",
                "PygameShader/Assets/ES_WaterDrip3.wav",
                "PygameShader/Assets/film_strip2.png",
                "PygameShader/Assets/firepit.ogg",
                "PygameShader/Assets/img.jpg",
                "PygameShader/Assets/jump_flight.ogg",
                "PygameShader/Assets/Parrot.jpg",
                "PygameShader/Assets/predator.ogg",
                "PygameShader/Assets/px.png",
                "PygameShader/Assets/Radial4.png",
                "PygameShader/Assets/Radial8.png",
                "PygameShader/Assets/redvignette.png",
                "PygameShader/Assets/space1.jpg",
                "PygameShader/Assets/space1_alpha.jpg",
                "PygameShader/Assets/space2.jpg",
                "PygameShader/Assets/space2_seamless_alpha.jpg",
                "PygameShader/Assets/space3.jpg",
                "PygameShader/Assets/space5.jpg",
                "PygameShader/Assets/space7.jpg",
                "PygameShader/Assets/teslaColor03_m.png",
                "PygameShader/Assets/vision_swap.ogg",
            ],
        ),
        (
            "./lib/site-packages/PygameShader/Demo",
            [
                "PygameShader/Demo/__init__.py",
                "PygameShader/Demo/cloud_smoke_effect.py",
                "PygameShader/Demo/demo_bloom.py",
                "PygameShader/Demo/demo_bloom_mask.py",
                "PygameShader/Demo/demo_burst.py",
                "PygameShader/Demo/demo_burst_exp.py",
                "PygameShader/Demo/demo_cartoon.py",
                "PygameShader/Demo/demo_chromatic.py",
                "PygameShader/Demo/demo_fire.py",
                "PygameShader/Demo/demo_fire_border.py",
                "PygameShader/Demo/demo_fisheye.py",
                "PygameShader/Demo/demo_glitch.py",
                "PygameShader/Demo/demo_hsl.py",
                "PygameShader/Demo/demo_hsv.py",
                "PygameShader/Demo/demo_light.py",
                "PygameShader/Demo/demo_magnifier.py",
                "PygameShader/Demo/demo_predator.py",
                "PygameShader/Demo/demo_rain.py",
                "PygameShader/Demo/demo_ripple.py",
                "PygameShader/Demo/demo_ripple_seabed.py",
                "PygameShader/Demo/demo_ripple_seabed1d.py",
                "PygameShader/Demo/demo_scroll.py",
                "PygameShader/Demo/demo_scroll_32bit.py",
                "PygameShader/Demo/demo_transition.py",
                "PygameShader/Demo/demo_transition_inplace.py",
                "PygameShader/Demo/demo_tunnel.py",
                "PygameShader/Demo/demo_wave.py",
                "PygameShader/Demo/demo_wave_static.py",
                "PygameShader/Demo/demo_zoom.py",
                "PygameShader/Demo/Fire_and_smoke.py",
                "PygameShader/Demo/fire_subsurface.py",
                "PygameShader/Demo/GPU_cartoon.py",
                "PygameShader/Demo/GPU_chromatic.py",
                "PygameShader/Demo/GPU_demo_ripple.py",
                "PygameShader/Demo/GPU_fisheye.py",
                "PygameShader/Demo/GPU_hsl.py",
                "PygameShader/Demo/GPU_hsv.py",
                "PygameShader/Demo/GPU_light.py",
                "PygameShader/Demo/GPU_testing.py",
                "PygameShader/Demo/GPU_wave.py",
                "PygameShader/Demo/GPU_zoom.py",
            ],
        ),
    ],

    # -------------------------------------------------------------------------
    # Project URLs
    # -------------------------------------------------------------------------

    project_urls={
        "Bug Reports": "https://github.com/yoyoberenguer/PygameShader/issues",
        "Source": "https://github.com/yoyoberenguer/PygameShader",
    },
)
