# Pygame Shaders Library 

<p align="left">
    <img src="https://github.com/yoyoberenguer/PygameShader/blob/main/PygameShaderLogo512x341.png?raw=true">
</p>

[![Python 3.15 Build ](https://github.com/yoyoberenguer/PygameShader/actions/workflows/build.yml/badge.svg?branch=develop)](https://github.com/yoyoberenguer/PygameShader/actions/workflows/build.yml)
<br>
![GitHub stars](https://img.shields.io/github/stars/yoyoberenguer/PygameShader?style=plastic)
![GitHub forks](https://img.shields.io/github/forks/yoyoberenguer/PygameShader?style=plastic)
![GitHub issues](https://img.shields.io/github/issues/yoyoberenguer/PygameShader?style=plastic)
![GitHub License](https://img.shields.io/github/license/yoyoberenguer/PygameShader?style=plastic)
![GitHub last commit](https://img.shields.io/github/last-commit/yoyoberenguer/PygameShader?plastic)
![PyPI Downloads](https://img.shields.io/pypi/dm/PygameShader?style=plastic&color=blue&logo=pypi)

Summary – PygameShader 1.0.12

Version 1.0.12 introduces significant improvements across image processing, GPU acceleration, and memory management.
- Expanded visual effects: New fisheye, median filtering, posterization, CRT, radial lighting, tunnel, sepia, wavelength-based colour processing, and water ripple effects.
- Enhanced GPU processing: Additional CUDA and CuPy functionality, including BT.601/BT.709 grayscale conversion, blue-noise and Bayer dithering, emboss filtering, and GPU colourisation.
- Improved image and buffer management: Better RGBA composition, alpha handling, buffer transposition, pixel-format conversion, memory allocation, image resizing, and contiguity checking.
- Performance and code optimisation: Greater use of low-level memory operations, optimised Cython implementations, improved validation, and reorganised APIs.
Important compatibility note: Version 1.0.12 introduces API changes, including renamed, replaced, and removed functions. Existing applications may require modifications to remain compatible.

Overall, this release expands PygameShader's capabilities while improving performance, GPU processing, and control over image data.

## Installation

### CPU-accelerated shaders (default installation)

Install PygameShader with CPU acceleration:

```bash
pip install PygameShader==1.0.12
```

### CPU- and GPU-accelerated shaders (CUDA support)
To enable GPU acceleration, install PygameShader with its optional GPU dependencies:
```markdown
pip install PygameShader==1.0.12[gpu]
```

### Contributors

Thanks to everyone who contributes to PygameShader!

- ProfessorDragon (https://github.com/ProfessorDragon)

---

<br><br>
<br><br>


<p align="left">
    <img src="https://github.com/yoyoberenguer/PygameShader/blob/main/zoom1.gif?raw=true">
</p>

<p align="left">
    <img src="https://github.com/yoyoberenguer/PygameShader/blob/main/lens.gif?raw=true">
</p>

<p align="left">
    <img src="https://github.com/yoyoberenguer/PygameShader/blob/main/bloom.gif?raw=true">
</p>

<p align="left">
    <img src="https://github.com/yoyoberenguer/PygameShader/blob/main/fire.gif?raw=true">
</p>

<p align="left">
    <img src="https://github.com/yoyoberenguer/PygameShader/blob/main/swirl.gif?raw=true">
</p>

# Pygame Shader Project

**PygameShader** is a **wrapper around the Pygame library**, written in **Python** and **Cython**, 
designed to add **advanced visual effects** to multimedia applications, including **2D games, arcade games, 
and real-time image processing** for video and camera feeds.  

This library extends **Pygame** by enabling developers to apply **shaders** to **sprite textures, surfaces, 
and the entire game display**, significantly enhancing the visual experience with minimal performance overhead.  


## Internal Documentation
**PygameShader** does not include internal Sphinx documentation by default.
However, you can access comprehensive documentation in **English**, **French**, and **Spanish** on the project's GitHub page.
Detailed documentation can be found within the `sphinx` directory of the repository.

The HTML versions of the documentation are located in the following folders:
- French: `Sphinx/_build/html/fr`
- Spanish: `Sphinx/_build/html/es`
- English (default): `Sphinx/_build/html`

## License

GNU GENERAL PUBLIC LICENSE Version 3

Copyright (c) 2019 Yoann Berenguer

---

# GPU Shaders with CUPY & CUDA

Some scripts have been ported to the GPU using **CUPY** and CUDA raw kernels, allowing them to run on NVIDIA graphics cards with a compute capability of **3.0 or higher**. Note that these shaders are compatible **only with NVIDIA chipsets**.

## Requirements

To use the GPU shaders, you must have:
- The `CUPY` library installed on your system.
- The CUDA Toolkit installed. 

For full installation instructions, please refer to the [CUPY installation guide](https://docs.cupy.dev/en/stable/install.html).

## Experimental Status and Performance Considerations

The GPU shaders are still experimental. Their performance is constrained by PCI Express bandwidth due to the volume of data transferred from the CPU to the GPU, especially during real-time rendering.

For an example of real-time rendering of a `pygame.Surface`, check out the `GPU_demo_ripple.py` script in the `Demo` folder.

## Comparison with GLSL

You may wonder how these shaders compare to GLSL (GL Shading Language). While **GLSL** undeniably outperforms CUPY and CUDA in raw graphics performance, CUDA leverages its highly parallelized architecture to accelerate algorithms originally designed for CPU architectures (in Python and Cython).

### Shading Language vs. CUDA

- **GLSL (Shading Language):** Primarily used for graphics rendering.
- **CUDA:** Allows you to run compute shaders without relying on a graphics API and without being tied to a specific language. CUDA programs are compiled into PTX, NVIDIA's equivalent of x86 assembly for the GPU.

For further insights, check out this [excellent post on GPU programming](https://carpentries-incubator.github.io/lesson-gpu-programming/aio/index.html).

## Usage in Python

To import the GPU shaders in your Python code, use:

```python
from PygameShader.shader_gpu import *
```

## Demo

In the PygameShader `Demo` directory 

(press ESC to quit the demo)
`Some demos may require you to move the mouse in order to generate the effects.`

```bash
C:\>python demo_fire.py
C:\>python demo_transition.py
C:\>python demo_wave.py
```
*if cupy and CUDA are installed correctly on your system you can run the GPU shaders*
```bash
C:\>python gpu_chromatic.py
C:\>python gpu_zoom.py
C:\>python gpu_wave.py

```
---

## Installation from pip
Check the link for newest version https://pypi.org/project/PygameShader/

**Supported Python Versions:** `3.6 - 3.15`

| Platform | Supported architectures |
|:---|:---|
| Windows | `x86`, `x86_64` |
| Linux | `x86`, `x86_64` |
| macOS | `x86`, `x86_64` |
```
pip install PygameShader 
```

* Checking the installed version 
  (*Imported module is case sensitive*) 
```python
>>>from PygameShader.shader import __VERSION__
>>>__VERSION__
```
---
## Installation from source code

*Download the source code and decompress the Tar or zip file*
* Linux
```bash
tar -xvf source-1.0.x.tar.gz
cd PygameShader-1.0.x
python3 setup.py bdist_wheel
cd dist 
pip3 install PygameShader-xxxxxx 
```
* Windows 

*Decompress the archive and enter PygameShader directory* 
```bash
python setup.py bdist_wheel 
cd dist
pip install PygameShader-xxxxxx
```

---

## Building Cython & C code 

#### When do you need to compile the cython code ? 

Each time you are modifying any of the pyx files such as 
shader.pyx, shader.pxd, __init__.pxd or any external C code if applicable

1) open a terminal window
2) Go in the main project directory where (shader.pyx & 
   shader.pxd files are located)
3) run : `C:\>python setup_shader.py build_ext --inplace --force`

If you have to compile the code with a specific python 
version, make sure to reference the right python version 
in (`python38 setup_shader.py build_ext --inplace`)

If the compilation fail, refers to the requirement section and 
make sure Cython and a C-compiler are correctly install on your
 system.
- A compiler such visual studio, MSVC, CGYWIN setup correctly on 
  your system.
  - a C compiler for windows (Visual Studio, MinGW etc) install 
  on your system and linked to your Windows environment.
  Note that some adjustment might be needed once a compiler is 
  install on your system, refer to external documentation or 
  tutorial in order to setup this process.e.g :
    
https://devblogs.microsoft.com/python/unable-to-find-vcvarsall-bat/

*Edit the file config.py and check the variable OPENMP.*
*You can enable or disable multi-processing*
```python
# Build the cython code with mutli-processing (OPENMP) 
OPENMP : bool = True
```
*Save the change and build the cython code with the following instruction:*
```bash
C:\PygameShader\PygameShader\python setup_shader.py build_ext --inplace --force
````
*If the project build successfully, the compilation will end up with the following lines*
```
Generating code
Finished generating code
```
If you have any compilation error(s) refer to the section ```Building cython code```, make sure 
your system has the following program & libraries installed. Check also that the code is not 
running in a different thread. 
- Python 
- numpy 
- pygame/pygame-ce
- cython
- setuptools
- cupy
- A C compiler for windows (Visual Studio, MinGW etc)
---
## OPENMP for Linux and Windows

The pip packages (including LINUX architectures i686 and x86_64), are build by default with multiprocessing for 
the CPU's shader. If you need to build the package without multiprocessing, you can change the flag OPENMP  
in the setup.py file such as :

To build the package without multiprocessing (OPENMP=False)


*in the config.py file*
```bash
# True enable the multiprocessing
OPENMP : bool = True
OPENMP_PROC : str = "-fopenmp" 
```
*Then compile the code (e.g : Version 1.0.8, 64-bit python3.7)*
```cmdline
C:\PygameShader\python setup.py bdist_wheel 
cd dist
pip install PygameShader-1.0.8-cp37-cp37m-win_amd64.whl
```

*The same variable `OPENMP` exist also in the setup_config.py file when building the Cython code*

* Building PygameShader package will automatically check and compile the source code, you do not 
need to build manually the Cython code.
---

## Credit
Yoann Berenguer 

## Dependencies :
```
Python 
numpy 
pygame / pygame-ce
cython 
setuptools
*cupy  
```
(*) Used for GPU shader (not compulsory during installation). In order to use the GPU shaders 
you would need to have a NVIDIA graphic card, CUDA and CUPY install sucessfully on your platform. 
