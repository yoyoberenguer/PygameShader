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

 Copyright (C) 2007 Free Software Foundation, Inc. <https://fsf.org/>
 Everyone is permitted to copy and distribute verbatim copies
 of this license document, but changing it is not allowed.

Copyright Yoann Berenguer
"""


try:
    cimport numpy as np

except ImportError:
    raise ImportError("\n<numpy> library is missing on your system."
          "\nTry: \n   C:\\pip install numpy on a window command prompt.")

np.import_array()
try:
    cimport cupy as cp

except ImportError:
    raise ImportError("\n<cupy> library is missing on your system."
          "\nTry: \n   C:\\pip install cupy on a window command prompt.")


except ImportError:
    raise ImportError("\n<cupy> library is missing on your system."
          "\nTry: \n   C:\\pip install cupy on a window command prompt.")


cdef extern from 'Include/Shaderlib.c':

    float fmax_rgb_value(float red, float green, float blue)nogil;
    float fmin_rgb_value(float red, float green, float blue)nogil;
    float hue_to_rgb(float m1, float m2, float hue)nogil;
    int *quickSort(int arr[], int low, int high)nogil;
    double *my_sort(double buffer[], int filter_size)nogil;
    rgb_color_int wavelength_to_rgb(int wavelength, float gamma)nogil;

    struct rgb_color_int:
        int r;
        int g;
        int b;

    struct hsl:
        float h
        float s
        float l


cpdef long long int get_gpu_free_mem()

cpdef long long int get_gpu_maxmem()

cpdef str get_gpu_pci_bus_id()

cpdef str get_compute_capability()

cpdef unsigned int get_max_grid_per_block()

cdef list get_divisors(
    const unsigned int n
)

cpdef grid_block(
    const Py_ssize_t w,
    const Py_ssize_t h
)

cpdef grid_and_block_info(
    const Py_ssize_t w,
    const Py_ssize_t h
)

cpdef object invert_gpu(object surface_)

cpdef void invert_gpu_inplace(surface_)

cpdef void invert_buffer_gpu(
    unsigned char [::1] bgr_array
)

cpdef void invert_rgb_array_inplace(
    rgb_array
)


cpdef object sepia_gpu(surface_)

cdef void sepia_cupy(gpu_array_)

cpdef void sepia_rgb_array_gpu(rgb_array)

cpdef void sepia_buffer_gpu(
    tuple grid_,
    tuple block_,
    const Py_ssize_t w,
    const Py_ssize_t h,
    unsigned char [::1] bgr_array,
    bint format_32 = *
)




cpdef object bpf_gpu(
    surface_,
    unsigned char threshold_ = *
)


cdef void bpf_cupy(
    gpu_array_,
    const unsigned char threshold_
)

cpdef void bpf_inplace_gpu(
    tuple grid_,
    tuple block_,
    surface_,
    unsigned char threshold_ = *
)



cdef void bpf_inplace_cupy(
    tuple grid_,
    tuple block_,
    const unsigned int w,
    const unsigned int h,
    gpu_array_,
    const unsigned char threshold_,
    const unsigned char bytesize
)


cpdef void bpf_buffer_gpu(
    tuple grid,
    tuple block,
    const Py_ssize_t w,
    const Py_ssize_t h,
    unsigned char [::1] bgr_array,
    const unsigned char bytesize,
    unsigned char threshold_ = *,
    bint format_32 = *
)


cpdef object grayscale_bt601_gpu(object surface_)

cdef void grayscale_bt601_cupy(gpu_array_)

cpdef object grayscale_bt709_gpu(object surface_)

cdef void grayscale_bt709_cupy(gpu_array_)



cpdef object median_generic_filter_gpu(
    object surface_,
    unsigned int size_ = *
)

cdef object median_generic_filter_cupy(
        gpu_array,
        unsigned char filter_size=*
)

cpdef object median_filter_gpu(
    object surface_,
    unsigned int size_ = *
)

cdef void median_filter_cupy(
    gpu_array_,
    unsigned int size_ = *
)





cpdef object gaussian_5x5_gpu(
    object surface_,
    unsigned char times = *
)

cdef void gaussian_5x5_cupy(
    gpu_array_,
    const unsigned char times
)



cpdef object gaussian_3x3_gpu(
    object surface_,
    unsigned char times = *
)

cdef void gaussian_3x3_cupy(
    gpu_array_,
    const unsigned char times
)


cpdef object sobel_gpu(object surface_)

cdef void sobel_cupy(gpu_array_)


cpdef object prewitt_gpu(object surface_)

cdef void prewitt_cupy(
    const Py_ssize_t w,
    const Py_ssize_t h,
    gpu_array_)

cpdef object canny_gpu(object surface_)

cdef void canny_cupy(
    const Py_ssize_t w,
    const Py_ssize_t h,
    gpu_array_)



cpdef object color_reduction_gpu(
    object surface_,
    int color_number = *
)

cdef void color_reduction_cupy(
    const Py_ssize_t w,
    const Py_ssize_t h,
    gpu_array_,
    const int color_number
)




cpdef object hsv_gpu(
    object surface_,
    const float val_,
    tuple grid_ = *,
    tuple block_ = *
)
cdef void hsv_cupy(
    gpu_array,
    tuple grid_,
    tuple block_,
    const float val_,
    const Py_ssize_t w,
    const Py_ssize_t h
)

cdef tuple mult_downscale_gpu(
    object gpu_array,
    bint x2,
    bint x4,
    bint x8,
    bint x16
)

# cpdef object zoom_in_gpu(object surface, int w, int h)
# cpdef object upscale_gpu(object gpu_array_, int w, int h)

# ------------------ BLOOM ------------------

cdef void bpf_c(
    object gpu_array_,
    unsigned char threshold_=*
)

cdef void gaussian_3x3_c(
    object gpu_array_
)


cdef void gaussian_5x5_c(
    object gpu_array_
)


cdef object upscale_c(
    object gpu_array_,
    Py_ssize_t new_width,
    Py_ssize_t new_height,
    unsigned char order_=*
)

cpdef object bloom_gpu(
    object surface_,
    unsigned char threshold_ = *,
    bint fast_ = *,
    unsigned int flag_ = *,
    unsigned short int factor_ = *
    )

cpdef bloom_array(
        gpu_array_,
        unsigned int threshold_ = *,
        bint fast_ = *,
        int flag_  = *,
        mask_ = *
)
# ----------------------------------------------

cpdef object cartoon_gpu(
    object surface_,
    unsigned char sobel_threshold_ = *,
    unsigned char median_kernel_   = *,
    unsigned int color_ = *,
    bint contour_        = *,
    unsigned char flag_  = *
)

cdef void canny_cupy_c(object gpu_array_)

cdef void sobel_cupy_c(object gpu_array_)

cdef void median_cupy_c(
    object gpu_array_,
    unsigned char size_=*
)

cdef object color_reduction_cupy_c(
    object gpu_array_,
    int color_number
)


cdef object cartoon_cupy(
    object surface_,
    unsigned char sobel_threshold_,
    unsigned char median_kernel_,
    unsigned int color_,
    bint contour_,
    unsigned char flag_
)


cpdef object blending_gpu(
    object source_,
    object destination_,
    const float percentage_
)


cpdef object sharpen_gpu(
    object surface_,
    unsigned char repeat = *
)


cpdef object sharpen1_gpu(
    object surface_,
    tuple grid_,
    tuple block_
)


cpdef tuple ripple_effect_gpu(
    tuple grid,
    tuple block,
    const Py_ssize_t w,
    const Py_ssize_t h,
    object previous,
    object current,
    object texture_array,
    object background_array,
    const float dispersion,
    const float visual_distortion
)

cpdef object mirroring_gpu(
    object surface_,
    tuple grid_,
    tuple block_,
    bint format_ = *
)

cdef mirroring_cupy(
    const Py_ssize_t w,
    const Py_ssize_t h,
    object gpu_array_,
    tuple grid_,
    tuple block_,
    bint format_=*)


cpdef object saturation_gpu(
    object surface_,
    tuple grid_,
    tuple block_,
    float val_ = *
)
cdef object saturation_cupy(
    const Py_ssize_t w,
    const Py_ssize_t h,
    cupy_array,
    tuple grid_,
    tuple block_,
    float val_ = *
)


cpdef object bilateral_gpu(
    object surface_,
    const unsigned int kernel_size_
)


cdef object bilateral_cupy(
    const Py_ssize_t w,
    const Py_ssize_t h,
    object gpu_array_,
    const unsigned int kernel_size_
)


cpdef object emboss3x3_gpu(object surface_)

cdef object emboss3x3_cupy(
    const Py_ssize_t w,
    const Py_ssize_t h,
    object gpu_array_
)



cpdef tuple area24_gpu(
    const int x, 
    const int y,
    object background_rgb,
    object mask_alpha,
    float intensity=*,
    color=*
)

cpdef object brightness_gpu(
    object surface_,
    const float brightness_factor,
    tuple grid_,
    tuple block_
)


cdef object brightness_cupy(
    object cupy_array,
    tuple grid_,
    tuple block_,
    const float brightness_factor,
    const Py_ssize_t w,
    const Py_ssize_t h
)

cpdef hsl_gpu(
    surface_,
    const float val_,
    tuple grid_  = *,
    tuple block_ = *
)
cdef void hsl_cupy(
    gpu_array,
    tuple grid_,
    tuple block_,
    const float val_,
    const Py_ssize_t w,
    const Py_ssize_t h
)

cpdef object blue_noise_dithering_gpu(
    object surface_,
    tuple grid_,
    tuple block_,
    const unsigned char [:, :] blue_noise
)

cpdef object bayer_dithering_gpu(
    object surface_,
    tuple grid_,
    tuple block_,
)


cpdef object fisheye_gpu(
    object surface_,
    const float focal,
    const float focal_texture,
    tuple grid_,
    tuple block_
)

cdef fisheye_cupy(
    gpu_array, 
    const float focal, 
    const float focal_texture,
    tuple grid_, 
    tuple block_
)


cpdef object swirl_gpu(
    object surface_,
    const float rad,
    tuple grid_,
    tuple block_,
    const unsigned int centre_x,
    const unsigned int centre_y
)

cdef object swirl_cupy(
    object gpu_array,
    const float rad,         
    tuple grid_,      
    tuple block_,     
    const unsigned int centre_x,  
    const unsigned int centre_y
)

cpdef object wave_gpu(
    object surface_,
    const float rad_, 
    const int size_, 
    tuple grid_, 
    tuple block_
    )


cpdef object rgb_split_gpu(
    object surface_,
    float delta_x,
    float delta_y,
    tuple grid_,
    tuple block_
)

cdef object rgb_split_cupy(
    object gpu_array,
    const Py_ssize_t prev_w,
    const Py_ssize_t prev_h,
    tuple grid_,
    tuple block_,
    const float delta_x,
    const float delta_y
)


cpdef object chromatic_gpu(
    object surface_,
    unsigned int delta_x,
    unsigned int delta_y,
    tuple grid_,
    tuple block_,
    float zoom = *,
    float fx = *
)

cdef object chromatic_cupy(
    object gpu_array,
    tuple grid_,
    tuple block_,
    unsigned int delta_x,
    unsigned int delta_y,
    float zoom = *,
    float fx = *
)


cpdef zoom_gpu(
    object surface_,
    unsigned int delta_x,
    unsigned int delta_y,
    tuple grid_,
    tuple block_,
    float zoom = *
)


cdef zoom_cupy(
    object gpu_array,
    tuple grid_,
    tuple block_,
    const unsigned int centre_x,
    const unsigned int centre_y,
    float zoom = *
)


cpdef object wavelength_colorize_gpu(
    object surface_,
    tuple grid_,
    tuple block_,
    unsigned short int layer_=*
)

cdef tuple wavelength_mapper(
    const unsigned int wavelength_min, 
    const unsigned int wavelength_max
    )

cdef wavelength_colorize_cupy(
    object gpu_array,
    tuple grid_,
    tuple block_,
    unsigned short int layer_
)

cpdef object heatmap_gpu(
    object surface_,
    tuple grid_,
    tuple block_,
    bint invert_ = *
)

cdef object heatmap_cupy(
    object gpu_array,
    rgb_array,
    tuple grid_,
    tuple block_,
    const bint invert_
)

cpdef void heatmap_gpu_inplace(
    surface_,
    tuple grid_,
    tuple block_,
    bint invert_ = *
)

cdef void heatmap_cupy_inplace(
    object gpu_array,
    rgb_array,
    tuple grid_,
    tuple block_,
    const bint invert_
)

cpdef predator_gpu(
    object surface_,
    tuple grid_,
    tuple block_,
    unsigned int bloom_smooth    = *,
    unsigned int bloom_threshold = *,
    bint inv_colormap            = *,
    int blend                    = *,
    bint bloom_flag              = *
)

cpdef object downscale_surface_gpu(
    object surface_,
    tuple grid_,
    tuple block_,
    const int new_width,
    const int new_height
)

cdef downscale_surface_cupy(
    object gpu_array,
    tuple grid_,
    tuple block_,
    const int w2,
    const int h2
)