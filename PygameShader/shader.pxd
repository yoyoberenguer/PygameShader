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


import warnings
cimport numpy as np
np.import_array()

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ImportWarning)

cdef extern from 'Include/Shaderlib.c':

    packed struct yiq:
        float y;
        float i;
        float q;


    packed struct hsv:
        float h;
        float s;
        float v;

    packed struct hsl:
        float h
        float s
        float l

    packed struct rgb:
        float r
        float g
        float b

    packed struct rgb_color_int:
        int r;
        int g;
        int b;

    packed struct rgb_uint8:
        unsigned char r;
        unsigned char g;
        unsigned char b;

    # struct extremum:
    #     int min;
    #     int max;

    hsl struct_rgb_to_hsl(const float r, const float g, const float b)nogil;
    rgb struct_hsl_to_rgb(const float h, const float s, const float l)nogil;

    rgb struct_hsv_to_rgb(const float h, const float s, const float v)nogil;
    hsv struct_rgb_to_hsv(const float r, const float g, const float b)nogil;

    yiq rgb_to_yiq(const float r, const float g, const float b)nogil;
    rgb yiq_to_rgb(const float y, const float i, const float q)nogil;


    # unsigned char * new_quickSort(unsigned char arr[ ],  int low, int high)nogil;
    void new_quickSort(
            unsigned char *arr,
            int low,
            int high
    )nogil


    rgb_color_int wavelength_to_rgb(int wavelength, float gamma)nogil;
    rgb_color_int wavelength_to_rgb_custom(int wavelength, int arr[], float gamma)nogil;

    int randRange(int lower, int upper)nogil;
    float randRangeFloat(float lower, float upper)nogil;


cdef extern from "Include/median_histogram.c" nogil:

    char histogram_median_uint(
        const unsigned int *hist,
        const unsigned int count)

    unsigned char histogram_median_uchar(
        const unsigned char *hist,
        const unsigned int count)


cpdef void bgr(object surface_)


cpdef object bgr_copy(object surface_)



cpdef void bgr_3d(unsigned char [:, :, :] rgb_array)
cpdef void bgr_1d(unsigned char [::1] rgb_array, bint format_32=*)

cpdef void brg(object surface_)
cpdef brg_copy(object surface_)
cpdef void brg_3d(unsigned char [:, :, :] rgb_array)
cpdef void brg_1d(unsigned char [::1] rgb_array, bint format_32=*)
cpdef np.ndarray[np.uint8_t, ndim=1] bgr_1d_copy(
        const unsigned char [::1] bgr_array, bint format_32=*)
cpdef void grey(object surface_)
cpdef object grey_copy(object surface_)
cpdef np.ndarray[np.uint8_t, ndim=2] grey_2d(surface_)
cpdef void grey_3d(unsigned char [:, :, :] rgb_array)
cpdef void grey_1d(unsigned char [::1] rgb_array, bint format_32=*)
cpdef np.ndarray[np.uint8_t, ndim=1] grey_1d_cp(
        const unsigned char [::1] bgr_array, const unsigned short int bytesize, bint format_32=*)
cpdef void sepia(object surface_)
cpdef sepia_copy(object surface_)
cpdef void sepia3d(unsigned char [:, :, : ] rgb_array)
cpdef void sepia_1d(
        unsigned char[::1] rgb_array,
        const unsigned short int bytesize,
        bint format_32=*
    )
cpdef np.ndarray[np.uint8_t, ndim=1, mode='c'] sepia_1d_cp(
        const unsigned char [::1] rgb_array,
        const unsigned short int bytesize,
        bint format_32=*)


cpdef void painting(object surface_)


cpdef void pixels(
    object surface_,
    unsigned char kernel_size = *,
    unsigned char reduce_factor = *
)






cpdef void posterize(
    object surface_,
    unsigned char color_number=*
)

cpdef void sobel(
    object surface_,
    unsigned char threshold=*,
    bint greyscale=*
)


cpdef void sobel_1d(
    const Py_ssize_t w,
    const Py_ssize_t h,
    unsigned char[::1] bgr_array,
    const unsigned char bytesize,
    tmp_array=*,
    unsigned char threshold=*,
    bint has_alpha=*,
    bint greyscale=*
)


cpdef object sobel_fast(
    object surface_,
    unsigned char threshold=*,
    unsigned char factor=*,
    bint greyscale=*
)

cpdef void invert(
    object surface_
)


cpdef object invert_copy(
    object surface_
)


cpdef void invert3d(
    unsigned char [:, :, :] rgb_array
)



cpdef void invert1d(
    unsigned char [::1] rgb_array,
    bint format_32=*
)


cpdef np.ndarray[np.uint8_t, ndim=1] invert1d_cp(
    const unsigned char [::1] rgb_array,
    const bint format_32
)


cpdef void hsl_effect(
    object surface_,
    const float shift
)


cpdef void hsl3d(
    unsigned char [:, :, :] rgb_array,
    const float shift
)nogil


cpdef void hsl1d(
    unsigned char [::1] bgr_array,
    const float shift,
    const unsigned char bytesize,
    bint has_alpha=*
)nogil



cpdef np.ndarray[np.uint8_t, ndim=1, mode="c"] hsl1d_cp(
    const unsigned char [::1] bgr_array,
    const float shift,
    const unsigned char bytesize,
    bint has_alpha=*
)

cpdef void hsv_effect(
    object surface_,
    const float shift
)

cpdef void hsv3d(
    unsigned char [:, :, :] rgb_array,
    const float shift
)nogil


cpdef void hsv1d(
    unsigned char [::1] bgr_array,
    const float shift,
    const unsigned char bytesize,
    bint has_alpha=*
)nogil



cpdef np.ndarray[np.uint8_t, ndim=1] hsv1d_cp(
    const unsigned char [::1] bgr_array,
    const float shift,
    const unsigned char bytesize,
    bint has_alpha=*
)

cpdef void wave32(
    object texture,
    const float phase_rad,
    const int block_size
)

cpdef void wave_static(
    object texture,
    object src_pixels,
    const float phase_rad,
    const int block_size
)





cpdef void swirl(
    object surface_,
    const float degrees,
    bint precision = *
)



cpdef void plasma_config(
        object surface_,
        int frame,
        float hue_=*,
        float sat_=*,
        float value_=*,
        float a_=*,
        float b_=*,
        float c_=*
)

cpdef void plasma(
    surface_,
    const float frame,
    const unsigned int [::1] palette_
)


cpdef void brightness_scale(
    unsigned char[:, :, :] rgb_array,
    const float shift
) nogil

cdef void brightness_scale_c(
    unsigned char[:, :, :] rgb_array,
    const float shift
) nogil

cpdef void brightness(
    object surface_,
    const float shift
)


cpdef void brightness3d(
    unsigned char [:, :, :] rgb_array,
    float shift
)nogil


cpdef void brightness1d(
    unsigned char [::1] bgr_array,
    const float shift,
    const unsigned short int bytesize,
    bint has_alpha=*
)nogil

cpdef np.ndarray[np.uint8_t, ndim=1] brightness1d_copy(
    unsigned char [::1] bgr_array,
    const float shift,
    unsigned short int bytesize,
    bint has_alpha=*
)

cpdef object brightness_copy(
        object surface_,
        const float shift
)



cpdef void brightness_exclude(
        object surface_,
        const float shift_,
        tuple color_=*
)

cpdef void brightness_bpf(
    object surface_,
    const float shift_,
    unsigned char bpf_threshold = *
)



cpdef void saturation(
    object surface_,
    const float shift_
)

cpdef void saturation3d(
    unsigned char [:, :, :] rgb_array,
    const float shift
)

cpdef void saturation1d(
    unsigned char [::1] buffer,
    const float shift,
    const unsigned char bytesize,
    bint has_alpha=*
)

cpdef np.ndarray[np.uint8_t, ndim=1] saturation1d_cp(
    const unsigned char[::1] buffer,
    const float shift,
    const unsigned char bytesize,
    bint has_alpha=*
)

cpdef void heatconvection(
        object surface_,
        float amplitude,
        float center = *,
        float sigma = *,
        float mu = *)

cpdef void horizontal_glitch(
        object surface_,
        const float deformation,
        const float frequency,
        const float amplitude
)
cpdef void horizontal_sglitch(
        object surface_,
        object array_,
        const float deformation,
        const float frequency,
        const float amplitude
)


cpdef void bpf(
    object surface_,
    unsigned char threshold = *
)


cpdef void bloom(
    object surface_,
    const unsigned char threshold_,
    bint fast_=*,
    object mask_=*
)

cpdef np.ndarray[np.uint32_t, ndim=3] fisheye_footprint(
    const int w,
    const int h,
    const unsigned int centre_x,
    const unsigned int centre_y
)

cdef np.ndarray[np.uint32_t, ndim=3] fisheye_footprint_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const unsigned int centre_x,
    const unsigned int centre_y
)


cpdef void generate_fisheye_map(
    unsigned int [:, :, ::1] coordinate_map,
    const float center_x,
    const float center_y,
    const float distortion_factor,
    const float lens_strength
)

cdef void generate_fisheye_map_c(
        unsigned int [:, :, :] tmp_array_,
        float centre_x,
        float centre_y,
        float param1,
        float focal_length,
)

cpdef void fisheye(
    object image,
    const unsigned int [:, :, ::1] fisheye_model
)


cpdef void init_crt_flicker(unsigned int seed=*)


cpdef void tv_scan(
    surface_,
    int space=*,
    unsigned int frame=*,
    bint interlaced=*
)


cpdef tuple ripple(
        const Py_ssize_t rows,
        const Py_ssize_t cols,
        const float[:, ::1] previous,
        float[:, ::1] current,
        unsigned char[:, :, :] rgb_array,
        float dispersion = *
)

cpdef tuple ripple_seabed(
    int cols, int rows,
    const float[:, ::1] previous,
    float[:, ::1] current,
    const unsigned char[:, :, ::1] texture,
    unsigned char[:, :, :] background,
    float dispersion = *
)


cpdef tuple ripple_seabed1d(
    const int cols,
    const int rows,
    const float[::1] previous,
    float[::1] current,
    const unsigned char[::1] texture,
    unsigned char[::1] background,
    unsigned short int bytesize,
    float dispersion = *
)

cdef tuple ripple_seabed1d_c(
    const int rows,
    const int cols,
    const float[::1] previous,
    float[::1] current,
    const unsigned char[::1] texture,
    unsigned char[::1] background,
    unsigned short int bytesize,
    float dispersion = *
)

cpdef void heatmap(
    object surface_,
    bint rgb_=*
)


cpdef predator_vision(
        object surface_,
        unsigned int sobel_threshold = *,
        unsigned int bpf_threshold   = *,
        unsigned int bloom_threshold = *,
        bint inv_colormap            = *,
        bint fast                    = *,
        int blend                    = *
)
cpdef  void blood(
        object surface_,
        const float [:, :] mask_,
        float percentage_
)

cpdef  np.ndarray[np.uint8_t, ndim=3] mirroring_array(
        const unsigned char [:, :, :] rgb_array
)

cpdef  void mirroring(
    object surface_
)


cpdef  void sharpen(
    object surface_
)

cpdef  void sharpen_1d(
    const Py_ssize_t w,
    const Py_ssize_t h,
    unsigned char [::1] bgr_array,
    bint format_32=*
)

cdef  void sharpen_1d_c(
        const Py_ssize_t w,
        const Py_ssize_t l,
        unsigned char [::1] bgr_array,
        const unsigned char [::1] bgr_array_cp,
        bint format_32=*)nogil

cpdef  np.ndarray[np.uint8_t, ndim=1] sharpen_1d_cp(
        const Py_ssize_t w,
        const Py_ssize_t h,
        const unsigned char [::1] bgr_array,
        bint format_32=*
)
cdef  unsigned char [::1] sharpen_1d_cp_c(
        const Py_ssize_t w,
        const Py_ssize_t l,
        const unsigned char [::1] bgr_array,
        unsigned char [::1] bgr_array_cp,
        bint format_32=*
)nogil


cpdef void dirt_lens(
        object surface_,
        object lens_model_,
        unsigned char flag_=*,
        float light_=*
)

cpdef  void end_game(object surface)
cpdef  void level_clear(object surface)



cdef object dithering_c(
    unsigned char [:, :, :] rgb_array
)

cdef void dithering_inplace_c(
    short[:, :, ::1] rgb_array,
    unsigned char[:, :, :] tmp
) nogil

cdef object dithering_atkinson_c(
    short[:, :, ::1] rgb_array
)

cdef dithering1D_atkinson_c(
        const Py_ssize_t w,
        const Py_ssize_t h,
        unsigned char [::1] bgr_array,
        bint format_32 = *
)

cpdef object dithering(object surface_)
cpdef  void dithering_inplace(object surface_)

cpdef  void dithering1d(
        const Py_ssize_t w,
        const Py_ssize_t h,
        unsigned char [::1] bgr_array,
        const unsigned short int bytesize,
        bint has_alpha=*
)
cdef  void dithering1d_c(
        const Py_ssize_t w,
        const Py_ssize_t h,
        const Py_ssize_t length,
        unsigned char [::1] bgr_array,
        unsigned char [::1] tmp_array,
        const unsigned short int bytesize,
        bint has_alpha=*
)nogil


cpdef np.ndarray[np.uint8_t, ndim=1] dithering1d_cp(
        Py_ssize_t w,
        Py_ssize_t h,
        unsigned char [::1] rgb_array,
        bint has_per_pixel_alpha = *
)

cdef unsigned char [::1] dithering1d_cp_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const Py_ssize_t length,
    short[::1] bgr_array,
    unsigned char[::1] tmp_array,
    bint has_per_pixel_alpha=*
)nogil

cpdef object dithering_atkinson(object surface_)


cpdef  void dithering_atkinson1d(
    const Py_ssize_t w,
    const Py_ssize_t h,
    unsigned char [::1] c_buffer,
    bint format_32=*
)

cdef void dithering_atkinson1d_c(
        const Py_ssize_t w,
        const Py_ssize_t h,
        const Py_ssize_t length,
        unsigned char[::1] c_buffer,
        short[::1] tmp_buffer,
        bint format_32=*
) nogil



cpdef object pixelation(
    object surface_,
    unsigned int target_resolution=*
)


cpdef object blend(object source, object destination, float percentage)
cpdef object blend1d(
        const Py_ssize_t w,
        const Py_ssize_t h,
        const unsigned char [::1] source,
        const unsigned char [::1] destination,
        const float percentage,
        object modes,
        bint format_32 = *)

cdef object blend1d_c(
        const Py_ssize_t w,
        const Py_ssize_t h,
        const Py_ssize_t l,
        const unsigned char[::1] source_array,
        const unsigned char[::1] destination_array,
        const float percentage,
        object modes,
        bint format_32 = *)



cpdef void blend_inplace(
        object destination,
        object source,
        const float percentage
        )


cpdef object cartoon(
    object surface_,
    unsigned char sobel_threshold=*,
    unsigned char median_kernel=*,
    unsigned char color=*,
    unsigned char flag=*,
    bint emboss_image=*,
    unsigned char emboss_flag=*
)


cpdef  void convert_27(object surface_)
cpdef object bilateral(object image, const float sigma_s, const float sigma_i, unsigned int kernel_size = *)

cpdef object emboss(
    object surface_,
    const unsigned short int flag
)

cpdef void emboss_inplace(
    object surface_,
    object tmp_array = *
)

cpdef  void emboss1d(
        const Py_ssize_t w,
        const Py_ssize_t h,
        unsigned char [::1] bgr_array,
        tmp_array = *,
        bint format_32 = *
)
cpdef object emboss_gray(object surface_)
cpdef object bilinear(
    object surface_,
    tuple size,
    fx=*,
    fy=*
    )
cpdef tuple precompute_tunnel_tables(
        const Py_ssize_t width,
        const Py_ssize_t height,
        object surface_
)
cpdef tunnel_render24(
        float t,
        const Py_ssize_t screen_width,
        const Py_ssize_t screen_height,
        const Py_ssize_t screen_w2,
        const Py_ssize_t screen_h2,
        const int [::1] distances,
        const int [::1] angles,
        const int [::1] shades,
        const unsigned char [::1] scr_data,
        unsigned char [::1] dest_array
)

cpdef tuple precompute_tunnel32_tables(
        const Py_ssize_t width,
        const Py_ssize_t height,
        object surface_
)


cpdef object tunnel_render32(
        float t,
        const Py_ssize_t width,
        const Py_ssize_t height,
        const Py_ssize_t w2,
        const Py_ssize_t h2,
        const int [::1] distances,
        const int [::1] angles,
        const int [::1] shades,
        const unsigned char [::1] scr_data,
        unsigned char [::1] dest_array
)



cdef  float damped_oscillation(float t)nogil

cdef float gauss(
    const float x,
    const float c,
    float sigma=*,
    float mu=*
)nogil


cdef  void bgr_c(unsigned char [:, :, :] rgb_array)nogil
cdef  void bgr_1d_c(unsigned char [::1] rgb_array, bint format_32=*)nogil
cdef  np.ndarray[np.uint8_t, ndim=1] bgr_1d_copy_c(
        unsigned char [::1] rgb_array, bint format_32=*)


cdef  void brg_c(unsigned char [:, :, :] rgb_array)
cdef  void brg_1d_c(
        unsigned char [::1] bgr_array, bint format_32=*)
cdef  np.ndarray[np.uint8_t, ndim=1] brg_1d_copy_c(
        const unsigned char [::1] brg_array, bint format_32=*)


cdef void grey_c(unsigned char [:, :, :] rgb_array)
cdef unsigned char [:, ::1] grey_2d_c(unsigned char [:, :, :] rgb_array)
cdef  void grey_1d_c(unsigned char [::1] rgb_array, bint format_32=*)
cdef unsigned char [::1] grey_1d_cp_c(
    const unsigned char[::1] bgr_array,
    const unsigned short int bytesize,
    bint format_32 = *)


cdef void sepia_c(unsigned char [:, :, :] rgb_array)
cdef void sepia_1d_c(
        unsigned char[::1] src_array,
        const unsigned short int bytesize,
        bint format_32=*
    ) nogil
cdef unsigned char [::1] sepia_1d_cp_c(
        const unsigned char [::1] src_array,
        unsigned char [::1] dst_array,
        const unsigned short int bytesize,
        bint format_32=*
    )nogil





cpdef void median_fast(
    object texture,
    unsigned short int kernel_size=*,
    unsigned short int reduce_factor=*
)

cpdef void median_grayscale(
    object surface_,
    unsigned char kernel_size_=*
)



cpdef void median(
        object surface_,
        unsigned short int kernel_size=*,
        bint fast=*,
        unsigned short int reduce_factor=*,
        unsigned short int mode=*)

cpdef void median_hist1d(
    object surf,
    unsigned short int kernel_size = *
)



cdef void median_inplace_1d_sort_c(
    unsigned char[::1] src_array,
    const unsigned short int kernel_size,
    const unsigned char bytesize,
    const bint has_per_pixel_alpha
) nogil

cdef void median_inplace_1d_hist_c(
    unsigned char[::1] src_array,
    const unsigned short int kernel_size,
    const unsigned char bytesize,
    const bint has_per_pixel_alpha
) nogil


cdef void median_hist1d_inplace_c(
    unsigned char[::1] src_array,
    const Py_ssize_t w,
    const Py_ssize_t h,
    const unsigned short int bytesize,
    unsigned short int kernel_size = *
)nogil

cdef void median_hist_inplace_c(
    unsigned char[:, :, :] src_array,
    unsigned short int kernel_size=*)

cdef void median_inplace_3d_c(
        unsigned char [:, :, :] src_array,
        unsigned short int kernel_size=*
)

cdef  void median_grayscale_inplace_c(
        unsigned char [:, :, :] rgb_array_, int kernel_size_=*)





cdef void color_quantize_c(
    unsigned char[:, :, :] rgb_array,
    const unsigned char color_number
) nogil


cdef void sobel_inplace_c(
    unsigned char [:, :, :] rgb_array,
    float threshold=*
)


cdef void sobel_1d_c(
    const Py_ssize_t w,
    const Py_ssize_t l,
    unsigned char[::1] bgr_array,
    const unsigned char[::1] bgr_array_cp,
    const unsigned char bytesize,
    const unsigned char threshold,
    const bint has_alpha,
    const bint greyscale
) nogil


cdef void sobel_fast_inplace_c(
    Py_ssize_t w,
    Py_ssize_t h,
    unsigned char [:, :, :] source_array,
    unsigned char [:, :, :] downscale_array,
    unsigned char [:, :, :] new_array,
    unsigned char threshold_=*,
    unsigned char factor_=*
)


cdef  void invert3d_c(
        unsigned char [:, :, :] rgb_array)

cdef void invert1d_c(unsigned char [::1] rgb_array, bint format_32=*)

cdef np.ndarray[np.uint8_t, ndim=1] invert1d_cp_c(
        const unsigned char [::1] rgb_array,
        const Py_ssize_t bytesize,
        const bint format_32
)



cdef void wave32_c(
    unsigned char [:, :, ::1] dst_pixels,
    const unsigned char [:, :, ::1] src_pixels,
    const Py_ssize_t w,
    const Py_ssize_t h,
    const float phase_rad,
    const int block_size,
    const unsigned short int bytesize,
    const bint has_per_pixel_alpha
)nogil



cdef void wave_static_c(
    unsigned char [:, :, :] rgb_array,
    const unsigned char [:, :, :] rgb_array_cp,
    const float rad,
    const int size
)nogil


cdef void swirl_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    unsigned char[:, :, ::1] dst_array,
    const unsigned char[:, :, ::1] src_array,
    float degrees,
    const unsigned char bytesize,
    const bint precision
)nogil



cdef  void plasma_inplace_c(
        unsigned char [:, :, :] rgb_array_,
        int frame,
        float hue_=*,
        float sat_=*,
        float value_=*,
        float a_=*,
        float b_=*,
        float c_=*
)


cdef void plasma_c(
    object surface_,
    const float frame,
    const unsigned int [::1] palette_
)


cdef void hsl_c(
    unsigned char [:, :, :] rgb_array,
    const float shift
)nogil



cdef void hsl1d_c(
    unsigned char [::1] bgr_array,
    const Py_ssize_t length,
    const float shift,
    const unsigned char bytesize,
    bint format_32=*
)nogil


cdef unsigned char [::1] hsl1d_cp_c(
    const unsigned char[::1] src_array,
    unsigned char [::1] dst_array,
    const Py_ssize_t length,
    const float shift,
    const unsigned char bytesize,
    bint has_alpha=*
)nogil


cdef void hsv3d_c(
    unsigned char [:, :, :] rgb_array,
    const float shift_
)nogil


cdef void hsv1d_c(
    unsigned char [::1] bgr_array,
    const Py_ssize_t length,
    const float shift,
    const unsigned char bytesize,
    bint has_alpha=*
)nogil

cdef unsigned char [::1] hsv1d_cp_c(
    const unsigned char [::1] bgr_array,
    unsigned char [::1] dst_array,
    const Py_ssize_t length,
    const float shift,
    const unsigned char bytesize,
    bint has_alpha=*
)nogil

cdef  void brightness_c(
    unsigned char [:, :, :] rgb_array,
    const float shift
)nogil

cdef unsigned char [:, :, ::1] brightness_copy_c(
    const unsigned char[:, :, :] rgb_array,
    unsigned char[:, :, ::1] dst_array,
    const float shift
)nogil

cdef void brightness1d_c(
    unsigned char [::1] bgr_array,
    const float shift,
    const unsigned short int bytesize,
    bint has_alpha=*
)nogil


cdef unsigned char [::1] brightness1d_copy_c(
    const unsigned char [::1] bgr_array,
    unsigned char [::1] dst_array,
    const float shift,
    const unsigned short int bytesize,
    bint has_alpha=*
)nogil

cdef void brightness_exclude_c(
    unsigned char [:, :, :] rgb_array,
    const float shift,
    const rgb_color_int color
)nogil


cdef void brightness_bpf_c(
    unsigned char[:, :, :] rgb_array_,
    const float shift_,
    const unsigned char bpf_threshold_
) nogil


cdef  void saturation_c(
    unsigned char [:, :, :] rgb_array_,
    const float shift_
)nogil

cdef  void saturation1d_c(
    unsigned char [::1] buffer,
    const float shift,
    const unsigned char bytesize,
    bint has_alpha=*
)nogil

cdef unsigned char [::1] saturation1d_cp_c(
    const unsigned char [::1] buffer,
    unsigned char [::1] buffer_cp,
    const float shift,
    const unsigned char bytesize,
    bint has_alpha=*
)nogil

cdef  saturation_mask(
        const unsigned char [:, :, :] rgb_array,
        const float shift,
        const unsigned char [:, :] mask,
)
cdef void saturation_mask_inplace(
        unsigned char [:, :, ::1] rgb_array,
        const float shift,
        const unsigned char [:, :] mask,
        const int w,
        const int h
)
cdef  void heatconvection_inplace_c(
        unsigned char [:, :, :] rgb_array,
        float amplitude,
        float center=*,
        float sigma=*,
        float mu=*)
cdef  void horizontal_glitch_c(
        unsigned char [:, :, :] rgb_array,
        const float deformation,
        const float frequency,
        const float amplitude)
cdef  void horizontal_sglitch_c(
        unsigned char [:, :, :] bck_array,
        unsigned char [:, :, :] array,
        const float deformation,
        const float frequency,
        const float amplitude)


cdef void bpf_inplace_c(
    unsigned char[:, :, :] rgb_array,
    const Py_ssize_t width,
    const Py_ssize_t height,
    const unsigned char threshold
)nogil

cdef void bpf_light_c(
        object rgb_array,
        unsigned char threshold = *
)


cpdef void bpf_c(
    object surface_,
    unsigned char threshold = *
)

cdef void bpf_raw_c(
    object surface_,
    unsigned char threshold=*
)


cdef  bpf24_c(
        unsigned char [:, :, :] rgb_array,
        int threshold = *,
        )
cdef void filtering24_c(object surface_, mask_)

cdef void filtering_inplace_c(
    object surface_,
    object mask_
)

cdef void filtering1d_inplace_c(object surface_, mask_)


cdef void bloom_c(
    object surface_,
    const unsigned char threshold_,
    bint fast_ = *,
    object mask_ = *
)


cpdef object shader_bloom_fast(
        surface_,
        const int threshold,
        bint fast = *,
        unsigned short int factor = *
)


cpdef void shader_bloom_fast1(
    object surface,
    unsigned char smooth_ = *,
    unsigned char threshold_ = *,
    unsigned char flag_ = *,
    bint saturation_ = *,
    object mask_ = *
)




cdef  void fisheye_inplace_c(
        unsigned char [:, :, :] rgb_array,
        const unsigned int [:, :, ::1] fisheye_model
)

cdef void tv_scanline_c(
    unsigned char[:, :, :] rgb_array,
    int space,
    unsigned int frame=*,
    bint interlaced=*
)

cpdef object split_channels(
        object surface_,
        char offset_,
        array_ = *)

cdef object split_channels_c(
        object surface_,
        char offset_,
        array_ = *)



cpdef void split_channels_inplace(
        object surface_,
        const char offset,
        rgb_array=*
)

cdef void split_channels_inplace_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    const unsigned char[:, :, ::1] src,
    unsigned char[:, :, :] dst,
    const char offset
) nogil



cdef tuple ripple_c(
    const Py_ssize_t rows,
    const Py_ssize_t cols,
    const float[:, ::1] previous,
    float[:, ::1] current,
    unsigned char[:, :, :] rgb_array,
    float dispersion=*
)

cdef tuple ripple_seabed_c(
    const int rows,
    const int cols,
    const float[:, ::1] previous,
    float[:, ::1] current,
    const unsigned char[:, :, ::1] texture,
    unsigned char[:, :, :] background,
    float dispersion = *,
    float visual_distortion = *
)

cpdef (int, int, int) wavelength2rgb(
    const int wavelength,
    float gamma=*
)

cpdef tuple custom_map(
    int wavelength,
    int [::1] color_array,
    float gamma=*
)


cdef void heatmap_c(
    object surface_,
    bint rgb_=*
)

cpdef  void bluescale(object surface_)


cpdef void wavelength2rgb_inplace(
    const int wavelength,
    const float gamma,
    unsigned char* r,
    unsigned char* g,
    unsigned char* b
)


cpdef (int, int, int) rgb_from_wavelength(
    const int wavelength,
    float gamma=*
)

cpdef  void redscale(object surface_)

cdef void blood_inplace_c(
    const Py_ssize_t w,
    const Py_ssize_t h,
    unsigned char [:, :, :] rgb_array,
    const float [:, :] blood_mask,
    const float intensity
)nogil

cdef  unsigned char [:, :, ::1] mirroring_c(
        const Py_ssize_t w,
        const Py_ssize_t h,
        const unsigned char[:, :, :] rgb_array,
        unsigned char [:, :, ::1] new_array
)nogil

cdef void mirroring_inplace_c(
        const Py_ssize_t w,
        const Py_ssize_t h,
        unsigned char[:, :, :] rgb_array,
        const unsigned char [::1, :, :] rgb_array_cp
)nogil



cpdef tuple dampening(
        object surface_,
        int frame,
        int display_width,
        int display_height,
        float amplitude = *,
        int duration    = *,
        float freq      = *)

cpdef  float lateral_dampening(
        int frame,
        float amplitude = *,
        int duration    = *,
        float freq      = *)


cdef void sharpen_inplace_c(
    unsigned char [:, :, ::1] rgb_array,
    const unsigned short int bytesize
)




cdef object cartoon_c(
    object surface_,
    unsigned char sobel_threshold=*,
    unsigned char median_kernel=*,
    unsigned char color=*,
    unsigned char flag=*,
    bint emboss_image=*,
    unsigned char emboss_flag=*
)


cdef object blend_c(
        unsigned char[:, :, :] source_array,
        unsigned char[:, :, :] destination_array,
        float percentage
)

cdef  void blend_inplace_c(
        unsigned char[:, :, :] destination,
        const unsigned char[:, :, :] source,
        const float percentage
       )

cpdef object alpha_blending(
    object source,
    object destination,
    object tmp_array = *
)

cpdef void alpha_blending_inplace(
    object source,
    object destination
)

cdef void dirt_lens_c(
    object source_,
    object lens_model_,
    const int flag_,
    const float light_
)




cdef void convert_27_c(
        const Py_ssize_t w,
        const Py_ssize_t h,
        unsigned char [:, :, :] rgb_array)nogil


cdef object bilateral_c(
        const unsigned char [:, :, :] rgb_array_,
        const float sigma_s_,
        const float sigma_i_,
        unsigned int kernel_size = *
)
cdef object emboss3d_c(const unsigned char [:, :, :] rgb_array_)

cdef object emboss3d_gray_c(const unsigned char [:, :, :] rgb_array_)

cdef void emboss3d_inplace_c(
    unsigned char [:, :, :] rgb_array,
    const unsigned char [:, :, ::1] rgb_array_cp
)

cdef void emboss1d_c(
    const Py_ssize_t w,
    const Py_ssize_t l,
    unsigned char [::1] bgr_array,
    const unsigned char [::1] bgr_array_cp,
    bint format_32 = *
)nogil


cdef object bilinear_c(
    unsigned char [:, :, :] rgb_array,
    tuple size,
    fx=*,
    fy=*
)

cpdef tuple render_light_effect24(
        const int x,
        const int y,
        np.ndarray[np.uint8_t, ndim=3] background_rgb,
        np.ndarray[np.uint8_t, ndim=2] mask_alpha,
        float intensity=*,
        float [::1] color=*,
        bint smooth=*,
        bint saturation=*,
        float sat_value=*,
        bint bloom=*,
        unsigned int threshold=*,
        bint heat=*,
        float frequency=*)

cdef tuple bpf24_c2(image, int threshold = *, bint transpose=*)


cpdef  object bloom_effect_array24_c2(
        object surface_,
        const unsigned char threshold_,
        int smooth_=*,
        mask_=*,
        bint fast_ = *
)
cpdef render_radial_light_map(
        const int x, int y,
        np.ndarray[np.uint8_t, ndim=3] background_rgb,
        np.ndarray[np.uint8_t, ndim=2] mask_alpha, float intensity=*,
        float [::1] color=*,
        bint smooth=*, bint saturation=*, float sat_value=*, bint bloom=*,
        unsigned char bloom_threshold=*
)

cpdef object chromatic(
        surface_,
        unsigned int delta_x,
        unsigned int delta_y,
        float zoom=*,
        float fx=*
)
cpdef object chromatic_inplace(
    surface_,
    unsigned int delta_x,
    unsigned int delta_y,
    float zoom=*,
    float fx=*
)

cpdef object zoom(surface_, unsigned int delta_x, unsigned int delta_y, float zx=*)
cpdef void zoom_inplace(
    surface_,
    unsigned int delta_x,
    unsigned int delta_y,
    float zx = *
)

cpdef void Luma_GreyScale(object surface_)

cdef heatwave_array24_horiz_c(
    unsigned char[:, :, :] rgb_array,
    const unsigned char[:, :] mask_array,
    const float frequency,
    const float amplitude,
    float attenuation=*,
    unsigned char threshold=*
)

cdef  void Luma_GreyScale_c(unsigned char [:, :, :] src_array)

