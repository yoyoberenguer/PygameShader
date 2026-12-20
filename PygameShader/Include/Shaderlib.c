/* C implementation

                  GNU GENERAL PUBLIC LICENSE
                       Version 3, 29 June 2007

 Copyright (C) 2007 Free Software Foundation, Inc. <https://fsf.org/>
 Everyone is permitted to copy and distribute verbatim copies
 of this license document, but changing it is not allowed.

 Copyright Yoann Berenguer

*/

/*
gcc -O2 -fomit-frame-pointer -o ShaderLib ShaderLib.c
gcc -ffast-math -O3 -fomit-frame-pointer -o ShaderLib ShaderLib.c

WITH OPENMP
gcc -ffast-math -O3 -fopenmp -o ShaderLib ShaderLib.c

This will generate an object file (.o), now you take it and create the .so file:

gcc hello.o -shared -o libhello.so

gcc -shared -o libhello.so -fPIC hello.c

cl /O2 /fp:fast /GL ShaderLib.c /Fe:ShaderLib.exe

*/
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <memory.h>
#include <math.h>
#include <float.h>
#include <assert.h>
#include <time.h>
#include <omp.h>
#include <immintrin.h>
#include <windows.h>


//inline void new_swap(unsigned char* a, unsigned char* b);
//inline int new_partition (unsigned char arr[], int low, int high);
//inline unsigned char * new_quickSort(unsigned char arr[], int low, int high);
static inline void new_quickSort(
    unsigned char *arr,
    int low,
    int high
);


inline float hue_to_rgb(float m1, float m2, float hue);

static inline struct hsl struct_rgb_to_hsl(const float r, const float g, const float b);
static inline struct rgb struct_hsl_to_rgb(const float h, const float s, const float l);

static inline struct rgb struct_hsv_to_rgb(const float h, const float s, const float v);
static inline struct hsv struct_rgb_to_hsv(const float r, const float g, const float b);

inline struct yiq rgb_to_yiq(const float r, const float g, const float b);
inline struct rgb yiq_to_rgb(const float y, const float i, const float q);

static inline float fmax_rgb_value(const float red, const float green, const float blue);
static inline float fmin_rgb_value(const float red, const float green, const float blue);

inline struct rgb_color_int wavelength_to_rgb(int wavelength, float gamma);
inline struct rgb_color_int wavelength_to_rgb_custom(int wavelength, int arr[], float gamma);

//inline float perlin(float x, float y);
inline float randRangeFloat(const float lower, const float upper);
inline int randRange(const int lower, const int upper);
inline int get_largest(int arr[], int n);
inline float min_f(const float arr[], unsigned int n);
inline struct s_min minf_struct(float arr[], unsigned int n);
inline int min_c(int arr[], int n);
inline unsigned int min_index(float arr[], unsigned int n);

#define ONE_SIX 1.0f/6.0f
#define ONE_THIRD 1.0f / 3.0f
#define TWO_THIRD 2.0f / 3.0f
#define ONE_255 1.0f/255.0f
#define ONE_360 1.0f/360.0f

struct im_stats{
    float red_mean;
    float red_std_dev;
    float green_mean;
    float green_std_dev;
    float blue_mean;
    float blue_std_dev;
};

struct im_stats_with_alpha{
    float red_mean;
    float red_std_dev;
    float green_mean;
    float green_std_dev;
    float blue_mean;
    float blue_std_dev;
    float alpha_mean;
    float alpha_std_dev;
};

struct lab{
    float l;
    float a;
    float b;
};

struct xyz{
    float x;
    float y;
    float z;
};

struct yiq{
    float y;
    float i;
    float q;
};

struct hsv{
    float h;    // hue
    float s;    // saturation
    float v;    // value
};

struct hsl{
    float h;    // hue
    float s;    // saturation
    float l;    // value
};

struct rgb{
    float r;
    float g;
    float b;
};

struct rgb_color_int{
    int r;
    int g;
    int b;
};

struct extremum{
    int min;
    int max;
};

struct s_min{
    float value;
    unsigned int index;
};

void init_clock(){
    // clock_t t;
    srand(clock());
}


/*
randRangeFloat - Generate a Random Floating-Point Number Within a Specified Range
Description:

The randRangeFloat function generates a random floating-point number within the specified range [lower, upper].
It uses the standard rand() function to generate a pseudo-random integer and then normalizes and scales
the result to fall within the desired range.
Parameters:

    lower (float): The lower bound of the range. The generated number will be greater than or equal to this value.
    upper (float): The upper bound of the range. The generated number will be less than or equal to this value.

Returns:

A random floating-point number within the range [lower, upper].
How It Works:
    Generate a Random Integer: The rand() function generates a random integer between 0 and RAND_MAX.
    Normalize to Range [0, 1]: By dividing the result of rand() by RAND_MAX, the number is normalized to a
    floating-point value in the range [0.0, 1.0].
    Scale to Desired Range: The normalized value is then scaled by multiplying it by (upper - lower) to
    span the range between lower and upper.
    Shift to Start from lower: Finally, lower is added to the result, ensuring the generated number falls
    within the correct range [lower, upper].

Formula:

The formula for generating a random floating-point number within the range [lower, upper] is:
random_float=lower+(rand()RAND_MAX)×(upper−lower)
random_float=lower+(RAND_MAXrand()​)×(upper−lower)
*/

// Generates a random floating-point number within the specified range [lower, upper].
float randRangeFloat(const float lower, const float upper) {
    // rand() generates a random integer between 0 and RAND_MAX.
    // Dividing by RAND_MAX normalizes it to a range [0, 1].
    // Multiplying by (upper - lower) scales it to the desired range.
    // Adding 'lower' shifts it to start from the lower bound.
    return lower + ((float)rand() / (float)(RAND_MAX)) * (upper - lower);
}


/*
randRange - Generate a Random Integer Within a Specified Range
Description:

The randRange function generates a random integer within a specified range [lower, upper],
inclusive of both bounds. It utilizes the rand() function to produce a random number and then
scales and shifts the result to fit within the given range.
Parameters:

    lower (int): The lower bound of the range. The generated number will be greater than or equal to this value.
    upper (int): The upper bound of the range. The generated number will be less than or equal to this value.

Returns:

A random integer within the range [lower, upper], inclusive.
How It Works:

    Generate a Random Integer: The rand() function generates a pseudo-random integer between 0 and RAND_MAX.
    Scale to Range Size: The result of rand() is taken modulo (upper - lower + 1).
    This ensures that the random number fits within the desired range size and includes the upper bound.
    Shift to Desired Range: Adding the lower value shifts the generated number to start from the lower bound,
    ensuring the final result lies within [lower, upper].

Formula:

The formula for generating a random integer within the range [lower, upper] is:
random_int=(rand()%(upper−lower+1))+lower

*/
// Function to generate a random integer within a specified range
int randRange(const int lower, const int upper)
{
    // rand() generates a random number, then we take the remainder of dividing it by the range size
    // (upper - lower + 1) to ensure the range is inclusive of both bounds.
    // Adding 'lower' shifts the result into the desired range.
    return (rand() % (upper - lower + 1)) + lower;
}



// NOTE: new version 1.0.12

#if defined(_MSC_VER)
__declspec(thread) static uint32_t rng_state = 0xCAFEBABEu;
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
static _Thread_local uint32_t rng_state = 0xCAFEBABEu;
#else
static __thread uint32_t rng_state = 0xCAFEBABEu;
#endif
// NOTE: new version 1.0.12

/*
 * xorshift32 - generate a fast 32-bit pseudo-random integer
 * Thread-safe because rng_state is thread-local
 */
static inline uint32_t xorshift32_tls(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

// NOTE: new version 1.0.12

/*
 * randRangeTLS
 * ------------
 * Generate a random integer in [lower, upper] inclusively.
 * Thread-safe and bias-free using rejection sampling.
 */
static inline int randRangeTLS(int lower, int upper)
{
    uint32_t range = (uint32_t)(upper - lower + 1);
    if (range == 0) return lower;  // invalid range fallback

    uint32_t limit = UINT32_MAX - (UINT32_MAX % range);
    uint32_t r;

    do {
        r = xorshift32_tls();
    } while (r > limit);  // reject to remove modulo bias

    return (int)(r % range) + lower;
}




// NOTE: new version 1.0.12
/*
 * seed_rng_tls
 * ------------
 * Initialize (seed) the thread-local random number generator state.
 *
 * This function sets the initial state of the RNG for the *current thread*.
 * Each thread maintains its own independent RNG state, ensuring thread safety
 * without requiring locks or synchronization.
 *
 * Parameters:
 *   seed (uint32_t) - User-provided seed value.
 *
 * Notes:
 * - A seed value of zero is explicitly avoided because many simple PRNGs
 *   (including xorshift variants) degenerate or get stuck when initialized
 *   with zero.
 * - If the provided seed is zero, a fixed non-zero fallback value
 *   (0xA5A5A5A5) is used instead.
 * - This function should be called once per thread before generating
 *   random numbers to ensure unique and reproducible sequences.
 */
static inline void seed_rng_tls(uint32_t seed)
{
    /* Use the provided seed if non-zero; otherwise, use a safe default */
    rng_state = seed ? seed : 0xA5A5A5A5u;
}


// NOTE: new version 1.0.12
/*
 * xorshift32
 * ----------
 * Very fast 32-bit pseudo-random number generator.
 *
 * Uses the xorshift algorithm:
 *   - XOR and bit-shift operations only (no division or modulo)
 *   - Extremely fast and suitable for simulations, games, DSP, etc.
 *
 * Note:
 * - This is NOT cryptographically secure.
 * - The static state variable preserves the generator state
 *   between function calls.
 */
static inline uint32_t xorshift32(void)
{
    /* Internal PRNG state (initialized once) */
    static uint32_t x = 0xCAFEBABEu;

    /* Xorshift scrambling steps */
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;

    /* Return next pseudo-random value */
    return x;
}

/*
 * rand01Fast
 * ----------
 * Generates a fast random floating-point value in the range [0.0, 1.0).
 *
 * Technique:
 * - Uses IEEE-754 float representation
 * - Constructs a float in the range [1.0, 2.0)
 * - Subtracts 1.0 to shift it into [0.0, 1.0)
 *
 * This avoids:
 * - Division
 * - Floating-point normalization
 *
 * Result:
 * - Very fast conversion from integer RNG to float
 * - Uniform distribution over the float mantissa
 */
static inline float rand01Fast(void)
{
    /* Type-punning union to reinterpret bits */
    union {
        uint32_t i;  /* Raw integer bits */
        float    f;  /* IEEE-754 float */
    } u;

    /*
     * Take the top 23 random bits (float mantissa size),
     * insert them into the mantissa field,
     * and set the exponent to 127 (1.0 in IEEE-754).
     *
     * Resulting float range: [1.0, 2.0)
     */
    u.i = (xorshift32() >> 9) | 0x3F800000u;

    /* Shift range from [1.0, 2.0) to [0.0, 1.0) */
    return u.f - 1.0f;
}

/*
 * randRangeFloatFast
 * ------------------
 * Generates a fast random floating-point value within a custom range.
 *
 * Parameters:
 *   lower - Lower bound of the output range
 *   upper - Upper bound of the output range
 *
 * Returns:
 *   A random float in the range [lower, upper)
 *
 * Notes:
 * - Uses rand01Fast() for speed
 * - No error checking for lower > upper (caller responsibility)
 */
static inline float randRangeFloatFast(float lower, float upper)
{
    /* Scale [0.0,1.0) to [lower, upper) */
    return lower + rand01Fast() * (upper - lower);
}


/**
 * @brief Compute the maximum value among three RGB components.
 *
 * This function returns the largest value from the given red, green,
 * and blue channel intensities. All inputs are expected to be in the
 * range [0.0, 255.0], but the function does not enforce this.
 *
 * The implementation is branchless (uses ternary operators), which
 * allows modern compilers to generate efficient instructions.
 *
 * @param red   Red channel value (float, typically [0.0, 255.0])
 * @param green Green channel value (float, typically [0.0, 255.0])
 * @param blue  Blue channel value (float, typically [0.0, 255.0])
 *
 * @return The maximum of red, green, and blue.
 */
static inline float fmax_rgb_value(
    const float red,
    const float green,
    const float blue
)
{
    const float max = (red > green) ? red : green;
    return (max > blue) ? max : blue;
}



/**
 * @brief Compute the minimum value among three RGB components.
 *
 * This function returns the smallest value from the given red, green,
 * and blue channel intensities. All inputs are expected to be in the
 * range [0.0, 255.0], but the function does not enforce this.
 *
 * The implementation uses a branchless approach (ternary operators),
 * allowing modern compilers to generate efficient instructions.
 *
 * @param red   Red channel value (float, typically [0.0, 255.0])
 * @param green Green channel value (float, typically [0.0, 255.0])
 * @param blue  Blue channel value (float, typically [0.0, 255.0])
 *
 * @return The minimum of red, green, and blue.
 */
static inline float fmin_rgb_value(
    const float red,
    const float green,
    const float blue
)
{
    const float min = (red < green) ? red : green;
    return (min < blue) ? min : blue;
}





/*
 * =============================================================================
 * struct_rgb_to_hsl
 * =============================================================================
 *
 * Convert normalized RGB values to normalized HSL.
 *
 * INPUT:
 *     r, g, b : RGB components in [0.0f, 1.0f].
 *
 * OUTPUT:
 *     hsl.h : Hue        [0.0f, 1.0f]
 *     hsl.s : Saturation [0.0f, 1.0f]
 *     hsl.l : Lightness  [0.0f, 1.0f]
 *
 * NOTES:
 *     - Inputs are assumed to have already been validated.
 *     - Hue is returned directly in normalized form.
 *     - No fmodf() or fabsf() is required.
 *     - The reciprocal of delta is calculated once and reused.
 *     - Grayscale colors return H = 0 and S = 0.
 *
 * PERFORMANCE:
 *     Designed for use in performance-critical code.
 *     The function should be compiled with optimization enabled.
 *
 * =============================================================================
 */
static inline struct hsl struct_rgb_to_hsl(
    const float r,
    const float g,
    const float b
)
{
    struct hsl hsl_;

    /*
     * Determine the maximum and minimum RGB components.
     *
     * These comparisons avoid calling fmaxf()/fminf() multiple times.
     */
    float cmax;
    float cmin;

    if (r > g) {
        cmax = (r > b) ? r : b;
        cmin = (g < b) ? g : b;
    }
    else {
        cmax = (g > b) ? g : b;
        cmin = (r < b) ? r : b;
    }

    /*
     * Calculate chroma (difference between maximum and minimum).
     */
    const float delta = cmax - cmin;

    /*
     * Lightness is the midpoint between the maximum and minimum channels.
     */
    const float l = (cmax + cmin) * 0.5f;

    /*
     * Grayscale:
     *
     *     R = G = B
     *     delta = 0
     *
     * Hue is undefined and saturation is zero.
     */
    if (delta == 0.0f) {
        hsl_.h = 0.0f;
        hsl_.s = 0.0f;
        hsl_.l = l;
        return hsl_;
    }

    /*
     * Calculate the reciprocal once.
     *
     * This replaces repeated divisions by delta.
     */
    const float delta_ = 1.0f / delta;

    float h;

    /*
     * Calculate normalized hue directly.
     *
     * The factor 1/6 converts the hue sector calculation directly
     * into the normalized [0.0f, 1.0f] range.
     */
    if (cmax == r) {
        h = (g - b) * delta_ * ONE_SIX;

        /*
         * Wrap negative hue into [0.0f, 1.0f].
         */
        if (h < 0.0f)
            h += 1.0f;
    }
    else if (cmax == g) {
        h = (b - r) * delta_ * ONE_SIX + ONE_THIRD;
    }
    else {
        h = (r - g) * delta_ * ONE_SIX + TWO_THIRD;
    }

    /*
     * Calculate saturation.
     *
     * Standard HSL saturation:
     *
     *     S = delta / (cmax + cmin)              when L <= 0.5
     *
     *     S = delta / (2 - cmax - cmin)          when L > 0.5
     *
     * Use the reciprocal of the denominator to reduce the operation to
     * multiplication.
     */
    float s;

    if (l <= 0.5f) {
        s = delta / (cmax + cmin);
    }
    else {
        s = delta / (2.0f - cmax - cmin);
    }

    hsl_.h = h;
    hsl_.s = s;
    hsl_.l = l;

    return hsl_;
}


//
//
//// Function to convert hue to RGB value based on the given parameters m1, m2, and h
//inline float hue_to_rgb(float m1, float m2, float h)
//{
//    // Ensure that hue 'h' is within the range [0.0, 1.0] (wraps or adjusts if out of bounds)
//    if ((fabsf(h) > 1.0f) && (h > 0.0f)) {
//        // Wrap 'h' into the [0, 1] range by using modulo operation
//        h = (float)fmodf(h, 1.0f);
//    }
//    else if (h < 0.0f) {
//        // If 'h' is negative, adjust it to be within the [0, 1] range
//        h = 1.0f - (float)fabsf(h);
//    }
//
//    // The following conditions compute the RGB value based on the adjusted hue
//    // 1. If hue is in the range [0, 1/6), compute the value using a linear interpolation
//    if (h < ONE_SIX) {
//        return m1 + (m2 - m1) * h * 6.0f;
//    }
//
//    // 2. If hue is in the range [1/6, 1/2), simply return 'm2' (a constant value)
//    if (h < 0.5f) {
//        return m2;
//    }
//
//    // 3. If hue is in the range [1/2, 2/3), compute the value using a linear interpolation
//    if (h < TWO_THIRD) {
//        return m1 + (m2 - m1) * (float)((float)TWO_THIRD - h) * 6.0f;
//    }
//
//    // 4. If hue is in the range [2/3, 1), return the base value 'm1'
//    return m1;
//}



/*
 * =============================================================================
 * hue_to_rgb
 * =============================================================================
 *
 * Convert a hue value into a single normalized RGB component for HSL to RGB
 * conversion.
 *
 * Parameters:
 *
 *     m1
 *         Lower RGB boundary calculated from the HSL lightness and saturation.
 *
 *     m2
 *         Upper RGB boundary calculated from the HSL lightness and saturation.
 *
 *     h
 *         Hue value. Normally in the range [0.0f, 1.0f], but values outside
 *         this range are accepted and wrapped when necessary.
 *
 * Returns:
 *
 *     A normalized RGB component in the range [0.0f, 1.0f].
 *
 * Hue handling:
 *
 *     Positive values greater than 1.0f are wrapped using fmodf().
 *
 *     Negative values are shifted by one full hue cycle. This is sufficient
 *     for the HSL conversion because h - ONE_THIRD can only reach -1/3 when
 *     the input hue is normalized to [0.0f, 1.0f].
 *
 * Performance:
 *
 *     - Removes the unnecessary fabsf() calls from the normal path.
 *     - Removes unnecessary float casts.
 *     - Computes (m2 - m1) * 6.0f only once.
 *     - Keeps the original hue interpolation behavior.
 *
 * =============================================================================
 */
static inline float hue_to_rgb(
    const float m1,
    const float m2,
    float h
)
{
    /*
     * Wrap positive hue values greater than one complete hue cycle.
     *
     * The normal HSL path does not usually enter this branch.
     */
    if (h > 1.0f) {
        h = fmodf(h, 1.0f);
    }
    /*
     * Wrap negative hue values.
     *
     * In the normal HSL -> RGB conversion, the minimum possible value is
     * -ONE_THIRD, so adding one is sufficient.
     */
    else if (h < 0.0f) {
        h += 1.0f;
    }

    /*
     * Precompute the interpolation coefficient.
     *
     * This avoids calculating (m2 - m1) * 6.0f in multiple branches.
     */
    const float c = (m2 - m1) * 6.0f;

    /*
     * Hue range [0, 1/6):
     *
     * Linearly interpolate from m1 to m2.
     */
    if (h < ONE_SIX) {
        return m1 + c * h;
    }

    /*
     * Hue range [1/6, 1/2):
     *
     * The RGB component remains at the upper boundary m2.
     */
    if (h < 0.5f) {
        return m2;
    }

    /*
     * Hue range [1/2, 2/3):
     *
     * Linearly interpolate from m2 back to m1.
     */
    if (h < TWO_THIRD) {
        return m1 + c * (TWO_THIRD - h);
    }

    /*
     * Hue range [2/3, 1):
     *
     * The RGB component remains at the lower boundary m1.
     */
    return m1;
}



/*
 * =============================================================================
 * struct_hsl_to_rgb
 * =============================================================================
 *
 * Convert normalized HSL values to normalized RGB values.
 *
 * INPUT:
 *     h : Hue        [0.0f, 1.0f]
 *     s : Saturation [0.0f, 1.0f]
 *     l : Lightness  [0.0f, 1.0f]
 *
 * OUTPUT:
 *     struct rgb
 *         r, g, b : RGB components in [0.0f, 1.0f]
 *
 * NOTES:
 *     - Inputs are assumed to have already been validated.
 *     - Hue is assumed to be normalized to [0.0f, 1.0f].
 *     - The function is designed for performance-critical code.
 *     - hue_to_rgb() expects its hue argument to be normalized.
 *
 * PERFORMANCE:
 *     - No assertions or range checks are performed.
 *     - No fmodf() or fabsf() is used.
 *     - Hue wrapping uses simple additions/subtractions.
 *     - Common intermediate values are calculated only once.
 *
 * =============================================================================
 */
static inline struct rgb struct_hsl_to_rgb(
    const float h,
    const float s,
    const float l
)
{
    struct rgb rgb_;

    /*
     * Grayscale:
     *
     * When saturation is zero, hue has no effect and all RGB channels
     * are equal to the lightness.
     */
    if (s == 0.0f) {
        rgb_.r = l;
        rgb_.g = l;
        rgb_.b = l;
        return rgb_;
    }

    /*
     * Calculate the upper RGB boundary.
     *
     * For L <= 0.5:
     *
     *     m2 = L * (1 + S)
     *
     * For L > 0.5:
     *
     *     m2 = L + S - L*S
     */
    const float m2 = (l <= 0.5f)
        ? l * (1.0f + s)
        : l + s - l * s;

    /*
     * Calculate the lower RGB boundary.
     */
    const float m1 = 2.0f * l - m2;

    /*
     * Hue offsets for the three RGB channels.
     *
     * Red   = H + 1/3
     * Green = H
     * Blue  = H - 1/3
     */
    float hr = h + ONE_THIRD;
    float hg = h;
    float hb = h - ONE_THIRD;

    /*
     * Wrap hue into [0.0f, 1.0f].
     *
     * Because h is guaranteed to be in [0,1], only one correction
     * can ever be necessary for each offset.
     */
    if (hr >= 1.0f)
        hr -= 1.0f;

    if (hb < 0.0f)
        hb += 1.0f;

    /*
     * Convert the three hue positions into RGB components.
     */
    rgb_.r = hue_to_rgb(m1, m2, hr);
    rgb_.g = hue_to_rgb(m1, m2, hg);
    rgb_.b = hue_to_rgb(m1, m2, hb);

    return rgb_;
}




/*
 * =============================================================================
 * struct_rgb_to_hsv
 * =============================================================================
 *
 * Convert a normalized RGB color to HSV.
 *
 * INPUT:
 *     r, g, b
 *         RGB components in the range [0.0f, 1.0f].
 *
 * OUTPUT:
 *     struct hsv
 *         h = Hue        [0.0f, 1.0f]
 *         s = Saturation [0.0f, 1.0f]
 *         v = Value      [0.0f, 1.0f]
 *
 * NOTES:
 *     - Hue is returned directly in normalized form [0.0f, 1.0f].
 *     - Grayscale colors have h = 0.0f and s = 0.0f.
 *     - Black also produces h = 0.0f, s = 0.0f, v = 0.0f.
 *     - No fmodf() is required.
 *     - No degree-to-normalized conversion is required.
 *     - The reciprocal of delta is calculated only when delta != 0.
 *
 * PERFORMANCE:
 *     This version is intended for performance-critical code.
 *     The input range is assumed to be guaranteed by the caller.
 *
 * =============================================================================
 */
static inline struct hsv struct_rgb_to_hsv(
    const float r,
    const float g,
    const float b
)
{
    struct hsv hsv_;

    /* Find maximum and minimum RGB components. */
    const float mx = fmax_rgb_value(r, g, b);
    const float mn = fmin_rgb_value(r, g, b);

    /* Value is the maximum RGB component. */
    hsv_.v = mx;

    /* Difference between maximum and minimum components. */
    const float df = mx - mn;

    /*
     * Grayscale color:
     *
     *     r == g == b
     *
     * Hue is undefined and is conventionally represented by zero.
     * Saturation is also zero.
     */
    if (df == 0.0f) {
        hsv_.h = 0.0f;
        hsv_.s = 0.0f;
        return hsv_;
    }

    /*
     * Calculate the reciprocal once.
     *
     * Multiplication by df_ is faster than performing the division
     * repeatedly in the hue calculation.
     */
    const float df_ = 1.0f / df;

    /*
     * Saturation:
     *
     *     S = delta / maximum
     *
     * Since df != 0, mx is guaranteed to be non-zero.
     */
    hsv_.s = df / mx;

    /*
     * Calculate hue directly in normalized [0.0f, 1.0f] form.
     *
     * ONE_SIX = 1.0f / 6.0f
     * ONE_THIRD = 1.0f / 3.0f
     * TWO_3 = 2.0f / 3.0f
     */
    if (mx == r) {
        hsv_.h = (g - b) * df_ * ONE_SIX;

        /*
         * Wrap negative hue into [0.0f, 1.0f].
         */
        if (hsv_.h < 0.0f)
            hsv_.h += 1.0f;
    }
    else if (mx == g) {
        hsv_.h = (b - r) * df_ * ONE_SIX + ONE_THIRD;

        /*
         * The expression is normally already positive, but retain
         * the correction to guarantee the normalized range.
         */
        if (hsv_.h < 0.0f)
            hsv_.h += 1.0f;
    }
    else {
        hsv_.h = (r - g) * df_ * ONE_SIX + TWO_THIRD;

        /*
         * Wrap negative hue into [0.0f, 1.0f].
         */
        if (hsv_.h < 0.0f)
            hsv_.h += 1.0f;
    }

    return hsv_;
}


/*
 * ============================================================================
 * struct_hsv_to_rgb
 * ============================================================================
 *
 * Convert an HSV color to RGB.
 *
 * Parameters:
 *     h : Hue value. Positive values are accepted and wrapped cyclically
 *         every full rotation (1.0 = 360 degrees).
 *     s : Saturation value.
 *     v : Value/brightness.
 *
 * Returns:
 *     RGB color with floating-point components.
 *
 * Notes:
 *     - Hue must be greater than 0.0.
 *     - Hue values greater than 1.0 are wrapped cyclically.
 *     - A hue difference of 1.0 represents one complete 360-degree rotation.
 *     - Saturation of zero produces a grayscale color.
 *     - Input validation is intentionally omitted for performance.
 * ============================================================================
 */
static inline struct rgb struct_hsv_to_rgb(
    const float h,
    const float s,
    const float v
)
{
    struct rgb rgb_;

    /* Zero saturation produces a grayscale color. */
    if (s == 0.0f)
    {
        rgb_.r = v;
        rgb_.g = v;
        rgb_.b = v;
        return rgb_;
    }

    /*
     * Convert the hue to six sectors.
     *
     * Calculate h * 6 only once. Since h is positive, the integer
     * sector index is also positive and can safely be wrapped with % 6.
     */
    const float h6 = h * 6.0f;
    int i = (int)h6;
    const float f = h6 - (float)i;

    /* Wrap the sector index into the range [0, 5]. */
    i %= 6;

    /*
     * Calculate the intermediate values.
     *
     * s * f is calculated once and reused by q and t.
     */
    const float sf = s * f;
    const float p = v * (1.0f - s);
    const float q = v * (1.0f - sf);
    const float t = v * (1.0f - s + sf);

    /* Assign RGB components according to the hue sector. */
    if (i == 0)
    {
        rgb_.r = v;
        rgb_.g = t;
        rgb_.b = p;
    }
    else if (i == 1)
    {
        rgb_.r = q;
        rgb_.g = v;
        rgb_.b = p;
    }
    else if (i == 2)
    {
        rgb_.r = p;
        rgb_.g = v;
        rgb_.b = t;
    }
    else if (i == 3)
    {
        rgb_.r = p;
        rgb_.g = q;
        rgb_.b = v;
    }
    else if (i == 4)
    {
        rgb_.r = t;
        rgb_.g = p;
        rgb_.b = v;
    }
    else
    {
        /* Sector 5. */
        rgb_.r = v;
        rgb_.g = p;
        rgb_.b = q;
    }

    return rgb_;
}




/*
 * ============================================================================
 * new_quickSort
 * ============================================================================
 *
 * In-place quicksort for an array of unsigned 8-bit values.
 *
 * This implementation uses a three-way partitioning scheme:
 *
 *     [ < pivot ][ == pivot ][ > pivot ]
 *
 * Elements smaller than the pivot are moved to the left partition, elements
 * equal to the pivot remain in the middle partition, and elements greater
 * than the pivot are moved to the right partition.
 *
 * To reduce recursion depth, the smaller partition is sorted recursively
 * while the larger partition is processed iteratively.
 *
 * Parameters:
 *     arr  : Pointer to the array to sort.
 *     low  : Lower index of the range to sort.
 *     high : Upper index of the range to sort.
 *
 * Notes:
 *     - The array is sorted in ascending order.
 *     - Sorting is performed in-place.
 *     - The function requires a valid, writable array.
 *     - No additional array storage is required.
 *     - The input range is inclusive: [low, high].
 * ============================================================================
 */
static inline void new_quickSort(
    unsigned char *arr,
    int low,
    int high
)
{
    /*
     * Continue processing while at least two elements remain in the
     * current partition.
     */
    while (low < high)
    {
        /*
         * Select the first element as the pivot.
         */
        unsigned char pivot = arr[low];

        /*
         * Three-way partition boundaries:
         *
         *     [low .. lt-1]  : elements smaller than pivot
         *     [lt  .. i-1]   : elements equal to pivot
         *     [i   .. gt]    : elements not yet classified
         *     [gt+1 .. high] : elements greater than pivot
         */
        int lt = low;
        int i  = low + 1;
        int gt = high;

        /*
         * Partition the array into three regions:
         *     values < pivot
         *     values == pivot
         *     values > pivot
         */
        while (i <= gt)
        {
            /*
             * Current value belongs to the lower partition.
             */
            if (arr[i] < pivot)
            {
                unsigned char tmp = arr[lt];
                arr[lt] = arr[i];
                arr[i] = tmp;

                /*
                 * Expand the lower partition and advance to the next
                 * unclassified element.
                 */
                ++lt;
                ++i;
            }
            /*
             * Current value belongs to the upper partition.
             */
            else if (arr[i] > pivot)
            {
                unsigned char tmp = arr[i];
                arr[i] = arr[gt];
                arr[gt] = tmp;

                /*
                 * The element swapped from the upper partition has not
                 * yet been classified, so 'i' must not be incremented.
                 */
                --gt;
            }
            /*
             * Current value is equal to the pivot.
             */
            else
            {
                ++i;
            }
        }

        /*
         * The partitioning is now complete:
         *
         *     [low .. lt-1] : < pivot
         *     [lt  .. gt]   : == pivot
         *     [gt+1 .. high]: > pivot
         *
         * Sort the smaller partition recursively and process the larger
         * partition iteratively. This limits the maximum recursion depth.
         */
        if (lt - low < high - gt)
        {
            /*
             * Recursively sort the smaller left partition.
             */
            new_quickSort(arr, low, lt - 1);

            /*
             * Continue iteratively with the larger right partition.
             */
            low = gt + 1;
        }
        else
        {
            /*
             * Recursively sort the smaller right partition.
             */
            new_quickSort(arr, gt + 1, high);

            /*
             * Continue iteratively with the larger left partition.
             */
            high = lt - 1;
        }
    }
}



/*
rgb_to_yiq - Convert RGB to YIQ Color Model
Description:

The rgb_to_yiq function converts RGB (Red, Green, Blue) color values to the YIQ color model.
The YIQ color model is used primarily in video encoding systems (such as NTSC) and separates the
luminance (Y) from chrominance (I and Q) to optimize the encoding of color information.

    Y (Luminance): Represents the brightness of the color (monochrome information).
    I (In-phase chrominance): Encodes the color difference along the red-blue axis.
    Q (Quadrature chrominance): Encodes the color difference along the green-blue axis.

This function computes the Y, I, and Q components based on the input RGB values and returns
a structure containing these values.

Parameters:

    r (float): The red component of the color, in the range [0.0, 1.0].
    g (float): The green component of the color, in the range [0.0, 1.0].
    b (float): The blue component of the color, in the range [0.0, 1.0].

Returns:

The function returns a struct yiq containing the following components:

    y (float): Luminance (Y) component, in the range [0.0, 1.0].
    i (float): In-phase chrominance (I) component, in the range [-1.0, 1.0].
    q (float): Quadrature chrominance (Q) component, in the range [-1.0, 1.0].

Formula:

The conversion from RGB to YIQ is done using the following formulas:

    Y (Luminance):
    Y=0.299⋅R+0.587⋅G+0.114⋅B
    Y=0.299⋅R+0.587⋅G+0.114⋅B

    I (In-phase Chrominance):
    I=0.5959⋅R−0.2746⋅G−0.3213⋅B
    I=0.5959⋅R−0.2746⋅G−0.3213⋅B

    Q (Quadrature Chrominance):
    Q=0.2115⋅R−0.5227⋅G+0.3112⋅B
    Q=0.2115⋅R−0.5227⋅G+0.3112⋅B
*/
// Convert RGB values to YIQ
inline struct yiq rgb_to_yiq(const float r, const float g, const float b)
{
    // Initialize the YIQ structure to hold the resulting Y, I, Q values
    struct yiq yiq_;
    yiq_.y = 0.0f;  // Luminance (Y)
    yiq_.i = 0.0f;  // In-phase chrominance (I)
    yiq_.q = 0.0f;  // Quadrature chrominance (Q)

    // Calculate the Y (luminance) component using the standard formula
    // Y = 0.299 * R + 0.587 * G + 0.114 * B
    yiq_.y = (float)0.299 * r + (float)0.587 * g + (float)0.114 * b;

    // Calculate the I (in-phase chrominance) component
    // I = 0.5959 * R - 0.2746 * G - 0.3213 * B
    yiq_.i = (float)0.5959 * r - (float)0.2746 * g - (float)0.3213 * b;

    // Calculate the Q (quadrature chrominance) component
    // Q = 0.2115 * R - 0.5227 * G + 0.3112 * B
    yiq_.q = (float)0.2115 * r - (float)0.5227 * g + (float)0.3112 * b;

    // Return the resulting YIQ structure
    return yiq_;
}


/*

yiq_to_rgb - Convert YIQ to RGB Color Model
Description:

The yiq_to_rgb function converts YIQ color model values to RGB (Red, Green, Blue) color space.
The YIQ model is commonly used in video encoding (e.g., NTSC) and separates luminance (Y) from
chrominance (I and Q). This function performs the reverse transformation, converting YIQ values back to RGB.

    Y (Luminance): Represents the brightness of the color.
    I (In-phase chrominance): Encodes the color difference along the red-blue axis.
    Q (Quadrature chrominance): Encodes the color difference along the green-blue axis.

This function uses a mathematical formula to compute the RGB components from the provided
YIQ components and ensures the resulting RGB values are within the valid range [0.0, 1.0].
Parameters:

    y (float): The luminance component of the color, in the range [0.0, 1.0].
    i (float): The in-phase chrominance component, in the range [-1.0, 1.0].
    q (float): The quadrature chrominance component, in the range [-1.0, 1.0].

Returns:

The function returns a struct rgb containing the RGB components of the color:

    r (float): The red component, in the range [0.0, 1.0].
    g (float): The green component, in the range [0.0, 1.0].
    b (float): The blue component, in the range [0.0, 1.0].

Formula:

The conversion from YIQ to RGB is done using the following formulas:

    R (Red):
    R=Y+0.956⋅I+0.619⋅Q
    R=Y+0.956⋅I+0.619⋅Q

    G (Green):
    G=Y−0.272⋅I−0.647⋅Q
    G=Y−0.272⋅I−0.647⋅Q

    B (Blue):
    B=Y−1.106⋅I+1.703⋅Q
    B=Y−1.106⋅I+1.703⋅Q

After the RGB components are calculated, they are clamped to ensure that they stay within the valid range [0.0, 1.0]:

    If any component is less than 0.0, it is clamped to 0.0.
    If any component is greater than 1.0, it is clamped to 1.0.

*/


// Convert YIQ to RGB color model
inline struct rgb yiq_to_rgb(const float y, const float i, const float q)
{
    // Initialize the rgb structure to hold the result
    struct rgb rgb_;

    rgb_.r = 0.0f;  // Red component (initialize to 0.0)
    rgb_.g = 0.0f;  // Green component (initialize to 0.0)
    rgb_.b = 0.0f;  // Blue component (initialize to 0.0)

    // Calculate the RGB values using the YIQ-to-RGB conversion formulas:
    // R = Y + 0.956 * I + 0.619 * Q
    float r = y + (float)0.956 * i + (float)0.619 * q;

    // G = Y - 0.272 * I - 0.647 * Q
    float g = y - (float)0.272 * i - (float)0.647 * q;

    // B = Y - 1.106 * I + 1.703 * Q
    float b = y - (float)1.106 * i + (float)1.703 * q;

    // Assign the calculated RGB values to the rgb structure
    rgb_.r = r;
    rgb_.g = g;
    rgb_.b = b;

    // Ensure the RGB components are within the valid range [0.0, 1.0]
    if (r < 0) {
        rgb_.r = (float)0.0;  // Clamp red to 0.0 if it is less than 0
    } else if (r > 1.0) {
        rgb_.r = (float)1.0;  // Clamp red to 1.0 if it exceeds 1.0
    }

    if (g < 0) {
        rgb_.g = (float)0.0;  // Clamp green to 0.0 if it is less than 0
    } else if (g > 1.0) {
        rgb_.g = (float)1.0;  // Clamp green to 1.0 if it exceeds 1.0
    }

    if (b < 0) {
        rgb_.b = (float)0.0;  // Clamp blue to 0.0 if it is less than 0
    } else if (b > 1.0) {
        rgb_.b = (float)1.0;  // Clamp blue to 1.0 if it exceeds 1.0
    }

    // Return the RGB structure with the final values
    return rgb_;
}




/**
 * Convert a wavelength (in nanometers) to an approximate RGB color.
 *
 * This function maps a wavelength in the visible light spectrum
 * (380 nm to 750 nm) to an RGB color using a piecewise approximation
 * based on human visual perception.
 *
 * The algorithm is adapted from Dan Bruton’s method:
 * http://www.physics.sfasu.edu/astro/color/spectra.html
 *
 * ------------------------------------------------------------------
 * Visible spectrum ranges (approximate):
 *
 *   Violet : 380–440 nm
 *   Blue   : 440–490 nm
 *   Green  : 490–510 nm
 *   Yellow : 510–580 nm
 *   Orange : 580–645 nm
 *   Red    : 645–750 nm
 *
 * ------------------------------------------------------------------
 *
 * Parameters
 * ----------
 * wavelength : int
 *     Wavelength in nanometers. Expected range: [380, 750].
 *
 * gamma : float
 *     Gamma correction factor. Typical values:
 *       - 1.0 → linear
 *       - >1  → darker tones
 *       - <1  → brighter tones
 *
 * Returns
 * -------
 * struct rgb_color_int
 *     RGB color with components in [0, 255].
 *
 * Notes
 * -----
 * - Uses piecewise linear interpolation per spectral band.
 * - Applies gamma correction via powf().
 * - Uses clamping + rounding to avoid overflow and banding.
 * - Violet region applies stronger blue emphasis (gamma + 3).
 *
 * Performance
 * -----------
 * This function uses powf() and is relatively expensive.
 * For high-performance rendering, consider using a LUT.
 */
inline struct rgb_color_int wavelength_to_rgb(int wavelength, float gamma)
{
    // --- Initialize output color (default: black) ---
    struct rgb_color_int color = {0, 0, 0};

    // --- Validate wavelength range ---
    if (wavelength < 380 || wavelength > 750)
        return color;

    float attenuation = 0.0f;
    float value = 0.0f;

    // VIOLET
    if (wavelength <= 440)
    {
      float attenuation = 0.3f + 0.7f * (wavelength - 380.0f) / 60.0f;
      color.r = (int)fmaxf((powf((((380 - wavelength) / 60.0f) * attenuation), gamma) * 255.0f), 0);

      color.b = (int)(powf(attenuation, gamma + 3.0f) * 255.0f);
    }

    // ============================================================
    // BLUE (440–490 nm)
    // Blue full, green increasing
    // ============================================================
    else if (wavelength <= 490)
    {
        float t = (wavelength - 440.0f) / 50.0f;

        value = powf(t, gamma) * 255.0f;
        color.g = (int)(fminf(fmaxf(value, 0.0f), 255.0f));

        color.b = 255;
    }

    // ============================================================
    // GREEN (490–510 nm)
    // Green full, blue decreasing
    // ============================================================
    else if (wavelength <= 510)
    {
        float t = (510.0f - wavelength) / 20.0f;

        color.g = 255;

        value = powf(t, gamma) * 255.0f;
        color.b = (int)(fminf(fmaxf(value, 0.0f), 255.0f));
    }

    // ============================================================
    // YELLOW (510–580 nm)
    // Green full, red increasing
    // ============================================================
    else if (wavelength <= 580)
    {
        float t = (wavelength - 510.0f) / 70.0f;

        value = powf(t, gamma) * 255.0f;
        color.r = (int)(fminf(fmaxf(value, 0.0f), 255.0f));

        color.g = 255;
    }

    // ============================================================
    // ORANGE (580–645 nm)
    // Red full, green decreasing
    // ============================================================
    else if (wavelength <= 645)
    {
        float t = (645.0f - wavelength) / 65.0f;

        color.r = 255;

        value = powf(t, gamma) * 255.0f;
        color.g = (int)(fminf(fmaxf(value, 0.0f), 255.0f));
    }

    // ============================================================
    // RED (645–750 nm)
    // Red fades out toward infrared
    // ============================================================
    else
    {
        attenuation = 0.3f + 0.7f * (750.0f - wavelength) / 105.0f;

        value = powf(attenuation, gamma) * 255.0f;
        color.r = (int)(fminf(fmaxf(value, 0.0f), 255.0f));
    }

    return color;
}



inline struct rgb_color_int wavelength_to_rgb_custom(int wavelength, int arr[], float gamma)
{

    struct rgb_color_int color;
    color.r = (int)0;
    color.g = (int)0;
    color.b = (int)0;

    float attenuation=0;

    // VIOLET
    if ((wavelength >= arr[0]) & (wavelength <= arr[1]))
    {
      attenuation = 0.3f + 0.7f * (wavelength - (float)arr[0]) / (float)(arr[1] - arr[0]);
      color.r = (int)fmaxf(((float)pow(((((float)arr[0] - wavelength) /
      (float)(arr[1] - arr[0])) * attenuation), gamma) * 255.0f), 0);
      color.b = (int)(powf(attenuation, gamma + 3.0f) * 255.0f);
    }

    // BLUE
    else if((wavelength >=arr[2]) && (wavelength <= arr[3]))
    {
      color.g = (int)((float)powf((wavelength - (float)arr[2]) /
      (float)(arr[3] - arr[2]), gamma) * 255.0f);
      color.b = 255;
    }


    // GREEN
    else if ((wavelength>=arr[4]) && (wavelength <= arr[5])){
      color.g = 255;
      color.b = (int)(powf(((float)arr[5] - wavelength) /(float)(arr[5] - arr[4]), gamma) * 255.0f);
    }



    // YELLOW
    else if ((wavelength>=arr[6]) && (wavelength <= arr[7])){
      color.r = (int)(powf((wavelength - (float)arr[6]) / (float)(arr[7] - arr[6]), gamma) * 255.0f);
      color.g = 255;

    }


    // ORANGE
    else if ((wavelength>=arr[8]) && (wavelength <= arr[9])){
      color.r = 255;
      color.g = (int)(powf(((float)arr[9] - wavelength) / (float)(arr[9] - arr[8]), gamma) * 255.0f);
    }


    // RED
    else if ((wavelength>=arr[10]) && (wavelength <= arr[11])){
      attenuation = 0.3f + 0.7f * ((float)arr[11] - wavelength) / (float)(arr[11] - arr[10]);
      color.r = (int)(powf(attenuation, gamma) * 255.0f);

    }
    else
    {
    wavelength = (int)fmaxf((float)wavelength, 1000.0f);
    attenuation = (float)(0.99f * (float)(1000.0f - (float)wavelength) / (float)(1000.0f - arr[11]));
    color.r = (int)attenuation;
    color.r = (int)(powf(attenuation, gamma) * 255.0f);
    color.g = 0;
    color.b = 0;
    }
    return color;
}




//
///* Function to linearly interpolate between a0 and a1
// * Weight w should be in the range [0.0, 1.0]
// */
//float interpolate(float a0, float a1, float w) {
//    /* // You may want clamping by inserting:
//     * if (0.0 > w) return a0;
//     * if (1.0 < w) return a1;
//     */
//    return (a1 - a0) * w + a0;
//    /* // Use this cubic interpolation [[Smoothstep]] instead, for a smooth appearance:
//     * return (a1 - a0) * (3.0 - w * 2.0) * w * w + a0;
//     *
//     * // Use [[Smootherstep]] for an even smoother result with a second derivative equal to zero on boundaries:
//     * return (a1 - a0) * ((w * (w * 6.0 - 15.0) + 10.0) * w * w * w) + a0;
//     */
//}
//
//typedef struct {
//    float x, y;
//} vector2;
//
///* Create pseudorandom direction vector
// */
//vector2 randomGradient(int ix, int iy) {
//    // No precomputed gradients mean this works for any number of grid coordinates
//    const unsigned w = 8 * sizeof(unsigned);
//    const unsigned s = w / 2; // rotation width
//    unsigned a = ix, b = iy;
//    a *= 3284157443; b ^= (a << s) | (a >> (w-s));
//    b *= 1911520717; a ^= (b << s) | (b >> (w-s));
//    a *= 2048419325;
//    float random = a * (3.14159265f / ~(~0u >> 1)); // in [0, 2*Pi]
//    vector2 v;
//    v.x = (float)sinf(random); v.y = (float)cosf(random);
//    return v;
//}
//
//// Computes the dot product of the distance and gradient vectors.
//float dotGridGradient(int ix, int iy, float x, float y) {
//    // Get gradient from integer coordinates
//    vector2 gradient = randomGradient(ix, iy);
//
//    // Compute the distance vector
//    float dx = x - (float)ix;
//    float dy = y - (float)iy;
//
//    // Compute the dot-product
//    return (dx*gradient.x + dy*gradient.y);
//}

// C function to find maximum in arr[] of size n
inline int get_largest(int arr[], int n)
{
    int i;

    // Initialize maximum element
    int max = arr[0];

    // Traverse array elements from second and
    // compare every element with current max
    for (i = 1; i < n; i++)
        if (arr[i] > max)
            max = arr[i];

    return max;
}


// C function to find minimum in arr[] of size n
// Integer array values
inline int min_c(int arr[], int n)
{
    int i;

    // Initialize minimum element
    int min = arr[0];

    // Traverse array elements from second and
    // compare every element with current min
    for (i = 1; i < n; i++)
        if (arr[i] < min)
            min = arr[i];

    return min;
}


/**
 * Compute the minimum value of a float array.
 *
 * This function scans a contiguous array of floating-point values
 * and returns the smallest element.
 *
 * Parameters
 * ----------
 * arr : const float*
 *     Pointer to the first element of the input array.
 *     Must not be NULL.
 *
 * n : unsigned int
 *     Number of elements in the array.
 *     Must be greater than 0.
 *
 * Returns
 * -------
 * float
 *     The minimum value found in the array.
 *
 * Preconditions
 * -------------
 * - `arr` must be a valid pointer to at least `n` elements.
 * - `n > 0`
 *
 * Notes
 * -----
 * - Runs in O(n) time with a single pass.
 * - No bounds checking is performed beyond assertions.
 * - Suitable for performance-critical code (inlined).
 *
 * Warnings
 * --------
 * - If `arr` is NULL or `n == 0`, behavior is undefined in release
 *   builds (asserts may be disabled).
 */
static inline float min_f(const float arr[], unsigned int n)
{
    // --- Validate input (debug only) ---
    assert(arr != NULL);
    assert(n > 0);

    // --- Initialize with first element ---
    float min_val = arr[0];

    // --- Iterate through remaining elements ---
    for (unsigned int i = 1; i < n; i++)
    {
        // Update minimum if a smaller value is found
        if (arr[i] < min_val)
            min_val = arr[i];
    }

    // --- Return result ---
    return min_val;
}

// C function to find minimum in arr[] of size n
// float array values
inline struct s_min minf_struct(float arr[], unsigned int n)
{
    unsigned int i=0;

    struct s_min s_min_f;
    s_min_f.value = (float)0.0;
    s_min_f.index = (unsigned int)0;

    // Initialize minimum element
    float min = arr[0];

    // Find min value from array
    for (i = 1; i < n; i++)
        if (arr[i] < min)
            min = arr[i];

    s_min_f.value = min;
    s_min_f.index = i;
    return s_min_f;
}



inline unsigned int min_index(float arr[], unsigned int n)
{
    unsigned int i=0;

    // Initialize minimum element
    unsigned int index = 0;
    float min = arr[0];

    // Find min value from array
    for (i = 1; i < n; i++)
        if (arr[i] < min){
            min = arr[i];
            index = i;
            }
    return index;
}


//int main(){
//};

/*
 * =============================================================================
 * RGB <-> HSL CONVERSION TEST AND PERFORMANCE BENCHMARK
 * =============================================================================
 *
 * This test program performs two tests on the RGB/HSL conversion functions:
 *
 * 1. PERFORMANCE BENCHMARK
 * ------------------------
 *    Measures the execution time of struct_rgb_to_hsl() using
 *    QueryPerformanceCounter(), the high-resolution performance counter
 *    provided by the Windows API.
 *
 *    A fixed RGB color is converted to HSL repeatedly for a large number
 *    of iterations. The total execution time and average time per conversion
 *    are then reported.
 *
 *    The input RGB components are normalized from the 8-bit range [0, 255]
 *    to the floating-point range [0.0, 1.0].
 *
 *
 * 2. EXHAUSTIVE RGB -> HSL -> RGB VALIDATION
 * ------------------------------------------
 *    Tests every possible 8-bit RGB color combination:
 *
 *        256 x 256 x 256 = 16,777,216 colors
 *
 *    Each RGB color is converted to HSL and then converted back to RGB:
 *
 *        RGB -> HSL -> RGB
 *
 *    The reconstructed RGB values are converted back to the 8-bit range
 *    [0, 255] and compared with the original input values.
 *
 *    This provides an exhaustive round-trip test of the RGB/HSL conversion
 *    functions for all possible 24-bit RGB colors.
 *
 *    The hue component is also checked to ensure that it remains within
 *    the expected normalized range [0.0, 1.0].
 *
 *
 * HSV / HSL COMPONENTS
 * --------------------
 *
 *    HSL:
 *
 *        h = Hue
 *        s = Saturation
 *        l = Lightness
 *
 *    RGB:
 *
 *        r = Red
 *        g = Green
 *        b = Blue
 *
 *
 * REQUIRED HEADERS
 * ----------------
 *    <stdio.h>    printf()
 *    <math.h>     round(), fabs()
 *    <windows.h>  LARGE_INTEGER, LONGLONG,
 *                 QueryPerformanceFrequency(),
 *                 QueryPerformanceCounter()
 *
 * =============================================================================
 */

int main(void)
{
    /*
     * Structures used to store the results of the RGB <-> HSL conversions.
     */
    struct hsl hsl_;
    struct rgb rgb_;

    /*
     * Individual HSL components:
     *
     *     h = Hue
     *     l = Lightness
     *     s = Saturation
     */
    double h, l, s;

    /*
     * Individual RGB components after converting the normalized RGB result
     * back to the 8-bit [0, 255] range.
     */
    double r, g, b;

    /*
     * Loop counters used by the exhaustive RGB validation.
     */
    int i, j, k;

    /*
     * Number of failed tests.
     *
     * The program terminates immediately when the first error is detected,
     * so this value will normally remain 0 or become 1.
     */
    int errors = 0;

    /*
     * Number of RGB -> HSL conversions performed by the benchmark.
     *
     * A large number of iterations reduces the relative influence of timer
     * resolution and measurement overhead.
     */
    const long long iterations = 100000000LL;

    /*
     * ========================================================================
     * PERFORMANCE BENCHMARK
     * ========================================================================
     *
     * Benchmark struct_rgb_to_hsl() using a fixed RGB input.
     *
     * The RGB components are normalized from [0, 255] to [0.0, 1.0]:
     *
     *     R = 25  -> 25 / 255
     *     G = 60  -> 60 / 255
     *     B = 128 -> 128 / 255
     *
     * QueryPerformanceCounter() is used because it provides a high-resolution
     * timer suitable for measuring very fast functions on Windows.
     */
    printf("Benchmarking struct_rgb_to_hsl()...\n");

    /*
     * Windows high-resolution performance-counter structures.
     *
     * frequency contains the number of counter ticks per second.
     * begin and end contain the counter values before and after the benchmark.
     */
    LARGE_INTEGER frequency;
    LARGE_INTEGER begin;
    LARGE_INTEGER end;

    /*
     * Retrieve the frequency of the high-resolution performance counter.
     *
     * This value is required to convert counter ticks into seconds.
     */
    if (!QueryPerformanceFrequency(&frequency)) {
        printf("QueryPerformanceFrequency failed.\n");
        return -1;
    }

    /*
     * Record the performance-counter value immediately before the benchmark.
     */
    if (!QueryPerformanceCounter(&begin)) {
        printf("QueryPerformanceCounter(begin) failed.\n");
        return -1;
    }

    /*
     * Display the initial performance-counter value.
     */
    printf("BEGIN = %lld\n", begin.QuadPart);

    /*
     * Execute the RGB -> HSL conversion repeatedly.
     *
     * The result is stored in hsl_ so that the conversion result remains
     * available after the benchmark.
     */
    for (i = 0; i < iterations; ++i) {
        hsl_ = struct_rgb_to_hsl(
            25.0 / 255.0,
            60.0 / 255.0,
            128.0 / 255.0
        );
    }

    /*
     * Record the performance-counter value immediately after the benchmark.
     */
    if (!QueryPerformanceCounter(&end)) {
        printf("QueryPerformanceCounter(end) failed.\n");
        return -1;
    }

    /*
     * Display the final performance-counter value.
     */
    printf("END   = %lld\n", end.QuadPart);

    /*
     * Calculate the number of performance-counter ticks elapsed during
     * the benchmark.
     */
    LONGLONG ticks = end.QuadPart - begin.QuadPart;

    printf("TICKS = %lld\n", ticks);

    /*
     * Convert the elapsed counter ticks into seconds.
     *
     * frequency.QuadPart contains the number of counter ticks per second.
     */
    double time_spent =
        (double)ticks / (double)frequency.QuadPart;

    /*
     * Display the total benchmark execution time.
     */
    printf("Total time: %.9f seconds\n", time_spent);

    /*
     * Display the number of RGB -> HSL conversions performed.
     */
    printf("Iterations: %lld\n", iterations);

    /*
     * Calculate the average execution time of one conversion.
     *
     * The result is displayed in nanoseconds:
     *
     *     seconds / iterations * 1,000,000,000
     */
    printf("Time/call: %.3f ns\n",
           time_spent * 1.0e9 / (double)iterations);

    /*
     * ========================================================================
     * EXHAUSTIVE RGB -> HSL -> RGB VALIDATION
     * ========================================================================
     *
     * Test every possible 8-bit RGB color.
     *
     * The three nested loops generate all combinations of:
     *
     *     Red   = 0..255
     *     Green = 0..255
     *     Blue  = 0..255
     *
     * Total number of tested colors:
     *
     *     256 x 256 x 256 = 16,777,216
     */
    printf("\nTesting RGB -> HSL -> RGB...\n");

    /*
     * Iterate through every possible red channel value.
     */
    for (i = 0; i < 256; ++i) {

        /*
         * Iterate through every possible green channel value.
         */
        for (j = 0; j < 256; ++j) {

            /*
             * Iterate through every possible blue channel value.
             */
            for (k = 0; k < 256; ++k) {

                /*
                 * Convert the 8-bit RGB input from [0, 255] to normalized
                 * floating-point RGB values in the [0.0, 1.0] range.
                 */
                hsl_ = struct_rgb_to_hsl(
                    i / 255.0f,
                    j / 255.0f,
                    k / 255.0f
                );

                /*
                 * Extract the HSL components from the result structure.
                 */
                h = hsl_.h;
                l = hsl_.l;
                s = hsl_.s;

                /*
                 * Verify that the hue is within its expected normalized range.
                 *
                 * Valid hue:
                 *
                 *     0.0 <= h <= 1.0
                 *
                 * A value outside this range indicates an invalid HSL result.
                 */
                if (h < 0.0 || h > 1.0) {
                    printf("\nInvalid hue: %f", h);
                    return -1;
                }

                /*
                 * Convert the HSL value back to normalized RGB.
                 *
                 * The RGB components returned by struct_hsl_to_rgb() are
                 * expected to be within the [0.0, 1.0] range.
                 */
                rgb_ = struct_hsl_to_rgb(h, s, l);

                /*
                 * Convert the normalized RGB components back to the
                 * 8-bit [0, 255] range.
                 *
                 * round() removes small floating-point errors introduced
                 * during the RGB -> HSL -> RGB conversion.
                 */
                r = round(rgb_.r * 255.0f);
                g = round(rgb_.g * 255.0f);
                b = round(rgb_.b * 255.0f);

                /*
                 * Compare the reconstructed RGB values with the original
                 * 8-bit RGB input.
                 *
                 * fabs() is used because r, g, and b are double values.
                 *
                 * The tolerance of 0.1 ensures that the reconstructed
                 * integer-valued channel must effectively match the original
                 * RGB channel.
                 */
                if (fabs(i - r) > 0.1 ||
                    fabs(j - g) > 0.1 ||
                    fabs(k - b) > 0.1) {

                    /*
                     * Display the RGB color that caused the failure.
                     */
                    printf("\n\nRGB INPUT:  R:%d G:%d B:%d",
                           i, j, k);

                    /*
                     * Display the reconstructed RGB values.
                     */
                    printf("\nRGB OUTPUT: R:%f G:%f B:%f",
                           r, g, b);

                    /*
                     * Display the intermediate HSL values.
                     */
                    printf("\nHSL: H:%f L:%f S:%f\n",
                           h, l, s);

                    /*
                     * Increment the error counter.
                     *
                     * The test terminates immediately below.
                     */
                    errors++;

                    return -1;
                }
            }
        }
    }

    /*
     * If execution reaches this point, all 16,777,216 possible 8-bit RGB
     * colors successfully passed the RGB -> HSL -> RGB round-trip test.
     */
    printf("All tests passed.\n");

    /*
     * Display the total number of detected errors.
     */
    printf("Errors: %d\n", errors);

    /*
     * Return 0 to indicate successful completion.
     */
    return 0;
}

/*
 * =============================================================================
 * RGB <-> HSV VALIDATION AND PERFORMANCE TEST
 * =============================================================================
 *
 * This test program performs two independent tests on the RGB/HSV conversion
 * functions:
 *
 * 1. PERFORMANCE BENCHMARK
 * ------------------------
 *    Measures the execution time of struct_rgb_to_hsv() over a large number
 *    of iterations.
 *
 *    The same RGB color is converted repeatedly:
 *
 *        RGB -> HSV
 *
 *    The elapsed time is measured using clock(). The average execution time
 *    per call is then calculated.
 *
 *    Note:
 *    For highly accurate benchmarking of very fast functions on Windows,
 *    QueryPerformanceCounter() is preferable to clock().
 *
 *
 * 2. EXHAUSTIVE ROUND-TRIP VALIDATION
 * -----------------------------------
 *    Tests every possible 8-bit RGB color combination:
 *
 *        256 x 256 x 256 = 16,777,216 colors
 *
 *    Each RGB color is converted to HSV and then converted back to RGB:
 *
 *        RGB -> HSV -> RGB
 *
 *    The resulting RGB values are rounded back to the [0, 255] integer range
 *    and compared with the original input values.
 *
 *    The test therefore verifies that the conversion functions preserve every
 *    possible 8-bit RGB color through a complete RGB -> HSV -> RGB round trip.
 *
 *    A tolerance of 0.1 is used for the final RGB comparison. Because the
 *    output values are rounded with round(), a correctly reconstructed
 *    8-bit channel should normally differ from its original integer value
 *    by no more than this tolerance.
 *
 *
 *    The HSV components are also checked to ensure that hue remains within
 *    the expected [0.0, 1.0] range.
 *
 *
 * REQUIRED HEADERS
 * ----------------
 *    <stdio.h>    printf()
 *    <time.h>     clock(), CLOCKS_PER_SEC
 *    <math.h>     round(), fabs()
 *
 * =============================================================================
 */

/*
 * =============================================================================
 * RGB <-> HSV CONVERSION TEST AND PERFORMANCE BENCHMARK
 * =============================================================================
 *
 * This test program performs two tests on the RGB/HSV conversion functions:
 *
 * 1. PERFORMANCE BENCHMARK
 * ------------------------
 *    Measures the execution time of struct_rgb_to_hsv() using
 *    QueryPerformanceCounter(), the high-resolution performance counter
 *    provided by the Windows API.
 *
 *    A fixed RGB color is converted to HSV repeatedly for a large number
 *    of iterations. The total execution time and average time per conversion
 *    are then reported.
 *
 *    The input RGB components are normalized from the 8-bit range [0, 255]
 *    to the floating-point range [0.0, 1.0].
 *
 *
 * 2. EXHAUSTIVE RGB -> HSV -> RGB VALIDATION
 * ------------------------------------------
 *    Tests every possible 8-bit RGB color combination:
 *
 *        256 x 256 x 256 = 16,777,216 colors
 *
 *    Each RGB color is converted to HSV and then converted back to RGB:
 *
 *        RGB -> HSV -> RGB
 *
 *    The reconstructed RGB values are converted back to the 8-bit range
 *    [0, 255] and compared with the original input values.
 *
 *    This provides an exhaustive round-trip test of the RGB/HSV conversion
 *    functions for all possible 24-bit RGB colors.
 *
 *    The hue component is also checked to ensure that it remains within
 *    the expected normalized range [0.0, 1.0].
 *
 *
 * REQUIRED HEADERS
 * ----------------
 *    <stdio.h>    printf()
 *    <math.h>     round(), fabs()
 *    <windows.h>  LARGE_INTEGER, LONGLONG,
 *                 QueryPerformanceFrequency(),
 *                 QueryPerformanceCounter()
 *
 * =============================================================================
 */

//int main(void)
//{
//    /*
//     * Structures used to store the results of the RGB <-> HSV conversions.
//     */
//    struct hsv hsv_;
//    struct rgb rgb_;
//
//    /*
//     * Individual HSV components:
//     *
//     *     h = Hue
//     *     s = Saturation
//     *     v = Value
//     */
//    double h, s, v;
//
//    /*
//     * Individual RGB components after converting the normalized RGB result
//     * back to the 8-bit [0, 255] range.
//     */
//    double r, g, b;
//
//    /*
//     * Loop counters used by the exhaustive RGB validation.
//     */
//    int i, j, k;
//
//    /*
//     * Number of failed tests.
//     *
//     * The program terminates immediately when the first error is detected,
//     * so this value will normally remain 0 or become 1.
//     */
//    int errors = 0;
//
//    /*
//     * Number of RGB -> HSV conversions performed by the benchmark.
//     *
//     * A large number of iterations reduces the relative influence of the
//     * timer resolution and measurement overhead.
//     */
//    const long long iterations = 1000000000LL;
//
//    /*
//     * ========================================================================
//     * PERFORMANCE BENCHMARK
//     * ========================================================================
//     *
//     * Benchmark struct_rgb_to_hsv() using a fixed RGB input.
//     *
//     * The RGB components are normalized from [0, 255] to [0.0, 1.0]:
//     *
//     *     R = 25  -> 25 / 255
//     *     G = 60  -> 60 / 255
//     *     B = 128 -> 128 / 255
//     *
//     * QueryPerformanceCounter() is used instead of clock() because it provides
//     * a high-resolution timer suitable for measuring very fast functions.
//     */
//    printf("Benchmarking struct_rgb_to_hsv()...\n");
//
//    /*
//     * Windows high-resolution performance-counter structures.
//     *
//     * frequency contains the number of counter ticks per second.
//     * begin and end contain the counter values before and after the benchmark.
//     */
//    LARGE_INTEGER frequency;
//    LARGE_INTEGER begin;
//    LARGE_INTEGER end;
//
//    /*
//     * Retrieve the frequency of the high-resolution performance counter.
//     *
//     * This value is required to convert counter ticks into seconds.
//     */
//    if (!QueryPerformanceFrequency(&frequency)) {
//        printf("QueryPerformanceFrequency failed.\n");
//        return -1;
//    }
//
//    /*
//     * Record the performance-counter value immediately before the benchmark.
//     */
//    if (!QueryPerformanceCounter(&begin)) {
//        printf("QueryPerformanceCounter(begin) failed.\n");
//        return -1;
//    }
//
//    /*
//     * Display the initial counter value.
//     *
//     * This is mainly useful when debugging or verifying the timer.
//     */
//    printf("BEGIN = %lld\n", begin.QuadPart);
//
//    /*
//     * Execute the RGB -> HSV conversion repeatedly.
//     *
//     * The result is stored in hsv_ so that the result of the conversion
//     * remains available after the loop.
//     */
//    for (i = 0; i < iterations; ++i) {
//        hsv_ = struct_rgb_to_hsv(
//            25.0 / 255.0,
//            60.0 / 255.0,
//            128.0 / 255.0
//        );
//    }
//
//    /*
//     * Record the performance-counter value immediately after the benchmark.
//     */
//    if (!QueryPerformanceCounter(&end)) {
//        printf("QueryPerformanceCounter(end) failed.\n");
//        return -1;
//    }
//
//    /*
//     * Display the final counter value.
//     */
//    printf("END   = %lld\n", end.QuadPart);
//
//    /*
//     * Calculate the number of performance-counter ticks elapsed during
//     * the benchmark.
//     */
//    LONGLONG ticks = end.QuadPart - begin.QuadPart;
//
//    printf("TICKS = %lld\n", ticks);
//
//    /*
//     * Convert the elapsed counter ticks into seconds.
//     *
//     * frequency.QuadPart contains the number of counter ticks per second.
//     */
//    double time_spent =
//        (double)ticks / (double)frequency.QuadPart;
//
//    /*
//     * Display the total benchmark execution time.
//     */
//    printf("Total time: %.9f seconds\n", time_spent);
//
//    /*
//     * Display the number of RGB -> HSV conversions performed.
//     */
//    printf("Iterations: %lld\n", iterations);
//
//    /*
//     * Calculate the average execution time of one conversion.
//     *
//     * The result is displayed in nanoseconds:
//     *
//     *     seconds / iterations * 1,000,000,000
//     */
//    printf("Time/call: %.5f ns\n",
//           time_spent * 1.0e9 / (double)iterations);
//
//    /*
//     * ========================================================================
//     * EXHAUSTIVE RGB -> HSV -> RGB VALIDATION
//     * ========================================================================
//     *
//     * Test every possible 8-bit RGB color.
//     *
//     * The three nested loops generate all combinations of:
//     *
//     *     Red   = 0..255
//     *     Green = 0..255
//     *     Blue  = 0..255
//     *
//     * Total number of tested colors:
//     *
//     *     256 x 256 x 256 = 16,777,216
//     */
//    printf("\nTesting RGB -> HSV -> RGB...\n");
//
//    /*
//     * Iterate through every possible red channel value.
//     */
//    for (i = 0; i < 256; ++i) {
//
//        /*
//         * Iterate through every possible green channel value.
//         */
//        for (j = 0; j < 256; ++j) {
//
//            /*
//             * Iterate through every possible blue channel value.
//             */
//            for (k = 0; k < 256; ++k) {
//
//                /*
//                 * Convert the 8-bit RGB input from [0, 255] to normalized
//                 * floating-point RGB values in the [0.0, 1.0] range.
//                 */
//                hsv_ = struct_rgb_to_hsv(
//                    i / 255.0,
//                    j / 255.0,
//                    k / 255.0
//                );
//
//                /*
//                 * Extract the HSV components from the result structure.
//                 */
//                h = hsv_.h;
//                s = hsv_.s;
//                v = hsv_.v;
//
//                /*
//                 * Verify that the hue is within its expected normalized range.
//                 *
//                 * Valid hue:
//                 *
//                 *     0.0 <= h <= 1.0
//                 *
//                 * A value outside this range indicates an invalid HSV result.
//                 */
//                if (h < 0.0 || h > 1.0) {
//                    printf("\nInvalid hue: %f", h);
//                    return -1;
//                }
//
//                /*
//                 * Convert the HSV value back to normalized RGB.
//                 *
//                 * The RGB components returned by struct_hsv_to_rgb() are
//                 * expected to be within the [0.0, 1.0] range.
//                 */
//                rgb_ = struct_hsv_to_rgb(h, s, v);
//
//                /*
//                 * Convert the normalized RGB components back to the
//                 * 8-bit [0, 255] range.
//                 *
//                 * round() removes the small floating-point differences that
//                 * can occur during the RGB -> HSV -> RGB conversion.
//                 */
//                r = round(rgb_.r * 255.0);
//                g = round(rgb_.g * 255.0);
//                b = round(rgb_.b * 255.0);
//
//                /*
//                 * Compare the reconstructed RGB values with the original
//                 * 8-bit RGB input.
//                 *
//                 * fabs() is used because r, g, and b are double values.
//                 *
//                 * The tolerance of 0.1 ensures that the reconstructed
//                 * integer-valued channel must effectively match the original
//                 * RGB channel.
//                 */
//                if (fabs(i - r) > 0.1 ||
//                    fabs(j - g) > 0.1 ||
//                    fabs(k - b) > 0.1) {
//
//                    /*
//                     * Display the RGB color that caused the failure.
//                     */
//                    printf("\n\nRGB INPUT:  R:%d G:%d B:%d", i, j, k);
//
//                    /*
//                     * Display the reconstructed RGB values.
//                     */
//                    printf("\nRGB OUTPUT: R:%f G:%f B:%f",
//                           r, g, b);
//
//                    /*
//                     * Display the intermediate HSV values.
//                     */
//                    printf("\nHSV: H:%f S:%f V:%f\n",
//                           h, s, v);
//
//                    /*
//                     * Increment the error counter.
//                     *
//                     * The test terminates immediately below, so this will
//                     * normally only be incremented once.
//                     */
//                    errors++;
//
//                    return -1;
//                }
//            }
//        }
//    }
//
//    /*
//     * If execution reaches this point, all 16,777,216 possible 8-bit RGB
//     * colors successfully passed the RGB -> HSV -> RGB round-trip test.
//     */
//    printf("All tests passed.\n");
//
//    /*
//     * Display the total number of detected errors.
//     */
//    printf("Errors: %d\n", errors);
//
//    /*
//     * Return 0 to indicate successful completion.
//     */
//    return 0;
//}


//printf("\nError(s) found n=%i", n);
//float hh;
//hh = 1.2f;
//hh = (float)fmodf(hh, 1.0f);
//printf("\n%f", hh);
//
//hh = -0.5f;
//hh = (float)fmodf(hh, 1.0f);
//printf("\n%f", hh);
//
//
//hh = 1.2f;
//hh =hh % 1.0f;
//printf("\n%f", hh);
//
//hh = -0.5f;
//hh = hh %1.0f;
//printf("\n%f", hh);
//
//return 0;
//}
