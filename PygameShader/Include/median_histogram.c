

#include <string.h>

/*
 * =============================================================================
 * 8-BIT HISTOGRAM MEDIAN EXTRACTION
 * =============================================================================
 *
 * Purpose
 * -------
 * This module provides optimized helper functions for extracting the median
 * value from a histogram containing unsigned 8-bit samples.
 *
 * Since an unsigned 8-bit value can take only 256 possible values (0..255),
 * a histogram contains exactly 256 bins:
 *
 *     hist[0]   -> number of samples with value 0
 *     hist[1]   -> number of samples with value 1
 *     ...
 *     hist[255] -> number of samples with value 255
 *
 * Unlike a sorting-based median calculation, these functions do not need to
 * sort the individual samples. They scan the histogram from the lowest value
 * to the highest value and locate the bin containing the median sample.
 *
 * This approach is particularly useful for uint8 image-processing algorithms,
 * such as histogram-based median filters, where the input value range is
 * fixed to 0..255.
 *
 * Two implementations are provided:
 *
 *     histogram_median_uint()
 *         Uses unsigned int histogram counters.
 *         Suitable when histogram bins may contain more than 255 samples.
 *
 *     histogram_median_uchar()
 *         Uses unsigned char histogram counters.
 *         Reduces the histogram memory footprint from 1024 bytes to 256 bytes.
 *         Suitable when each histogram bin is guaranteed not to exceed 255.
 *
 * Both functions:
 *
 *     - operate on exactly 256 histogram bins;
 *     - require a valid sample count;
 *     - return an unsigned 8-bit median value in the range 0..255;
 *     - can be called without the Python GIL;
 *     - perform no dynamic memory allocation;
 *     - are declared static inline so that the compiler can inline them
 *       into performance-critical image-processing code.
 *
 * Median extraction
 * -----------------
 * For N samples, the target median position is calculated as:
 *
 *     target = N >> 1
 *
 * The histogram is then accumulated from bin 0 to bin 255. The first bin
 * whose cumulative population is greater than the target contains the
 * median value.
 *
 * Example:
 *
 *     Histogram:
 *
 *         value:       10   11   12   13
 *         count:        2    3    4    1
 *
 *     Total samples = 10
 *     target        = 10 >> 1 = 5
 *
 *     Cumulative:
 *
 *         bin 10 -> 2
 *         bin 11 -> 5
 *         bin 12 -> 9  <-- median
 *
 *     Therefore, the median value is 12.
 *
 * =============================================================================
 */


/*
 * -----------------------------------------------------------------------------
 * histogram_median_uint
 * -----------------------------------------------------------------------------
 *
 * Extract the median value from a 256-bin histogram whose counters are stored
 * as unsigned int values.
 *
 * Parameters
 * ----------
 * hist : const unsigned int *
 *     Pointer to an array containing exactly 256 histogram counters.
 *     Each bin represents one possible uint8 value (0..255).
 *
 * count : unsigned int
 *     Total number of samples represented by the histogram.
 *
 * Returns
 * -------
 * uint8_t
 *     Median value in the range 0..255.
 *
 * Notes
 * -----
 * unsigned int counters allow individual histogram bins to contain more than
 * 255 samples. This version is therefore suitable for larger neighborhoods
 * where unsigned char histogram counters could overflow.
 *
 * The histogram itself occupies:
 *
 *     256 * sizeof(unsigned int)
 *
 * bytes.
 */
static inline uint8_t histogram_median_uint(
    const unsigned int *hist,
    const unsigned int count)
{
    /* Pointer used to scan the histogram from value 0 to value 255. */
    const unsigned int *p = hist;

    /* Calculate the zero-based median position. */
    unsigned int target = count >> 1;

    /* Running number of samples encountered so far. */
    unsigned int cumulative = 0;

    /* Scan all 256 possible uint8 values. */
    while (p < hist + 256) {

        /* Add the population of the current histogram bin. */
        cumulative += *p;

        /*
         * The first bin whose cumulative population exceeds the target
         * contains the median value.
         */
        if (cumulative > target)
            return (uint8_t)(p - hist);

        /* Move to the next histogram bin. */
        ++p;
    }

    /*
     * Fallback value.
     *
     * A valid histogram whose 'count' matches the total population should
     * always return from inside the loop. Returning 255 protects against
     * malformed or inconsistent histogram data.
     */
    return 255;
}


/*
 * -----------------------------------------------------------------------------
 * histogram_median_uchar
 * -----------------------------------------------------------------------------
 *
 * Extract the median value from a 256-bin histogram whose counters are stored
 * as unsigned char values.
 *
 * Parameters
 * ----------
 * hist : const unsigned char *
 *     Pointer to an array containing exactly 256 histogram counters.
 *     Each bin represents one possible uint8 value (0..255).
 *
 * count : unsigned int
 *     Total number of samples represented by the histogram.
 *
 * Returns
 * -------
 * uint8_t
 *     Median value in the range 0..255.
 *
 * Notes
 * -----
 * Each histogram counter is limited to 0..255. Therefore, this version must
 * only be used when no individual histogram bin can contain more than 255
 * samples.
 *
 * The histogram itself occupies only:
 *
 *     256 * sizeof(unsigned char)
 *
 * bytes.
 *
 * This reduces the histogram storage requirement from typically 1024 bytes
 * with unsigned int counters to 256 bytes with unsigned char counters.
 */
static inline uint8_t histogram_median_uchar(
    const unsigned char *hist,
    const unsigned int count)
{
    /* Pointer used to scan the histogram from value 0 to value 255. */
    const unsigned char *p = hist;

    /* Calculate the zero-based median position. */
    unsigned int target = count >> 1;

    /*
     * Use an unsigned int for the cumulative population even though the
     * histogram counters themselves are unsigned char.
     *
     * This prevents the cumulative sum from overflowing at 255.
     */
    unsigned int cumulative = 0;

    /* Scan all 256 possible uint8 values. */
    while (p < hist + 256) {

        /* Add the population of the current histogram bin. */
        cumulative += *p;

        /*
         * The first bin whose cumulative population exceeds the target
         * contains the median value.
         */
        if (cumulative > target)
            return (uint8_t)(p - hist);

        /* Move to the next histogram bin. */
        ++p;
    }

    /*
     * Fallback value.
     *
     * A valid histogram whose 'count' matches the total population should
     * always return from inside the loop. Returning 255 protects against
     * malformed or inconsistent histogram data.
     */
    return 255;
}