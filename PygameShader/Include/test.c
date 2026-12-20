#include <stdio.h>
#include <windows.h>

int main(void)
{
    LARGE_INTEGER frequency;
    LARGE_INTEGER begin;
    LARGE_INTEGER end;

    const int iterations = 100000000;
    volatile double result = 0.0;

    QueryPerformanceFrequency(&frequency);

    printf("Frequency: %lld\n", frequency.QuadPart);
    printf("Iterations: %d\n", iterations);

    QueryPerformanceCounter(&begin);

    for (int i = 0; i < iterations; ++i) {
        result += 25.0 / 255.0;
    }

    QueryPerformanceCounter(&end);

    const LONGLONG ticks =
        end.QuadPart - begin.QuadPart;

    const double elapsed =
        (double)ticks / (double)frequency.QuadPart;

    printf("Result: %.15f\n", result);
    printf("Ticks: %lld\n", ticks);
    printf("Total time: %.9f seconds\n", elapsed);
    printf("Time/call: %.3f ns\n",
           elapsed * 1.0e9 / iterations);
    printf("Calls/sec: %.3f million\n",
           iterations / elapsed / 1.0e6);

    return 0;
}