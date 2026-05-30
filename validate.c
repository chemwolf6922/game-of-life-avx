/* Compare gol.c (accelerated) against gol_base.c (naive) step-for-step on
   random initial states across a range of sizes and worker counts. */

#include "gol.h"
#include "gol_base.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fill_random(uint8_t* buf, size_t n, unsigned seed, int density_inv)
{
    /* density_inv = N means roughly 1/N cells alive. */
    srand(seed);
    for (size_t i = 0; i < n; i++)
        buf[i] = ((rand() % density_inv) == 0) ? 1 : 0;
}

static int run_case(size_t w, size_t h, size_t steps, unsigned seed,
                    size_t workers)
{
    printf("[ %4zux%-4zu steps=%-4zu seed=%u workers=%zu ] ",
           w, h, steps, seed, workers);
    fflush(stdout);

    uint8_t* init = (uint8_t*)malloc(w * h);
    if (!init) { printf("alloc fail\n"); return 1; }
    fill_random(init, w * h, seed, 3);

    gol_t* fast = gol_new(w, h, init, workers);
    gol_base_t* base = gol_base_new(w, h, init);
    free(init);
    if (!fast || !base)
    {
        printf("ALLOC FAIL\n");
        if (fast) gol_free(fast);
        if (base) gol_base_free(base);
        return 1;
    }

    uint8_t* a = (uint8_t*)malloc(w * h);
    uint8_t* b = (uint8_t*)malloc(w * h);
    int fail = 0;
    for (size_t s = 1; s <= steps; s++)
    {
        gol_step(fast);
        gol_base_step(base);
        gol_get_state(fast, a, w * h);
        gol_base_get_state(base, b, w * h);
        if (memcmp(a, b, w * h) != 0)
        {
            printf("MISMATCH at step %zu\n", s);
            size_t shown = 0;
            for (size_t i = 0; i < w * h && shown < 12; i++)
            {
                if (a[i] != b[i])
                {
                    printf("    (%zu,%zu): fast=%u  base=%u\n",
                           i % w, i / w, a[i], b[i]);
                    shown++;
                }
            }
            fail = 1;
            break;
        }
    }
    if (!fail)
        printf("PASS\n");
    free(a); free(b);
    gol_free(fast);
    gol_base_free(base);
    return fail;
}

int main(void)
{
    int fails = 0;
    fails += run_case(  1,   1,  5, 1, 0);
    fails += run_case(  2,   2,  5, 2, 0);
    fails += run_case( 13,   7, 30, 3, 0);
    fails += run_case( 28,  10, 40, 4, 0);
    fails += run_case( 29,  10, 40, 5, 0);
    fails += run_case( 56,  10, 40, 6, 0);
    fails += run_case( 57,  10, 40, 7, 0);
    fails += run_case(100, 100, 30, 8, 0);
    fails += run_case(248,  50, 30, 9, 0);
    fails += run_case(249,  50, 30, 10, 0);
    fails += run_case(500, 200, 20, 11, 0);
    fails += run_case(497, 200, 20, 12, 0);
    fails += run_case(997, 257, 15, 13, 0);
    fails += run_case(1000, 500, 10, 14, 0);
    /* Same shapes, multi-threaded. */
    fails += run_case( 13,   7, 30, 3, 1);
    fails += run_case(100, 100, 30, 8, 2);
    fails += run_case(249,  50, 30, 10, 4);
    fails += run_case(500, 200, 20, 11, 4);
    fails += run_case(997, 257, 15, 13, 8);
    fails += run_case(1000, 500, 10, 14, 8);
    printf("\n%d failure(s)\n", fails);
    return fails ? 1 : 0;
}
