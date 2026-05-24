#pragma once

#include <stddef.h>
#include <stdint.h>

/**
 * Naive reference implementation of Game of Life. Single-threaded, no SIMD,
 * no fancy layout. Exists purely as a correctness oracle to compare against
 * the accelerated implementation in gol.c.
 */
typedef struct gol_base_s gol_base_t;

gol_base_t* gol_base_new(size_t width, size_t height, const uint8_t* initial_state);
void gol_base_free(gol_base_t* game);
void gol_base_step(gol_base_t* game);
int gol_base_get_state(const gol_base_t* game, uint8_t* buffer, size_t buffer_size);
