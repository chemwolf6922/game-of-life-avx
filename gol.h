#pragma once

#include <stdint.h>
#include <stddef.h>

typedef struct gol_s gol_t;

/**
 * @brief Create a new Game of Life instance.
 *
 * @param width
 * @param height
 * @param initial_state Each cell is represented as a byte.
 * @param worker_count Number of worker threads to spawn. Pass 0 to auto-detect
 *                     (uses the number of online CPUs). Capped internally so
 *                     it never exceeds the number of blocks. Pass 1 to run
 *                     synchronously on the calling thread with no pool.
 * @return gol_t*
 */
gol_t* gol_new(size_t width, size_t height, const uint8_t* initial_state, size_t worker_count);

void gol_free(gol_t* game);

void gol_step(gol_t* game);

int gol_get_state(const gol_t* game, uint8_t* buffer, size_t buffer_size);
