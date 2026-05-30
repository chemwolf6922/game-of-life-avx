#pragma once

#include <stdint.h>
#include <stddef.h>

typedef struct gol_s gol_t;

/**
 * @brief Create a new Game of Life instance.
 *
 * @param width
 * @param height
 * @param initial_state One byte per cell; non-zero means alive. Must not be NULL;
 *                      use gol_new_random for a randomly-initialised grid without
 *                      materialising a width*height byte buffer.
 * @param worker_count  Number of worker threads. 0 = no threads (runs entirely
 *                      on the calling thread, no pool is created). >=1 spawns
 *                      that many workers; capped internally at block_count.
 * @return gol_t*
 */
gol_t* gol_new(size_t width, size_t height, const uint8_t* initial_state,
               size_t worker_count);

gol_t* gol_new_random(size_t width, size_t height, uint32_t seed,
                      size_t worker_count);

void gol_free(gol_t* game);

void gol_step(gol_t* game);

int gol_get_state(const gol_t* game, uint8_t* buffer, size_t buffer_size);

int gol_get_partial_state(const gol_t* game, uint8_t* buffer, size_t buffer_size,
                      size_t x, size_t y, size_t w, size_t h);
