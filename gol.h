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
 * @return gol_t*
 *
 * Note: the engine is single-threaded by design. An earlier multi-threaded
 * version existed, but at the current per-step cost (~40 us on a 2000x1000
 * grid) the fixed sync overhead of futex-based wakes dominates any parallel
 * gain, so threading was removed for clarity.
 */
gol_t* gol_new(size_t width, size_t height, const uint8_t* initial_state);

gol_t* gol_new_random(size_t width, size_t height, uint32_t seed);

void gol_free(gol_t* game);

void gol_step(gol_t* game);

int gol_get_state(const gol_t* game, uint8_t* buffer, size_t buffer_size);

int gol_get_partial_state(const gol_t* game, uint8_t* buffer, size_t buffer_size,
                      size_t x, size_t y, size_t w, size_t h);
