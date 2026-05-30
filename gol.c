#include "gol.h"

#include <stdlib.h>
#include <string.h>
#include <immintrin.h>
#include <stdbool.h>
#include <pthread.h>
#include <semaphore.h>

/**
 * @brief Bit-packed AVX2 layout. One bit per cell.
 *
 * Each block is one __m256i (32 bytes / 4 x uint64_t lanes) wide and holds
 * 248 data columns. Per lane k of a row:
 *
 *   bit  0      : external R column (mirror)
 *   bits 1..62  : 62 data cells (cols k*62 + (b-1) within block)
 *   bit  63     : external R column (mirror)
 *
 * Internal "R columns" mirror across adjacent 64-bit lanes inside the same
 * row: lane(k+1) bit 0 == lane(k) bit 62, and lane(k) bit 63 == lane(k+1)
 * bit 1. The two outermost R cols (lane 0 bit 0, lane 3 bit 63) mirror
 * the neighbouring block.
 *
 * `_mm256_slli_epi64(R, 1)` / `_mm256_srli_epi64(R, 1)` shift each 64-bit
 * lane independently -- exactly the lane-confined horizontal shift we need.
 * The R-column bits feed the missing neighbour into the first/last data
 * bit of each lane.
 *
 * Top and bottom rows of each block are zero (Z padding).
 *
 * Optional worker pool: gol_new* takes a worker_count. 0 disables threading
 * entirely (no pthread_create at all). >=1 spawns that many workers that
 * sync with the main thread via per-worker `start` semaphores and a shared
 * `done` semaphore (two phases per step: kernel, then paddings).
 */

#define LANE_DATA   62                  /* data bits per 64-bit lane */
#define BLOCK_DATA  (LANE_DATA * 4)     /* = 248: data cells per block */
#define ROW_BYTES   32

typedef enum gol_phase_e
{
    GOL_PHASE_UPDATE_BLOCKS = 0,
    GOL_PHASE_UPDATE_PADDINGS = 1,
} gol_phase_t;

typedef struct gol_worker_s
{
    pthread_t tid;
    struct gol_s* game;
    sem_t start;        /* main posts here to wake this specific worker */
    size_t start_block;
    size_t end_block;
} gol_worker_t;

struct gol_s
{
    size_t width;
    size_t height;
    size_t block_size;
    size_t block_count;
    /* Worker pool (NULL/0 when worker_count == 0). */
    size_t worker_count;
    gol_worker_t* workers;
    sem_t done;         /* workers post here on phase completion */
    bool stop;
    gol_phase_t phase;
    /* Mask of valid data bits for the LAST block. Applied in the kernel so
       cells in the partially-used tail can never come alive. Stored as 4 u64
       rather than __m256i because malloc only guarantees 16-byte alignment
       and direct __m256i field access uses aligned loads. */
    uint64_t tail_mask[4];
    uint8_t blocks[];
};

static void gol_update_block(gol_t* game, size_t i);
static void gol_update_paddings(gol_t* game, size_t i);
static void* gol_worker_main(void* arg);

static inline uint64_t* row_lanes(uint8_t* block, size_t row_idx)
{
    return (uint64_t*)(block + row_idx * ROW_BYTES);
}
static inline const uint64_t* row_lanes_c(const uint8_t* block, size_t row_idx)
{
    return (const uint64_t*)(block + row_idx * ROW_BYTES);
}

typedef int (*cell_init_fn)(void* ctx, size_t x, size_t y);

static gol_t* gol_new_with_fn(size_t width, size_t height,
                              cell_init_fn fn, void* ctx,
                              size_t worker_count)
{
    if (width == 0 || height == 0)
        return NULL;
    size_t block_count = (width + BLOCK_DATA - 1) / BLOCK_DATA;
    size_t block_size = (height + 2) * ROW_BYTES;
    size_t total_size = sizeof(gol_t) + block_count * block_size;
    gol_t* game = (gol_t*)malloc(total_size);
    if (!game)
        return NULL;
    memset(game, 0, sizeof(gol_t));
    game->width = width;
    game->height = height;
    game->block_size = block_size;
    game->block_count = block_count;

    /* Zero all blocks (including padding rows). */
    memset(game->blocks, 0, block_count * block_size);

    /* Fill data bits from the per-cell init function. */
    for (size_t y = 0; y < height; y++)
    {
        for (size_t x = 0; x < width; x++)
        {
            if (!fn(ctx, x, y))
                continue;
            size_t i = x / BLOCK_DATA;
            size_t c = x % BLOCK_DATA;
            size_t k = c / LANE_DATA;
            size_t b = (c % LANE_DATA) + 1;
            uint64_t* row = row_lanes(game->blocks + i * block_size, y + 1);
            row[k] |= (1ULL << b);
        }
    }

    /* Build tail mask: 1 at every valid data bit in the last block, 0 elsewhere
       (in particular 0 at every R column position, bits 0 and 63 of each lane). */
    {
        size_t real_cols = width - (block_count - 1) * BLOCK_DATA;
        game->tail_mask[0] = game->tail_mask[1] = 0;
        game->tail_mask[2] = game->tail_mask[3] = 0;
        for (size_t c = 0; c < real_cols; c++)
        {
            size_t k = c / LANE_DATA;
            size_t b = (c % LANE_DATA) + 1;
            game->tail_mask[k] |= (1ULL << b);
        }
    }

    /* Prime R columns before the first step. */
    for (size_t i = 0; i < block_count; i++)
        gol_update_paddings(game, i);

    /* No threading requested -- done. */
    if (worker_count == 0)
        return game;

    /* Cap workers at block_count (no point spawning more than there is work). */
    if (worker_count > block_count)
        worker_count = block_count;
    game->worker_count = worker_count;

    if (sem_init(&game->done, 0, 0) != 0)
    {
        game->worker_count = 0;
        gol_free(game);
        return NULL;
    }

    game->workers = (gol_worker_t*)calloc(worker_count, sizeof(gol_worker_t));
    if (!game->workers)
    {
        sem_destroy(&game->done);
        game->worker_count = 0;
        gol_free(game);
        return NULL;
    }

    /* Partition block range across workers (static, near-equal slices). */
    size_t per = block_count / worker_count;
    size_t rem = block_count % worker_count;
    size_t cursor = 0;
    for (size_t t = 0; t < worker_count; t++)
    {
        size_t take = per + (t < rem ? 1 : 0);
        game->workers[t].game = game;
        game->workers[t].start_block = cursor;
        game->workers[t].end_block = cursor + take;
        cursor += take;
        if (sem_init(&game->workers[t].start, 0, 0) != 0)
        {
            for (size_t k = 0; k < t; k++)
                sem_destroy(&game->workers[k].start);
            sem_destroy(&game->done);
            free(game->workers);
            game->workers = NULL;
            game->worker_count = 0;
            gol_free(game);
            return NULL;
        }
    }

    for (size_t t = 0; t < worker_count; t++)
    {
        if (pthread_create(&game->workers[t].tid, NULL,
                           gol_worker_main, &game->workers[t]) != 0)
        {
            /* Tell already-spawned workers to stop, then clean up. */
            game->stop = true;
            for (size_t k = 0; k < t; k++)
                sem_post(&game->workers[k].start);
            for (size_t k = 0; k < t; k++)
                pthread_join(game->workers[k].tid, NULL);
            for (size_t k = 0; k < worker_count; k++)
                sem_destroy(&game->workers[k].start);
            sem_destroy(&game->done);
            free(game->workers);
            game->workers = NULL;
            game->worker_count = 0;
            gol_free(game);
            return NULL;
        }
    }

    return game;
}

typedef struct {
    const uint8_t* buf;
    size_t width;
} buf_ctx_t;

static int cell_from_buf(void* ctx, size_t x, size_t y)
{
    buf_ctx_t* c = (buf_ctx_t*)ctx;
    return c->buf[y * c->width + x] != 0;
}

static int cell_random(void* ctx, size_t x, size_t y)
{
    (void)ctx; (void)x; (void)y;
    return (rand() & 3) == 0;   /* ~25% alive */
}

gol_t* gol_new(size_t width, size_t height, const uint8_t* initial_state,
               size_t worker_count)
{
    if (!initial_state)
        return NULL;
    buf_ctx_t ctx = { initial_state, width };
    return gol_new_with_fn(width, height, cell_from_buf, &ctx, worker_count);
}

gol_t* gol_new_random(size_t width, size_t height, uint32_t seed,
                      size_t worker_count)
{
    srand(seed);
    return gol_new_with_fn(width, height, cell_random, NULL, worker_count);
}

void gol_free(gol_t* game)
{
    if (!game)
        return;
    if (game->worker_count > 0 && game->workers)
    {
        game->stop = true;
        for (size_t t = 0; t < game->worker_count; t++)
            sem_post(&game->workers[t].start);
        for (size_t t = 0; t < game->worker_count; t++)
            pthread_join(game->workers[t].tid, NULL);
        for (size_t t = 0; t < game->worker_count; t++)
            sem_destroy(&game->workers[t].start);
        sem_destroy(&game->done);
        free(game->workers);
    }
    free(game);
}

void gol_step(gol_t* game)
{
    if (game->worker_count == 0)
    {
        for (size_t i = 0; i < game->block_count; i++)
            gol_update_block(game, i);
        for (size_t i = 0; i < game->block_count; i++)
            gol_update_paddings(game, i);
        return;
    }

    /* Phase 0: kernel. Post to each worker, wait for N completions. */
    game->phase = GOL_PHASE_UPDATE_BLOCKS;
    for (size_t t = 0; t < game->worker_count; t++)
        sem_post(&game->workers[t].start);
    for (size_t t = 0; t < game->worker_count; t++)
        sem_wait(&game->done);

    /* Phase 1: paddings. Same dance. */
    game->phase = GOL_PHASE_UPDATE_PADDINGS;
    for (size_t t = 0; t < game->worker_count; t++)
        sem_post(&game->workers[t].start);
    for (size_t t = 0; t < game->worker_count; t++)
        sem_wait(&game->done);
}

int gol_get_state(const gol_t* game, uint8_t* buffer, size_t buffer_size)
{
    if (!game || !buffer)
        return -1;
    size_t width = game->width;
    size_t height = game->height;
    if (buffer_size < width * height)
        return -1;
    for (size_t y = 0; y < height; y++)
    {
        for (size_t x = 0; x < width; x++)
        {
            size_t i = x / BLOCK_DATA;
            size_t c = x % BLOCK_DATA;
            size_t k = c / LANE_DATA;
            size_t b = (c % LANE_DATA) + 1;
            const uint64_t* row = row_lanes_c(game->blocks + i * game->block_size, y + 1);
            buffer[y * width + x] = (uint8_t)((row[k] >> b) & 1ULL);
        }
    }
    return 0;
}

int gol_get_partial_state(const gol_t* game, uint8_t* buffer, size_t buffer_size,
                          size_t x, size_t y, size_t w, size_t h)
{
    if (!game || !buffer) return -1;
    if (w == 0 || h == 0) return -1;
    if (x + w > game->width || y + h > game->height) return -1;
    if (buffer_size < w * h) return -1;
    for (size_t yy = 0; yy < h; yy++)
    {
        for (size_t xx = 0; xx < w; xx++)
        {
            size_t gx = x + xx;
            size_t i = gx / BLOCK_DATA;
            size_t c = gx % BLOCK_DATA;
            size_t k = c / LANE_DATA;
            size_t b = (c % LANE_DATA) + 1;
            const uint64_t* row = row_lanes_c(game->blocks + i * game->block_size, (y + yy) + 1);
            buffer[yy * w + xx] = (uint8_t)((row[k] >> b) & 1ULL);
        }
    }
    return 0;
}

/* Bit-sliced full-adder of three 1-bit inputs (a, b, c) -> (hi, lo) such that
   2*hi + lo == a + b + c at each bit position. */
static inline void bit_add3(__m256i a, __m256i b, __m256i c,
                            __m256i* lo, __m256i* hi)
{
    __m256i ab = _mm256_xor_si256(a, b);
    *lo = _mm256_xor_si256(ab, c);
    *hi = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(c, ab));
}

static void gol_update_block(gol_t* game, size_t block_index)
{
    uint8_t* block = game->blocks + block_index * game->block_size;
    const bool is_last = (block_index + 1 == game->block_count);
    const __m256i tail_mask = _mm256_loadu_si256((const __m256i*)game->tail_mask);
    const __m256i ones = _mm256_set1_epi64x(-1);

    __m256i prev = _mm256_loadu_si256((const __m256i*)block);
    __m256i curr = _mm256_loadu_si256((const __m256i*)(block + ROW_BYTES));
    for (size_t j = 1; j <= game->height; j++)
    {
        __m256i next = _mm256_loadu_si256((const __m256i*)(block + (j + 1) * ROW_BYTES));

        /* Horizontal 3-sum per row: count of {left, self, right} per bit. */
        __m256i pL = _mm256_slli_epi64(prev, 1);
        __m256i pR = _mm256_srli_epi64(prev, 1);
        __m256i p0, p1; bit_add3(pL, prev, pR, &p0, &p1);

        __m256i cL = _mm256_slli_epi64(curr, 1);
        __m256i cR = _mm256_srli_epi64(curr, 1);
        __m256i c0, c1; bit_add3(cL, curr, cR, &c0, &c1);

        __m256i nL = _mm256_slli_epi64(next, 1);
        __m256i nR = _mm256_srli_epi64(next, 1);
        __m256i n0, n1; bit_add3(nL, next, nR, &n0, &n1);

        /* Sum three 2-bit numbers (p1:p0) + (c1:c0) + (n1:n0) -> (s3:s2:s1:s0). */
        __m256i s0, cy0; bit_add3(p0, c0, n0, &s0, &cy0);
        __m256i t0, t1;  bit_add3(p1, c1, n1, &t0, &t1);
        __m256i s1 = _mm256_xor_si256(t0, cy0);
        __m256i cy1 = _mm256_and_si256(t0, cy0);
        __m256i s2 = _mm256_xor_si256(t1, cy1);
        __m256i s3 = _mm256_and_si256(t1, cy1);

        /* GoL rule on 9-cell sum (8-neighbour + self):
             sum == 3                  -> next alive
             sum == 4 AND self alive   -> next alive
             otherwise                 -> next dead
           is3 = ~s3 & ~s2 &  s1 &  s0
           is4 = ~s3 &  s2 & ~s1 & ~s0  */
        __m256i nor_hi = _mm256_andnot_si256(_mm256_or_si256(s3, s2), ones);  /* ~(s3|s2) */
        __m256i nor_lo = _mm256_andnot_si256(_mm256_or_si256(s1, s0), ones);  /* ~(s1|s0) */
        __m256i s2_only = _mm256_andnot_si256(s3, s2);                         /* s2 & ~s3 */
        __m256i is3 = _mm256_and_si256(nor_hi, _mm256_and_si256(s1, s0));
        __m256i is4 = _mm256_and_si256(s2_only, nor_lo);
        __m256i alive = _mm256_or_si256(is3, _mm256_and_si256(is4, curr));

        if (is_last)
            alive = _mm256_and_si256(alive, tail_mask);

        prev = curr;
        curr = next;

        _mm256_storeu_si256((__m256i*)(block + j * ROW_BYTES), alive);
    }
}

static void gol_update_paddings(gol_t* game, size_t block_index)
{
    size_t block_size = game->block_size;
    size_t height = game->height;
    uint8_t* block = game->blocks + block_index * block_size;
    const bool has_left = (block_index > 0);
    const bool has_right = (block_index + 1 < game->block_count);
    /* Mask that keeps only data bits (clears bits 0 and 63) in each lane. */
    const uint64_t keep_data = ~((1ULL << 0) | (1ULL << 63));

    for (size_t j = 1; j <= height; j++)
    {
        uint64_t* row = row_lanes(block, j);

        /* 1. Clear all R-column bits. */
        row[0] &= keep_data;
        row[1] &= keep_data;
        row[2] &= keep_data;
        row[3] &= keep_data;

        /* 2. Internal R columns: mirror across each lane boundary inside this row. */
        row[1] |= ((row[0] >> 62) & 1ULL);          /* lane 1 bit 0  <- lane 0 bit 62 */
        row[0] |= ((row[1] >> 1)  & 1ULL) << 63;    /* lane 0 bit 63 <- lane 1 bit 1  */
        row[2] |= ((row[1] >> 62) & 1ULL);          /* lane 2 bit 0  <- lane 1 bit 62 */
        row[1] |= ((row[2] >> 1)  & 1ULL) << 63;    /* lane 1 bit 63 <- lane 2 bit 1  */
        row[3] |= ((row[2] >> 62) & 1ULL);          /* lane 3 bit 0  <- lane 2 bit 62 */
        row[2] |= ((row[3] >> 1)  & 1ULL) << 63;    /* lane 2 bit 63 <- lane 3 bit 1  */

        /* 3. External R columns. */
        if (has_left)
        {
            const uint64_t* lrow = row_lanes_c(
                game->blocks + (block_index - 1) * block_size, j);
            row[0] |= ((lrow[3] >> 62) & 1ULL);     /* lane 0 bit 0 <- left's lane 3 bit 62 */
        }
        if (has_right)
        {
            const uint64_t* rrow = row_lanes_c(
                game->blocks + (block_index + 1) * block_size, j);
            row[3] |= ((rrow[0] >> 1) & 1ULL) << 63; /* lane 3 bit 63 <- right's lane 0 bit 1 */
        }
        /* If no right neighbour, lane 3 bit 63 stays 0 (already cleared). */
    }
}

static void* gol_worker_main(void* arg)
{
    gol_worker_t* w = (gol_worker_t*)arg;
    gol_t* game = w->game;
    for (;;)
    {
        sem_wait(&w->start);
        if (game->stop)
            return NULL;
        if (game->phase == GOL_PHASE_UPDATE_BLOCKS)
        {
            for (size_t i = w->start_block; i < w->end_block; i++)
                gol_update_block(game, i);
        }
        else
        {
            for (size_t i = w->start_block; i < w->end_block; i++)
                gol_update_paddings(game, i);
        }
        sem_post(&game->done);
    }
}
