#include "gol.h"

#include <stdlib.h>
#include <string.h>
#include <immintrin.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdbool.h>
#include <unistd.h>

/**
 * @brief Each block is 32 bytes wide (one __m256i), holding 28 data cells.
 *
 * Byte layout per row:
 *   byte 0           : external R column (mirror of left neighbour byte 30)
 *   bytes 1..14      : 14 data cells (left half, fits in low 128-bit lane)
 *   bytes 15, 16     : internal R columns (mirror across halves within row)
 *   bytes 17..30     : 14 data cells (right half, fits in high 128-bit lane)
 *   byte 31          : external R column (mirror of right neighbour byte 1)
 *
 * Top and bottom rows of the block are Z (zero) padding, like before.
 *
 * The horizontal SIMD shift (_mm256_slli_si256/_mm256_srli_si256) is
 * lane-confined per 128-bit half. That is exactly the property we need:
 * the left half and the right half each see their own R columns at byte 0
 * and byte 15 (low lane) / byte 16 and byte 31 (high lane). The internal R
 * columns at bytes 15 and 16 carry the cross-half data so the kernel can
 * compute correct 8-neighbour sums for the inner data cells without
 * crossing lanes.
 */
typedef enum gol_phase_e
{
    GOL_PHASE_UPDATE_BLOCKS = 0,
    GOL_PHASE_UPDATE_PADDINGS = 1,
} gol_phase_t;

typedef struct gol_worker_s
{
    pthread_t tid;
    struct gol_s* game;
    sem_t start;        /* posted by main to wake this specific worker */
    size_t start_block;
    size_t end_block;
} gol_worker_t;

struct gol_s 
{
    size_t width;
    size_t height;
    size_t worker_count;
    gol_worker_t* workers;
    sem_t* done;
    bool stop;
    gol_phase_t phase;
    size_t block_size;
    size_t block_count;
    uint8_t blocks[];
};

static void gol_update_block(gol_t* game, size_t block_index);
static void gol_update_paddings(gol_t* game, size_t block_index);
static void* gol_worker_main(void* arg);

gol_t* gol_new(size_t width, size_t height, const uint8_t* initial_state, size_t worker_count)
{
    if (width == 0 || height == 0)
        return NULL;
    size_t block_count = (width + 27) / 28;
    size_t block_size = (height + 2) * 32;
    size_t total_size = sizeof(gol_t) + block_count * block_size;
    gol_t* game = (gol_t*)malloc(total_size);
    if (!game)
        return NULL;
    memset(game, 0, sizeof(gol_t));
    game->width = width;
    game->height = height;
    game->block_size = block_size;
    game->block_count = block_count;

    /* Resolve worker count. 0 => auto-detect; cap at block_count. */
    if (worker_count == 0)
    {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        worker_count = (n > 0) ? (size_t)n : 1;
    }
    if (worker_count > block_count)
        worker_count = block_count;
    if (worker_count == 0)
        worker_count = 1;
    game->worker_count = worker_count;

    for (size_t i = 0; i < block_count; i++)
    {
        uint8_t* block = game->blocks + i * block_size;
        /* Top zero-padding row */
        memset(block, 0, 32);
        /* Bottom zero-padding row */
        memset(block + (height + 1) * 32, 0, 32);
        /* Interior rows: 14 data cols at bytes 1..14, 14 more at bytes 17..30. */
        for (size_t j = 0; j < height; j++)
        {
            uint8_t* row = block + (j + 1) * 32;
            /* R columns (byte 0, 15, 16, 31) start zero; sync'd by gol_update_paddings */
            memset(row, 0, 32);
            for (size_t c = 0; c < 28; c++)
            {
                size_t x = i * 28 + c;
                if (!initial_state || x >= width)
                    continue;
                size_t byte_idx = (c < 14) ? (c + 1) : (c + 3);
                row[byte_idx] = initial_state[j * width + x] ? 1 : 0;
            }
        }
    }

    /* Prime the R columns so the very first gol_step sees correct neighbors
       across block and intra-block boundaries. */
    for (size_t i = 0; i < block_count; i++)
        gol_update_paddings(game, i);

    /* Single-threaded: no pool needed. */
    if (worker_count <= 1)
        return game;

    /* Allocate pool resources. */
    game->workers = (gol_worker_t*)calloc(worker_count, sizeof(gol_worker_t));
    game->done    = (sem_t*)malloc(sizeof(sem_t));
    if (!game->workers || !game->done)
    {
        gol_free(game);
        return NULL;
    }
    if (sem_init(game->done, 0, 0) != 0)
    {
        free(game->done); game->done = NULL;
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
        game->workers[t].game        = game;
        game->workers[t].start_block = cursor;
        game->workers[t].end_block   = cursor + take;
        cursor += take;
        if (sem_init(&game->workers[t].start, 0, 0) != 0)
        {
            /* Roll back: destroy already-initialised sems. */
            for (size_t k = 0; k < t; k++)
                sem_destroy(&game->workers[k].start);
            game->worker_count = 0;
            gol_free(game);
            return NULL;
        }
    }

    /* Spawn workers. */
    for (size_t t = 0; t < worker_count; t++)
    {
        if (pthread_create(&game->workers[t].tid, NULL, gol_worker_main, &game->workers[t]) != 0)
        {
            /* Tear down the workers we already spawned. */
            game->stop = true;
            for (size_t k = 0; k < t; k++)
                sem_post(&game->workers[k].start);
            for (size_t k = 0; k < t; k++)
                pthread_join(game->workers[k].tid, NULL);
            for (size_t k = 0; k < worker_count; k++)
                sem_destroy(&game->workers[k].start);
            game->worker_count = 0;
            gol_free(game);
            return NULL;
        }
    }
    return game;
}

void gol_free(gol_t* game)
{
    if (!game)
        return;
    if (game->worker_count > 1 && game->workers)
    {
        game->stop = true;
        for (size_t t = 0; t < game->worker_count; t++)
            sem_post(&game->workers[t].start);
        for (size_t t = 0; t < game->worker_count; t++)
            pthread_join(game->workers[t].tid, NULL);
        for (size_t t = 0; t < game->worker_count; t++)
            sem_destroy(&game->workers[t].start);
    }
    if (game->done)  { sem_destroy(game->done);  free(game->done);  }
    free(game->workers);
    free(game);
}

void gol_step(gol_t* game)
{
    if (game->worker_count <= 1)
    {
        for (size_t i = 0; i < game->block_count; i++)
            gol_update_block(game, i);
        for (size_t i = 0; i < game->block_count; i++)
            gol_update_paddings(game, i);
        return;
    }

    /* Phase 0: update blocks. */
    game->phase = GOL_PHASE_UPDATE_BLOCKS;
    for (size_t t = 0; t < game->worker_count; t++)
        sem_post(&game->workers[t].start);
    for (size_t t = 0; t < game->worker_count; t++)
        sem_wait(game->done);

    /* Phase 1: update paddings (R columns + last-block dead column). */
    game->phase = GOL_PHASE_UPDATE_PADDINGS;
    for (size_t t = 0; t < game->worker_count; t++)
        sem_post(&game->workers[t].start);
    for (size_t t = 0; t < game->worker_count; t++)
        sem_wait(game->done);
}

int gol_get_state(const gol_t* game, uint8_t* buffer, size_t buffer_size)
{
    if (!game || !buffer)
        return -1;
    size_t width = game->width;
    size_t height = game->height;
    if (buffer_size < width * height)
        return -1;
    for (size_t i = 0; i < game->block_count; i++)
    {
        const uint8_t* block = game->blocks + i * game->block_size;
        for (size_t j = 0; j < height; j++)
        {
            const uint8_t* row = block + (j + 1) * 32;
            for (size_t c = 0; c < 28; c++)
            {
                size_t x = i * 28 + c;
                if (x >= width)
                    break;
                size_t byte_idx = (c < 14) ? (c + 1) : (c + 3);
                buffer[j * width + x] = row[byte_idx];
            }
        }
    }
    return 0;
}

static void gol_update_block(gol_t* game, size_t block_index)
{
    uint8_t* block = game->blocks + block_index * game->block_size;
    __m256i prev = _mm256_loadu_si256((const __m256i*)block);
    __m256i curr = _mm256_loadu_si256((const __m256i*)(block + 32));
    for (size_t j = 1; j <= game->height; j++)
    {
        __m256i next = _mm256_loadu_si256((const __m256i*)(block + (j + 1) * 32));
        __m256i sum  = _mm256_add_epi8(_mm256_add_epi8(prev, curr), next);
        /* Horizontal 3-sum within each 128-bit lane (lane-confined shifts). */
        __m256i sum2 = _mm256_add_epi8(sum, _mm256_slli_si256(sum, 1));
        sum2 = _mm256_add_epi8(sum2, _mm256_srli_si256(sum, 1));
        sum2 = _mm256_sub_epi8(sum2, curr);              /* 8-neighbour count */
        __m256i eq2 = _mm256_cmpeq_epi8(sum2, _mm256_set1_epi8(2));
        __m256i eq3 = _mm256_cmpeq_epi8(sum2, _mm256_set1_epi8(3));
        __m256i alive = _mm256_or_si256(eq3, _mm256_and_si256(eq2, curr));
        __m256i new_curr = _mm256_and_si256(alive, _mm256_set1_epi8(1));

        prev = curr;
        curr = next;

        _mm256_storeu_si256((__m256i*)(block + j * 32), new_curr);
    }
}

static void gol_update_paddings(gol_t* game, size_t block_index)
{
    size_t block_size = game->block_size;
    size_t height = game->height;
    uint8_t* block = game->blocks + block_index * block_size;

    /* Left external R column (byte 0). */
    if (block_index > 0)
    {
        const uint8_t* left = game->blocks + (block_index - 1) * block_size;
        for (size_t j = 1; j <= height; j++)
            block[j * 32 + 0] = left[j * 32 + 30];
    }
    else
    {
        for (size_t j = 1; j <= height; j++)
            block[j * 32 + 0] = 0;
    }

    /* Internal R columns (bytes 15 and 16) mirror across the half-boundary
       within the same row of this block. */
    for (size_t j = 1; j <= height; j++)
    {
        uint8_t* row = block + j * 32;
        row[15] = row[17];
        row[16] = row[14];
    }

    /* Right external R column (byte 31), plus rightmost-block padding zero. */
    if (block_index + 1 < game->block_count)
    {
        const uint8_t* right = game->blocks + (block_index + 1) * block_size;
        for (size_t j = 1; j <= height; j++)
            block[j * 32 + 31] = right[j * 32 + 1];
    }
    else
    {
        /* Rightmost block: zero the first unused data byte (or byte 31 if
           width is an exact multiple of 28). All bytes beyond it stay 0 by
           induction. */
        size_t real_cols = game->width - (game->block_count - 1) * 28;
        size_t pad_byte;
        if (real_cols >= 28)
            pad_byte = 31;
        else if (real_cols < 14)
            pad_byte = real_cols + 1;
        else
            pad_byte = real_cols + 3;
        for (size_t j = 1; j <= height; j++)
            block[j * 32 + pad_byte] = 0;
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
        sem_post(game->done);
    }
}
