#include "gol.h"

#include <stdlib.h>
#include <string.h>
#include <immintrin.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdbool.h>
#include <unistd.h>

/**
 * @brief Each block contains The following structure
 * 
 * R: repeated values from neighboring blocks
 * Z: zero padding
 * The hight is the game height + 2 (for zero padding)
 * The width is 16, including 2 repeated values from neighboring blocks.
 * This should fit into a 128bit vector nicely. And the repetition allows for multi threaded updates without dependencies.
 * 
 * Z Z Z Z Z Z Z Z Z Z Z Z Z Z Z Z Z
 * R 0 1 2 3 4 5 6 7 8 9 A B C D E R
 * R 0 1 2 3 4 5 6 7 8 9 A B C D E R
 * R 0 1 2 3 4 5 6 7 8 9 A B C D E R
 * ...
 * Z Z Z Z Z Z Z Z Z Z Z Z Z Z Z Z Z
 * 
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
    size_t block_count = (width + 13) / 14;
    size_t block_size = (height + 2) * 16;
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
        memset(block, 0, 16);
        /* Bottom zero-padding row */
        memset(block + (height + 1) * 16, 0, 16);
        /* Interior rows: 14 data columns at offsets 1..14, plus R columns at 0 and 15 */
        for (size_t j = 0; j < height; j++)
        {
            uint8_t* row = block + (j + 1) * 16;
            /* Left repeated column (filled later by gol_update_paddings) */
            row[0] = 0;
            /* Right repeated column */
            row[15] = 0;
            for (size_t c = 0; c < 14; c++)
            {
                size_t x = i * 14 + c;
                if (initial_state && x < width)
                    row[c + 1] = initial_state[j * width + x] ? 1 : 0;
                else
                    row[c + 1] = 0;
            }
        }
    }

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
            const uint8_t* row = block + (j + 1) * 16;
            for (size_t c = 0; c < 14; c++)
            {
                size_t x = i * 14 + c;
                if (x >= width)
                    break;
                buffer[j * width + x] = row[c + 1];
            }
        }
    }
    return 0;
}

static void gol_update_block(gol_t* game, size_t block_index)
{
    uint8_t* block = game->blocks + block_index * game->block_size;
    __m128i prev = _mm_lddqu_si128((__m128i*)block);
    __m128i curr = _mm_lddqu_si128((__m128i*)(block + 16));
    for (size_t j = 1; j <= game->height; j++)
    {
        __m128i next = _mm_lddqu_si128((__m128i*)(block + (j + 1) * 16));
        __m128i sum = _mm_add_epi8(_mm_add_epi8(prev, curr), next);
        __m128i sum2 = _mm_add_epi8(sum, _mm_slli_si128(sum, 1));
        sum2 = _mm_add_epi8(sum2, _mm_srli_si128(sum, 1));
        sum2 = _mm_sub_epi8(sum2, curr);
        __m128i eq2 = _mm_cmpeq_epi8(sum2, _mm_set1_epi8(2));
        __m128i eq3 = _mm_cmpeq_epi8(sum2, _mm_set1_epi8(3));
        __m128i alive = _mm_or_si128(eq3, _mm_and_si128(eq2, curr));
        __m128i new_curr = _mm_and_si128(alive, _mm_set1_epi8(1));

        prev = curr;
        curr = next;

        _mm_storeu_si128((__m128i*)(block + j * 16), new_curr);
    }
}

static void gol_update_paddings(gol_t* game, size_t block_index)
{
    size_t block_size = game->block_size;
    size_t height = game->height;
    uint8_t* block = game->blocks + block_index * block_size;

    if (block_index > 0)
    {
        const uint8_t* left = game->blocks + (block_index - 1) * block_size;
        for (size_t j = 1; j <= height; j++)
            block[j * 16] = left[j * 16 + 14];
    }
    else
    {
        for (size_t j = 1; j <= height; j++)
            block[j * 16] = 0;
    }

    if (block_index + 1 < game->block_count)
    {
        const uint8_t* right = game->blocks + (block_index + 1) * block_size;
        for (size_t j = 1; j <= height; j++)
            block[j * 16 + 15] = right[j * 16 + 1];
    }
    else
    {
        /* Rightmost block: zero the first unused padding column.
           When width % 14 == 0 this is column 15 (the R column);
           otherwise it's the column just past the last real data column,
           and column 15 stays 0 by induction. */
        size_t pad_col = game->width - (game->block_count - 1) * 14 + 1;
        for (size_t j = 1; j <= height; j++)
            block[j * 16 + pad_col] = 0;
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
