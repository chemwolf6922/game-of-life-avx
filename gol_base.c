#include "gol_base.h"

#include <stdlib.h>
#include <string.h>

struct gol_base_s
{
    size_t width;
    size_t height;
    uint8_t* curr;
    uint8_t* next;
};

gol_base_t* gol_base_new(size_t width, size_t height, const uint8_t* initial_state)
{
    if (width == 0 || height == 0)
        return NULL;
    gol_base_t* g = (gol_base_t*)calloc(1, sizeof(*g));
    if (!g)
        return NULL;
    g->width = width;
    g->height = height;
    g->curr = (uint8_t*)calloc(width * height, 1);
    g->next = (uint8_t*)calloc(width * height, 1);
    if (!g->curr || !g->next)
    {
        gol_base_free(g);
        return NULL;
    }
    if (initial_state)
    {
        for (size_t i = 0; i < width * height; i++)
            g->curr[i] = initial_state[i] ? 1 : 0;
    }
    return g;
}

void gol_base_free(gol_base_t* g)
{
    if (!g)
        return;
    free(g->curr);
    free(g->next);
    free(g);
}

void gol_base_step(gol_base_t* g)
{
    size_t W = g->width;
    size_t H = g->height;
    for (size_t y = 0; y < H; y++)
    {
        for (size_t x = 0; x < W; x++)
        {
            int n = 0;
            for (int dy = -1; dy <= 1; dy++)
            {
                for (int dx = -1; dx <= 1; dx++)
                {
                    if (dx == 0 && dy == 0)
                        continue;
                    long nx = (long)x + dx;
                    long ny = (long)y + dy;
                    if (nx < 0 || nx >= (long)W || ny < 0 || ny >= (long)H)
                        continue;
                    n += g->curr[ny * W + nx];
                }
            }
            int alive = g->curr[y * W + x];
            g->next[y * W + x] = ((n == 3) || (n == 2 && alive)) ? 1 : 0;
        }
    }
    uint8_t* tmp = g->curr;
    g->curr = g->next;
    g->next = tmp;
}

int gol_base_get_state(const gol_base_t* g, uint8_t* buffer, size_t buffer_size)
{
    if (!g || !buffer)
        return -1;
    if (buffer_size < g->width * g->height)
        return -1;
    memcpy(buffer, g->curr, g->width * g->height);
    return 0;
}
