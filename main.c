#include "gol.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>

#include <X11/Xlib.h>
#include <X11/Xutil.h>

/* ------------------------------------------------------------------ */
/* Timing helpers                                                     */
/* ------------------------------------------------------------------ */

static double now_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ------------------------------------------------------------------ */
/* Window / render context                                            */
/* ------------------------------------------------------------------ */

typedef struct {
    Display* dpy;
    int      screen;
    Window   win;
    GC       gc;
    XImage*  img;
    uint32_t* pixels;     /* owned by img->data */
    int      win_w;
    int      win_h;
    int      grid_w;
    int      grid_h;
    int      scale;       /* pixels per cell */
} render_t;

static int choose_scale(int grid_w, int grid_h)
{
    /* Aim for a window no larger than ~900x900, but at least 1px per cell.
       Large grids (>= 900 in either dim) render 1:1 (per-pixel). */
    const int max_dim = 900;
    int s_w = max_dim / grid_w;
    int s_h = max_dim / grid_h;
    int s = s_w < s_h ? s_w : s_h;
    if (s < 1) s = 1;
    if (s > 16) s = 16;
    return s;
}

static int render_init(render_t* r, int grid_w, int grid_h)
{
    r->grid_w = grid_w;
    r->grid_h = grid_h;
    r->scale  = choose_scale(grid_w, grid_h);
    r->win_w  = grid_w * r->scale;
    r->win_h  = grid_h * r->scale;

    r->dpy = XOpenDisplay(NULL);
    if (!r->dpy)
    {
        fprintf(stderr, "Cannot open X display (is $DISPLAY set / X forwarding enabled?)\n");
        return -1;
    }
    r->screen = DefaultScreen(r->dpy);

    unsigned long black = BlackPixel(r->dpy, r->screen);
    r->win = XCreateSimpleWindow(r->dpy, RootWindow(r->dpy, r->screen),
                                 0, 0, r->win_w, r->win_h,
                                 0, black, black);

    XStoreName(r->dpy, r->win, "Game of Life");
    XSelectInput(r->dpy, r->win, ExposureMask | KeyPressMask | StructureNotifyMask);
    XMapWindow(r->dpy, r->win);

    r->gc = XCreateGC(r->dpy, r->win, 0, NULL);

    int depth = DefaultDepth(r->dpy, r->screen);
    Visual* vis = DefaultVisual(r->dpy, r->screen);

    /* Allocate a 32-bpp ZPixmap image; X server will convert as needed. */
    r->pixels = (uint32_t*)malloc((size_t)r->win_w * (size_t)r->win_h * 4);
    if (!r->pixels)
    {
        fprintf(stderr, "Out of memory for pixel buffer\n");
        return -1;
    }
    r->img = XCreateImage(r->dpy, vis, depth, ZPixmap, 0,
                          (char*)r->pixels, r->win_w, r->win_h, 32, 0);
    if (!r->img)
    {
        fprintf(stderr, "XCreateImage failed\n");
        return -1;
    }
    return 0;
}

static void render_destroy(render_t* r)
{
    if (r->img)
    {
        /* XDestroyImage frees img->data (our pixels) too. */
        XDestroyImage(r->img);
        r->img = NULL;
        r->pixels = NULL;
    }
    if (r->gc)  XFreeGC(r->dpy, r->gc);
    if (r->win) XDestroyWindow(r->dpy, r->win);
    if (r->dpy) XCloseDisplay(r->dpy);
}

/* Fill the pixel buffer from a grid state (1 byte per cell, row-major). */
static void render_paint(render_t* r, const uint8_t* state)
{
    const uint32_t alive_color = 0x00FFFFFFu; /* white */
    const uint32_t dead_color  = 0x00000000u; /* black */
    int s = r->scale;
    int w = r->grid_w;
    int h = r->grid_h;
    int win_w = r->win_w;

    if (s == 1)
    {
        for (int y = 0; y < h; y++)
        {
            uint32_t* dst = r->pixels + (size_t)y * win_w;
            const uint8_t* src = state + (size_t)y * w;
            for (int x = 0; x < w; x++)
                dst[x] = src[x] ? alive_color : dead_color;
        }
    }
    else
    {
        for (int y = 0; y < h; y++)
        {
            const uint8_t* src = state + (size_t)y * w;
            uint32_t* row0 = r->pixels + (size_t)y * s * win_w;
            for (int x = 0; x < w; x++)
            {
                uint32_t c = src[x] ? alive_color : dead_color;
                uint32_t* p = row0 + x * s;
                for (int dx = 0; dx < s; dx++)
                    p[dx] = c;
            }
            /* Replicate the row (s-1) more times. */
            for (int dy = 1; dy < s; dy++)
                memcpy(row0 + (size_t)dy * win_w, row0, (size_t)win_w * 4);
        }
    }

    XPutImage(r->dpy, r->win, r->gc, r->img, 0, 0, 0, 0, r->win_w, r->win_h);
    XFlush(r->dpy);
}

/* Drain pending X events; returns 1 if user pressed a key (quit request). */
static int render_poll_events(render_t* r)
{
    int quit = 0;
    while (XPending(r->dpy))
    {
        XEvent ev;
        XNextEvent(r->dpy, &ev);
        if (ev.type == KeyPress) quit = 1;
    }
    return quit;
}

/* ------------------------------------------------------------------ */
/* Game setup                                                         */
/* ------------------------------------------------------------------ */

static uint8_t* make_random_state(size_t width, size_t height)
{
    uint8_t* buf = (uint8_t*)malloc(width * height);
    if (!buf) return NULL;
    for (size_t i = 0; i < width * height; i++)
        buf[i] = (rand() & 3) == 0 ? 1 : 0;   /* ~25% alive */
    return buf;
}

static void usage(const char* prog)
{
    fprintf(stderr,
        "Usage: %s -w <width> -h <height> [-j <workers>] [-t <frames>]\n"
        "  -w W       grid width  (required)\n"
        "  -h H       grid height (required)\n"
        "  -j N       worker thread count (0 = auto, default 0)\n"
        "  -t FRAMES  speed-test mode: run FRAMES steps as fast as\n"
        "             possible, render only the final state, print FPS.\n"
        "             Without -t, runs in normal mode at ~2 steps/sec,\n"
        "             rendering every frame. Press any key to quit.\n",
        prog);
}

/* ------------------------------------------------------------------ */
/* Main                                                               */
/* ------------------------------------------------------------------ */

int main(int argc, char** argv)
{
    size_t width = 0, height = 0;
    size_t worker_count = 0;
    int    speed_test = 0;
    long   frames_arg = 0;

    int opt;
    while ((opt = getopt(argc, argv, "w:h:j:t:")) != -1)
    {
        long v;
        switch (opt)
        {
        case 'w':
            v = strtol(optarg, NULL, 10);
            if (v <= 0) { usage(argv[0]); return 1; }
            width = (size_t)v;
            break;
        case 'h':
            v = strtol(optarg, NULL, 10);
            if (v <= 0) { usage(argv[0]); return 1; }
            height = (size_t)v;
            break;
        case 'j':
            v = strtol(optarg, NULL, 10);
            if (v < 0) { usage(argv[0]); return 1; }
            worker_count = (size_t)v;
            break;
        case 't':
            frames_arg = strtol(optarg, NULL, 10);
            if (frames_arg <= 0) { usage(argv[0]); return 1; }
            speed_test = 1;
            break;
        default:
            usage(argv[0]);
            return 1;
        }
    }

    if (width == 0 || height == 0)
    {
        usage(argv[0]);
        return 1;
    }

    srand((unsigned)time(NULL));
    uint8_t* init = make_random_state(width, height);
    if (!init)
    {
        fprintf(stderr, "Out of memory for initial state\n");
        return 1;
    }

    gol_t* game = gol_new(width, height, init, worker_count);
    free(init);
    if (!game)
    {
        fprintf(stderr, "gol_new failed\n");
        return 1;
    }

    render_t r;
    memset(&r, 0, sizeof(r));
    if (render_init(&r, (int)width, (int)height) != 0)
    {
        gol_free(game);
        return 1;
    }

    uint8_t* state = (uint8_t*)malloc(width * height);
    if (!state)
    {
        fprintf(stderr, "Out of memory for state buffer\n");
        render_destroy(&r);
        gol_free(game);
        return 1;
    }

    printf("Grid: %zux%zu  scale: %dpx/cell  window: %dx%d  mode: %s\n",
           width, height, r.scale, r.win_w, r.win_h,
           speed_test ? "speed-test" : "normal");

    if (speed_test)
    {
        /* Wait for the window to be ready so the final frame is visible. */
        XEvent ev;
        do { XNextEvent(r.dpy, &ev); } while (ev.type != Expose);

        double t0 = now_seconds();
        for (long f = 0; f < frames_arg; f++)
            gol_step(game);
        double t1 = now_seconds();

        gol_get_state(game, state, width * height);
        render_paint(&r, state);

        double dt = t1 - t0;
        double fps = (double)frames_arg / dt;
        printf("Speed test: %ld frames in %.3f s => %.2f FPS  (%.2f Mcells/s)\n",
               frames_arg, dt, fps,
               fps * (double)width * (double)height / 1e6);
        printf("Press any key in the window to exit.\n");

        /* Hold the final image until user closes. */
        for (;;)
        {
            XNextEvent(r.dpy, &ev);
            if (ev.type == KeyPress) break;
            if (ev.type == Expose)   render_paint(&r, state);
        }
    }
    else
    {
        const double target_dt = 0.5;   /* 2 fps */
        double next_t = now_seconds();
        for (;;)
        {
            if (render_poll_events(&r)) break;

            gol_get_state(game, state, width * height);
            render_paint(&r, state);
            gol_step(game);

            next_t += target_dt;
            double now = now_seconds();
            double sleep_s = next_t - now;
            if (sleep_s > 0)
                usleep((useconds_t)(sleep_s * 1e6));
            else
                next_t = now;   /* fell behind; resync */
        }
    }

    free(state);
    render_destroy(&r);
    gol_free(game);
    return 0;
}
