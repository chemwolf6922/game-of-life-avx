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

static int clamp_int(int v, int lo, int hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* ------------------------------------------------------------------ */
/* Window / render context                                            */
/* ------------------------------------------------------------------ */

/* Cap the rendered region to at most VIEW_MAX x VIEW_MAX cells; the
   game itself can be arbitrarily large and we render a window into it. */
#define VIEW_MAX 1000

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
    int      view_w;      /* viewport size in cells (<= grid and <= VIEW_MAX) */
    int      view_h;
    int      view_x;      /* viewport origin in the grid */
    int      view_y;
    int      scale;       /* pixels per cell */
} render_t;

static int choose_scale(int view_w, int view_h)
{
    const int max_dim = 900;
    int s_w = max_dim / view_w;
    int s_h = max_dim / view_h;
    int s = s_w < s_h ? s_w : s_h;
    if (s < 1) s = 1;
    if (s > 16) s = 16;
    return s;
}

static int render_init(render_t* r, int grid_w, int grid_h)
{
    r->grid_w = grid_w;
    r->grid_h = grid_h;
    r->view_w = grid_w < VIEW_MAX ? grid_w : VIEW_MAX;
    r->view_h = grid_h < VIEW_MAX ? grid_h : VIEW_MAX;
    r->view_x = 0;
    r->view_y = 0;
    r->scale  = choose_scale(r->view_w, r->view_h);
    r->win_w  = r->view_w * r->scale;
    r->win_h  = r->view_h * r->scale;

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
    XSelectInput(r->dpy, r->win,
                 ExposureMask | KeyPressMask | StructureNotifyMask |
                 ButtonPressMask | ButtonReleaseMask);
    XMapWindow(r->dpy, r->win);

    r->gc = XCreateGC(r->dpy, r->win, 0, NULL);

    int depth = DefaultDepth(r->dpy, r->screen);
    Visual* vis = DefaultVisual(r->dpy, r->screen);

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
        XDestroyImage(r->img);
        r->img = NULL;
        r->pixels = NULL;
    }
    if (r->gc)  XFreeGC(r->dpy, r->gc);
    if (r->win) XDestroyWindow(r->dpy, r->win);
    if (r->dpy) XCloseDisplay(r->dpy);
}

/* Fill the pixel buffer from a viewport-sized state buffer. */
static void render_paint(render_t* r, const uint8_t* state)
{
    const uint32_t alive_color = 0x00FFFFFFu;
    const uint32_t dead_color  = 0x00000000u;
    int s = r->scale;
    int w = r->view_w;
    int h = r->view_h;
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
            for (int dy = 1; dy < s; dy++)
                memcpy(row0 + (size_t)dy * win_w, row0, (size_t)win_w * 4);
        }
    }

    XPutImage(r->dpy, r->win, r->gc, r->img, 0, 0, 0, 0, r->win_w, r->win_h);
    XFlush(r->dpy);
}

static void fetch_view(const gol_t* game, const render_t* r, uint8_t* state)
{
    gol_get_partial_state(game, state, (size_t)r->view_w * (size_t)r->view_h,
                          (size_t)r->view_x, (size_t)r->view_y,
                          (size_t)r->view_w, (size_t)r->view_h);
}

/* Apply a drag delta (in window pixels) to the viewport, clamped.
   Returns 1 if the viewport actually moved. */
static int apply_drag(render_t* r, int dx_px, int dy_px, int vx0, int vy0)
{
    /* Dragging right reveals cells to the left -> view origin moves left. */
    int dx_cells = dx_px / r->scale;
    int dy_cells = dy_px / r->scale;
    int max_x = r->grid_w - r->view_w;
    int max_y = r->grid_h - r->view_h;
    int new_x = clamp_int(vx0 - dx_cells, 0, max_x);
    int new_y = clamp_int(vy0 - dy_cells, 0, max_y);
    if (new_x == r->view_x && new_y == r->view_y) return 0;
    r->view_x = new_x;
    r->view_y = new_y;
    return 1;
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
        "Usage: %s -w <width> -h <height> [-t <frames>]\n"
        "  -w W       grid width  (required)\n"
        "  -h H       grid height (required)\n"
        "  -t FRAMES  speed-test mode: run FRAMES steps as fast as\n"
        "             possible, render only the final state, print FPS.\n"
        "             Without -t, runs in normal mode at ~2 steps/sec,\n"
        "             rendering every frame. Press any key to quit.\n"
        "  Render is capped to %dx%d cells; drag with left mouse button\n"
        "  to pan the viewport on larger grids.\n",
        prog, VIEW_MAX, VIEW_MAX);
}

/* ------------------------------------------------------------------ */
/* Main                                                               */
/* ------------------------------------------------------------------ */

int main(int argc, char** argv)
{
    size_t width = 0, height = 0;
    int    speed_test = 0;
    long   frames_arg = 0;

    int opt;
    while ((opt = getopt(argc, argv, "w:h:t:")) != -1)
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

    gol_t* game = gol_new(width, height, init);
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

    uint8_t* state = (uint8_t*)malloc((size_t)r.view_w * (size_t)r.view_h);
    if (!state)
    {
        fprintf(stderr, "Out of memory for state buffer\n");
        render_destroy(&r);
        gol_free(game);
        return 1;
    }

    printf("Grid: %zux%zu  view: %dx%d  scale: %dpx/cell  window: %dx%d  mode: %s\n",
           width, height, r.view_w, r.view_h, r.scale, r.win_w, r.win_h,
           speed_test ? "speed-test" : "normal");

    /* Drag state */
    int dragging = 0;
    int drag_x0 = 0, drag_y0 = 0;
    int view_x0 = 0, view_y0 = 0;

    if (speed_test)
    {
        XEvent ev;
        do { XNextEvent(r.dpy, &ev); } while (ev.type != Expose);

        double t0 = now_seconds();
        for (long f = 0; f < frames_arg; f++)
            gol_step(game);
        double t1 = now_seconds();

        fetch_view(game, &r, state);
        render_paint(&r, state);

        double dt = t1 - t0;
        double fps = (double)frames_arg / dt;
        printf("Speed test: %ld frames in %.3f s => %.2f FPS  (%.2f Mcells/s)\n",
               frames_arg, dt, fps,
               fps * (double)width * (double)height / 1e6);
        printf("Press any key in the window to exit.  Drag to pan.\n");

        for (;;)
        {
            XNextEvent(r.dpy, &ev);
            if (ev.type == KeyPress) break;
            if (ev.type == Expose) render_paint(&r, state);
            else if (ev.type == ButtonPress && ev.xbutton.button == Button1)
            {
                dragging = 1;
                drag_x0 = ev.xbutton.x;
                drag_y0 = ev.xbutton.y;
                view_x0 = r.view_x;
                view_y0 = r.view_y;
            }
            else if (ev.type == ButtonRelease && ev.xbutton.button == Button1 && dragging)
            {
                dragging = 0;
                if (apply_drag(&r, ev.xbutton.x - drag_x0,
                                   ev.xbutton.y - drag_y0,
                                   view_x0, view_y0))
                {
                    fetch_view(game, &r, state);
                    render_paint(&r, state);
                }
            }
        }
    }
    else
    {
        const double target_dt = 0.5;   /* 2 fps */
        double next_t = now_seconds();
        int    quit = 0;
        while (!quit)
        {
            while (XPending(r.dpy))
            {
                XEvent ev;
                XNextEvent(r.dpy, &ev);
                if (ev.type == KeyPress) { quit = 1; }
                else if (ev.type == ButtonPress && ev.xbutton.button == Button1)
                {
                    dragging = 1;
                    drag_x0 = ev.xbutton.x;
                    drag_y0 = ev.xbutton.y;
                    view_x0 = r.view_x;
                    view_y0 = r.view_y;
                }
                else if (ev.type == ButtonRelease && ev.xbutton.button == Button1 && dragging)
                {
                    dragging = 0;
                    apply_drag(&r, ev.xbutton.x - drag_x0,
                                   ev.xbutton.y - drag_y0,
                                   view_x0, view_y0);
                    /* Repaint at the new offset happens on the next tick. */
                }
            }
            if (quit) break;

            fetch_view(game, &r, state);
            render_paint(&r, state);
            gol_step(game);

            next_t += target_dt;
            double now = now_seconds();
            double sleep_s = next_t - now;
            if (sleep_s > 0)
                usleep((useconds_t)(sleep_s * 1e6));
            else
                next_t = now;
        }
    }

    free(state);
    render_destroy(&r);
    gol_free(game);
    return 0;
}
