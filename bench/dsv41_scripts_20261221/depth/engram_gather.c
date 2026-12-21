// engram_gather.c -- positional row gather for the engram tables, called through ctypes so the whole slice loop runs WITHOUT the GIL
// (the Python pread loop holds the GIL between calls: ~4 us of interpreter work per row x ~74K preads = the 0.3-0.45 s layer-1 stall).
// cc -O2 -shared -fPIC -o libengram_gather.dylib engram_gather.c
#include <stdint.h>
#include <stddef.h>
#include <unistd.h>

int gather_rows(int fd, int64_t base, int64_t width, const int64_t *rows, int64_t lo, int64_t hi, uint8_t *out) {
    for (int64_t i = lo; i < hi; i++) {
        int64_t off = base + rows[i] * width;
        int64_t got = 0;
        while (got < width) {
            ssize_t r = pread(fd, out + i * width + got, (size_t)(width - got), (off_t)(off + got));
            if (r <= 0) return -1;
            got += r;
        }
    }
    return 0;
}
