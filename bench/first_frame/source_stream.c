// Decode one complete Blender gzip member into a private scratch file.
// Only the caller publishes the file. No Blender or Metal dependencies.
#include <dispatch/dispatch.h>
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>

static uint64_t tick(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static int store(int fd, const unsigned char *ptr, size_t n, off_t pos) {
    while (n) {
        ssize_t rc = pwrite(fd, ptr, n, pos);
        if (rc < 0 && errno == EINTR) continue;
        if (rc <= 0) return -1;
        n -= (size_t)rc;
        pos += rc;
        ptr += rc;
    }
    return 0;
}

// stats = {decode ns, write ns, overlap ns, blocks}. All writes join,
// including a failed trailer, before either input or descriptor can expire.
int nb_inflate_member(unsigned char *source, size_t length, size_t expected,
                      int fd, uint64_t stats[4]) {
    if (!source || !stats || length < 18 || length > UINT_MAX || expected < 12 ||
        expected > (512u << 20) || fd < 0) return -1;
    z_stream z = {0};
    if (inflateInit2(&z, 31) != Z_OK) return -2;
    z.next_in = source;
    z.avail_in = (uInt)length;
    const size_t block = 2u << 20;
    unsigned char *buffers = malloc(2 * block);
    dispatch_queue_t queue = dispatch_queue_create("neoblender.gzip.write", DISPATCH_QUEUE_SERIAL);
    __block uint64_t start = 0, end = 0;
    __block int failed = 0;
    uint64_t decoded = 0, written = 0, overlap = 0, count = 0;
    int valid = 0;
    while (buffers && queue) {
        const size_t offset = z.total_out;
        unsigned char *out = buffers + (count % 2) * block;
        z.next_out = out;
        z.avail_out = (uInt)block;
        const uint64_t a = tick();
        int status = inflate(&z, Z_NO_FLUSH);
        const uint64_t b = tick();
        decoded += b - a;
        // The previous write used the other buffer. Fence it before
        // inspecting the timestamps and reusing its storage next time.
        dispatch_sync(queue, ^{});
        written += end - start;
        const uint64_t left = a > start ? a : start, right = b < end ? b : end;
        if (right > left) overlap += right - left;
        if (failed || (status != Z_OK && status != Z_STREAM_END) || z.total_out > expected) break;
        const size_t made = z.total_out - offset;
        if (!count && (made < 7 || memcmp(out, "BLENDER", 7))) break;
        if (made) {
            dispatch_async(queue, ^{
                start = tick();
                failed = store(fd, out, made, (off_t)offset);
                end = tick();
            });
            ++count;
        }
        if (status == Z_STREAM_END) {
            // inflate verified CRC and ISIZE. Reject concatenation or padding.
            if (made) {
                dispatch_sync(queue, ^{});
                written += end - start;
            }
            valid = !failed && !z.avail_in && z.total_out == expected;
            break;
        }
        if (!made) break;
    }
    if (queue) dispatch_release(queue);
    free(buffers);
    inflateEnd(&z);
    if (!valid) return -3;
    stats[0] = decoded;
    stats[1] = written;
    stats[2] = overlap;
    stats[3] = count;
    return 0;
}
