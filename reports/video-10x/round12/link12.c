// Darwin: wait for the owner to unpublish its PID link. No spinning,
// scheduling priority change, worker pool, removal or replacement of a peer.
// The caller already holds an exclusive flock on the private inode.
#include <sys/event.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <errno.h>
#include <unistd.h>

// Return errno, or zero once we published. A bounded wait returns EAGAIN
// to the interpreter to allow ordinary cancellation even under contention.
int wait_publish(const char *source, const char *target) {
    if (link(source, target) == 0) return 0;
    if (errno != EEXIST) return errno;
    int fd = open(target, O_EVTONLY | O_CLOEXEC);
    if (fd < 0) return errno == ENOENT ? EAGAIN : errno;
    int q = kqueue();
    int result = q < 0 ? errno : EAGAIN;
    if (q >= 0) {
        struct kevent event;
        EV_SET(&event, fd, EVFILT_VNODE, EV_ADD | EV_ONESHOT, NOTE_DELETE | NOTE_RENAME, 0, NULL);
        struct stat a, b;
        if (kevent(q, &event, 1, NULL, 0, NULL) != 0 || fstat(fd, &a) != 0) {
            result = errno;
        } else if (stat(target, &b) == 0 && a.st_dev == b.st_dev && a.st_ino == b.st_ino) {
            struct timespec timeout = {5, 0};
            int n = kevent(q, NULL, 0, &event, 1, &timeout);
            if (n == 1 && !(event.flags & EV_ERROR)) {
                // Exactly one attempt on release, before closing our watch.
                if (link(source, target) == 0) result = 0;
                else if (errno != EEXIST) result = errno;
            } else if (n < 0) {
                result = errno;
            } else if (n == 1) {
                result = (int)event.data;
            }
        }
        close(q);
    }
    close(fd);
    return result;
}
