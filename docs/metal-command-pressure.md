# Metal command pressure

## What the application can observe

Check [command-buffer status](https://developer.apple.com/documentation/metal/mtlcommandbufferstatus)
after completion. Reject errors including device loss and [system timeout](https://developer.apple.com/documentation/metal/mtlcommandbuffererror-swift.struct/code/timeout).
Measure [GPU end minus GPU start](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime)
only after completion. Both timestamps must be finite, positive and strictly ordered.
This interval may include contention. Never subtract estimated time for other clients.
A host-side check cannot preempt work already committed to Metal.

## Why 250 ms

[Apple's discussion of hangs](https://developer.apple.com/documentation/xcode/understanding-hangs-in-your-app)
describes 100 ms as a perceptual scale for discrete interactions and 250 ms as a common
reporting threshold for an unresponsive main run loop. Neither specifies a GPU timeout.
We borrow the latter as a conservative application stop on the shared desktop.
The operating system handles a command that never completes. The application stops
sending new work once it observes a completed interval of at least 250 ms.

In the December 26 Studio capture at cbc69aa5, five successful Metal completions
triggered the former abort gate at 101.255, 129.932, 149.137, 165.495 and 193.860 ms.
In matched 8,192-triangle probes, waiting for lower load changed the mask dispatch
from 109.145 to 1.635 ms and the fully reused pipe dispatch from 103.394 to 1.777 ms.
Submission-to-start and completion callbacks each took less than 1 ms on those
two slow commands. The chosen stop accommodates those completed outliers while
still stopping the old 56,644-triangle grass batch at 278.085 ms and the
half-second and longer stalls in earlier unbounded preparation. The probes cannot
identify the cause of every old stall or establish an OS watchdog duration.

## Response

For a healthy completion at or above its soft target (100 ms in general, 20 ms
for paced native trace and 12 ms on the tighter native paths), log the raw
duration, keep the result and reduce the next adjustable submission. Preserve
the existing bounds for paths, geometry and transfers. Never split an atomic
build again or change the requested sample count, seed or image dimensions.

After three consecutive slow commands on a stream, give other clients roughly
one 60 Hz refresh interval before continuing. Double the pause up to the same
250 ms responsiveness boundary. An on-target completion clears the streak.
Eight consecutive misses stop the stream after five opportunities to recover
(16 + 32 + 64 + 128 + 250 = 490 ms of pauses). This is a bounded local retry
budget for reducing pressure. No completed command is executed again.

The Studio visual review independently observes worker-local Metal commands,
including those inside a denoiser. Separate load observations may disqualify a
timing sample even if the image is complete. A slow interval by itself does
not identify the process responsible.
