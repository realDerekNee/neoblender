// Pure host test. No Objective-C runtime, device or Metal command queue.
#include <assert.h>
#define NB_REVIEW_HOST_TEST
#include "review-metal.m"

int main(void) {
    assert(classify(1, 1.0, 1.099, 100) == OK);
    assert(classify(1, 0.5, 0.625, 100) == SLOW);
    assert(classify(1, 1.0, 1.24999, 100) == SLOW);
    assert(classify(1, 1.0, 1.25, 100) == STOP);
    assert(classify(0, 1.0, 1.001, 100) == STOP);
    assert(classify(1, 0.0, 0.003, 100) == STOP);
    assert(classify(1, 2.0, 2.0, 100) == STOP);
    assert(classify(1, NAN, 3.0, 100) == STOP);
    assert(classify(1, 1.0, INFINITY, 100) == STOP);
    assert(classify(1, 1.0, 1.020, 12) == STOP);
    assert(delay_ms(2) == 0 && delay_ms(3) == 16 && delay_ms(7) == 250);
    assert(delay_ms(8) == -1);
    return 0;
}
