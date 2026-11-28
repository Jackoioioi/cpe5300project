/* locktest.c - migratory sharing microbenchmark for gem5 syscall-emulation mode.
 *
 * custom spin lock instead of pthred_mutex:
 * gem5's SE mode has no real kernel behind it, so the futex paths that a
 * modern glibc mutex depends on are only partly emulated. On a recent glibc
 * a contended pthread_mutex can wait on a wakeup that never arrives, and the
 * simulation spins forever. A lock built from atomic instructions needs no OS
 * support at all, because atomics are ordinary CPU instructions.
 *
 *
 * build: gcc -O2 -static -pthread -o locktest locktest.c
 * run:   ./locktest <threads> <iterations-per-thread>
 */

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

#define CACHELINE 64

static int lock_var __attribute__((aligned(CACHELINE)));

/* the data, the cache line whose
   ownership migrates from core to core, and the one the 
   coherence protocol modification is meant to speed up. */
static struct {
    long counter;
    long checksum;
} shared __attribute__((aligned(CACHELINE)));

/* Start barrier and completion counter, each alone on its line. */
static int barrier_count __attribute__((aligned(CACHELINE)));
static int done_count    __attribute__((aligned(CACHELINE)));

static long nthreads, iters;

/* Test-and-test-and-set spinlock. The inner loop spins on a READ, so waiting
   threads do not keep stealing the line with writes while someone holds it.
   That is the standard form, and it keeps the traffic you measure meaningful. */
static inline void spin_lock(void)
{
    for (;;) {
        if (!__atomic_exchange_n(&lock_var, 1, __ATOMIC_ACQUIRE))
            return;
        while (__atomic_load_n(&lock_var, __ATOMIC_RELAXED))
            ;
    }
}

static inline void spin_unlock(void)
{
    __atomic_store_n(&lock_var, 0, __ATOMIC_RELEASE);
}

static void *worker(void *arg)
{
    long id = (long)arg;

    /* Everyone starts together, so the lock is genuinely contended rather
       than being handed between threads that happen to arrive at different
       times. */
    __atomic_add_fetch(&barrier_count, 1, __ATOMIC_ACQ_REL);
    while (__atomic_load_n(&barrier_count, __ATOMIC_ACQUIRE) < (int)nthreads)
        ;

    for (long i = 0; i < iters; i++) {
        spin_lock();
        long c = shared.counter;             /* read  */
        shared.counter  = c + 1;             /* write, same line */
        shared.checksum += (c ^ id) & 0xff;
        spin_unlock();
    }

    __atomic_add_fetch(&done_count, 1, __ATOMIC_ACQ_REL);
    return NULL;
}

int main(int argc, char **argv)
{
    nthreads = (argc > 1) ? atol(argv[1]) : 4;
    iters    = (argc > 2) ? atol(argv[2]) : 2000;

    if (nthreads < 1) nthreads = 1;

    pthread_t *t = malloc((size_t)nthreads * sizeof(pthread_t));
    if (!t) return 2;

    /* This thread is worker 0, so spawn nthreads-1 others. */
    for (long i = 1; i < nthreads; i++) {
        if (pthread_create(&t[i], NULL, worker, (void *)i) != 0) {
            printf("pthread_create failed at thread %ld\n", i);
            return 2;
        }
    }

    worker((void *)0L);

    /* Spin rather than join, since join also goes through futexes. */
    while (__atomic_load_n(&done_count, __ATOMIC_ACQUIRE) < (int)nthreads)
        ;

    long expected = nthreads * iters;
    printf("threads=%ld iters=%ld counter=%ld checksum=%ld %s\n",
           nthreads, iters, shared.counter, shared.checksum,
           shared.counter == expected ? "PASS" : "FAIL");

    free(t);
    return shared.counter == expected ? 0 : 1;
}
