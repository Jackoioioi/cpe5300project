#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

#define CACHELINE 64

//modifying locktest.c do be more effective with our current migratory implementation
//need to get rid of locks, and make two variables one for each thread, reduce testing to two threads
//so threads not always reading same lock and exchanging ownership/M state of it and invalidating

//give thread 0 the lock first so can at least start program
static int lock_var_0 __attribute__((aligned(CACHELINE))) = 1;
static int lock_var_1 __attribute__((aligned(CACHELINE)));

//shared sum variable both threads will accumulate to 
static long volatile shared_sum __attribute__((aligned(CACHELINE)));
static int done_count __attribute__((aligned(CACHELINE))); //from lock tests for multiple iterations
static long iters;

//pthread func
static void *worker(void *arg) {
    long id = (long)arg; //since unique to thread use this for computation

    for (long i = 0; i < iters; i++) {
        //can add random computations using id so have more parallelism? instead of straight to busy waiting (pretty sequential) 
        if(id == 0){
            //implement busy wait from OS so have two variables and not one lock (ping ponging)
            while(__atomic_load_n(&lock_var_0, __ATOMIC_ACQUIRE) == 0);
            shared_sum += (id + 1);
            __atomic_store_n(&lock_var_0, 0, __ATOMIC_RELEASE); //release da lock 0
            __atomic_store_n(&lock_var_1, 1, __ATOMIC_RELEASE); //give thread 1 access to lock 1 (CS)
        } else {
            //like test and set, but check if you have lock and then if you do can run critical section
            while(__atomic_load_n(&lock_var_1, __ATOMIC_ACQUIRE) == 0);
            shared_sum += (id + 1);
            __atomic_store_n(&lock_var_1, 0, __ATOMIC_RELEASE); //release da lock 1
            __atomic_store_n(&lock_var_0, 1, __ATOMIC_RELEASE);
        }
    }

    __atomic_add_fetch(&done_count, 1, __ATOMIC_ACQ_REL); //fetch and add 1 to done_count
    return NULL;
}

int main(int argc, char **argv) {
    if(argc > 1){
        iters = atol(argv[1]);
    } else {
        iters = 100000; //idrk how many iterations we want
    }

    pthread_t thread;
    pthread_create(&thread, NULL, worker, (void *)1L);
    worker((void *)0L);

    while(__atomic_load_n(&done_count, __ATOMIC_ACQUIRE) < 2); //wait for processes to be done

    //do same format as locktest
    long expected = (iters * 1) + (iters * 2);
    printf("threads=2 iters=%ld sum=%ld expected=%ld %s\n", iters, shared_sum, expected, shared_sum == expected ? "PASS" : "FAIL");

    return shared_sum == expected ? 0 : 1;
}
