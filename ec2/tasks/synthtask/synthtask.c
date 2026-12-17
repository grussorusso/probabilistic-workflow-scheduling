/*
 * synthtask: synthetic task with a controllable, deterministic CPU load
 * (Track A of the PoC).
 *
 *   synthtask --work W [--serial-fraction S] [--output-mb M] [--threads N]
 *
 * W is CPU work in calibrated units (1 unit = UNIT_ITERS iterations of a
 * fixed integer kernel). An Amdahl split: S*W units run on one thread, then
 * (1-S)*W units are divided evenly among N threads (default EPOSS_VCPUS).
 * The time on a VM type j is then W * (S/r1_j + (1-S)/rN_j) plus a constant,
 * where r1_j and rN_j are the unit rates measured by calibration.
 *
 * Inputs: for each predecessor listed in EPOSS_INPUTS, checks that
 * $EPOSS_IN/<pred>/manifest.json exists and that data.bin has the size it
 * records. Output: M MiB of pseudo-random (incompressible) bytes in
 * $EPOSS_OUT/data.bin, plus manifest.json. Prints one JSON line with the
 * internal timings to stdout.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* Roughly 1 s per unit on one vCPU of a current cloud x86 core (calibration
 * measures the real rate per VM type; only its stability matters). */
#define UNIT_ITERS 400000000ULL

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void die(const char *fmt, const char *a, const char *b) {
    fprintf(stderr, "synthtask: ");
    fprintf(stderr, fmt, a, b);
    fprintf(stderr, "\n");
    exit(1);
}

/* Four independent xorshift/multiply chains: throughput-bound integer code,
 * so SMT siblings share the core as with typical compute kernels. */
static uint64_t kernel(uint64_t iters, uint64_t seed) {
    uint64_t a = seed | 1, b = seed * 3 + 7, c = seed ^ 0x9e3779b97f4a7c15ULL, d = ~seed;
    for (uint64_t i = 0; i < iters; i++) {
        a ^= a << 13; a ^= a >> 7; a ^= a << 17; a *= 0x2545f4914f6cdd1dULL;
        b ^= b << 13; b ^= b >> 7; b ^= b << 17; b *= 0x2545f4914f6cdd1dULL;
        c ^= c << 13; c ^= c >> 7; c ^= c << 17; c *= 0x2545f4914f6cdd1dULL;
        d ^= d << 13; d ^= d >> 7; d ^= d << 17; d *= 0x2545f4914f6cdd1dULL;
    }
    return a ^ b ^ c ^ d;
}

struct job { uint64_t iters, seed, result; };

static void *worker(void *arg) {
    struct job *j = arg;
    j->result = kernel(j->iters, j->seed);
    return NULL;
}

static uint64_t xs_state;
static inline uint64_t xs_next(void) {
    uint64_t x = xs_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return xs_state = x;
}

static long long file_size(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 ? (long long)st.st_size : -1;
}

static void check_inputs(const char *in_dir, const char *task) {
    const char *list = getenv("EPOSS_INPUTS");
    if (!list || !*list) return;
    char *copy = strdup(list), *save = NULL;
    for (char *pred = strtok_r(copy, ",", &save); pred; pred = strtok_r(NULL, ",", &save)) {
        char path[4096], buf[4096];
        snprintf(path, sizeof path, "%s/%s/manifest.json", in_dir, pred);
        FILE *f = fopen(path, "r");
        if (!f) die("input %s missing (%s)", pred, strerror(errno));
        size_t n = fread(buf, 1, sizeof buf - 1, f);
        fclose(f);
        buf[n] = 0;
        char *p = strstr(buf, "\"bytes\":");
        if (!p) die("input %s: bad manifest%s", pred, "");
        long long want = atoll(p + 8);
        snprintf(path, sizeof path, "%s/%s/data.bin", in_dir, pred);
        if (file_size(path) != want) die("input %s: data.bin has the wrong size%s", pred, "");
    }
    free(copy);
    (void)task;
}

int main(int argc, char **argv) {
    double work = -1, serial = 0, out_mb = 0;
    const char *env_vcpus = getenv("EPOSS_VCPUS");
    long threads = env_vcpus ? atol(env_vcpus) : sysconf(_SC_NPROCESSORS_ONLN);
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!v) die("missing value for %s%s", a, "");
        if (!strcmp(a, "--work")) work = atof(v);
        else if (!strcmp(a, "--serial-fraction")) serial = atof(v);
        else if (!strcmp(a, "--output-mb")) out_mb = atof(v);
        else if (!strcmp(a, "--threads")) threads = atol(v);
        else die("unknown option %s%s", a, "");
        i++;
    }
    if (work < 0 || serial < 0 || serial > 1 || out_mb < 0 || threads < 1)
        die("usage: synthtask --work W [--serial-fraction S] [--output-mb M] [--threads N]%s%s", "", "");

    const char *in_dir = getenv("EPOSS_IN") ? getenv("EPOSS_IN") : "/eposs/in";
    const char *out_dir = getenv("EPOSS_OUT") ? getenv("EPOSS_OUT") : "/eposs/out";
    const char *task = getenv("EPOSS_TASK_ID") ? getenv("EPOSS_TASK_ID") : "?";
    const char *run = getenv("EPOSS_RUN_ID") ? getenv("EPOSS_RUN_ID") : "";

    double t0 = now();
    check_inputs(in_dir, task);
    double t1 = now();

    /* Serial part. */
    uint64_t total = (uint64_t)(work * (double)UNIT_ITERS + 0.5);
    uint64_t s_iters = (uint64_t)(serial * (double)total + 0.5);
    volatile uint64_t sink = kernel(s_iters, 42); /* volatile: keep it before t2 */
    double t2 = now();

    /* Parallel part. */
    uint64_t p_iters = total - s_iters;
    pthread_t *tid = calloc(threads, sizeof *tid);
    struct job *jobs = calloc(threads, sizeof *jobs);
    for (long k = 0; k < threads; k++) {
        jobs[k].iters = p_iters / threads + ((uint64_t)k < p_iters % threads);
        jobs[k].seed = 1000 + k;
        if (pthread_create(&tid[k], NULL, worker, &jobs[k])) die("pthread_create failed%s%s", "", "");
    }
    for (long k = 0; k < threads; k++) {
        pthread_join(tid[k], NULL);
        sink ^= jobs[k].result;
    }
    double t3 = now();

    /* Output. */
    char path[4096];
    snprintf(path, sizeof path, "%s/data.bin", out_dir);
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) die("cannot create %s: %s", path, strerror(errno));
    long long nbytes = (long long)(out_mb * 1048576.0);
    xs_state = 0x853c49e6748fea9bULL ^ (uint64_t)nbytes ^ sink;
    enum { CHUNK = 1 << 20 };
    uint64_t *buf = malloc(CHUNK);
    for (long long left = nbytes; left > 0;) {
        for (size_t k = 0; k < CHUNK / 8; k++) buf[k] = xs_next();
        size_t n = left < CHUNK ? (size_t)left : CHUNK;
        if (write(fd, buf, n) != (ssize_t)n) die("write failed: %s%s", strerror(errno), "");
        left -= n;
    }
    close(fd);
    snprintf(path, sizeof path, "%s/manifest.json", out_dir);
    FILE *m = fopen(path, "w");
    if (!m) die("cannot create %s: %s", path, strerror(errno));
    fprintf(m, "{\"task\": \"%s\", \"run_id\": \"%s\", \"bytes\": %lld}\n", task, run, nbytes);
    fclose(m);
    double t4 = now();

    printf("{\"task\": \"%s\", \"work\": %.6f, \"serial_fraction\": %.4f, \"threads\": %ld, "
           "\"output_bytes\": %lld, \"inputs_s\": %.4f, \"serial_s\": %.4f, "
           "\"parallel_s\": %.4f, \"output_s\": %.4f, \"total_s\": %.4f, \"sink\": %llu}\n",
           task, work, serial, threads, nbytes, t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0,
           (unsigned long long)(sink & 0xffff));
    free(buf); free(jobs); free(tid);
    return 0;
}
