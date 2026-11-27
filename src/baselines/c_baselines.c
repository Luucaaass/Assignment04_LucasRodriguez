/* Reused baseline kernels from Assignments 2 & 3:
 *   - sequential_ijk: Assignment 2 (Assignment02_Materials/src/benchmark_a2.c, dense_ijk)
 *                     & Assignment 3 (assignment_03/src/matrix_common.c, reference_matmul_ijk)
 *   - sequential_ikj: Assignment 3 (assignment_03/src/sequential.c, matmul_sequential_ikj)
 *   - parallel_omp  : Assignment 3 (assignment_03/src/parallel_omp.c, matmul_parallel_omp_ikj)
 *
 * Adapted for Assignment 4 to consume shared binary float64 input files
 * (identical logical matrices to PySpark) and report BOTH:
 *   1) end_to_end_sec : file read (A, B) + allocation + multiply + checksum
 *   2) kernel_sec     : isolated multiplication kernel (including C zeroing)
 * Never conflating the two timing boundaries.
 */
#include "../common/matrix_common.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* Basic triple-loop sequential ijk (Assignment 1/2 validated baseline) */
static void matmul_sequential_ijk(const double * __restrict__ A,
                                  const double * __restrict__ B,
                                  double * __restrict__ C,
                                  int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double sum = 0.0;
            for (int k = 0; k < n; k++) {
                sum += A[(long)i * n + k] * B[(long)k * n + j];
            }
            C[(long)i * n + j] = sum;
        }
    }
}

/* Cache-friendly sequential ikj (Assignment 3 validated baseline) */
static void matmul_sequential_ikj(const double * __restrict__ A,
                                  const double * __restrict__ B,
                                  double * __restrict__ C,
                                  int n) {
    for (int i = 0; i < n; i++) {
        double * __restrict__ c_row = &C[(long)i * n];
        for (int j = 0; j < n; j++) {
            c_row[j] = 0.0;
        }
        for (int k = 0; k < n; k++) {
            double a_ik = A[(long)i * n + k];
            const double * __restrict__ b_row = &B[(long)k * n];
            for (int j = 0; j < n; j++) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}

/* OpenMP shared-memory parallel ikj (Assignment 3 validated baseline) */
static void matmul_parallel_omp_ikj(const double * __restrict__ A,
                                    const double * __restrict__ B,
                                    double * __restrict__ C,
                                    int n,
                                    int num_threads) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(num_threads)
#endif
    for (int i = 0; i < n; i++) {
        double * __restrict__ c_row = &C[(long)i * n];
        for (int j = 0; j < n; j++) {
            c_row[j] = 0.0;
        }
        for (int k = 0; k < n; k++) {
            double a_ik = A[(long)i * n + k];
            const double * __restrict__ b_row = &B[(long)k * n];
            for (int j = 0; j < n; j++) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}

static void dispatch_kernel(const char *method, const double *A, const double *B,
                            double *C, int n, int threads) {
    if (strcmp(method, "sequential_ijk") == 0) {
        matmul_sequential_ijk(A, B, C, n);
    } else if (strcmp(method, "sequential_ikj") == 0) {
        matmul_sequential_ikj(A, B, C, n);
    } else if (strcmp(method, "parallel_omp") == 0) {
        matmul_parallel_omp_ikj(A, B, C, n, threads);
    } else {
        fprintf(stderr, "[FATAL] Unknown method: %s\n", method);
        exit(EXIT_FAILURE);
    }
}

int main(int argc, char **argv) {
    /* Mode 1: --generate <n> <path_A> <path_B>
     * Generates deterministic xorshift64* matrices matching Assignment 3 bit-for-bit. */
    if (argc == 5 && strcmp(argv[1], "--generate") == 0) {
        int n = atoi(argv[2]);
        const char *path_A = argv[3];
        const char *path_B = argv[4];
        double *A = alloc_matrix(n);
        double *B = alloc_matrix(n);
        generate_random_matrix(A, n, DEFAULT_SEED + (uint64_t)n);
        generate_random_matrix(B, n, DEFAULT_SEED + (uint64_t)n + 1000ULL);
        int ok = save_matrix_bin(path_A, A, n) && save_matrix_bin(path_B, B, n);
        free_matrix(A);
        free_matrix(B);
        return ok ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    /* Mode 2: --check-file <method> <n> <threads> <path_A> <path_B> <path_C_out>
     * Computes C = A * B from shared files and writes C to disk for external reference check. */
    if (argc == 8 && strcmp(argv[1], "--check-file") == 0) {
        const char *method = argv[2];
        int n = atoi(argv[3]);
        int threads = atoi(argv[4]);
        const char *path_A = argv[5];
        const char *path_B = argv[6];
        const char *path_C = argv[7];
#ifdef _OPENMP
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
#endif
        double *A = alloc_matrix(n);
        double *B = alloc_matrix(n);
        double *C = alloc_matrix(n);
        if (!load_matrix_bin(path_A, A, n) || !load_matrix_bin(path_B, B, n)) {
            free_matrix(A); free_matrix(B); free_matrix(C);
            return EXIT_FAILURE;
        }
        dispatch_kernel(method, A, B, C, n, threads);
        int ok = save_matrix_bin(path_C, C, n);
        free_matrix(A); free_matrix(B); free_matrix(C);
        return ok ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    /* Mode 3: --bench <method> <n> <threads> <warmups> <reps> <path_A> <path_B>
     * Runs warm-up + measured repetitions, recording both end_to_end and kernel_only timings. */
    if (argc == 9 && strcmp(argv[1], "--bench") == 0) {
        const char *method = argv[2];
        int n = atoi(argv[3]);
        int threads = atoi(argv[4]);
        int warmups = atoi(argv[5]);
        int reps = atoi(argv[6]);
        const char *path_A = argv[7];
        const char *path_B = argv[8];

#ifdef _OPENMP
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
#endif

        /* Untimed warm-up runs */
        for (int w = 0; w < warmups; w++) {
            double *A = alloc_matrix(n);
            double *B = alloc_matrix(n);
            double *C = alloc_matrix(n);
            if (!load_matrix_bin(path_A, A, n) || !load_matrix_bin(path_B, B, n)) {
                free_matrix(A); free_matrix(B); free_matrix(C);
                return EXIT_FAILURE;
            }
            dispatch_kernel(method, A, B, C, n, threads);
            volatile double chk = compute_checksum(C, n);
            (void)chk;
            free_matrix(A); free_matrix(B); free_matrix(C);
        }

        /* Timed repetitions */
        for (int r = 1; r <= reps; r++) {
            double t_e2e_start = get_wall_time_sec();

            double *A = alloc_matrix(n);
            double *B = alloc_matrix(n);
            double *C = alloc_matrix(n);
            double t_io_start = get_wall_time_sec();
            if (!load_matrix_bin(path_A, A, n) || !load_matrix_bin(path_B, B, n)) {
                free_matrix(A); free_matrix(B); free_matrix(C);
                return EXIT_FAILURE;
            }
            double t_io_end = get_wall_time_sec();

            double t_kern_start = get_wall_time_sec();
            dispatch_kernel(method, A, B, C, n, threads);
            double t_kern_end = get_wall_time_sec();

            double chk = compute_checksum(C, n);
            double t_e2e_end = get_wall_time_sec();

            long peak_rss_kb = get_peak_rss_kb();
            free_matrix(A); free_matrix(B); free_matrix(C);

            /* Emit structured CSV line:
             * CSV,method,n,threads,rep,end_to_end_sec,io_load_sec,kernel_sec,peak_rss_kb,checksum */
            printf("CSV,%s,%d,%d,%d,%.9f,%.9f,%.9f,%ld,%.6f\n",
                   method, n, threads, r,
                   t_e2e_end - t_e2e_start,
                   t_io_end - t_io_start,
                   t_kern_end - t_kern_start,
                   peak_rss_kb, chk);
            fflush(stdout);
        }
        return EXIT_SUCCESS;
    }

    fprintf(stderr,
            "Usage:\n"
            "  %s --generate <n> <path_A> <path_B>\n"
            "  %s --check-file <method> <n> <threads> <path_A> <path_B> <path_C_out>\n"
            "  %s --bench <method> <n> <threads> <warmups> <reps> <path_A> <path_B>\n",
            argv[0], argv[0], argv[0]);
    return EXIT_FAILURE;
}
