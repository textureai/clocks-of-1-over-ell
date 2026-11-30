/*
 * clocks_engine.c
 * ===============
 * High-speed multithreaded C99 engine for the "Clocks of 1/l" applications suite.
 *
 * Mode 1 ("base2"):
 *   Computes exact binary clocks c(l) = ord_l(2) for ALL odd primes l <= X
 *   (default X = 10^8, 5,761,454 odd primes; also records exact X = 2*10^7 snapshot
 *   matching D'Onofrio 2026) and outputs:
 *     1. u-binned weighted clock densities (step du = 2e-4, u < 18.5, m = 1, 2, 3)
 *        for n in {2, 3, 4, 5, 6, 7, 8, 9, 11} and sigma in {0.3, 0.4, 0.5, 0.6, 0.7},
 *        at BOTH X = 2e7 and X = 1e8, to binary files in data_clocks/.
 *     2. Dense log-grid profile of Artin's primitive-root count N_2(x)
 *        (#{odd primes l <= x : c(l) = l - 1}) and pi(x), for Hooley spectral duality.
 *     3. Dense log-grid profiles of the Chebotarev 3-way prime races
 *        (split a_p = p-1, inert a_p = -1, non-1 a_p = 0) for p in {3, 5, 7}.
 *     4. Exact Gauss criterion check: l = x^2 + 27 y^2 <=> c(l) | (l - 1)/3
 *        for all primes l == 1 (mod 3) up to 2e7 AND up to 1e8.
 *     5. Wieferich prime check (2^(p-1) == 1 mod p^2) for all odd primes <= 1e8.
 *
 * Mode 2 ("multibase"):
 *   Computes exact base-b cubic clock densities a_{3,b}(l^m) (m = 1, 2) for a
 *   family of cube-free integer bases b >= 2 up to X_mb (default 2*10^6) on a
 *   u-grid for Katz-Sarnak lowest-zero & 1-level density analysis.
 *
 * Build:
 *   cc -O3 -pthread clocks_engine.c -lm -o clocks_engine
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <sys/stat.h>
#include <time.h>

#define LIMIT_DEFAULT 100000000ULL
#define SNAP_2E7      20000000ULL
#define N_THREADS     16

/* u-grid parameters: matches paper du = 2e-4, covers up to log(1e8) = 18.4207 */
#define DU            0.0002
#define U_BINS        92500   /* 92500 * 2e-4 = 18.50 > log(1e8) */

/* Orders n to track in base2 mode */
#define NUM_N 9
static const int N_LIST[NUM_N] = {2, 3, 4, 5, 6, 7, 8, 9, 11};

/* Sigmas to track for Faddeeva/Voigt fits */
#define NUM_SIG 5
static const double SIG_LIST[NUM_SIG] = {0.3, 0.4, 0.5, 0.6, 0.7};

/* Dense log-x grid for Hooley primitive-root fluctuations & Chebotarev prime races */
#define LOGX_BINS     4000
#define LOGX_MIN      4.0               /* e^4 ~ 54.6 */
#define LOGX_MAX      18.42068074395237 /* log(1e8) */

/* Global smallest-prime-factor table for odd numbers 2*k + 1 <= LIMIT_DEFAULT */
/* spf_odd[k] == 0 means 2*k + 1 is prime; else smallest odd prime factor (<= 10000) */
static uint16_t *spf_odd = NULL;
static uint64_t g_limit = LIMIT_DEFAULT;

static inline uint64_t pow_mod(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t res = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) {
            res = (uint64_t)(((__uint128_t)res * base) % mod);
        }
        base = (uint64_t)(((__uint128_t)base * base) % mod);
        exp >>= 1;
    }
    return res;
}

static inline uint64_t gcd64(uint64_t a, uint64_t b) {
    while (b) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static void build_spf_odd(uint64_t limit) {
    uint64_t half = limit / 2 + 1;
    spf_odd = (uint16_t *)calloc(half, sizeof(uint16_t));
    if (!spf_odd) {
        fprintf(stderr, "Failed to allocate spf_odd (%llu bytes)\n",
                (unsigned long long)(half * sizeof(uint16_t)));
        exit(1);
    }
    spf_odd[0] = 1; /* 1 is not prime */
    uint64_t sq = (uint64_t)sqrt((double)limit) + 1;
    for (uint64_t i = 3; i <= sq; i += 2) {
        if (spf_odd[i >> 1] == 0) {
            for (uint64_t j = i * i; j <= limit; j += 2 * i) {
                uint64_t idx = j >> 1;
                if (spf_odd[idx] == 0) {
                    spf_odd[idx] = (uint16_t)i;
                }
            }
        }
    }
}

/* Compute exact multiplicative order of 2 mod odd prime p */
static inline uint64_t order2_mod_prime(uint64_t p) {
    uint64_t pm1 = p - 1;
    uint64_t ord = pm1;
    uint64_t tmp = pm1;

    /* Factor out 2 */
    if ((tmp & 1ULL) == 0) {
        while ((tmp & 1ULL) == 0) tmp >>= 1;
        while ((ord & 1ULL) == 0 && pow_mod(2, ord >> 1, p) == 1) {
            ord >>= 1;
        }
    }
    /* Factor out odd prime factors using spf_odd */
    while (tmp > 1) {
        uint64_t q = spf_odd[tmp >> 1];
        if (q == 0) q = tmp;
        while (tmp % q == 0) tmp /= q;
        while (ord % q == 0 && pow_mod(2, ord / q, p) == 1) {
            ord /= q;
        }
    }
    return ord;
}

/* Coefficient a_n(q) for q = l^m, l odd prime not dividing 2*n, given c = ord_l(2) */
static inline int coeff_an(int n, uint64_t qm1, uint64_t c) {
    uint64_t d = gcd64((uint64_t)n, qm1);
    if (d == 1) return 0;
    /* 2 is an n-th power in F_q iff d*c | (q - 1), i.e. ((q - 1)/d) % c == 0 */
    if (((qm1 / d) % c) == 0) {
        return (int)d - 1;
    } else {
        return -1;
    }
}

/* ============================================================================
 * MODE 1: BASE-2 CLOCK ENGINE (up to X = 10^8)
 * ============================================================================ */

typedef struct {
    int tid;
    uint64_t lo_k;
    uint64_t hi_k;
    /* Counts */
    uint64_t n_primes_2e7, n_primes_1e8;
    uint64_t n_primroot_2e7, n_primroot_1e8;
    uint64_t n_1mod3_2e7, n_1mod3_1e8;
    uint64_t gauss_mismatch_2e7, gauss_mismatch_1e8;
    uint64_t wieferich[8];
    int n_wieferich;
    /* Bin arrays for u-grid:
     *   For sigma = 0.5 (all NUM_N orders) at 2e7 and 1e8:
     *     grid_s05_2e7[NUM_N][U_BINS], grid_s05_1e8[NUM_N][U_BINS]
     *   For all NUM_SIG sigmas (orders n = 2, 3, 5, 7 -> indices 0, 1, 3, 5):
     *     grid_sig_2e7[4][NUM_SIG][U_BINS], grid_sig_1e8[4][NUM_SIG][U_BINS]
     */
    double *grid_s05_2e7;  /* NUM_N * U_BINS */
    double *grid_s05_1e8;  /* NUM_N * U_BINS */
    double *grid_sig_2e7;  /* 4 * NUM_SIG * U_BINS */
    double *grid_sig_1e8;  /* 4 * NUM_SIG * U_BINS */

    /* Log-x binned counts (to be prefix-summed after merge):
     *   bin_pi[LOGX_BINS]       : odd primes l
     *   bin_primroot[LOGX_BINS] : odd primes l with c(l) = l - 1
     *   bin_race[3][3][LOGX_BINS]: for p in {3, 5, 7} (idx 0,1,2),
     *                              class 0: split (a_p = p-1),
     *                              class 1: inert (a_p = -1),
     *                              class 2: non-1 (a_p = 0)
     */
    uint64_t bin_pi[LOGX_BINS];
    uint64_t bin_primroot[LOGX_BINS];
    uint64_t bin_race[3][3][LOGX_BINS];
    /* Also counts below LOGX_MIN */
    uint64_t pre_pi;
    uint64_t pre_primroot;
    uint64_t pre_race[3][3];
} Base2Worker;

static uint8_t *is_x2_27y2 = NULL;

static void build_gauss_table(uint64_t limit) {
    is_x2_27y2 = (uint8_t *)calloc(limit + 1, sizeof(uint8_t));
    if (!is_x2_27y2) {
        fprintf(stderr, "Failed to allocate gauss table\n");
        exit(1);
    }
    uint64_t ymax = (uint64_t)sqrt((double)limit / 27.0) + 1;
    for (uint64_t y = 0; y <= ymax; y++) {
        uint64_t y27 = 27ULL * y * y;
        if (y27 > limit) break;
        uint64_t xmax = (uint64_t)sqrt((double)(limit - y27)) + 1;
        for (uint64_t x = 0; x <= xmax; x++) {
            uint64_t v = x * x + y27;
            if (v > limit) break;
            is_x2_27y2[v] = 1;
        }
    }
}

static void *base2_worker_fn(void *arg) {
    Base2Worker *w = (Base2Worker *)arg;
    const int sig_n_idx[4] = {0, 1, 3, 5}; /* n = 2, 3, 5, 7 in N_LIST */
    const int race_p[3] = {3, 5, 7};
    const double inv_du = 1.0 / DU;
    const double logx_scale = (double)LOGX_BINS / (LOGX_MAX - LOGX_MIN);

    for (uint64_t k = w->lo_k; k < w->hi_k; k++) {
        if (spf_odd[k] != 0) continue;
        uint64_t p = 2 * k + 1;
        uint64_t c = order2_mod_prime(p);
        int is_pr = (c == p - 1);
        int in_2e7 = (p <= SNAP_2E7);

        w->n_primes_1e8++;
        if (is_pr) w->n_primroot_1e8++;
        if (in_2e7) {
            w->n_primes_2e7++;
            if (is_pr) w->n_primroot_2e7++;
        }

        /* Gauss check for p == 1 (mod 3) */
        if (p % 3 == 1) {
            w->n_1mod3_1e8++;
            int clk_cube = (((p - 1) / 3) % c == 0);
            int form_ok = is_x2_27y2[p];
            if (clk_cube != form_ok) {
                w->gauss_mismatch_1e8++;
                if (in_2e7) w->gauss_mismatch_2e7++;
            }
            if (in_2e7) w->n_1mod3_2e7++;
        }

        /* Wieferich check: 2^(p-1) == 1 (mod p^2) — fast check since c | (p-1) */
        if (p < 100000000ULL) {
            __uint128_t p2 = (__uint128_t)p * (__uint128_t)p;
            /* Compute 2^c mod p^2; since c | p-1, 2^(p-1) == 1 mod p^2 iff 2^c == 1 mod p^2
             * (because (1 + a*p)^((p-1)/c) == 1 + ((p-1)/c)*a*p mod p^2 and p nmid (p-1)/c) */
            __uint128_t res = 1, base = 2;
            uint64_t e = c;
            while (e > 0) {
                if (e & 1ULL) res = (res * base) % p2;
                base = (base * base) % p2;
                e >>= 1;
            }
            if (res == 1 && w->n_wieferich < 8) {
                w->wieferich[w->n_wieferich++] = p;
            }
        }

        double logp = log((double)p);

        /* Log-x binning for Hooley & Chebotarev prime races */
        if (logp < LOGX_MIN) {
            w->pre_pi++;
            if (is_pr) w->pre_primroot++;
            for (int ri = 0; ri < 3; ri++) {
                int rp = race_p[ri];
                if (p == (uint64_t)rp) continue;
                int a = coeff_an(rp, p - 1, c);
                int cls = (a > 0) ? 0 : ((a < 0) ? 1 : 2);
                w->pre_race[ri][cls]++;
            }
        } else {
            int lb = (int)((logp - LOGX_MIN) * logx_scale);
            if (lb >= LOGX_BINS) lb = LOGX_BINS - 1;
            if (lb < 0) lb = 0;
            w->bin_pi[lb]++;
            if (is_pr) w->bin_primroot[lb]++;
            for (int ri = 0; ri < 3; ri++) {
                int rp = race_p[ri];
                if (p == (uint64_t)rp) continue;
                int a = coeff_an(rp, p - 1, c);
                int cls = (a > 0) ? 0 : ((a < 0) ? 1 : 2);
                w->bin_race[ri][cls][lb]++;
            }
        }

        /* Accumulate u-grid for m = 1, 2, 3 while q = p^m <= limit */
        uint64_t q = p;
        for (int m = 1; m <= 3; m++) {
            if (m > 1) {
                if (q > g_limit / p) break;
                q *= p;
            }
            double u = (double)m * logp;
            int ubin = (int)(u * inv_du + 0.5);
            if (ubin >= U_BINS) break;
            int q_in_2e7 = (q <= SNAP_2E7);

            /* Precompute logp * q^(-sigma) */
            double w_sig[NUM_SIG];
            double dq = (double)q;
            double inv_sqrt_q = 1.0 / sqrt(dq);
            double w05 = logp * inv_sqrt_q;
            for (int si = 0; si < NUM_SIG; si++) {
                if (si == 2) w_sig[si] = w05;
                else w_sig[si] = logp * pow(dq, -SIG_LIST[si]);
            }

            uint64_t qm1 = q - 1;
            int a_vals[NUM_N];
            for (int ni = 0; ni < NUM_N; ni++) {
                int n = N_LIST[ni];
                /* Exclude ramified primes p | 2n */
                if ((n % (int)p) == 0 && p <= (uint64_t)n) {
                    a_vals[ni] = 0;
                    continue;
                }
                int a = coeff_an(n, qm1, c);
                a_vals[ni] = a;
                if (a != 0) {
                    double val = (double)a * w05;
                    w->grid_s05_1e8[(size_t)ni * U_BINS + ubin] += val;
                    if (q_in_2e7) {
                        w->grid_s05_2e7[(size_t)ni * U_BINS + ubin] += val;
                    }
                }
            }

            for (int fi = 0; fi < 4; fi++) {
                int a = a_vals[sig_n_idx[fi]];
                if (a == 0) continue;
                for (int si = 0; si < NUM_SIG; si++) {
                    double val = (double)a * w_sig[si];
                    size_t off = ((size_t)fi * NUM_SIG + si) * U_BINS + ubin;
                    w->grid_sig_1e8[off] += val;
                    if (q_in_2e7) {
                        w->grid_sig_2e7[off] += val;
                    }
                }
            }
        }
    }
    return NULL;
}

static void save_bin(const char *path, const void *buf, size_t nbytes) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "Cannot open %s for writing\n", path);
        exit(1);
    }
    if (fwrite(buf, 1, nbytes, f) != nbytes) {
        fprintf(stderr, "Short write on %s\n", path);
        exit(1);
    }
    fclose(f);
}

static void run_base2(uint64_t limit) {
    g_limit = limit;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    printf("[base2] Building SPF table up to %llu...\n", (unsigned long long)limit);
    build_spf_odd(limit);
    build_gauss_table(limit);

    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("[base2] Sieves ready in %.2fs. Launching %d threads...\n",
           (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec), N_THREADS);

    uint64_t total_k = limit / 2; /* k = 1 .. total_k - 1 -> odd p in [3, limit - 1] */
    Base2Worker workers[N_THREADS];
    pthread_t threads[N_THREADS];

    for (int t = 0; t < N_THREADS; t++) {
        memset(&workers[t], 0, sizeof(Base2Worker));
        workers[t].tid = t;
        workers[t].lo_k = 1 + (total_k - 1) * (uint64_t)t / N_THREADS;
        workers[t].hi_k = 1 + (total_k - 1) * (uint64_t)(t + 1) / N_THREADS;
        workers[t].grid_s05_2e7 = (double *)calloc((size_t)NUM_N * U_BINS, sizeof(double));
        workers[t].grid_s05_1e8 = (double *)calloc((size_t)NUM_N * U_BINS, sizeof(double));
        workers[t].grid_sig_2e7 = (double *)calloc((size_t)4 * NUM_SIG * U_BINS, sizeof(double));
        workers[t].grid_sig_1e8 = (double *)calloc((size_t)4 * NUM_SIG * U_BINS, sizeof(double));
        pthread_create(&threads[t], NULL, base2_worker_fn, &workers[t]);
    }
    for (int t = 0; t < N_THREADS; t++) {
        pthread_join(threads[t], NULL);
    }

    /* Reduce */
    double *s05_2e7 = (double *)calloc((size_t)NUM_N * U_BINS, sizeof(double));
    double *s05_1e8 = (double *)calloc((size_t)NUM_N * U_BINS, sizeof(double));
    double *sig_2e7 = (double *)calloc((size_t)4 * NUM_SIG * U_BINS, sizeof(double));
    double *sig_1e8 = (double *)calloc((size_t)4 * NUM_SIG * U_BINS, sizeof(double));

    uint64_t np2 = 0, np8 = 0, pr2 = 0, pr8 = 0, n13_2 = 0, n13_8 = 0, gm2 = 0, gm8 = 0;
    uint64_t tot_pi[LOGX_BINS] = {0};
    uint64_t tot_pr[LOGX_BINS] = {0};
    uint64_t tot_race[3][3][LOGX_BINS];
    memset(tot_race, 0, sizeof(tot_race));
    uint64_t pre_pi = 0, pre_pr = 0, pre_race[3][3] = {{0}};

    printf("[base2] Wieferich primes <= %llu:", (unsigned long long)limit);
    for (int t = 0; t < N_THREADS; t++) {
        np2 += workers[t].n_primes_2e7;
        np8 += workers[t].n_primes_1e8;
        pr2 += workers[t].n_primroot_2e7;
        pr8 += workers[t].n_primroot_1e8;
        n13_2 += workers[t].n_1mod3_2e7;
        n13_8 += workers[t].n_1mod3_1e8;
        gm2 += workers[t].gauss_mismatch_2e7;
        gm8 += workers[t].gauss_mismatch_1e8;
        pre_pi += workers[t].pre_pi;
        pre_pr += workers[t].pre_primroot;
        for (int ri = 0; ri < 3; ri++)
            for (int c = 0; c < 3; c++)
                pre_race[ri][c] += workers[t].pre_race[ri][c];
        for (int i = 0; i < workers[t].n_wieferich; i++)
            printf(" %llu", (unsigned long long)workers[t].wieferich[i]);
        for (size_t i = 0; i < (size_t)NUM_N * U_BINS; i++) {
            s05_2e7[i] += workers[t].grid_s05_2e7[i];
            s05_1e8[i] += workers[t].grid_s05_1e8[i];
        }
        for (size_t i = 0; i < (size_t)4 * NUM_SIG * U_BINS; i++) {
            sig_2e7[i] += workers[t].grid_sig_2e7[i];
            sig_1e8[i] += workers[t].grid_sig_1e8[i];
        }
        for (int b = 0; b < LOGX_BINS; b++) {
            tot_pi[b] += workers[t].bin_pi[b];
            tot_pr[b] += workers[t].bin_primroot[b];
            for (int ri = 0; ri < 3; ri++)
                for (int c = 0; c < 3; c++)
                    tot_race[ri][c][b] += workers[t].bin_race[ri][c][b];
        }
        free(workers[t].grid_s05_2e7);
        free(workers[t].grid_s05_1e8);
        free(workers[t].grid_sig_2e7);
        free(workers[t].grid_sig_1e8);
    }
    printf("\n");

    /* Prefix-sum log-x curves */
    uint64_t cum_pi[LOGX_BINS], cum_pr[LOGX_BINS], cum_race[3][3][LOGX_BINS];
    uint64_t r_pi = pre_pi, r_pr = pre_pr, r_rc[3][3];
    memcpy(r_rc, pre_race, sizeof(r_rc));
    for (int b = 0; b < LOGX_BINS; b++) {
        r_pi += tot_pi[b];
        r_pr += tot_pr[b];
        cum_pi[b] = r_pi;
        cum_pr[b] = r_pr;
        for (int ri = 0; ri < 3; ri++)
            for (int c = 0; c < 3; c++) {
                r_rc[ri][c] += tot_race[ri][c][b];
                cum_race[ri][c][b] = r_rc[ri][c];
            }
    }

    mkdir("data_clocks", 0755);
    save_bin("data_clocks/s05_2e7.bin", s05_2e7, (size_t)NUM_N * U_BINS * sizeof(double));
    save_bin("data_clocks/s05_1e8.bin", s05_1e8, (size_t)NUM_N * U_BINS * sizeof(double));
    save_bin("data_clocks/sig_2e7.bin", sig_2e7, (size_t)4 * NUM_SIG * U_BINS * sizeof(double));
    save_bin("data_clocks/sig_1e8.bin", sig_1e8, (size_t)4 * NUM_SIG * U_BINS * sizeof(double));
    save_bin("data_clocks/cum_pi.bin", cum_pi, LOGX_BINS * sizeof(uint64_t));
    save_bin("data_clocks/cum_primroot.bin", cum_pr, LOGX_BINS * sizeof(uint64_t));
    save_bin("data_clocks/cum_race.bin", cum_race, 3 * 3 * LOGX_BINS * sizeof(uint64_t));

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
    printf("[base2] DONE in %.2fs!\n", dt);
    printf("  X = 2e7: odd primes = %llu, prim-roots = %llu (ratio %.7f), 1mod3 = %llu, Gauss mismatches = %llu\n",
           (unsigned long long)np2, (unsigned long long)pr2, (double)pr2 / (double)np2,
           (unsigned long long)n13_2, (unsigned long long)gm2);
    printf("  X = 1e8: odd primes = %llu, prim-roots = %llu (ratio %.7f), 1mod3 = %llu, Gauss mismatches = %llu\n",
           (unsigned long long)np8, (unsigned long long)pr8, (double)pr8 / (double)np8,
           (unsigned long long)n13_8, (unsigned long long)gm8);

    free(s05_2e7); free(s05_1e8); free(sig_2e7); free(sig_1e8);
    free(is_x2_27y2); free(spf_odd);
}

/* ============================================================================
 * MODE 2: MULTI-BASE KATZ-SARNAK CUBIC CLOCKS (150+ cube-free bases b)
 * ============================================================================ */

#define MB_LIMIT   5000000ULL
#define MB_DU      0.0005
#define MB_UBINS   32000   /* 32000 * 5e-4 = 16.0 > log(5e6) = 15.425 */
#define MAX_BASES  2048

static int g_nbases = 0;
static int g_bases[MAX_BASES];
static uint32_t *g_mb_primes = NULL;
static int g_mb_nprimes = 0;

typedef struct {
    int tid;
    int lo_b;
    int hi_b;
    double *grids; /* (hi_b - lo_b) * MB_UBINS */
} MBWorker;

static void *mb_worker_fn(void *arg) {
    MBWorker *w = (MBWorker *)arg;
    const double inv_du = 1.0 / MB_DU;
    for (int bi = w->lo_b; bi < w->hi_b; bi++) {
        int b = g_bases[bi];
        double *row = w->grids + (size_t)(bi - w->lo_b) * MB_UBINS;
        for (int pi = 0; pi < g_mb_nprimes; pi++) {
            uint64_t p = g_mb_primes[pi];
            if (p == 3 || (b % (int)p) == 0) continue;
            double logp = log((double)p);
            if (p % 3 == 1) {
                /* p == 1 mod 3: a_{3,b}(p) = +2 if b^((p-1)/3) == 1 mod p, else -1 */
                uint64_t r = pow_mod((uint64_t)b, (p - 1) / 3, p);
                int a1 = (r == 1) ? 2 : -1;
                int u1 = (int)(logp * inv_du + 0.5);
                if (u1 < MB_UBINS) row[u1] += (double)a1 * logp / sqrt((double)p);
                /* m = 2: since p == 1 mod 3, p^2 - 1 = (p-1)(p+1), 3 | (p-1),
                 * so b is a cube in F_{p^2} iff b^((p^2-1)/3) == 1 iff b^((p-1)/3 * (p+1)) == 1
                 * iff r^(p+1) == 1; since p+1 == 2 mod 3 and r^3 = 1, r^2 = 1 iff r = 1! */
                uint64_t q = p * p;
                if (q <= MB_LIMIT) {
                    int u2 = (int)(2.0 * logp * inv_du + 0.5);
                    if (u2 < MB_UBINS) row[u2] += (double)a1 * logp / (double)p;
                    /* m = 3: for p == 1 mod 3, 3 | (p^2 + p + 1), so b^((p^3-1)/3) = (b^(p-1))^((p^2+p+1)/3) = 1 -> a1(p^3) = +2 ALWAYS! */
                    if (q <= MB_LIMIT / p) {
                        uint64_t q3 = q * p;
                        int u3 = (int)(3.0 * logp * inv_du + 0.5);
                        if (u3 < MB_UBINS) row[u3] += 2.0 * logp / sqrt((double)q3);
                        /* m = 4: p^4 - 1 = (p-1)(p+1)(p^2+1); (p+1)(p^2+1) == 2*2 == 1 mod 3 -> same as m = 1! */
                        if (q3 <= MB_LIMIT / p) {
                            int u4 = (int)(4.0 * logp * inv_du + 0.5);
                            if (u4 < MB_UBINS) row[u4] += (double)a1 * logp / (double)q;
                        }
                    }
                }
            } else {
                /* p == 2 mod 3: a_{3,b}(p) = 0; at m = 2, a_{3,b}(p^2) = +2 ALWAYS!
                 * at m = 3, 3 nmid (p^3 - 1) -> a = 0; at m = 4, 3 | (p^4 - 1) and (p-1) | (p^4-1)/3 -> a = +2 ALWAYS! */
                uint64_t q = p * p;
                if (q <= MB_LIMIT) {
                    int u2 = (int)(2.0 * logp * inv_du + 0.5);
                    if (u2 < MB_UBINS) row[u2] += 2.0 * logp / (double)p;
                    if (q <= MB_LIMIT / q) {
                        int u4 = (int)(4.0 * logp * inv_du + 0.5);
                        if (u4 < MB_UBINS) row[u4] += 2.0 * logp / (double)q;
                    }
                }
            }
        }
    }
    return NULL;
}

static int is_cubefree_rep(int b) {
    /* Exclude perfect cubes and cube-factors; also keep canonical representative
     * of each cubic field Q(b^{1/3}) (smallest b in {b, b^2 / cube}). */
    if (b < 2) return 0;
    int t = b;
    for (int p = 2; p * p * p <= t; p++) {
        if (t % (p * p * p) == 0) return 0;
    }
    /* Compute dual b_dual = cube-free part of b^2 */
    int b2 = b * b;
    for (int p = 2; p * p * p <= b2; p++) {
        while (b2 % (p * p * p) == 0) b2 /= (p * p * p);
    }
    return (b <= b2);
}

static void run_multibase(int target_nbases) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    g_nbases = 0;
    for (int b = 2; g_nbases < target_nbases && g_nbases < MAX_BASES; b++) {
        if (is_cubefree_rep(b)) g_bases[g_nbases++] = b;
    }
    printf("[multibase] Selected %d distinct pure cubic fields Q(b^{1/3}) (b = %d .. %d), X = %llu\n",
           g_nbases, g_bases[0], g_bases[g_nbases - 1], (unsigned long long)MB_LIMIT);

    /* Sieve primes up to MB_LIMIT */
    uint8_t *comp = (uint8_t *)calloc(MB_LIMIT + 1, 1);
    for (uint64_t i = 2; i * i <= MB_LIMIT; i++) {
        if (!comp[i]) {
            for (uint64_t j = i * i; j <= MB_LIMIT; j += i) comp[j] = 1;
        }
    }
    g_mb_primes = (uint32_t *)malloc(400000 * sizeof(uint32_t));
    g_mb_nprimes = 0;
    for (uint64_t i = 2; i <= MB_LIMIT; i++) {
        if (!comp[i]) g_mb_primes[g_mb_nprimes++] = (uint32_t)i;
    }
    free(comp);

    double *all_grids = (double *)calloc((size_t)g_nbases * MB_UBINS, sizeof(double));
    MBWorker workers[N_THREADS];
    pthread_t threads[N_THREADS];
    for (int t = 0; t < N_THREADS; t++) {
        workers[t].tid = t;
        workers[t].lo_b = g_nbases * t / N_THREADS;
        workers[t].hi_b = g_nbases * (t + 1) / N_THREADS;
        workers[t].grids = all_grids + (size_t)workers[t].lo_b * MB_UBINS;
        pthread_create(&threads[t], NULL, mb_worker_fn, &workers[t]);
    }
    for (int t = 0; t < N_THREADS; t++) pthread_join(threads[t], NULL);

    mkdir("data_clocks", 0755);
    save_bin("data_clocks/mb_bases.bin", g_bases, (size_t)g_nbases * sizeof(int));
    save_bin("data_clocks/mb_grids.bin", all_grids, (size_t)g_nbases * MB_UBINS * sizeof(double));

    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("[multibase] DONE in %.2fs! (%d primes x %d fields)\n",
           (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec),
           g_mb_nprimes, g_nbases);

    free(all_grids);
    free(g_mb_primes);
}

/* ============================================================================
 * MODE 3: BINARY CYCLIC-CODE, SAFE-PRIME GENERATOR & SPLITTING-FILTER SCANNER
 *   For odd prime l, c(l) = ord_l(2) is literally the degree of every
 *   non-trivial irreducible factor of (x^l - 1) over F_2!
 * ============================================================================ */

typedef struct {
    int tid;
    uint64_t lo_k;
    uint64_t hi_k;
    uint64_t n_primes;
    uint64_t n_primroot;     /* c(l) = l - 1 (single irred factor of x^l - 1 over F_2) */
    uint64_t n_safe_primes;  /* l = 2q + 1 with q prime */
    uint64_t n_safe_pr2;     /* safe prime where 2 is a primitive root (DH/SRP generator) */
    uint64_t n_qr_codes;     /* l == +-1 mod 8 and c(l) = (l-1)/2 (2-factor binary QR code) */
    uint64_t n_small_ord;    /* c(l) <= 32 (short-period / BCH / Golay-like cyclic codes) */
    uint64_t small_p[64];
    uint64_t small_c[64];
    int n_small_saved;
} CyclicWorker;

static void *cyclic_worker_fn(void *arg) {
    CyclicWorker *w = (CyclicWorker *)arg;
    for (uint64_t k = w->lo_k; k < w->hi_k; k++) {
        if (spf_odd[k] != 0) continue;
        uint64_t p = 2 * k + 1;
        uint64_t c = order2_mod_prime(p);
        w->n_primes++;
        int is_pr = (c == p - 1);
        if (is_pr) w->n_primroot++;

        uint64_t q = (p - 1) >> 1;
        int is_safe = (q == 2) || ((q & 1ULL) && q >= 3 && spf_odd[q >> 1] == 0);
        if (is_safe) {
            w->n_safe_primes++;
            if (is_pr) w->n_safe_pr2++;
        }

        if ((p % 8 == 1 || p % 8 == 7) && c == q) {
            w->n_qr_codes++;
        }

        if (c <= 32) {
            w->n_small_ord++;
            if (w->n_small_saved < 64) {
                w->small_p[w->n_small_saved] = p;
                w->small_c[w->n_small_saved] = c;
                w->n_small_saved++;
            }
        }
    }
    return NULL;
}

static void run_cyclic(uint64_t limit) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    g_limit = limit;
    build_spf_odd(limit);

    uint64_t total_k = limit / 2;
    CyclicWorker workers[N_THREADS];
    pthread_t threads[N_THREADS];
    memset(workers, 0, sizeof(workers));
    for (int t = 0; t < N_THREADS; t++) {
        workers[t].tid = t;
        workers[t].lo_k = 1 + (total_k - 1) * (uint64_t)t / N_THREADS;
        workers[t].hi_k = 1 + (total_k - 1) * (uint64_t)(t + 1) / N_THREADS;
        pthread_create(&threads[t], NULL, cyclic_worker_fn, &workers[t]);
    }
    for (int t = 0; t < N_THREADS; t++) pthread_join(threads[t], NULL);

    uint64_t n_p = 0, n_pr = 0, n_safe = 0, n_safe2 = 0, n_qr = 0, n_sm = 0;
    for (int t = 0; t < N_THREADS; t++) {
        n_p += workers[t].n_primes;
        n_pr += workers[t].n_primroot;
        n_safe += workers[t].n_safe_primes;
        n_safe2 += workers[t].n_safe_pr2;
        n_qr += workers[t].n_qr_codes;
        n_sm += workers[t].n_small_ord;
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
    printf("[cyclic] Scanned %llu odd primes < %llu in %.2fs!\n",
           (unsigned long long)n_p, (unsigned long long)limit, dt);
    printf("  Primitive-root primes (max-length binary cyclic code): %llu (%.6f)\n",
           (unsigned long long)n_pr, (double)n_pr / (double)n_p);
    printf("  Safe primes (l = 2q+1): %llu | with 2 as primitive root: %llu (%.4f of safe primes)\n",
           (unsigned long long)n_safe, (unsigned long long)n_safe2,
           (double)n_safe2 / (double)n_safe);
    printf("  Exact 2-factor binary QR codes (c(l) = (l-1)/2, l==+-1 mod 8): %llu (%.6f)\n",
           (unsigned long long)n_qr, (double)n_qr / (double)n_p);
    printf("  Short-order binary cyclic codes (c(l) <= 32): %llu (including Golay l=23, c=11)\n",
           (unsigned long long)n_sm);

    mkdir("data_clocks", 0755);
    FILE *fp = fopen("data_clocks/cyclic_summary.json", "w");
    if (fp) {
        fprintf(fp, "{\n");
        fprintf(fp, "  \"limit\": %llu,\n", (unsigned long long)limit);
        fprintf(fp, "  \"wall_sec\": %.4f,\n", dt);
        fprintf(fp, "  \"odd_primes\": %llu,\n", (unsigned long long)n_p);
        fprintf(fp, "  \"primroot_primes\": %llu,\n", (unsigned long long)n_pr);
        fprintf(fp, "  \"safe_primes\": %llu,\n", (unsigned long long)n_safe);
        fprintf(fp, "  \"safe_primes_base2_gen\": %llu,\n", (unsigned long long)n_safe2);
        fprintf(fp, "  \"qr_2factor_codes\": %llu,\n", (unsigned long long)n_qr);
        fprintf(fp, "  \"small_order_le32\": %llu,\n", (unsigned long long)n_sm);
        fprintf(fp, "  \"sample_small_order\": [");
        int first = 1;
        for (int t = 0; t < N_THREADS; t++) {
            for (int i = 0; i < workers[t].n_small_saved; i++) {
                if (!first) fprintf(fp, ", ");
                fprintf(fp, "[%llu, %llu]",
                        (unsigned long long)workers[t].small_p[i],
                        (unsigned long long)workers[t].small_c[i]);
                first = 0;
            }
        }
        fprintf(fp, "]\n}\n");
        fclose(fp);
    }
    free(spf_odd);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage:\n  %s base2 [limit=100000000]\n  %s multibase [nbases=200]\n  %s cyclic [limit=100000000]\n",
                argv[0], argv[0], argv[0]);
        return 1;
    }
    if (strcmp(argv[1], "base2") == 0) {
        uint64_t lim = (argc >= 3) ? strtoull(argv[2], NULL, 10) : LIMIT_DEFAULT;
        run_base2(lim);
    } else if (strcmp(argv[1], "multibase") == 0) {
        int nb = (argc >= 3) ? atoi(argv[2]) : 200;
        run_multibase(nb);
    } else if (strcmp(argv[1], "cyclic") == 0) {
        uint64_t lim = (argc >= 3) ? strtoull(argv[2], NULL, 10) : LIMIT_DEFAULT;
        run_cyclic(lim);
    } else {
        fprintf(stderr, "Unknown mode: %s\n", argv[1]);
        return 1;
    }
    return 0;
}
