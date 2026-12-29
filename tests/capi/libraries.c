// Link a C program against libnpyrandom and libnpymath from a Python process.
// Exercise every calling convention, including C long double by value.
#include <numpy/halffloat.h>
#include <numpy/npy_math.h>
#include <numpy/random/distributions.h>
#include <float.h>
#include <stdio.h>
#include <stdint.h>

#define CHECK(cond) do { if (!(cond)) { \
    fprintf(stderr, "%d: %s\n", __LINE__, #cond); return 1; \
} } while (0)

static uint64_t next64(void *state) {
    uint64_t *x = state;
    *x = *x * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
    return *x;
}

static uint32_t next32(void *state) {
    return (uint32_t)(next64(state) >> 32);
}

static double uniform(void *state) {
    return (next64(state) >> 11) * 0x1.0p-53;
}

int check(void) {
    CHECK(npy_gcd(-21, 14) == 7);
    CHECK(npy_lcmull(18, 20) == 180);
    CHECK(npy_popcounthh(-7) == 3);
    CHECK(npy_lshiftul(1, 4) == 16 && npy_rshift(-13, 2) == -4);
    CHECK(npy_double_to_half(1.0) == 0x3c00);
    CHECK(npy_half_to_float(0x8001) == -0x1p-24f);
    CHECK(npy_half_eq(0x8000, 0) && !npy_half_eq(0x7e00, 0x7e00));
    npy_half hm;
    CHECK(npy_half_divmod(0x4500, 0x4000, &hm) == 0x4000 && hm == 0x3c00);
    npy_longdouble lm = 0, large = 1 + LDBL_EPSILON;
    CHECK(npy_spacingl(1.L) == LDBL_EPSILON);
    CHECK(npy_hypotl(3.L, 4.L) == 5.L);
    CHECK(npy_divmodl(-3.5L, 2.L, &lm) == -2.L && lm == .5L);
    CHECK(npy_modfl(large, &lm) == LDBL_EPSILON && lm == 1.L);
    CHECK(npy_sinl(0.L) == 0 && npy_powl(large, 1.L) == large);
    CHECK(npy_cabsf(npy_cpackf(3.f, -4.f)) == 5.f);
    CHECK(npy_cabsl(npy_cpackl(3.L, -4.L)) == 5.L);
    npy_cdouble z = npy_csqrt(npy_cpack(-4, -0.));
    CHECK(npy_creal(z) == 0 && npy_cimag(z) == -2.);
    npy_clongdouble x = npy_csqrtl(npy_cpackl(3.L, 4.L));
    CHECK(npy_creall(x) == 2.L && npy_cimagl(x) == 1.L);
    x = npy_cpowl(npy_cpackl(large, -1.L), npy_cpackl(1.L, 0.L));
    CHECK(npy_creall(x) == large && npy_cimagl(x) == -1.L);
    char guard = 0;
    npy_clear_floatstatus();
    npy_set_floatstatus_overflow();
    npy_set_floatstatus_invalid();
    CHECK(npy_get_floatstatus_barrier(&guard) == (NPY_FPE_OVERFLOW | NPY_FPE_INVALID));
    CHECK(npy_clear_floatstatus_barrier(&guard) == (NPY_FPE_OVERFLOW | NPY_FPE_INVALID));
    CHECK(npy_get_floatstatus() == 0);

    uint64_t seed = 42;
    bitgen_t gen = {&seed, next64, next32, uniform, next64};
    double normal[7], exp[4];
    float single[5];
    random_standard_normal_fill(&gen, 7, normal);
    random_standard_exponential_inv_fill(&gen, 4, exp);
    random_standard_uniform_fill_f(&gen, 5, single);
    for (int i=0; i<7; ++i) printf("%.13g\n", normal[i]);
    for (int i=0; i<4; ++i) printf("%.13g\n", exp[i]);
    for (int i=0; i<5; ++i) printf("%a\n", single[i]);
    printf("%.13g\n", random_beta(&gen, 1.1, 2.1));
    printf("%.13g\n", random_standard_gamma(&gen, .5));
    printf("%.13g\n", random_triangular(&gen, 0., .5, 1.));
    printf("%lld\n", (long long)random_poisson(&gen, 18.));
    for (int masked = 0; masked < 2; ++masked) {
        int count = 0;
        uint32_t bits = 0;
        for (int i = 0; i < 9; ++i)
            printf("%d\n", random_buffered_bounded_uint8(&gen, 3, 10, 15, masked, &count, &bits));
        uint16_t shorts[17];
        npy_bool flags[53];
        random_bounded_uint16_fill(&gen, 10, 50, 17, masked, shorts);
        random_bounded_bool_fill(&gen, 0, 1, 53, masked, flags);
        for (int i = 0; i < 17; ++i) printf("%d\n", shorts[i]);
        for (int i = 0; i < 53; ++i) printf("%d\n", flags[i]);
    }
    binomial_t cache = {0};
    printf("%lld\n", (long long)random_binomial(&gen, .4, 120, &cache));
    int64_t draw[3] = {0}, colors[] = {9, 8, 11};
    double p[] = {.25, .5, .25};
    random_multinomial(&gen, 9, draw, p, 3, &cache);
    CHECK(draw[0] + draw[1] + draw[2] == 9);
    draw[0] = draw[1] = draw[2] = 0;
    CHECK(random_multivariate_hypergeometric_count(&gen, 28, 3, colors, 7, 1, draw) == 0);
    CHECK(draw[0] + draw[1] + draw[2] == 7);
    draw[0] = draw[1] = draw[2] = 0;
    random_multivariate_hypergeometric_marginals(&gen, 28, 3, colors, 11, 1, draw);
    CHECK(draw[0] + draw[1] + draw[2] == 11);
    printf("%llu\n", (unsigned long long)seed);

    // Keep the last bit of the platform's distribution expressions.
    // Reset the external generator so these draws stand on their own.
    seed = UINT64_C(78429423812252513);
    for (int i = 0; i < 32; ++i) {
        printf("%a\n", random_uniform(&gen, -3., 9.));
        printf("%a\n", random_normal(&gen, -3., 8.6));
        printf("%a\n", random_standard_gamma(&gen, .42));
        printf("%a\n", random_standard_gamma_f(&gen, 4.27f));
        printf("%a\n", random_noncentral_chisquare(&gen, 2.2, 4.5));
        printf("%a\n", random_laplace(&gen, .7, 1.9));
        printf("%a\n", random_gumbel(&gen, 2., .65));
        printf("%a\n", random_logistic(&gen, .95, 1.35));
        printf("%a\n", random_vonmises(&gen, 2.4, 4.1));
        printf("%a\n", random_loggam(0.375 + 0.75 * i));
    }
    printf("%llu\n", (unsigned long long)seed);
    return 0;
}
