/*
  FILE...: tofdm_acq_lags.c

  Burst acquisition correlates the preamble with the received signal four lags
  at a time.  This test checks that the results are the same, bit for bit, as
  correlating one lag at a time.  It includes ofdm.c to reach the static
  functions.
*/

#include "../src/ofdm.c"

#define MAXN 2048

static int fails;

static float uniform(void) { return (float)rand() / (float)RAND_MAX - 0.5f; }

static void noise(complex float *x, int n, float gain) {
  for (int i = 0; i < n; i++) {
    float re = uniform(), im = uniform();
    x[i] = gain * (re + I * im);
  }
}

static int same(const void *a, const void *b, size_t n) {
  return memcmp(a, b, n) == 0;
}

#if USE_VECTOR_OPS
static void test_dot_product(void) {
  static complex float left[4 * MAXN], right[MAXN];
  const int strides[] = {1, 2, 3, 4, 7, 100};
  int cases = 0;

  noise(left, 4 * MAXN, 1.0f);
  noise(right, MAXN, 1.0f);

  /* every short length, odd and even, then some frame sized ones */
  for (int n = 0; n <= MAXN - 100; n += n < 40 ? 1 : 131) {
    for (int s = 0; s < sizeof(strides) / sizeof(strides[0]); s++) {
      complex float got[4];
      ofdm_complex_dot_product_x4(left, strides[s], right, n, got);
      for (int k = 0; k < 4; k++) {
        complex float want =
            ofdm_complex_dot_product(&left[k * strides[s]], right, n);
        if (!same(&got[k], &want, sizeof(want))) {
          fprintf(stderr, "dot product n: %d stride: %d lag: %d differs\n", n,
                  strides[s], k);
          fails++;
        }
      }
      cases++;
    }
  }
  printf("dot product: %d cases\n", cases);
}
#endif

/* est_timing_and_freq() as a plain one lag at a time search */
static float reference_search(struct OFDM *ofdm, int *t_est, float *foff_est,
                              complex float *rx, int Nrx,
                              complex float *known_samples, int Npsam,
                              int tstep, float fmin, float fmax, float fstep) {
  float max_corr = 0;
  *t_est = 0;
  *foff_est = 0.0;
  for (float afcoarse = fmin; afcoarse <= fmax; afcoarse += fstep) {
    float w = TAU * afcoarse / ofdm->fs;
    complex float mvec[Npsam];
    for (int i = 0; i < Npsam; i++) {
      complex float ph = cmplx(w * i);
      mvec[i] = conjf(known_samples[i] * ph);
    }
    for (int t = 0; t < Nrx - Npsam + 1; t += tstep) {
      complex float corr = ofdm_complex_dot_product(&rx[t], mvec, Npsam);
      if (cabsf(corr) > max_corr) {
        max_corr = cabsf(corr);
        *t_est = t;
        *foff_est = afcoarse;
      }
    }
  }
  float mag1 = 0, mag2 = 0;
  for (int i = 0; i < Npsam; i++) {
    mag1 += cabsf(known_samples[i] * conjf(known_samples[i]));
    mag2 += cabsf(rx[i + *t_est] * conjf(rx[i + *t_est]));
  }
  return max_corr * max_corr / (mag1 * mag2 + 1E-12);
}

static void test_search(void) {
  struct OFDM_CONFIG *config =
      (struct OFDM_CONFIG *)calloc(1, sizeof(struct OFDM_CONFIG));
  assert(config != NULL);
  ofdm_init_mode("datac0", config);
  struct OFDM *ofdm = ofdm_create(config);
  assert(ofdm != NULL);
  complex float *known = (complex float *)ofdm->tx_preamble;
  static complex float rx[2 * MAXN];
  int cases = 0;

  /* an odd and an even correlation length */
  for (int Npsam = ofdm->samplesperframe - 1; Npsam <= ofdm->samplesperframe;
       Npsam++) {
    for (int tstep = 1; tstep <= 4; tstep += 3) {
      /* 1 to 13 lags, so every remainder after groups of four occurs, with the
         signal placed at each lag in turn and then just past the last one */
      for (int nlags = 1; nlags <= 13; nlags++) {
        for (int at = 0; at < nlags + 4; at++) {
          int d = at * tstep;
          int Nrx = Npsam + (nlags - 1) * tstep;
          int inside = at < nlags;
          assert(d + Npsam <= 2 * MAXN && Nrx <= 2 * MAXN);
          noise(rx, 2 * MAXN, 0.01f);
          for (int i = 0; i < Npsam; i++) rx[d + i] += known[i];

          int t_got, t_want;
          float f_got, f_want;
          float got = est_timing_and_freq(ofdm, &t_got, &f_got, rx, Nrx, known,
                                          Npsam, tstep, -5.0f, 5.0f, 5.0f);
          float want = reference_search(ofdm, &t_want, &f_want, rx, Nrx, known,
                                        Npsam, tstep, -5.0f, 5.0f, 5.0f);
          if (t_got != t_want || (inside && t_want != d) ||
              !same(&f_got, &f_want, 4) || !same(&got, &want, 4)) {
            fprintf(stderr,
                    "search Npsam: %d tstep: %d nlags: %d d: %d got t: %d "
                    "mx: %f want t: %d mx: %f\n",
                    Npsam, tstep, nlags, d, t_got, (double)got, t_want,
                    (double)want);
            fails++;
          }
          cases++;
        }
      }
    }
  }
  printf("search: %d cases\n", cases);
  ofdm_destroy(ofdm);
  free(config);
}

int main(void) {
  srand(1);
#if USE_VECTOR_OPS
  test_dot_product();
#endif
  test_search();
  printf("%s\n", fails ? "FAIL" : "PASS");
  return fails != 0;
}
