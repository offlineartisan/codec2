/*
   tquisk_filter_block.c

   quisk_ccfFilter() computes several outputs at a time.  Compare it with the
   one sample at a time loop it replaced, over random block lengths, in place
   and into a second buffer.  Outputs must match bit for bit, except where the
   compiler may use fused multiply-add: it then rounds the two loops in
   different places, so a rounding error is allowed.
*/

#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "filter.h"

#define MAXTAPS 163
#define MAXBLOCK 300

/* the size of the terms in each output, which bounds its rounding error */
static float bound[MAXBLOCK];

/* the previous quisk_ccfFilter() */
static void reference_ccfFilter(complex float *inSamples,
                                complex float *outSamples, int count,
                                struct quisk_cfFilter *filter) {
  int i, k;
  complex float *ptSample;
  complex float *ptCoef;
  complex float accum;

  for (i = 0; i < count; i++) {
    *filter->ptcSamp = inSamples[i];
    accum = 0;
    bound[i] = 0;
    ptSample = filter->ptcSamp;
    ptCoef = filter->cpxCoefs;

    for (k = 0; k < filter->nTaps; k++, ptCoef++) {
      accum += *ptSample * *ptCoef;
      bound[i] += cabsf(*ptSample) * cabsf(*ptCoef);

      if (--ptSample < filter->cSamples)
        ptSample = filter->cSamples + filter->nTaps - 1;
    }

    outSamples[i] = accum;

    if (++filter->ptcSamp >= filter->cSamples + filter->nTaps)
      filter->ptcSamp = filter->cSamples;
  }
}

static int outputs_match(const complex float *want, const complex float *got,
                         int n) {
#ifdef __FP_FAST_FMAF
  for (int i = 0; i < n; i++)
    if (!(cabsf(want[i] - got[i]) <= 1e-5f * bound[i])) return 0;
  return 1;
#else
  return memcmp(want, got, n * sizeof(complex float)) == 0;
#endif
}

static uint32_t state = 0x2545f491u;

static uint32_t next_random(void) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

static float next_float(void) {
  /* mixed magnitudes, so that the order of addition shows in the result */
  uint32_t r = next_random();
  float scale = (r & 7) == 0 ? 1e6f : (r & 7) == 1 ? 1e-6f : 1.0f;
  return scale * ((float)(r >> 8) / 8388608.0f - 1.0f);
}

int main(void) {
  const int taps_list[] = {1, 2, 3, 7, 8, 9, 63, 64, 65, 100, 101, MAXTAPS};
  static float coefs[MAXTAPS];
  static complex float in[MAXBLOCK], want[MAXBLOCK], got[MAXBLOCK];
  long samples = 0, failures = 0;

  for (size_t t = 0; t < sizeof(taps_list) / sizeof(taps_list[0]); t++) {
    int taps = taps_list[t];
    struct quisk_cfFilter a, b;

    for (int i = 0; i < taps; i++) coefs[i] = next_float();
    quisk_filt_cfInit(&a, coefs, taps);
    quisk_filt_cfInit(&b, coefs, taps);
    quisk_cfTune(&a, 0.19f);
    quisk_cfTune(&b, 0.19f);

    for (int call = 0; call < 200; call++) {
      /* every length up to 20 first, then random ones */
      int n = call <= 20 ? call : (int)(next_random() % (MAXBLOCK + 1));
      for (int i = 0; i < n; i++) {
        in[i] = CMPLXF(next_float(), next_float());
        /* exact zeros of both signs */
        if (next_random() % 16 == 0) in[i] = CMPLXF(-0.0f, 0.0f);
      }
      reference_ccfFilter(in, want, n, &a);
      if (call & 1) {
        memcpy(got, in, n * sizeof(complex float));
        quisk_ccfFilter(got, got, n, &b);
      } else {
        quisk_ccfFilter(in, got, n, &b);
      }
      samples += n;
      if (!outputs_match(want, got, n) ||
          memcmp(a.cSamples, b.cSamples, taps * sizeof(complex float)) != 0 ||
          a.ptcSamp - a.cSamples != b.ptcSamp - b.cSamples) {
        if (failures++ < 5)
          fprintf(stderr, "differs: taps %d call %d n %d\n", taps, call, n);
      }
    }
    quisk_filt_destroy(&a);
    quisk_filt_destroy(&b);
  }

  fprintf(stderr, "%ld samples\n", samples);
  if (failures) {
    fprintf(stderr, "FAIL: %ld blocks differ\n", failures);
    return 1;
  }
  fprintf(stderr, "PASS\n");
  return 0;
}
