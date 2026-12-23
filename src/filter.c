/*
  Copyright (C) 2018 James C. Ahlstrom

  All rights reserved.

  This program is free software; you can redistribute it and/or modify
  it under the terms of the GNU Lesser General Public License version 2.1, as
  published by the Free Software Foundation.  This program is
  distributed in the hope that it will be useful, but WITHOUT ANY
  WARRANTY; without even the implied warranty of MERCHANTABILITY or
  FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public
  License for more details.

  You should have received a copy of the GNU Lesser General Public License
  along with this program; if not, see <http://www.gnu.org/licenses/>.
*/

#include "filter.h"

#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "debug_alloc.h"
#include "filter_coef.h"

#define cmplx(value) (cosf(value) + sinf(value) * I)

/*
 * This is a library of filter functions. They were copied from Quisk and
 * converted to single precision.
 */

/*---------------------------------------------------------------------------*\

  FUNCTIONS...: quisk_filt_cfInit
  AUTHOR......: Jim Ahlstrom
  DATE CREATED: 27 August 2015
  MODIFIED: 4 June 2018

  Initialize a FIR filter that has complex samples, and either real or complex
coefficients.

\*---------------------------------------------------------------------------*/

void quisk_filt_cfInit(struct quisk_cfFilter *filter, float *coefs, int taps) {
  // Prepare a new filter using coefs and taps.  Samples are complex.
  // Coefficients can be real or complex.
  filter->dCoefs = coefs;
  filter->cpxCoefs = NULL;
  filter->cSamples = (complex float *)MALLOC(taps * sizeof(complex float));
  memset(filter->cSamples, 0, taps * sizeof(complex float));
  filter->ptcSamp = filter->cSamples;
  filter->nTaps = taps;
  filter->cBuf = NULL;
  filter->nBuf = 0;
  filter->decim_index = 0;
}

/*---------------------------------------------------------------------------*\

  FUNCTIONS...: quisk_filt_destroy
  AUTHOR......: Jim Ahlstrom
  DATE CREATED: 27 August 2015
  MODIFIED: 4 June 2018

  Destroy the FIR filter and free all resources.

\*---------------------------------------------------------------------------*/

void quisk_filt_destroy(struct quisk_cfFilter *filter) {
  if (filter->cSamples) {
    FREE(filter->cSamples);
    filter->cSamples = NULL;
  }

  if (filter->cBuf) {
    FREE(filter->cBuf);
    filter->cBuf = NULL;
  }

  if (filter->cpxCoefs) {
    FREE(filter->cpxCoefs);
    filter->cpxCoefs = NULL;
  }
}

/*---------------------------------------------------------------------------*\

  FUNCTIONS...: quisk_cfTune
  AUTHOR......: Jim Ahlstrom
  DATE CREATED: 4 June 2018

  Tune a low pass filter with float coefficients into an analytic I/Q bandpass
filter with complex coefficients.  The "freq" is the center frequency / sample
rate. If the float coefs represent a low pass filter with bandwidth 1 kHz, the
new bandpass filter has width 2 kHz. The filter can be re-tuned repeatedly.

\*---------------------------------------------------------------------------*/

void quisk_cfTune(struct quisk_cfFilter *filter, float freq) {
  float D, tune;
  int i;

  if (!filter->cpxCoefs)
    filter->cpxCoefs =
        (complex float *)MALLOC(filter->nTaps * sizeof(complex float));

  tune = 2.0 * M_PI * freq;
  D = (filter->nTaps - 1.0) / 2.0;

  for (i = 0; i < filter->nTaps; i++) {
    float tval = tune * (i - D);
    filter->cpxCoefs[i] = cmplx(tval) * filter->dCoefs[i];
  }
}

/* quisk_ccfFilter() works on up to this many samples at a time */
#define FILTER_BLOCK 64

typedef float float4 __attribute__((vector_size(16)));

static inline float4 load4(const float *p) {
  float4 v;
  memcpy(&v, p, sizeof(v));
  return v;
}

/* One output: coefficient k meets the sample k places before the newest, which
   re[0] and im[0] hold.  Adds from k = 0 up.  The products are stored before
   they are added: clang then does not fuse them into the sum on targets with
   FMA, and the results stay those of the complex multiply. */
static complex float ccf_one(const float *re, const float *im,
                             const complex float *coefs, int taps) {
  float accumRe = 0, accumIm = 0;

  for (int k = 0; k < taps; k++) {
    float cr = crealf(coefs[k]), ci = cimagf(coefs[k]);
    float rr = re[-k] * cr, ii = im[-k] * ci;
    float ri = re[-k] * ci, ir = im[-k] * cr;
    accumRe += rr - ii;
    accumIm += ri + ir;
  }
  return CMPLXF(accumRe, accumIm);
}

/* Eight outputs, each summed as in ccf_one().  re[0] and im[0] hold the newest
   sample of the first output. */
static void ccf_eight(const float *re, const float *im,
                      const complex float *coefs, int taps,
                      complex float *out) {
  float4 reLo = {0, 0, 0, 0}, reHi = {0, 0, 0, 0};
  float4 imLo = {0, 0, 0, 0}, imHi = {0, 0, 0, 0};

  for (int k = 0; k < taps; k++) {
    float r = crealf(coefs[k]), i = cimagf(coefs[k]);
    float4 cr = {r, r, r, r}, ci = {i, i, i, i};
    float4 xrLo = load4(re - k), xrHi = load4(re - k + 4);
    float4 xiLo = load4(im - k), xiHi = load4(im - k + 4);
    float4 rrLo = xrLo * cr, iiLo = xiLo * ci, rrHi = xrHi * cr,
           iiHi = xiHi * ci;
    float4 riLo = xrLo * ci, irLo = xiLo * cr, riHi = xrHi * ci,
           irHi = xiHi * cr;
    reLo += rrLo - iiLo;
    reHi += rrHi - iiHi;
    imLo += riLo + irLo;
    imHi += riHi + irHi;
  }

  for (int j = 0; j < 4; j++) {
    out[j] = CMPLXF(reLo[j], imLo[j]);
    out[j + 4] = CMPLXF(reHi[j], imHi[j]);
  }
}

/*---------------------------------------------------------------------------*\

  FUNCTIONS...: quisk_ccfFilter
  AUTHOR......: Jim Ahlstrom
  DATE CREATED: 4 June 2018

  Filter complex samples using complex coefficients. The inSamples and
outSamples may be the same array. The loop runs forward over coefficients but
backwards over samples. Therefore, the coefficients must be reversed unless they
are created by quisk_cfTune. Low pass filter coefficients are symmetrical, so
this does not usually matter.

\*---------------------------------------------------------------------------*/

void quisk_ccfFilter(complex float *inSamples, complex float *outSamples,
                     int count, struct quisk_cfFilter *filter) {
  const int history = filter->nTaps - 1;
  /* the history and one block of input, oldest first, re and im apart */
  float re[history + FILTER_BLOCK];
  float im[history + FILTER_BLOCK];

  while (count > 0) {
    const int n = count < FILTER_BLOCK ? count : FILTER_BLOCK;
    complex float *end = filter->cSamples + filter->nTaps;
    complex float *ptSample = filter->ptcSamp;
    int i;

    /* the oldest sample we still need follows the next write position */
    for (i = 0; i < history; i++) {
      if (++ptSample >= end) ptSample = filter->cSamples;
      re[i] = crealf(*ptSample);
      im[i] = cimagf(*ptSample);
    }

    /* read all the input first, as it may share memory with the output */
    for (i = 0; i < n; i++) {
      re[history + i] = crealf(inSamples[i]);
      im[history + i] = cimagf(inSamples[i]);
      *filter->ptcSamp = inSamples[i];
      if (++filter->ptcSamp >= end) filter->ptcSamp = filter->cSamples;
    }

    for (i = 0; i + 8 <= n; i += 8) {
      ccf_eight(&re[history + i], &im[history + i], filter->cpxCoefs,
                filter->nTaps, &outSamples[i]);
    }
    for (; i < n; i++) {
      outSamples[i] = ccf_one(&re[history + i], &im[history + i],
                              filter->cpxCoefs, filter->nTaps);
    }

    inSamples += n;
    outSamples += n;
    count -= n;
  }
}
