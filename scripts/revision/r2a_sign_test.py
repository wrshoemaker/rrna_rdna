"""Sign convention of the CPSD lag: build rDNA as a smooth random signal and rRNA as the same signal
shifted so that rRNA LEADS by k samples; report the lag the pipeline returns."""

import numpy
from cpsd_common import lag_stat, batch_lag_stat

rng = numpy.random.default_rng(0)
n, extra = 123, 20
base = numpy.convolve(rng.normal(size=n + 2 * extra + 10), numpy.ones(5) / 5, 'same')
for k in [1, 2, 3]:
    dna = base[extra : extra + n]
    rna = base[extra + k : extra + k + n]  # rna(t) = dna(t + k): rRNA leads by k samples
    for w in [123, 64, 32]:
        lag, coh = lag_stat(rna + 0.05 * rng.normal(size=n), dna, w)
        lag_b = batch_lag_stat((rna + 0.05 * rng.normal(size=n))[None, :], dna, w)[0]
        print(
            'rRNA leads by %d sample(s): window %3d -> lag %+5.2f samples (batch version %+5.2f); median coherence %.2f'
            % (k, w, lag, lag_b, numpy.median(coh))
        )
