"""Shared helpers for the CPSD revision analyses (functions taken verbatim from tsdata_to_cpsd.py)."""

import ast, os, numpy
from scipy.signal import welch, csd, windows

_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tsdata_to_cpsd.py')).read()
_ns = {'numpy': numpy, 'welch': welch, 'csd': csd, 'windows': windows}
for _node in ast.parse(_src).body:  # avoid importing tsdata_to_cpsd (it loads data via sine_parameter_utils)
    if isinstance(_node, ast.FunctionDef) and _node.name == 'cpsd_welch_matlab':
        exec(compile(ast.Module([_node], []), 'tsdata_to_cpsd', 'exec'), _ns)
cpsd_welch_matlab = _ns['cpsd_welch_matlab']
DAYS_PER_SAMPLE = 7.19672131147541
H, NFFT = 129, 256


def lag_stat(rna, dna, window, min_coh=0.3):
    """Coherence-weighted mean lag (in samples), exactly as in plot_cpsd_lag.make_cpsd_dict."""
    n = len(rna)
    noverlap = round(window / 2)
    S = cpsd_welch_matlab(numpy.column_stack((rna, dna)), n=2, h=H, nfft=NFFT, window=window, noverlap=noverlap, fs=1.0)
    Sxy = S[0, 1, :]
    freqs = numpy.linspace(0, 0.5, H)
    fnz = freqs.copy()
    fnz[0] = numpy.nan
    lag = numpy.angle(Sxy) / (2 * numpy.pi * fnz)
    coh = numpy.abs(Sxy) ** 2 / (numpy.real(S[0, 0, :]) * numpy.real(S[1, 1, :]))
    m = (~numpy.isnan(lag)) & (coh > min_coh) & (freqs > 1.0 / n)
    return (numpy.real(numpy.sum(lag[m] * coh[m]) / numpy.sum(coh[m])) if m.any() else numpy.nan), coh


def batch_lag_stat(rna_batch, dna, window, min_coh=0.3):
    """Vectorized lag_stat for many rRNA series (rows) against one rDNA series."""
    n = rna_batch.shape[1]
    noverlap = round(window / 2)
    win = windows.hamming(window, sym=False)
    kw = dict(
        fs=1.0,
        window=win,
        nperseg=window,
        noverlap=noverlap,
        nfft=NFFT,
        return_onesided=True,
        scaling='density',
        axis=-1,
    )
    _, Pxy = csd(rna_batch, dna[None, :], **kw)
    _, Pxx = welch(rna_batch, **kw)
    _, Pyy = welch(dna, **kw)
    freqs = numpy.linspace(0, 0.5, H)
    fnz = freqs.copy()
    fnz[0] = numpy.nan
    lag = numpy.angle(Pxy) / (2 * numpy.pi * fnz)
    coh = numpy.abs(Pxy) ** 2 / (numpy.real(Pxx) * numpy.real(Pyy)[None, :])
    m = (~numpy.isnan(lag)) & (coh > min_coh) & (freqs > 1.0 / n)
    num = numpy.where(m, lag * coh, 0).sum(1)
    den = numpy.where(m, coh, 0).sum(1)
    return numpy.real(num / numpy.where(den > 0, den, numpy.nan))


def phase_surrogates(x, n_surr, rng):
    """Phase-randomized surrogates of x (same construction as tsdata_to_cpsd.lag_null_distribution)."""
    n = len(x)
    X = numpy.fft.fft(x)
    amp = numpy.abs(X)
    ph = numpy.tile(numpy.angle(X), (n_surr, 1))
    r = rng.uniform(0, 2 * numpy.pi, (n_surr, n // 2 - 1))
    ph[:, 1 : n // 2] = r
    ph[:, -(n // 2) + 1 :] = -r[:, ::-1]
    return numpy.fft.ifft(amp[None, :] * numpy.exp(1j * ph), axis=1).real
