# utils/ewt_tools.py
# -*- coding: utf-8 -*-
"""
EWT tools (minimal, non-redundant):
- Provide EWT1D decomposition for 1D signals.
- Provide n_component estimation by significant peaks (Strategy A) OR fixed n_component.
- Provide valid-region mask utility.
- Provide a __main__ sanity test using (trend + 3 sinusoids).

Based on:
Gilles, J., 2013. Empirical Wavelet Transform. IEEE TSP 61(16).
Python port originally by Vinícius Rezende Carvalho (trimmed here).
"""

from __future__ import annotations

import numpy as np
from typing import Dict, Optional, List

# required by EWT_Boundaries_Detect if reg='gaussian'
from scipy.ndimage.filters import gaussian_filter


# ---------------------------------------------------------------------
# Utilities: mask + n_comp estimation (Strategy A) + decomposition wrapper
# ---------------------------------------------------------------------
def make_valid_mask(seq_len: int, region_ratio: float = 0.5) -> np.ndarray:
    """
    1D mask [seq_len], 1=valid, 0=invalid. Valid region centered.
    """
    assert 0 < region_ratio <= 1.0
    L = int(seq_len)
    valid_len = int(round(L * region_ratio))
    valid_len = max(1, min(L, valid_len))
    left = (L - valid_len) // 2
    right = left + valid_len
    mask = np.zeros((L,), dtype=np.int64)
    mask[left:right] = 1
    return mask


def estimate_n_comp_peak_principle(
    x_train: np.ndarray,
    max_comp: int = 6,
    min_prominence_ratio: float = 0.10,
    min_peak_distance_ratio: float = 0.02,
) -> int:
    """
    Estimate number of components n_comp using the 'significant peaks' principle.
    - x_train: 1D signal (recommend scaled).
    - n_comp includes the low-frequency component, so n_comp >= 2.
    """
    x = np.asarray(x_train, dtype=np.float64).flatten()
    x = x - np.mean(x)

    spec = np.abs(np.fft.rfft(x))
    if spec.size <= 3:
        return 2
    spec[0] = 0.0

    baseline = float(np.median(spec))
    span = float(np.max(spec) - baseline + 1e-8)
    min_prom = min_prominence_ratio * span
    min_dist = int(max(1, round(len(spec) * min_peak_distance_ratio)))

    # local maxima candidates
    candidates = np.where((spec[1:-1] > spec[:-2]) & (spec[1:-1] > spec[2:]))[0] + 1
    if candidates.size == 0:
        return 2

    # prominence filter
    prom = spec[candidates] - baseline
    candidates = candidates[prom >= min_prom]
    if candidates.size == 0:
        return 2

    # greedy non-maximum suppression by distance
    order = np.argsort(spec[candidates])[::-1]
    selected: List[int] = []
    for p in candidates[order]:
        if all(abs(int(p) - s) >= min_dist for s in selected):
            selected.append(int(p))
    n_peaks = len(selected)

    # components = 1 (low-freq) + details; at least one detail
    n_comp = 1 + max(1, n_peaks)
    n_comp = max(2, min(int(max_comp), int(n_comp)))
    return int(n_comp)


def ewt_decompose_window(
    x_win: np.ndarray,
    n_comp: int,
    ewt_kwargs: Optional[Dict] = None
) -> np.ndarray:
    """
    Decompose a window x_win:[L] to components [L, n_comp].
    IMPORTANT: Set completion=1 in ewt_kwargs to guarantee exactly n_comp components.
    """
    if ewt_kwargs is None:
        ewt_kwargs = {}
    x_win = np.asarray(x_win, dtype=np.float64).flatten()
    ewt, _, _ = EWT1D(x_win, N=int(n_comp), **ewt_kwargs)
    if ewt.ndim != 2 or ewt.shape[1] != int(n_comp):
        raise ValueError(
            f"EWT output shape {ewt.shape} != (L, n_comp) with n_comp={n_comp}. "
            f"Set completion=1 in ewt_kwargs to force exact component count."
        )
    return ewt.astype(np.float32)


# ---------------------------------------------------------------------
# Minimal EWT implementation (only what EWT1D needs)
# ---------------------------------------------------------------------
def EWT1D(
    f,
    N=5,
    log=0,
    detect="locmax",
    completion=0,
    reg='average',
    lengthFilter=10,
    sigmaFilter=5
):
    """
    Perform the Empirical Wavelet Transform of f over N scales (components).
    Outputs:
      ewt: [L, N] components (low-freq + wavelets), if completion=1 can enforce N
      mfb: filter bank in Fourier domain
      boundaries: boundaries (0..pi) length N-1 (ideally)
    """
    f = np.asarray(f).flatten()

    # signal spectrum (one-sided magnitude)
    ff = np.fft.fft(f)
    ff = abs(ff[0:int(np.ceil(ff.size / 2))])

    # extract boundaries of Fourier segments (indices -> radians)
    boundaries = EWT_Boundaries_Detect(ff, log, detect, N, reg, lengthFilter, sigmaFilter)
    boundaries = boundaries * np.pi / round(ff.size)

    if completion == 1 and len(boundaries) < N - 1:
        boundaries = EWT_Boundaries_Completion(boundaries, N - 1)

    # extend by mirroring to deal with boundaries
    ltemp = int(np.ceil(f.size / 2))
    fMirr = np.append(np.flip(f[0:ltemp - 1], axis=0), f)
    fMirr = np.append(fMirr, np.flip(f[-ltemp - 1:-1], axis=0))
    ffMirr = np.fft.fft(fMirr)

    # build filter bank
    mfb = EWT_Meyer_FilterBank(boundaries, ffMirr.size)

    # filter to extract each subband
    ewt = np.zeros(mfb.shape)
    for k in range(mfb.shape[1]):
        ewt[:, k] = np.real(np.fft.ifft(np.conjugate(mfb[:, k]) * ffMirr))

    # crop back to original length
    ewt = ewt[ltemp - 1:-ltemp, :]
    return ewt, mfb, boundaries


def EWT_Boundaries_Detect(ff, log, detect, N, reg, lengthFilter, sigmaFilter):
    """
    Segment spectrum into supports using:
      - locmax: midpoints between consecutive local maxima (default)
      - locmaxmin / locmaxminf also supported (kept for completeness)
    Returns boundaries in terms of indices (then +1 in caller).
    """
    ff = np.asarray(ff).flatten()

    if log == 1:
        ff = np.log(ff + 1e-12)

    # Regularization
    if reg == 'average':
        regFilter = np.ones(lengthFilter) / max(1, lengthFilter)
        presig = np.convolve(ff, regFilter, mode='same')
    elif reg == 'gaussian':
        regFilter = np.zeros(lengthFilter)
        regFilter[regFilter.size // 2] = 1
        presig = np.convolve(ff, gaussian_filter(regFilter, sigmaFilter), mode='same')
    else:
        presig = ff

    # Boundaries detection
    if detect == "locmax":
        boundaries = LocalMax(presig, N)
    elif detect == "locmaxmin":
        boundaries = LocalMaxMin(presig, N)
    elif detect == "locmaxminf":
        boundaries = LocalMaxMin(presig, N, fm=ff)
    else:
        # fallback
        boundaries = LocalMax(presig, N)

    return boundaries + 1


def LocalMax(ff, N):
    """
    Take midpoints between the (N-1) largest local maxima (in index domain).
    Returns a vector of boundaries (indices), length N-1 (or fewer).
    """
    ff = np.asarray(ff).flatten()
    N = int(N) - 1
    if N <= 0:
        return np.array([], dtype=np.float64)

    locmax = np.zeros(ff.size)
    for i in range(1, ff.size - 1):
        if ff[i - 1] < ff[i] and ff[i] > ff[i + 1]:
            locmax[i] = ff[i]

    N = min(N, locmax.size)
    maxidxs = np.sort(locmax.argsort()[::-1][:N])  # indices of top local maxima

    bound = np.zeros(N)
    for i in range(N):
        a = 0 if i == 0 else maxidxs[i - 1]
        bound[i] = (a + maxidxs[i]) / 2.0
    return bound


def LocalMaxMin(f, N, fm=0):
    """
    Detect lowest minima between consecutive selected maxima.
    Kept for completeness (not required if you only use detect='locmax').
    """
    f = np.asarray(f).flatten()
    locmax = np.zeros(f.size)
    f2 = f if isinstance(fm, int) else np.asarray(fm).flatten()
    locmin = max(f2) * np.ones(f2.size)

    for i in range(1, f.size - 1):
        if (f[i - 1] < f[i]) and (f[i] > f[i + 1]):
            locmax[i] = f[i]
        if (f2[i - 1] > f2[i]) and (f2[i] < f2[i + 1]):
            locmin[i] = f2[i]

    if N != -1:
        N = int(N) - 1
        Imax = np.sort(locmax.argsort()[::-1][:N])
        bound = np.zeros(N)
        for i in range(N):
            a = 1 if i == 0 else Imax[i - 1]
            seg = locmin[a:Imax[i]]
            ind = np.argsort(seg)
            seg_sorted = np.sort(seg)
            tmpp = seg_sorted[0]
            n = 0
            if n < len(seg_sorted):
                n = 1
                while (n < len(seg_sorted)) and (tmpp == seg_sorted[n]):
                    n += 1
            bound[i] = a + ind[n // 2] - 1
        return bound
    else:
        return np.array([], dtype=np.float64)


def EWT_Boundaries_Completion(boundaries, NT):
    """
    Complete boundaries to reach NT boundaries by equally splitting last band.
    """
    boundaries = np.asarray(boundaries, dtype=np.float64).flatten()
    if boundaries.size == 0:
        # fallback: uniform split
        return np.linspace(np.pi / (NT + 1), np.pi * NT / (NT + 1), NT)

    Nd = int(NT) - len(boundaries)
    if Nd <= 0:
        return boundaries

    deltaw = (np.pi - boundaries[-1]) / (Nd + 1)
    for _ in range(Nd):
        boundaries = np.append(boundaries, boundaries[-1] + deltaw)
    return boundaries


def EWT_Meyer_FilterBank(boundaries, Nsig):
    """
    Generate Meyer filter bank in Fourier domain given boundaries (0..pi).
    Returns mfb: [Nsig, len(boundaries)+1]
    """
    boundaries = np.asarray(boundaries, dtype=np.float64).flatten()
    Npic = len(boundaries)

    # compute gamma
    gamma = 1.0
    for k in range(Npic - 1):
        r = (boundaries[k + 1] - boundaries[k]) / (boundaries[k + 1] + boundaries[k] + 1e-12)
        gamma = min(gamma, r)
    r = (np.pi - boundaries[Npic - 1]) / (np.pi + boundaries[Npic - 1] + 1e-12) if Npic > 0 else 1.0
    gamma = min(gamma, r)
    gamma = (1 - 1 / Nsig) * gamma

    mfb = np.zeros((Nsig, Npic + 1), dtype=np.float64)

    # scaling function
    Mi = int(np.floor(Nsig / 2))
    w = np.fft.fftshift(np.linspace(0, 2 * np.pi - 2 * np.pi / Nsig, num=Nsig))
    w[0:Mi] = -2 * np.pi + w[0:Mi]
    aw = np.abs(w)

    yms = np.zeros(Nsig, dtype=np.float64)
    an = 1. / (2 * gamma * boundaries[0] + 1e-12) if Npic > 0 else 1.0
    pbn = (1. + gamma) * boundaries[0] if Npic > 0 else np.pi
    mbn = (1. - gamma) * boundaries[0] if Npic > 0 else 0.0

    for k in range(Nsig):
        if aw[k] <= mbn:
            yms[k] = 1
        elif (aw[k] >= mbn) and (aw[k] <= pbn):
            yms[k] = np.cos(np.pi * EWT_beta(an * (aw[k] - mbn)) / 2)

    yms = np.fft.ifftshift(yms)
    mfb[:, 0] = yms

    # wavelets
    for k in range(Npic - 1):
        mfb[:, k + 1] = EWT_Meyer_Wavelet(boundaries[k], boundaries[k + 1], gamma, Nsig)

    if Npic > 0:
        mfb[:, Npic] = EWT_Meyer_Wavelet(boundaries[Npic - 1], np.pi, gamma, Nsig)
    else:
        # no boundaries => only scaling
        pass

    return mfb


def EWT_beta(x):
    """
    Beta function used in Meyer construction.
    """
    if x < 0:
        return 0.0
    if x > 1:
        return 1.0
    return (x ** 4) * (35. - 84. * x + 70. * (x ** 2) - 20. * (x ** 3))


def EWT_Meyer_Wavelet(wn, wm, gamma, Nsig):
    """
    Generate Meyer wavelet in Fourier domain for band [wn, wm].
    """
    Mi = int(np.floor(Nsig / 2))
    w = np.fft.fftshift(np.linspace(0, 2 * np.pi - 2 * np.pi / Nsig, num=Nsig))
    w[0:Mi] = -2 * np.pi + w[0:Mi]
    aw = np.abs(w)

    ymw = np.zeros(Nsig, dtype=np.float64)
    an = 1. / (2 * gamma * wn + 1e-12)
    am = 1. / (2 * gamma * wm + 1e-12)

    pbn = (1. + gamma) * wn
    mbn = (1. - gamma) * wn
    pbm = (1. + gamma) * wm
    mbm = (1. - gamma) * wm

    for k in range(Nsig):
        if (aw[k] >= pbn) and (aw[k] <= mbm):
            ymw[k] = 1
        elif (aw[k] >= mbm) and (aw[k] <= pbm):
            ymw[k] = np.cos(np.pi * EWT_beta(am * (aw[k] - mbm)) / 2)
        elif (aw[k] >= mbn) and (aw[k] <= pbn):
            ymw[k] = np.sin(np.pi * EWT_beta(an * (aw[k] - mbn)) / 2)

    ymw = np.fft.ifftshift(ymw)
    return ymw


# ---------------------------------------------------------------------
# __main__ sanity test: trend + 3 sinusoids
# ---------------------------------------------------------------------
if __name__ == "__main__":
    np.random.seed(0)

    # synthetic series: slow trend + 3 sinusoids + small noise
    L = 512
    t = np.arange(L)

    trend = 0.002 * t  # slow monotone trend
    s1 = 1.0 * np.sin(2 * np.pi * t / 24)      # daily-like
    s2 = 0.7 * np.sin(2 * np.pi * t / 48 + 0.2)
    s3 = 0.9 * np.sin(2 * np.pi * t / 96 + 1.0)
    s4 = 0 * np.sin(2 * np.pi * t / 5 + 1.0)
    s5 = 0.8 * np.sin(2 * np.pi * t / 12 + 1.0)

    noise = 0.05 * np.random.randn(L)
    x = trend + s1 + s2 + s3 + s4 + s5 + noise

    # choose n_comp:
    fixed_n_comp = 5
    est_n_comp = estimate_n_comp_peak_principle(x, max_comp=8)
    print(f"[Sanity] fixed_n_comp={fixed_n_comp}, est_n_comp={est_n_comp}")

    # run EWT with fixed n_comp
    ewt_kwargs = {
        "log": 0,
        "detect": "locmax",
        "completion": 1,      # IMPORTANT: force exact component count
        "reg": "average",
        "lengthFilter": 10,
        "sigmaFilter": 5,
    }
    comps = ewt_decompose_window(x, n_comp=est_n_comp, ewt_kwargs=ewt_kwargs)  # [L, n_comp]
    recon = np.sum(comps, axis=1)

    # reconstruction error
    err = np.linalg.norm(recon - x) / (np.linalg.norm(x) + 1e-12)
    print(f"[Sanity] EWT components shape: {comps.shape}")
    print(f"[Sanity] Relative reconstruction error: {err:.6e}")

    # valid mask check
    mask = make_valid_mask(seq_len=L, region_ratio=0.5)
    print(f"[Sanity] valid ratio={mask.mean():.3f}, valid_len={mask.sum()}/{L}")

    # -----------------------------------------------------------------
    # Visualization: components + reconstruction + optional mask markers
    # -----------------------------------------------------------------
    import matplotlib.pyplot as plt

    # derive valid region boundaries for plotting
    valid_idx = np.where(mask == 1)[0]
    v_left = int(valid_idx[0]) if valid_idx.size > 0 else 0
    v_right = int(valid_idx[-1]) if valid_idx.size > 0 else L - 1

    n_comp = comps.shape[1]

    # Figure 1: Original vs Reconstruction + Error
    fig1 = plt.figure(figsize=(12, 6))

    ax1 = plt.subplot(2, 1, 1)
    ax1.plot(t, x, label="x (original)")
    ax1.plot(t, recon, label="recon = sum(comps)", linestyle="--")
    ax1.axvline(v_left, linestyle=":", label="valid region boundary")
    ax1.axvline(v_right, linestyle=":")
    ax1.set_title(f"Original vs Reconstruction (rel. error={err:.2e})")
    ax1.legend(loc="upper left")

    ax2 = plt.subplot(2, 1, 2)
    ax2.plot(t, recon - x, label="recon - x (residual)")
    ax2.axhline(0.0, linestyle="--")
    ax2.axvline(v_left, linestyle=":")
    ax2.axvline(v_right, linestyle=":")
    ax2.set_title("Reconstruction residual")
    ax2.legend(loc="upper left")

    plt.tight_layout()

    # Figure 2: Each component
    fig2 = plt.figure(figsize=(12, 2.2 * (n_comp + 1)))

    # top: original signal as reference
    ax0 = plt.subplot(n_comp + 1, 1, 1)
    ax0.plot(t, x, label="x (original)")
    ax0.axvline(v_left, linestyle=":")
    ax0.axvline(v_right, linestyle=":")
    ax0.set_title("Reference signal")
    ax0.legend(loc="upper left")

    # components
    for k in range(n_comp):
        axk = plt.subplot(n_comp + 1, 1, k + 2)
        axk.plot(t, comps[:, k], label=f"comp[{k}]")
        axk.axvline(v_left, linestyle=":")
        axk.axvline(v_right, linestyle=":")
        axk.legend(loc="upper left")
        if k == 0:
            axk.set_title("EWT components (each row is a component)")

    plt.tight_layout()
    plt.show()
