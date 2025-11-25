"""Objective evaluation for three-stem (music / speech / SFX) separation.

Implements the metrics from Petermann et al., "The Cocktail Fork Problem" (ICASSP 2022):
SI-SDR / SI-SDRi (Table 2), the oracle phase-sensitive mask upper bound (Table 2), and the
1-second overlap-scenario breakdown with Predicted Energy at Silence (Table 4).

    python evaluate.py                                  # bounds for the custom mix
    python evaluate.py --estimates out/custom_mix       # also score MRX outputs
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import istft, stft

SOURCES = ("music", "speech", "sfx")
EPS = 1e-8

# Table 2 of the paper, SI-SDR [dB] at 44.1 kHz: (music, speech, sfx).
PAPER_TABLE2_44K = {
    "No processing": (-6.8, 1.0, -5.0),
    "Oracle PSF": (11.6, 17.8, 13.7),
    "Conv-TasNet": (0.3, 8.5, 2.0),
    "MaskTCN64": (1.7, 9.7, 3.8),
    "UMX64": (3.1, 11.7, 4.4),
    "XUMX32": (2.9, 11.2, 4.7),
    "XUMX64": (3.5, 11.7, 5.1),
    "XUMX128": (3.7, 11.6, 5.1),
    "XUMX256": (2.9, 10.5, 4.4),
    "XUMX64,multi-dec": (3.5, 11.8, 5.0),
    "MRU single-stack": (3.5, 11.8, 4.4),
    "MRU multi-stack": (3.8, 12.0, 4.6),
    "MRX": (4.2, 12.3, 5.7),
}
# SI-SDR improvements quoted in the abstract: (music, speech, sfx).
PAPER_ABSTRACT_SI_SDRI = (11.0, 11.2, 10.8)
# Table 1: DnR target loudness per class [LUFS].
DNR_TARGET_LUFS = {"music": -24.0, "speech": -17.0, "sfx_fg": -21.0, "sfx_bg": -29.0}
MRX_WINDOWS_MS = (32, 64, 256)


def load(path):
    """Read audio as (channels, samples) float64."""
    x, sr = sf.read(path, always_2d=True)
    return x.T, sr


def si_sdr(est, ref):
    """Scale-invariant SDR [dB] (Le Roux et al., 2019), over the last axis."""
    est = est - est.mean(-1, keepdims=True)
    ref = ref - ref.mean(-1, keepdims=True)
    alpha = (est * ref).sum(-1, keepdims=True) / ((ref**2).sum(-1, keepdims=True) + EPS)
    target = alpha * ref
    return 10 * np.log10(((target**2).sum(-1) + EPS) / (((est - target) ** 2).sum(-1) + EPS))


def pes(est):
    """Predicted Energy at Silence [dB] (Schulze-Forster et al., 2019), over the last axis."""
    return 10 * np.log10((est**2).sum(-1) + EPS)


def stft_params(window_ms, sr, hop_ms=None):
    """Window length rounded to the nearest power of two; hop = 1/4 window (paper Sec. 5.1)."""
    n_fft = 2 ** int(np.round(np.log2(window_ms * sr / 1000)))
    hop = n_fft // 4 if hop_ms is None else 2 ** int(np.round(np.log2(hop_ms * sr / 1000)))
    return n_fft, hop


def oracle_psf(mix, stems, n_fft, hop):
    """Oracle truncated phase-sensitive mask (Erdogan et al., 2015) applied to the mixture."""
    kw = dict(nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    _, _, Y = stft(mix, **kw)
    out = []
    for s in stems:
        _, _, S = stft(s, **kw)
        mask = np.clip((np.abs(S) / (np.abs(Y) + EPS)) * np.cos(np.angle(S) - np.angle(Y)), 0, 1)
        _, x = istft(mask * Y, **kw)
        out.append(x[..., : mix.shape[-1]])
    return out


def score(mix, stems, estimates):
    """Per-source SI-SDR and SI-SDRi, averaged over channels."""
    return {
        name: {
            "si_sdr": float(si_sdr(e, s).mean()),
            "si_sdri": float((si_sdr(e, s) - si_sdr(mix, s)).mean()),
        }
        for name, s, e in zip(SOURCES, stems, estimates)
    }


def overlap_table(mix, stems, estimates, sr, seg_s=1.0, silence_db=-60.0):
    """Table 4: per 1 s segment, SI-SDRi if a source overlaps others, SI-SDR if it is alone,
    PES if it is silent. Returns {scenario: (n_segments, {source: mean value})}."""
    # ponytail: fixed -60 dBFS activity gate; the paper labels activity from mixing metadata.
    seg = int(seg_s * sr)
    n = mix.shape[-1] // seg
    cut = lambda x: x[..., : n * seg].reshape(*x.shape[:-1], n, seg)  # (ch, n, seg)
    Y, S, E = cut(mix), [cut(s) for s in stems], [cut(e) for e in estimates]
    active = np.array([10 * np.log10((s**2).mean((0, 2)) + EPS) > silence_db for s in S])
    table = {}
    for combo in itertools.product((True, False), repeat=3):
        idx = np.all(active.T == combo, axis=1)
        if not idx.any():
            continue
        vals = {}
        for j, name in enumerate(SOURCES):
            s, e, y = S[j][:, idx], E[j][:, idx], Y[:, idx]
            if not combo[j]:
                vals[name] = float(pes(e).mean())
            elif sum(combo) == 1:
                vals[name] = float(si_sdr(e, s).mean())
            else:
                vals[name] = float((si_sdr(e, s) - si_sdr(y, s)).mean())
        label = "{" + ",".join(c if a else "∅" for c, a in zip("MSX", combo)) + "}"
        table[label] = (int(idx.sum()), vals)
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mix", default="audio/custom_mix/mixture.wav")
    p.add_argument("--stems", default="audio/custom_mix/stems", help="dir with music/speech/sfx.wav")
    p.add_argument("--estimates", help="dir with separated music/speech/sfx.wav (e.g. MRX output)")
    a = p.parse_args()

    mix, sr = load(a.mix)
    stems = [load(Path(a.stems) / f"{n}.wav")[0] for n in SOURCES]
    rows = {
        "No processing": [mix] * 3,
        "Oracle PSF (64 ms)": oracle_psf(mix, stems, *stft_params(64, sr)),
    }
    if a.estimates:
        rows["MRX (ours)"] = [load(Path(a.estimates) / f"{n}.wav")[0][..., : mix.shape[-1]] for n in SOURCES]

    print(f"SI-SDR [dB] on {a.mix} ({sr} Hz)   [paper Table 2, 44.1 kHz, in brackets]")
    print(f"{'':20}" + "".join(f"{n:>18}" for n in SOURCES))
    paper = {"No processing": "No processing", "Oracle PSF (64 ms)": "Oracle PSF", "MRX (ours)": "MRX"}
    for label, est in rows.items():
        r = score(mix, stems, est)
        ref = PAPER_TABLE2_44K[paper[label]]
        print(f"{label:20}" + "".join(f"{r[n]['si_sdr']:>10.1f} [{v:5.1f}]" for n, v in zip(SOURCES, ref)))

    label = "MRX (ours)" if a.estimates else "Oracle PSF (64 ms)"
    print(f"\nOverlap scenarios, {label} (SI-SDRi; *alone: SI-SDR; ∅ source: PES)")
    for scen, (count, vals) in overlap_table(mix, stems, rows[label], sr).items():
        print(f"{scen:10} {count:4d} s" + "".join(f"{n:>8} {v:7.1f}" for n, v in vals.items()))


if __name__ == "__main__":
    main()
