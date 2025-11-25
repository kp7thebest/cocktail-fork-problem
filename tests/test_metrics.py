"""Unit checks for the metrics, STFT settings, and the paper's reported numbers."""
import numpy as np
import pytest

from evaluate import (
    DNR_TARGET_LUFS,
    PAPER_ABSTRACT_SI_SDRI,
    PAPER_TABLE2_44K,
    MRX_WINDOWS_MS,
    oracle_psf,
    pes,
    si_sdr,
    stft_params,
)

rng = np.random.default_rng(0)


def test_si_sdr_perfect_estimate_is_huge():
    ref = rng.standard_normal(16000)
    assert si_sdr(ref, ref) > 100


def test_si_sdr_is_scale_invariant():
    ref = rng.standard_normal(16000)
    est = ref + 0.3 * rng.standard_normal(16000)
    assert si_sdr(5 * est, ref) == pytest.approx(si_sdr(est, ref), abs=1e-6)
    assert si_sdr(-0.01 * est, ref) == pytest.approx(si_sdr(-est, ref), abs=1e-6)


@pytest.mark.parametrize("snr_db", [-10, 0, 12.3])
def test_si_sdr_matches_known_snr(snr_db):
    ref = rng.standard_normal(16000)
    ref -= ref.mean()
    noise = rng.standard_normal(16000)
    noise -= noise.mean()
    noise -= noise @ ref / (ref @ ref) * ref  # orthogonal to ref
    noise *= np.linalg.norm(ref) / np.linalg.norm(noise) * 10 ** (-snr_db / 20)
    assert si_sdr(ref + noise, ref) == pytest.approx(snr_db, abs=1e-6)


def test_si_sdr_works_per_channel():
    ref = rng.standard_normal((2, 8000))
    est = np.stack([ref[0], ref[1] + rng.standard_normal(8000)])
    out = si_sdr(est, ref)
    assert out.shape == (2,) and out[0] > 100 and out[1] == pytest.approx(0, abs=0.5)


def test_pes():
    assert pes(np.zeros(1000)) == pytest.approx(-80)  # 10*log10(EPS)
    assert pes(np.full(100, 0.1)) == pytest.approx(0, abs=1e-6)  # energy = 1


@pytest.mark.parametrize(
    "sr, expected",
    [(44100, [(1024, 256), (2048, 512), (8192, 2048)]), (16000, [(512, 128), (1024, 256), (4096, 1024)])],
)
def test_mrx_stft_windows_round_to_power_of_two(sr, expected):
    assert [stft_params(ms, sr) for ms in MRX_WINDOWS_MS] == expected


def test_mrx_resolutions_share_hop_of_shortest_window():
    # MRX uses one hop for all resolutions, set by the 32 ms window (8 ms at 32 ms / 4).
    hops = {stft_params(ms, 44100, hop_ms=8)[1] for ms in MRX_WINDOWS_MS}
    assert hops == {stft_params(32, 44100)[1]}


def test_oracle_psf_separates_disjoint_tones():
    sr = 16000
    t = np.arange(2 * sr) / sr
    stems = [np.sin(2 * np.pi * 440 * t), 0.5 * np.sin(2 * np.pi * 3000 * t)]
    est = oracle_psf(sum(stems), stems, *stft_params(64, sr))
    for e, s in zip(est, stems):
        assert e.shape == s.shape
        assert si_sdr(e, s) > 30


def test_paper_mrx_is_best_on_every_source():
    for j in range(3):
        best = max(v[j] for k, v in PAPER_TABLE2_44K.items() if k != "Oracle PSF")
        assert PAPER_TABLE2_44K["MRX"][j] == best


def test_paper_table2_matches_abstract_si_sdri():
    mrx, mix = PAPER_TABLE2_44K["MRX"], PAPER_TABLE2_44K["No processing"]
    for m, n, quoted in zip(mrx, mix, PAPER_ABSTRACT_SI_SDRI):
        assert m - n == pytest.approx(quoted, abs=0.15)  # table rounds to 0.1 dB


def test_dnr_level_order_speech_fg_music_bg():
    order = sorted(DNR_TARGET_LUFS, key=DNR_TARGET_LUFS.get, reverse=True)
    assert order == ["speech", "sfx_fg", "music", "sfx_bg"]
