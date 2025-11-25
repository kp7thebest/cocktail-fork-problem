"""Checks that the Ableton test mix follows the DnR recipe, and scores MRX outputs if present.

MRX outputs are read from $MRX_ESTIMATES (default: out/custom_mix), as written by
merlresearch/cocktail-fork-separation's separate.py. Those tests skip if it is missing.
"""
import os
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import pytest

from evaluate import SOURCES, load, oracle_psf, overlap_table, score, stft_params

ROOT = Path(__file__).resolve().parents[1]
MIX_DIR = ROOT / "audio" / "custom_mix"
EST_DIR = Path(os.environ.get("MRX_ESTIMATES", ROOT / "out" / "custom_mix"))


@pytest.fixture(scope="module")
def data():
    mix, sr = load(MIX_DIR / "mixture.wav")
    stems = [load(MIX_DIR / "stems" / f"{n}.wav")[0] for n in SOURCES]
    return mix, stems, sr


@pytest.fixture(scope="module")
def oracle(data):
    mix, stems, sr = data
    return oracle_psf(mix, stems, *stft_params(64, sr))


@pytest.fixture(scope="module")
def mrx(data):
    if not all((EST_DIR / f"{n}.wav").exists() for n in SOURCES):
        pytest.skip(f"no MRX outputs in {EST_DIR}")
    mix = data[0]
    return [load(EST_DIR / f"{n}.wav")[0][..., : mix.shape[-1]] for n in SOURCES]


def test_mix_is_full_band_44k(data):
    mix, stems, sr = data
    assert sr == 44100  # MRX checkpoints expect 44.1 kHz
    assert all(s.shape == mix.shape for s in stems)


def test_stems_sum_to_mixture(data):
    mix, stems, _ = data
    assert np.abs(sum(stems) - mix).max() <= 4 / 32768  # 16-bit rounding of each stem


def test_speech_sits_at_dnr_level_and_on_top(data):
    _, stems, sr = data
    lufs = dict(zip(SOURCES, (pyln.Meter(sr).integrated_loudness(s.T) for s in stems)))
    assert lufs["speech"] == pytest.approx(-17.0, abs=2.0)  # DnR target +-2 LU
    assert lufs["speech"] > lufs["music"] and lufs["speech"] > lufs["sfx"]


def test_no_processing_baseline_ranks_like_paper(data):
    # Paper: speech is the easiest "no processing" source, music/SFX far below it.
    mix, stems, _ = data
    r = score(mix, stems, [mix] * 3)
    assert r["speech"]["si_sdr"] > r["music"]["si_sdr"] and r["speech"]["si_sdr"] > r["sfx"]["si_sdr"]
    assert all(v["si_sdri"] == pytest.approx(0, abs=1e-6) for v in r.values())


def test_oracle_psf_upper_bound_beats_mixture(data, oracle):
    mix, stems, _ = data
    r = score(mix, stems, oracle)
    assert all(v["si_sdri"] > 5 for v in r.values()), r  # speech starts high, so has less headroom


def test_overlap_table_covers_every_second(data, oracle):
    mix, stems, sr = data
    table = overlap_table(mix, stems, oracle, sr)
    assert sum(n for n, _ in table.values()) == mix.shape[-1] // sr
    assert "{M,S,X}" in table  # DnR mixes are dominated by all-sources-active frames


def test_mrx_improves_every_source(data, mrx):
    mix, stems, _ = data
    r = score(mix, stems, mrx)
    assert all(v["si_sdri"] > 0 for v in r.values()), r


def test_mrx_below_oracle_and_speech_is_best(data, mrx, oracle):
    mix, stems, _ = data
    r, o = score(mix, stems, mrx), score(mix, stems, oracle)
    assert all(r[n]["si_sdr"] < o[n]["si_sdr"] for n in SOURCES)
    assert max(SOURCES, key=lambda n: r[n]["si_sdr"]) == "speech"  # as in paper Table 2
