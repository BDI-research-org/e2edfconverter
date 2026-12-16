"""QA: resampling / filtering / sampling rates / padding (DSP-01, DSP-02, RATE-1..3, RATE-04, PAD).

Pinned converter: 8f2869f.  Synthetic known-answer signals only; the reader and
header are monkeypatched (same pattern as tests/test_end_to_end.py) but the fake
reader mirrors data.read_nervus_data semantics that matter here:
  * one shared 1-based [begsample, endsample] window, sized by the FIRST requested
    channel's cumulative segment lengths (data.py:387-396);
  * NotImplementedError when requested channels have different cumulative
    lengths (data.py:419-423), which makes cli._read_segment_waveform fall back
    to per-channel reads padded with zeros (cli.py:988-1005).
The public header (Fs / targetSamplingRate / matchingChannels) is produced by the
REAL header._build_public_header.

Outcome classes: plain tests pin correct or documented behaviour; strict xfails
are CONFIRMED defects asserting the CORRECT behaviour (they flip when fixed).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from nicolet_e2edf.nicolet import cli, edf_writer as ew
from nicolet_e2edf.nicolet import header as hdrmod
from nicolet_e2edf.nicolet.types import NervusHeader, SegmentInfo
from nicolet_e2edf.tests.qa.edf_oracle import decode

T0 = datetime(2021, 5, 5, 8, 30, 0)


# --------------------------------------------------------------------------- harness
def build_header(tmp_path, segs, labels, *, seg_gap_s=0.0):
    """segs: list of dict(rates=[..per channel..], counts=[..], duration=optional)."""
    h = NervusHeader(filename=tmp_path / "syn.e")
    t = T0
    for s in segs:
        rates, counts = s["rates"], s["counts"]
        dur = s.get("duration", counts[0] / rates[0])
        h.Segments.append(
            SegmentInfo(
                dateOLE=0.0,
                date=t,
                duration=float(dur),
                chName=list(labels),
                refName=["REF"] * len(labels),
                samplingRate=np.array(rates, dtype=float),
                scale=np.ones(len(labels)),
                sampleCount=np.array(counts, dtype=np.int64),
            )
        )
        t = t + timedelta(seconds=float(dur) + seg_gap_s)
    return h


def make_reader(data):
    def read(path, header, channels=None, begsample=None, endsample=None, **_):
        chans = list(channels) if channels is not None else sorted(data)

        def cum(c):
            return np.concatenate(([0], np.cumsum([int(s.sampleCount[c - 1]) for s in header.Segments])))

        cb = cum(chans[0])
        for c in chans[1:]:
            if not np.array_equal(cum(c), cb):
                raise NotImplementedError("Mixed sampling rates across requested channels")
        total = int(cb[-1])
        beg = 1 if begsample is None else int(begsample)
        end = total if endsample is None else int(endsample)
        end_ex = min(end, total)
        out = np.zeros((len(chans), end_ex - (beg - 1)), dtype=np.float32)
        for i, c in enumerate(chans):
            out[i] = data[c][beg - 1 : end_ex]
        return out

    return read


def convert(monkeypatch, tmp_path, segs, data, labels, **kw):
    """Run the real cli.convert_file on a synthetic header + per-channel data."""
    h = build_header(tmp_path, segs, labels, seg_gap_s=kw.pop("seg_gap_s", 0.0))
    monkeypatch.setattr(cli, "read_nervus_header", lambda p, **_: (hdrmod._build_public_header(h), h))
    monkeypatch.setattr(cli, "read_nervus_data", make_reader(data))
    src = tmp_path / "syn.e"
    src.write_bytes(b"\x00")
    out = tmp_path / "out.edf"
    cli.convert_file(src, tmp_path, [], output_path=out, **kw)
    return out


def tone(n, fs, f, amp=100.0, phase=0.0):
    return (amp * np.sin(2 * np.pi * f * np.arange(n) / fs + phase)).astype(np.float32)


def sig_by_label(doc, label):
    return next(s for s in doc.data_signals() if s.label == label)


def sig_rate(doc, sig):
    """Samples per second implied by the EDF header for one signal."""
    return sig.spr / float(doc.header["record_duration"])


# --------------------------------------------------------------------------- defaults
def test_default_cli_options_take_native_branch():
    """Reachability baseline: defaults are resample=None, split=False, no filters."""
    args = cli.build_parser().parse_args(["--in", "x", "--out", "y"])
    assert args.resample_to is None
    assert args.split_by_segment is False
    assert args.lowcut is None and args.highcut is None and args.notch is None
    assert args.vendor_style is False
    # The interactive wizard also defaults resample/filters/notch to blank (tui.py:275-293) and
    # never exposes split_by_segment (main() uses getattr(args,"split_by_segment",False)).


# --------------------------------------------------------------------------- DSP-01
def _ref_decimate(x, orig_fs, target_fs):
    """Reference 'type-appropriate' resampler for discrete channels: nearest sample."""
    n_out = int(round(len(x) / orig_fs * target_fs))
    idx = np.minimum(np.round(np.arange(n_out) * orig_fs / target_fs).astype(int), len(x) - 1)
    return x[idx]


def test_dsp01_impulse_position_and_tone_phase_ok():
    """NOT-DEFECT (continuous channels): 256->128 keeps impulse position and tone phase."""
    x = np.zeros((2000, 1), np.float32)
    x[1000, 0] = 100.0
    y = cli._resample_waveform(x, 256.0, 128.0)
    assert y.shape[0] == 1000 and int(np.argmax(y[:, 0])) == 500
    t = tone(4096, 256.0, 10.0, phase=0.7)[:, None]
    r = cli._resample_waveform(t, 256.0, 128.0)[:, 0]
    ideal = tone(2048, 128.0, 10.0, phase=0.7)
    assert np.max(np.abs(r[100:-100] - ideal[100:-100])) < 0.5  # interior, 100 uV tone


def test_dsp01_resample_edges_reflect_padding_error_bounded():
    """Pins edge behaviour: first/last samples of a tone deviate (reflect padding) but bounded."""
    t = tone(4096, 256.0, 10.0, phase=0.7)[:, None]
    r = cli._resample_waveform(t, 256.0, 128.0)[:, 0]
    ideal = tone(2048, 128.0, 10.0, phase=0.7)
    edge = np.max(np.abs(r[:8] - ideal[:8]))
    assert edge < 25.0  # observed: edge error is non-zero (not asserted == 0)


@pytest.mark.parametrize("src", [128, 200, 256, 500, 512, 1000, 1024, 2000, 2048])
def test_dsp01_ratio_error_common_integer_rates_negligible(src):
    """NOT-DEFECT: for real Nicolet integer rates -> 128/200/256/500/512 the
    limit_denominator(1000) ratio error stays < 3 samples over a 1 h recording."""
    for tgt in (128, 200, 256, 500, 512):
        n = src * 3600
        t = max(int(round(n / src * tgt)), 1)
        up, down = cli._resample_ratio(n, t)
        assert abs(up / down - t / n) * t < 3.0


def test_dsp01_ratio_error_fractional_source_rate_499_9():
    """CONDITIONAL (fractional source rate, resample active): 499.9 Hz -> 500 Hz.
    n/target ratio 1.00020004 collapses to 1/1 (limit_denominator(1000)), so the
    polyphase stage stretches by 2e-4: ~360 samples (0.72 s) over 1 h at the tail
    before _trim_or_pad.  Pinned numerically; fractional rates are otherwise refused
    (RATE-1) so this is reachable only for minority channels / segment-2 rates."""
    n = int(round(499.9 * 3600))
    t = int(round(n / 499.9 * 500))
    up, down = cli._resample_ratio(n, t)
    drift_samples = abs(up / down - t / n) * t
    assert (up, down) == (1, 1)
    assert 300 < drift_samples < 400


def _trigger_train(n, period=64, amp=5.0):
    x = np.zeros(n, np.float32)
    x[period // 2 :: period] = amp  # 1-sample pulses at odd positions (worst case for decimation)
    return x


def _trigger_ok(y, expected_count):
    """Discrete channel must contain only {0, 5} and the same number of pulses."""
    return set(np.unique(np.round(y, 3))) <= {0.0, 5.0} and int((y > 2.5).sum()) == expected_count


def test_dsp01_reference_decimator_satisfies_trigger_check_mutation_sanity():
    """Mutation sanity: the oracle check accepts a type-appropriate resampler."""
    x = _trigger_train(2048 * 4)
    y = _ref_decimate(x, 256.0, 128.0)
    assert _trigger_ok(y, int((x > 2.5).sum()))


@pytest.mark.xfail(strict=True, reason="DSP-01: discrete/trigger channels are polyphase-interpolated by --resample-to (values other than {0,5}, pulses smeared/lost)")
def test_dsp01_trigger_channel_survives_resample(monkeypatch, tmp_path):
    n = 256 * 32
    trig = _trigger_train(n)
    data = {1: tone(n, 256.0, 10.0), 2: trig}
    segs = [{"rates": [256.0, 256.0], "counts": [n, n]}]
    out = convert(monkeypatch, tmp_path, segs, data, ["C3", "Trigger"], resample_to=128.0)
    doc = decode(out)
    y = sig_by_label(doc, "Trigger").physical
    assert _trigger_ok(y, int((trig > 2.5).sum()))


def test_dsp01_trigger_mutation_passes_with_reference_resampler(monkeypatch, tmp_path):
    """Same scenario as above with cli._resample_waveform swapped for a nearest-sample
    reference: the assertion then holds, so the xfail above is a real defect, not a bad test."""
    n = 256 * 32
    trig = _trigger_train(n)
    data = {1: tone(n, 256.0, 10.0), 2: trig}
    segs = [{"rates": [256.0, 256.0], "counts": [n, n]}]

    def ref(w, o, t):
        return np.stack([_ref_decimate(w[:, i], o, t) for i in range(w.shape[1])], axis=1)

    monkeypatch.setattr(cli, "_resample_waveform", ref)
    out = convert(monkeypatch, tmp_path, segs, data, ["C3", "Trigger"], resample_to=128.0)
    y = sig_by_label(decode(out), "Trigger").physical
    assert _trigger_ok(y, int((trig > 2.5).sum()))


def test_dsp01_trigger_pulse_amplitude_and_ringing_quantified():
    """Quantifies the defect: 1-sample 5-unit pulse at an odd index, 256->128."""
    x = np.zeros((4096, 1), np.float32)
    x[2001, 0] = 5.0
    y = cli._resample_waveform(x, 256.0, 128.0)[:, 0]
    assert abs(float(y.max()) - 5.0) > 1.0           # amplitude not preserved (observed ~2.5)
    assert float(y.min()) < -0.1                     # negative ringing appears on a >=0 signal
    assert np.count_nonzero(np.abs(y) > 1e-3) >= 10  # support spread over many samples


def test_dsp01_missing_segment_zero_fill_is_silent(monkeypatch, tmp_path, caplog):
    """Pins behaviour: a channel with sampleCount 0 in a segment is zero-filled with no
    warning and no annotation (resample segment-aware branch, cli.py:1136-1138).
    A channel sitting at DC +100 uV steps to 0 for the whole missing segment."""
    n1, n2 = 256 * 4, 256 * 4
    data = {1: tone(n1 + n2, 256.0, 8.0), 2: np.concatenate([np.full(n1, 100.0, np.float32), np.zeros(0, np.float32)])}
    segs = [
        {"rates": [256.0, 256.0], "counts": [n1, n1]},
        {"rates": [128.0, 128.0], "counts": [n2 // 2, 0]},  # rates differ over time -> segment-aware
    ]
    data[1] = np.concatenate([tone(n1, 256.0, 8.0), tone(n2 // 2, 128.0, 8.0)])
    with caplog.at_level(logging.WARNING):
        out = convert(monkeypatch, tmp_path, segs, data, ["C3", "DC"], resample_to=128.0)
    doc = decode(out)
    dc = sig_by_label(doc, "DC").physical
    half = len(dc) // 2
    assert np.allclose(dc[: half - 20], 100.0, atol=0.5) or np.allclose(dc[10 : half - 10], 100.0, atol=1.0)
    assert np.allclose(dc[half + 5 :], 0.0, atol=0.05)           # zero filled
    assert not [r for r in caplog.records if "missing" in r.getMessage().lower() or "zero" in r.getMessage().lower()]
    assert doc.annotations == [] or all("missing" not in " ".join(a[2]).lower() for a in doc.annotations)


@pytest.mark.xfail(strict=True, reason="DSP-N2: segment-aware resample sizes output from header segment.duration, not sampleCount/rate, silently time-stretching the data")
def test_dspn2_duration_vs_sample_count_mismatch_stretches(monkeypatch, tmp_path):
    """Segment holds 1024 samples @256 Hz = 4.0 s of data, header duration says 4.4 s.
    Correct: 512 samples @128 with the 10 Hz tone intact (frequency preserved)."""
    n = 1024
    sig = tone(n, 256.0, 10.0)
    segs = [
        {"rates": [256.0], "counts": [n], "duration": 4.4},
        {"rates": [128.0], "counts": [256], "duration": 2.0},  # rate change -> segment-aware resample
    ]
    data = {1: np.concatenate([sig, tone(256, 128.0, 10.0)])}
    out = convert(monkeypatch, tmp_path, segs, data, ["C3"], resample_to=128.0)
    y = sig_by_label(decode(out), "C3").physical
    seg1 = y[:512]
    ref = tone(512, 128.0, 10.0)
    assert len(y) >= 768 and np.max(np.abs(seg1[40:-40] - ref[40:-40])) < 1.0


@pytest.mark.xfail(strict=True, reason="DSP-N3: _segment_target_samples puts all rounding residue into the LAST segment; interior segment boundaries drift (many-segment files)")
def test_dspn3_segment_boundary_drift_many_segments():
    """30 segments of 1001 samples @200 Hz -> 128 Hz target.  Each true length is 640.64
    samples; rounding 641 per segment then dumping the residue in the last segment makes
    boundary k sit 0.36*k samples late (k=29: ~10 samples)."""
    class H:  # minimal header duck-type
        pass

    h = H()
    h.Segments = [type("S", (), {"duration": 1001 / 200.0})() for _ in range(30)]
    per = cli._segment_target_samples(h, 128.0)
    ideal = [1001 / 200.0 * 128.0] * 30
    boundary_err = max(abs(sum(per[: k + 1]) - sum(ideal[: k + 1])) for k in range(30))
    assert boundary_err < 1.0
    # observed: boundary_err ~ 10 samples at k=28; last segment absorbs ~ +10 extra


def test_dspn3_reference_largest_remainder_allocation_passes():
    """Mutation sanity for DSP-N3: cumulative rounding keeps every boundary within 0.5 sample."""
    ideal = np.full(30, 1001 / 200.0 * 128.0)
    cum = np.rint(np.cumsum(ideal)).astype(int)
    per = np.diff(np.concatenate([[0], cum]))
    assert max(abs(np.cumsum(per) - np.cumsum(ideal))) <= 0.5 + 1e-9


@pytest.mark.xfail(strict=True, reason="DSP-N4: non-segment-aware mixed-rate resample forces every channel to the FIRST channel's target length, stretching a shorter channel instead of zero-padding")
def test_dspn4_short_channel_is_stretched_to_first_channel_length(monkeypatch, tmp_path):
    n0, n1 = 2560, 1000  # ch1 truncated: 7.8125 s of data at 128 Hz vs 10 s on ch0
    data = {1: tone(n0, 256.0, 10.0), 2: tone(n1, 128.0, 5.0)}
    segs = [{"rates": [256.0, 128.0], "counts": [n0, n1]}]
    out = convert(monkeypatch, tmp_path, segs, data, ["A", "B"], resample_to=64.0)
    y = sig_by_label(decode(out), "B").physical
    ref = tone(500, 64.0, 5.0)  # 1000 @128 -> 500 @64
    assert np.max(np.abs(y[20:480] - ref[20:480])) < 2.0


# --------------------------------------------------------------------------- DSP-02
def _gain(y, fs, f, skip):
    n = len(y)
    t = np.arange(n) / fs
    a = np.sum(y[skip : n - skip] * np.sin(2 * np.pi * f * t[skip : n - skip])) / np.sum(np.sin(2 * np.pi * f * t[skip : n - skip]) ** 2)
    b = np.sum(y[skip : n - skip] * np.cos(2 * np.pi * f * t[skip : n - skip])) / np.sum(np.cos(2 * np.pi * f * t[skip : n - skip]) ** 2)
    return float(np.hypot(a, b))


def test_dsp02_notch_50hz_attenuates_and_preserves_neighbours():
    fs = 256.0
    n = 256 * 20
    x50 = tone(n, fs, 50.0)[:, None]
    x10 = tone(n, fs, 10.0)[:, None]
    assert _gain(cli._notch_filter(x50, fs, 50.0)[:, 0] / 100.0, fs, 50.0, 512) < 0.01
    assert _gain(cli._notch_filter(x10, fs, 50.0)[:, 0] / 100.0, fs, 10.0, 512) > 0.99


def test_dsp02_bandpass_in_band_gain_and_zero_phase():
    fs = 256.0
    n = 256 * 30
    x = tone(n, fs, 10.0, phase=0.3)[:, None]
    y = cli._bandpass_filter(x, fs, 1.0, 40.0)[:, 0]
    assert abs(_gain(y / 100.0, fs, 10.0, 512) - 1.0) < 0.02
    assert np.max(np.abs(y[1000:-1000] - x[1000:-1000, 0])) < 3.0  # zero phase: no shift


@pytest.mark.xfail(strict=True, reason="DSP-02: low cutoff silently clamped to 0.001*Nyquist (0.5 Hz high-pass at 2000 Hz becomes ~1 Hz) with no warning")
def test_dsp02_highpass_cutoff_clamped_at_high_fs_changes_cutoff():
    fs = 2000.0
    n = int(fs * 40)
    x = tone(n, fs, 0.5)[:, None]
    y = cli._bandpass_filter(x, fs, 0.5, None)[:, 0]
    # filtfilt => |H|^2: gain at the requested -3 dB corner should be ~0.5 (4th-order Butterworth)
    assert abs(_gain(y / 100.0, fs, 0.5, 20000) - 0.5) < 0.1  # observed ~0.004 (corner moved to ~1 Hz)


def test_dsp02_highpass_clamp_mutation_reference_sos_passes():
    """Mutation sanity: an SOS design at the requested cutoff hits gain 0.5 at 0.5 Hz."""
    from scipy.signal import butter, sosfiltfilt

    fs = 2000.0
    n = int(fs * 40)
    x = tone(n, fs, 0.5)
    sos = butter(4, 0.5, btype="high", fs=fs, output="sos")
    y = sosfiltfilt(sos, x)
    assert abs(_gain(y / 100.0, fs, 0.5, 20000) - 0.5) < 0.1


@pytest.mark.xfail(strict=True, reason="DSP-02: highcut above Nyquist is silently clamped to 0.999*Nyquist; no error or warning reports the transform actually applied")
def test_dsp02_highcut_above_nyquist_is_reported(caplog):
    x = tone(2048, 128.0, 10.0)[:, None]
    with caplog.at_level(logging.WARNING):
        try:
            cli._bandpass_filter(x, 128.0, None, 200.0)
        except ValueError:
            return
    assert caplog.records


@pytest.mark.xfail(strict=True, reason="DSP-02: lowcut=0.0 (meaning no high-pass) is not None, so it silently applies a 0.001*Nyquist high-pass")
def test_dsp02_lowcut_zero_is_not_a_highpass():
    fs = 256.0
    n = 256 * 60
    x = (tone(n, fs, 0.05) + 50.0).astype(np.float32)[:, None]  # slow drift + DC offset
    y = cli._bandpass_filter(x, fs, 0.0, None)[:, 0]
    assert abs(float(np.mean(y[2000:-2000])) - 50.0) < 1.0  # observed: DC removed


@pytest.mark.xfail(strict=True, reason="DSP-02: notch at/above Nyquist silently skipped (no log, no error); output claims nothing")
def test_dsp02_notch_above_nyquist_is_reported(caplog):
    x = tone(4096, 100.0, 10.0)[:, None]
    with caplog.at_level(logging.WARNING):
        try:
            y = cli._notch_filter(x, 100.0, 60.0)
        except ValueError:
            return
    assert caplog.records


def test_dsp02_notch_above_nyquist_is_identity_pinned():
    x = tone(4096, 100.0, 10.0)[:, None]
    assert cli._notch_filter(x, 100.0, 60.0) is x


def test_dsp02_filtfilt_short_input_raises():
    """Pins ops behaviour: <= 27 samples (4th-order band) raises from scipy; in split mode a
    tiny segment aborts the whole conversion after earlier segment files were written."""
    with pytest.raises(ValueError):
        cli._bandpass_filter(np.ones((20, 1), np.float32), 256.0, 1.0, 40.0)


@pytest.mark.xfail(strict=True, reason="DSP-02: filters are applied to every channel including discrete trigger channels (pulses acquire ringing / negative lobes)")
def test_dsp02_filter_applied_to_trigger_channel(monkeypatch, tmp_path):
    n = 256 * 20
    trig = np.zeros(n, np.float32)
    trig[1000:1010] = 5.0
    data = {1: tone(n, 256.0, 10.0), 2: trig}
    segs = [{"rates": [256.0, 256.0], "counts": [n, n]}]
    out = convert(monkeypatch, tmp_path, segs, data, ["C3", "Trigger"], lowcut=1.0, highcut=40.0)
    y = sig_by_label(decode(out), "Trigger").physical
    assert set(np.unique(np.round(y, 2))) <= {0.0, 5.0}


@pytest.mark.xfail(strict=True, reason="DSP-02: when segments are joined, filtfilt runs across the join, so a step at a segment gap leaks into the neighbouring segment (gaps are not respected)")
def test_dsp02_filtfilt_mixes_across_segment_gap(monkeypatch, tmp_path):
    n = 256 * 20
    seg1 = np.zeros(n, np.float32)
    seg2 = np.full(n, 100.0, np.float32)
    data = {1: np.concatenate([seg1, seg2])}
    segs = [{"rates": [256.0], "counts": [n]}, {"rates": [256.0], "counts": [n]}]
    out = convert(monkeypatch, tmp_path, segs, data, ["C3"], lowcut=None, highcut=30.0, seg_gap_s=3600.0)
    y = sig_by_label(decode(out), "C3").physical
    # correct: segment 1 (all zero) stays ~0 even 0.2 s before the join; observed: leakage
    assert np.max(np.abs(y[n - 60 : n - 5])) < 0.5


def test_dsp02_filtfilt_mixes_gap_mutation_per_segment_filter_passes():
    """Mutation sanity: filtering each segment separately keeps segment 1 clean."""
    n = 256 * 20
    seg1 = np.zeros((n, 1), np.float32)
    y = cli._bandpass_filter(seg1, 256.0, None, 30.0)[:, 0]
    assert np.max(np.abs(y)) < 1e-6


def test_dsp02_branch_order_differs_filter_vs_resample(monkeypatch, tmp_path):
    """CONFIRMED metadata/behaviour split: uniform branch filters at source rate THEN resamples
    (cli.py:1781-1797); mixed-over-time/resample and split branches resample THEN filter
    (cli.py:1704-1718, 1646-1654).  Same file+options, different output.  Quantified here with a
    28 Hz tone and highcut=30 (source 512 -> 128 Hz): gain differs by branch."""
    n = 512 * 20
    x = tone(n, 512.0, 28.0)
    # branch A: uniform (single rate, no variation)
    (tmp_path / "a").mkdir()
    outA = convert(monkeypatch, tmp_path / "a", [{"rates": [512.0], "counts": [n]}],
                   {1: x}, ["C3"], resample_to=128.0, highcut=30.0)
    ya = sig_by_label(decode(outA), "C3").physical
    # branch B: split path (one segment but len(segments)>1 required) -> use 2 segments, check seg1 file
    (tmp_path / "b").mkdir()
    h2 = n // 2
    segs = [{"rates": [512.0], "counts": [h2]}, {"rates": [512.0], "counts": [h2]}]
    outB = convert(monkeypatch, tmp_path / "b", segs, {1: x}, ["C3"], resample_to=128.0, highcut=30.0, split_by_segment=True)
    yb = sig_by_label(decode(tmp_path / "b" / "out_seg1.edf"), "C3").physical
    ga = _gain(ya[: len(yb)] / 100.0, 128.0, 28.0, 64)
    gb = _gain(yb / 100.0, 128.0, 28.0, 64)
    print("BRANCH-GAINS", ga, gb)
    assert abs(ga - gb) > 0.005  # transforms differ (observed ~0.03-0.1); no output metadata says which ran


@pytest.mark.xfail(strict=True, reason="DSP-02: applied filters/resampling are not reported anywhere (EDF prefiltering field empty, JSON sidecar has no filter info)")
def test_dsp02_applied_transforms_reported_in_edf_prefilter(monkeypatch, tmp_path):
    n = 256 * 20
    out = convert(monkeypatch, tmp_path, [{"rates": [256.0], "counts": [n]}], {1: tone(n, 256.0, 10.0)}, ["C3"],
                  lowcut=1.0, highcut=40.0, notch=50.0)
    raw = out.read_bytes()
    ns = int(raw[252:256])
    off = 256 + ns * (16 + 80 + 8 + 8 + 8 + 8 + 8)
    prefilter = raw[off : off + 80].decode("ascii").strip()
    assert prefilter != ""


# --------------------------------------------------------------------------- RATE-1
def _edf_timebase_ok(doc, true_rate, n_src):
    """Correct behaviour: declared samples/second equals the true rate (within 1e-7 rel)
    and all source samples are stored (no truncation/padding beyond record rounding)."""
    s = doc.data_signals()[0]
    return abs(sig_rate(doc, s) - true_rate) / true_rate < 1e-7 and len(s.digital) >= n_src


def _write_scalar(path, rate, n, writer=None):
    x = tone(n, rate, 5.0)[:, None]
    (writer or ew.write_edf)(path, x, rate, ["C3"])
    return decode(path)


@pytest.mark.parametrize("rate", [128.5, 127.5, 256.0001])
@pytest.mark.xfail(strict=True, reason="RATE-1: write_edf accepts fractional Hz and mis-declares round(f) samples/s in 1 s records (dead guard _require_integer_sampling_rate never called); test_data_sanity.py:49 documents the same")
def test_rate1_fractional_rate_rejected_or_timebase_exact(tmp_path, rate):
    n = int(round(rate * 100))
    try:
        doc = _write_scalar(tmp_path / "f.edf", rate, n)
    except ValueError:
        return
    assert _edf_timebase_ok(doc, rate, n)


def test_rate1_mutation_guarded_writer_passes(tmp_path):
    """Mutation sanity: calling the existing-but-unused validator first makes the check pass."""
    def guarded(path, x, rate, names, **kw):
        ew._require_integer_sampling_rate(rate)
        return ew.write_edf(path, x, rate, names, **kw)

    for rate in (128.5, 127.5, 256.0001):
        with pytest.raises(ValueError):
            _write_scalar(tmp_path / "g.edf", rate, int(rate * 100), writer=guarded)
    doc = _write_scalar(tmp_path / "ok.edf", 128.0, 12800, writer=guarded)
    assert _edf_timebase_ok(doc, 128.0, 12800)


@pytest.mark.parametrize(
    "rate,expected_spr,drift_s_per_h",
    [(128.5, 128, 3600 * (128.5 / 128 - 1)), (127.5, 128, 3600 * (127.5 / 128 - 1)), (256.0001, 256, 3600 * (256.0001 / 256 - 1))],
)
def test_rate1_measure_declared_vs_true_rate_and_drift(tmp_path, rate, expected_spr, drift_s_per_h):
    """Quantifies RATE-1 (current behaviour pinned): declared rate is round(f), record duration 1 s.
    128.5: EDF says 128 Hz -> sample k is placed at k/128 instead of k/128.5: stretched by +0.39 %,
           +14.06 s after 1 h, +337 s after 24 h; the last 0.5 samples/s are dropped (n_records is
           computed from the unrounded rate but data is consumed 128/record).
    127.5: spr 128 (banker's rounding): compressed by 0.39 %, -14.06 s/h, tail zero padded.
    256.0001: 3.9e-7 relative: +1.4 ms/h, +34 ms/24 h (below any practical threshold)."""
    n = int(round(rate * 100))
    doc = _write_scalar(tmp_path / "m.edf", rate, n)
    s = doc.data_signals()[0]
    assert s.spr == expected_spr and float(doc.header["record_duration"]) == 1.0
    declared = sig_rate(doc, s)
    assert abs(3600 * (rate / declared - 1) - drift_s_per_h) < 1e-6  # drift accumulated vs true clock (sign: stretch)
    if rate == 128.5:
        stored = len(s.digital)
        assert stored == 100 * 128 and n - stored == 50          # 50 source samples (0.39 s) lost per 100 s
        assert abs(drift_s_per_h) > 14.0 and abs(drift_s_per_h * 24) > 337.0


@pytest.mark.xfail(strict=True, reason="RATE-1/RATE-04: a fractional-rate MINORITY channel bypasses the Fs guard (guard sees only the modal first-segment rate) and is written as round(f) Hz, losing samples and distorting time")
def test_rate1_minority_fractional_channel_via_cli(monkeypatch, tmp_path):
    n_a, n_b = 256 * 100, int(128.5 * 100)  # ten channels at 256 Hz, one at 128.5 Hz
    labels = [f"E{i}" for i in range(4)] + ["SLOW"]
    data = {i + 1: tone(n_a, 256.0, 7.0) for i in range(4)}
    data[5] = tone(n_b, 128.5, 5.0)
    segs = [{"rates": [256.0] * 4 + [128.5], "counts": [n_a] * 4 + [n_b]}]
    try:
        out = convert(monkeypatch, tmp_path, segs, data, labels)
    except RuntimeError:
        return
    doc = decode(out)
    s = sig_by_label(doc, "SLOW")
    assert abs(sig_rate(doc, s) - 128.5) < 1e-3 and len(s.digital) >= n_b


# --------------------------------------------------------------------------- RATE-2
def _two_segment_case(rate1, rate2, secs=10):
    n1, n2 = int(rate1 * secs), int(rate2 * secs)
    data = {1: np.concatenate([tone(n1, rate1, 5.0), tone(n2, rate2, 5.0)]),
            2: np.concatenate([tone(n1, rate1, 3.0), tone(n2, rate2, 3.0)])}
    segs = [{"rates": [rate1, rate1], "counts": [n1, n1]}, {"rates": [rate2, rate2], "counts": [n2, n2]}]
    return segs, data, n1, n2


@pytest.mark.xfail(strict=True, reason="RATE-2: rates change 256->128 between segments, default options write all samples at the FIRST segment rate (segment 2 time-compressed 2x); no error, no warning")
def test_rate2_default_path_relabels_second_segment_rate(monkeypatch, tmp_path, caplog):
    segs, data, n1, n2 = _two_segment_case(256.0, 128.0)
    with caplog.at_level(logging.WARNING):
        try:
            out = convert(monkeypatch, tmp_path, segs, data, ["A", "B"])
        except RuntimeError:
            return
    doc = decode(out)
    true_duration = n1 / 256.0 + n2 / 128.0  # 20 s
    declared_duration = len(doc.data_signals()[0].digital) / sig_rate(doc, doc.data_signals()[0])
    assert abs(declared_duration - true_duration) < 1.0 or caplog.records
    # observed: 15 s duration (n1+n2 = 3840 samples @256), no warning


def test_rate2_default_path_observed_numbers(monkeypatch, tmp_path):
    """Pins the observed (wrong) numbers so the lead can cite them."""
    segs, data, n1, n2 = _two_segment_case(256.0, 128.0)
    out = convert(monkeypatch, tmp_path, segs, data, ["A", "B"])
    doc = decode(out)
    s = doc.data_signals()[0]
    assert s.spr == 256 and len(s.digital) // 256 == 15  # 15 s declared vs 20 s true


def test_rate2_split_path_writes_each_segment_at_own_rate(monkeypatch, tmp_path):
    segs, data, n1, n2 = _two_segment_case(256.0, 128.0)
    convert(monkeypatch, tmp_path, segs, data, ["A", "B"], split_by_segment=True)
    d1, d2 = decode(tmp_path / "out_seg1.edf"), decode(tmp_path / "out_seg2.edf")
    assert d1.data_signals()[0].spr == 256 and d2.data_signals()[0].spr == 128
    assert len(d1.data_signals()[0].digital) == n1 and len(d2.data_signals()[0].digital) == n2


def test_rate2_resample_branch_preserves_piecewise_time(monkeypatch, tmp_path):
    """NOT-DEFECT: with --resample-to the mixed-over-time branch resamples per segment; the 5 Hz
    tone keeps its frequency across the 256->128 change when brought to 128 Hz."""
    segs, data, n1, n2 = _two_segment_case(256.0, 128.0)
    out = convert(monkeypatch, tmp_path, segs, data, ["A", "B"], resample_to=128.0)
    y = sig_by_label(decode(out), "A").physical
    assert len(y) == 20 * 128
    ref = np.concatenate([tone(10 * 128, 128.0, 5.0), tone(10 * 128, 128.0, 5.0)])
    assert np.max(np.abs(y[40 : 10 * 128 - 40] - ref[40 : 10 * 128 - 40])) < 1.0
    assert np.max(np.abs(y[10 * 128 + 40 : -40] - ref[10 * 128 + 40 : -40])) < 1.0


@pytest.mark.xfail(strict=True, reason="RATE-2: native multi-rate path (some channels differ AND a minority channel changes rate over time) reads the whole channel at its first-segment rate and relabels segment 2")
def test_rate2_minority_channel_changes_rate_native(monkeypatch, tmp_path):
    n1, n2 = 512 * 10, 512 * 10
    labels = ["FAST", "SLOW"]
    data = {1: tone(n1 + n2, 512.0, 20.0), 2: np.concatenate([tone(128 * 10, 128.0, 5.0), tone(256 * 10, 256.0, 5.0)])}
    segs = [{"rates": [512.0, 128.0], "counts": [n1, 128 * 10], "duration": 10.0},
            {"rates": [512.0, 256.0], "counts": [n2, 256 * 10], "duration": 10.0}]
    try:
        out = convert(monkeypatch, tmp_path, segs, data, labels)
    except RuntimeError:
        return
    doc = decode(out)
    s = sig_by_label(doc, "SLOW")
    assert len(s.digital) / sig_rate(doc, s) == pytest.approx(20.0, abs=1.0)  # observed 30 s @128


# --------------------------------------------------------------------------- RATE-3
@pytest.mark.xfail(strict=True, reason="RATE-3: split path declares channel 0's rate for every channel and zero-pads the rest to the longest channel (128/512 Hz channels -> 512 Hz data stored as 128 Hz, 4x duration)")
def test_rate3_split_simultaneous_128_512(monkeypatch, tmp_path):
    n0, n1 = 128 * 10, 512 * 10
    data = {1: tone(n0, 128.0, 5.0), 2: tone(n1, 512.0, 5.0)}
    segs = [{"rates": [128.0, 512.0], "counts": [n0, n1]}, {"rates": [128.0, 512.0], "counts": [n0, n1]}]
    data = {1: np.concatenate([data[1], data[1]]), 2: np.concatenate([data[2], data[2]])}
    convert(monkeypatch, tmp_path, segs, data, ["LOW", "HIGH"], split_by_segment=True)
    doc = decode(tmp_path / "out_seg1.edf")
    for lab, true_rate in (("LOW", 128.0), ("HIGH", 512.0)):
        s = sig_by_label(doc, lab)
        assert abs(sig_rate(doc, s) - true_rate) < 1e-3 or len(s.digital) / sig_rate(doc, s) == pytest.approx(10.0, abs=0.01)
    # observed: both at 128 Hz, 40 s; LOW = 10 s of tone then 30 s of zeros; HIGH slowed 4x


def test_rate3_split_observed_numbers(monkeypatch, tmp_path):
    n0, n1 = 128 * 10, 512 * 10
    data = {1: np.tile(tone(n0, 128.0, 5.0), 2), 2: np.tile(tone(n1, 512.0, 5.0), 2)}
    segs = [{"rates": [128.0, 512.0], "counts": [n0, n1]}] * 2
    convert(monkeypatch, tmp_path, segs, data, ["LOW", "HIGH"], split_by_segment=True)
    doc = decode(tmp_path / "out_seg1.edf")
    lo, hi = sig_by_label(doc, "LOW"), sig_by_label(doc, "HIGH")
    assert lo.spr == hi.spr == 128 and len(lo.digital) == 5120  # 40 s declared vs 10 s true
    assert np.allclose(lo.physical[n0 + 64 :], _digital_zero_physical(lo), atol=1e-6)  # 30 s of pad after 10 s of tone
    # 4x slowed: 5 Hz tone at 512 Hz appears as 1.25 Hz at declared 128 Hz
    assert abs(_gain(hi.physical / 100.0, 128.0, 1.25, 64) - 1.0) < 0.05


def test_rate3_split_reordered_and_missing_channel_zero_fill(monkeypatch, tmp_path):
    """Pins: a channel with sampleCount 0 in a segment is silently zero-filled in split mode."""
    n = 256 * 4
    data = {1: tone(n * 2, 256.0, 6.0), 2: np.concatenate([tone(n, 256.0, 3.0), np.zeros(0, np.float32)])}
    segs = [{"rates": [256.0, 256.0], "counts": [n, n]}, {"rates": [256.0, 256.0], "counts": [n, 0]}]
    convert(monkeypatch, tmp_path, segs, data, ["A", "B"], split_by_segment=True)
    d2 = decode(tmp_path / "out_seg2.edf")
    b = sig_by_label(d2, "B")
    assert len(b.digital) == n and np.allclose(b.physical, 0.0, atol=0.05)


def test_rate04_split_partial_output_when_later_segment_fractional(monkeypatch, tmp_path):
    """Ops: split guard runs per segment *after* earlier segment files were written
    (cli.py:1644-1645): a fractional segment-2 rate raises RuntimeError and leaves seg1 behind."""
    segs = [{"rates": [256.0], "counts": [256 * 4]}, {"rates": [128.5], "counts": [514]}]
    data = {1: np.concatenate([tone(256 * 4, 256.0, 6.0), tone(514, 128.5, 6.0)])}
    with pytest.raises(RuntimeError, match="integer Hz"):
        convert(monkeypatch, tmp_path, segs, data, ["A"], split_by_segment=True)
    assert (tmp_path / "out_seg1.edf").exists()


# --------------------------------------------------------------------------- RATE-04
def test_rate04_all_channels_fractional_from_start_is_refused(monkeypatch, tmp_path):
    """NOT-DEFECT: all-channel fractional Fs is refused by the guard (cli.py:1612-1613)."""
    n = int(128.5 * 10)
    with pytest.raises(RuntimeError, match="integer Hz"):
        convert(monkeypatch, tmp_path, [{"rates": [128.5, 128.5], "counts": [n, n]}],
                {1: tone(n, 128.5, 5.0), 2: tone(n, 128.5, 5.0)}, ["A", "B"])


@pytest.mark.xfail(strict=True, reason="RATE-04: guard checks only first-segment Fs; all channels switching to a fractional rate in segment 2 passes and is written at the segment-1 integer rate with no error")
def test_rate04_all_channels_change_to_fractional_in_segment2(monkeypatch, tmp_path):
    n1, n2 = 256 * 10, int(127.5 * 10)
    segs = [{"rates": [256.0, 256.0], "counts": [n1, n1]}, {"rates": [127.5, 127.5], "counts": [n2, n2]}]
    data = {1: np.concatenate([tone(n1, 256.0, 6.0), tone(n2, 127.5, 6.0)]),
            2: np.concatenate([tone(n1, 256.0, 6.0), tone(n2, 127.5, 6.0)])}
    with pytest.raises(RuntimeError):
        convert(monkeypatch, tmp_path, segs, data, ["A", "B"])


def test_rate04_resample_to_handles_fractional_segment_rates(monkeypatch, tmp_path):
    """NOT-DEFECT: with --resample-to the fractional segment-2 rate is resampled correctly."""
    n1, n2 = 256 * 10, int(127.5 * 10)
    segs = [{"rates": [256.0], "counts": [n1]}, {"rates": [127.5], "counts": [n2]}]
    data = {1: np.concatenate([tone(n1, 256.0, 6.0), tone(n2, 127.5, 6.0)])}
    out = convert(monkeypatch, tmp_path, segs, data, ["A"], resample_to=128.0)
    y = sig_by_label(decode(out), "A").physical
    assert abs(len(y) - 20 * 128) <= 2
    ref = tone(20 * 128, 128.0, 6.0)
    assert np.max(np.abs(y[10 * 128 + 40 : 20 * 128 - 40] - ref[10 * 128 + 40 : 20 * 128 - 40])) < 1.0


# --------------------------------------------------------------------------- PAD
def _digital_zero_physical(sig):
    return (0 - sig.digmin) * (sig.physmax - sig.physmin) / (sig.digmax - sig.digmin) + sig.physmin


@pytest.mark.xfail(strict=True, reason="PAD: partial-record tail is padded with DIGITAL 0, which decodes to the channel's physical MIDPOINT (200 uV here), not 0 and not a marker; the pad is indistinguishable from signal")
def test_pad_tail_is_physical_zero_or_flagged(tmp_path):
    n = 128 * 10 + 64
    x = (200.0 + 100.0 * np.sin(2 * np.pi * 5 * np.arange(n) / 128.0)).astype(np.float32)[:, None]
    ew.write_edf(tmp_path / "p.edf", x, 128.0, ["C3"])
    s = decode(tmp_path / "p.edf").data_signals()[0]
    pad = s.physical[n:]
    assert len(pad) == 64 and np.allclose(pad, 0.0, atol=0.05)  # observed: ~200.0


def test_pad_tail_observed_equals_physical_midpoint(tmp_path):
    n = 128 * 10 + 64
    x = (200.0 + 100.0 * np.sin(2 * np.pi * 5 * np.arange(n) / 128.0)).astype(np.float32)[:, None]
    ew.write_edf(tmp_path / "p.edf", x, 128.0, ["C3"])
    s = decode(tmp_path / "p.edf").data_signals()[0]
    assert len(s.digital) == 128 * 11
    assert np.allclose(s.physical[n:], _digital_zero_physical(s), atol=1e-9)
    assert abs(_digital_zero_physical(s) - 200.0) < 0.1


def test_pad_mutation_pad_rewritten_to_physical_zero_passes(tmp_path):
    """Mutation sanity: rewriting the pad words to the digital code of physical 0 satisfies the
    xfail's assertion on the same file."""
    n = 128 * 10 + 64
    x = (-100.0 + 300.0 * np.sin(2 * np.pi * 5 * np.arange(n) / 128.0)).astype(np.float32)[:, None]
    p = tmp_path / "p.edf"
    ew.write_edf(p, x, 128.0, ["C3"])
    doc = decode(p)
    s = doc.data_signals()[0]
    zero_code = int(round(s.digmin + (0 - s.physmin) * (s.digmax - s.digmin) / (s.physmax - s.physmin)))
    raw = bytearray(p.read_bytes())
    hb = int(doc.header["header_bytes"])
    rec_bytes = doc.record_bytes
    off = hb + 10 * rec_bytes + 64 * 2  # last data record, after the 64 real samples
    raw[off : off + 64 * 2] = np.full(64, zero_code, "<i2").tobytes()
    p.write_bytes(bytes(raw))
    s2 = decode(p).data_signals()[0]
    assert np.allclose(s2.physical[n:], 0.0, atol=0.05)


def test_pad_ragged_channel_gets_long_synthetic_tail(tmp_path):
    """Pins/quantifies: a channel shorter than the longest one is padded to the full record count
    with the physical midpoint: here 5 s of fake mid-scale on a 10 s channel (no marker)."""
    a = (200.0 + 100.0 * np.sin(2 * np.pi * 5 * np.arange(128 * 10) / 128.0)).astype(np.float32)
    b = (200.0 + 100.0 * np.sin(2 * np.pi * 5 * np.arange(128 * 5) / 128.0)).astype(np.float32)
    ew.write_edf(tmp_path / "r.edf", [a, b], [128.0, 128.0], ["A", "B"])
    doc = decode(tmp_path / "r.edf")
    sb = sig_by_label(doc, "B")
    assert len(sb.digital) == 128 * 10
    assert np.allclose(sb.physical[128 * 5 :], _digital_zero_physical(sb), atol=1e-9)


@pytest.mark.xfail(strict=True, reason="PAD: non-finite samples are silently replaced by 0.0 (and 0.0 can widen the physical range) with no warning or error (edf_writer.py:328-331)")
def test_pad_nonfinite_is_reported(tmp_path, caplog):
    x = (200.0 + np.arange(1280, dtype=np.float32) * 0.05)[:, None].astype(np.float32)
    x[5, 0] = np.nan
    with caplog.at_level(logging.WARNING):
        try:
            ew.write_edf(tmp_path / "n.edf", x, 128.0, ["C3"])
        except ValueError:
            return
    assert caplog.records


def test_pad_nonfinite_observed_zero_and_range_widened(tmp_path):
    x = (200.0 + np.arange(1280, dtype=np.float32) * 0.05)[:, None].astype(np.float32)
    x[5, 0] = np.nan
    ew.write_edf(tmp_path / "n.edf", x, 128.0, ["C3"])
    s = decode(tmp_path / "n.edf").data_signals()[0]
    assert abs(s.physical[5]) < 0.01 and s.physmin == 0.0  # data range 200..264 widened to 0..264


@pytest.mark.xfail(strict=True, reason="PAD-N1: physical_diff is clamped to >=1.0 for scaling but the header still declares the true (<1 uV) range, so sub-microvolt channels decode with amplitude scaled by the range (0.4x here)")
def test_padn1_sub_microvolt_range_channel_amplitude(tmp_path):
    n = 1280
    x = (0.2 * np.sin(2 * np.pi * 5 * np.arange(n) / 128.0)).astype(np.float32)[:, None]  # +-0.2 uV
    ew.write_edf(tmp_path / "s.edf", x, 128.0, ["C3"])
    s = decode(tmp_path / "s.edf").data_signals()[0]
    assert np.max(np.abs(s.physical - x[:, 0])) < 1e-3  # observed error ~0.16 (amplitude 0.4x, offset)


def test_padn1_mutation_unclamped_scale_reference_passes(tmp_path):
    """Mutation sanity: a reference encoder using the true range reproduces the signal through the
    same oracle decode (so the oracle/test are sound; only the clamp is wrong)."""
    n = 1280
    x = (0.2 * np.sin(2 * np.pi * 5 * np.arange(n) / 128.0)).astype(np.float32)
    ew.write_edf(tmp_path / "s.edf", x[:, None], 128.0, ["C3"])
    doc = decode(tmp_path / "s.edf")
    s = doc.data_signals()[0]
    # re-encode the data records with scale = 65535/(physmax-physmin)
    scale = (s.digmax - s.digmin) / (s.physmax - s.physmin)
    dig = np.clip(np.rint((x - s.physmin) * scale + s.digmin), -32768, 32767).astype("<i2")
    raw = bytearray((tmp_path / "s.edf").read_bytes())
    hb = int(doc.header["header_bytes"])
    for r in range(doc.n_records_actual):
        o = hb + r * doc.record_bytes
        raw[o : o + 128 * 2] = dig[r * 128 : (r + 1) * 128].tobytes()
    (tmp_path / "s2.edf").write_bytes(bytes(raw))
    s2 = decode(tmp_path / "s2.edf").data_signals()[0]
    assert np.max(np.abs(s2.physical - x)) < 1e-3
