"""QA: boundary cases, defect INTERACTIONS, alternative execution paths and extra
silent-failure modes across the 30 converter defect groups (#133-#162).

Pinned release 8f2869f.  Test ids are ``B-<group>-<n>`` (python name
``test_B_<GROUP>_<n>_...``); every reason string states the parent register id and
whether the finding is NEW (not covered by any of #133-#162) or an EXTENSION
(belongs to an existing issue; named).

Conventions (as the other qa files):
  * plain test              -> behaviour verified / pinned as coded
  * xfail(strict=True)      -> CONFIRMED defect; asserts the CORRECT behaviour and
                               flips to XPASS (fail) when fixed.  ``--runxfail`` shows the
                               stated reason in the assertion message.
  * pytest.skip(...)        -> real-source-only hypothesis, names the measurement
  * ``*_reference_*``       -> the same assertion passes against a tiny in-memory fix
                               (proves the test is satisfiable, i.e. not a bad test)

Output assertions use the independent raw-binary oracle (edf_oracle.decode) or a private
TAL/EDF reader; never the converter's own reader as the sole reference.  Synthetic inputs
only; no patient data.
"""

from __future__ import annotations

import json
import logging
import math
import re
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from nicolet_e2edf.nicolet import cli, edf_writer, header as hdr, legacy, legacy_eeg
from nicolet_e2edf.nicolet.data import read_nervus_data
from nicolet_e2edf.nicolet.types import (
    EventItem,
    MainIndexEntry,
    NervusHeader,
    SegmentInfo,
    SleepEpoch,
    SleepScoreInfo,
    StaticPacket,
    TSEntry,
)
from nicolet_e2edf.tests.qa import test_qa_events_hypno as E  # helper functions only
from nicolet_e2edf.tests.qa.edf_oracle import decode
from nicolet_e2edf.tests.qa.test_qa_raw_amp import (  # helpers only (not tests)
    COALESCE,
    LegacyBuilder,
    ModernBuilder,
    convert_with,
)

UTC = timezone.utc
T0 = datetime(2021, 5, 5, 8, 30, 0, tzinfo=UTC)  # real readers return tz-aware datetimes


def xf(reason: str):
    return pytest.mark.xfail(strict=True, reason=reason)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def lsb_of(sig) -> float:
    return (sig.physmax - sig.physmin) / (sig.digmax - sig.digmin)


def val(seg: int, slot: int, n: int) -> np.ndarray:
    """Known-answer samples, unique per (segment, slot): ramp of length n."""
    return (1000.0 * (slot + 1) + 100.0 * seg + np.arange(n)).astype(np.float32)


def build_modern(tmp, segs, name="rec.e", fs_ts=10.0):
    """Multi-segment synthetic modern .e with a REAL raw int16 file (scale 1, offset 0).

    segs: list of dict(labels, rates=None, counts=None, dur, start_s=None, gen=None).
    Slot i of every segment is global data stream i (the reader's own assumption).
    """
    nslots = max(len(s["labels"]) for s in segs)
    streams: list[list[np.ndarray]] = [[] for _ in range(nslots)]
    seginfos = []
    cursor = 0.0
    for k, s in enumerate(segs):
        n = len(s["labels"])
        dur = float(s["dur"])
        rates = np.array(s.get("rates") or [fs_ts] * n, dtype=float)
        counts = np.array(
            s["counts"] if s.get("counts") is not None else np.rint(rates * dur).astype(int)
        )
        gen = s.get("gen") or val
        for i in range(n):
            streams[i].append(np.asarray(gen(k, i, int(counts[i])), dtype=np.float64))
        start = cursor if s.get("start_s") is None else float(s["start_s"])
        seginfos.append(
            SegmentInfo(
                dateOLE=0.0, date=T0 + timedelta(seconds=start), duration=dur,
                chName=list(s["labels"]), refName=["REF"] * n, samplingRate=rates,
                scale=np.ones(n), sampleCount=counts, eegOffset=np.zeros(n),
            )
        )
        cursor = start + dur
    path = Path(tmp) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = bytearray()
    statics, mi = [], []
    for i in range(nslots):
        arr = (np.concatenate(streams[i]) if streams[i] else np.zeros(0)).astype("<i2")
        mi.append(MainIndexEntry(sectionIdx=100 + i, offset=len(blob), blockL=0, sectionL=arr.size * 2))
        statics.append(StaticPacket(tag=str(i), index=100 + i, IDStr="x"))
        blob += arr.tobytes()
    path.write_bytes(bytes(blob))
    h = NervusHeader(
        filename=path, StaticPackets=statics, MainIndex=mi, Segments=seginfos,
        ChannelInfo=[], format="nicolet-e", startDateTime=T0,
    )
    h.TSInfo = [
        TSEntry(label=l, activeSensor=l, refSensor="REF", lowcut=0, hiCut=0, samplingRate=fs_ts,
                resolution=1.0, specialMark="", notch=False, eeg_offset=0.0)
        for l in segs[0]["labels"]
    ]
    h.Events = []
    h.SleepScores = []
    return path, h


def run_convert(tmp, monkeypatch, h, **kw):
    """convert_file with the REAL data reader / writer; only the header parse is replaced."""
    pub = hdr._build_public_header(h)
    monkeypatch.setattr(cli, "read_nervus_header", lambda p, **k: (pub, h))
    out = Path(tmp) / "out"
    res = cli.convert_file(h.filename, out, [], **kw)
    return out, res


def run_main_events(monkeypatch, tmp_path, segments, events=(), scores=None, n_samples=None,
                    extra=(), name="case"):
    """cli.main on a 1-channel/1 Hz synthetic header with EXACT events/segments given."""
    h = NervusHeader(filename=tmp_path / f"{name}.e")
    h.matchingChannels = [1]
    h.targetSamplingRate = 1.0
    h.Segments = list(segments)
    h.startDateTime = segments[0].date
    h.Events = list(events)
    h.SleepScores = scores or []
    total = int(sum(int(s.sampleCount[0]) for s in segments)) if n_samples is None else n_samples
    monkeypatch.setattr(cli, "read_nervus_header", lambda p, **k: ({"Fs": 1.0}, h))
    monkeypatch.setattr(
        cli, "read_nervus_data",
        lambda p, hh, channels=None, begsample=None, endsample=None: np.ones(
            (1, total if begsample is None else int(endsample) - int(begsample) + 1), dtype=np.float32),
    )
    (tmp_path / f"{name}.e").write_bytes(b"\x00")
    out = tmp_path / "out"
    rc = cli.main(["--in", str(tmp_path / f"{name}.e"), "--out", str(out), *extra])
    return rc, out


def seg1hz(start_s, dur_s, n=None):
    n = int(dur_s) if n is None else n
    return SegmentInfo(
        dateOLE=0.0, date=T0 + timedelta(seconds=start_s), duration=float(dur_s), chName=["C3"],
        refName=["REF"], samplingRate=np.array([1.0]), scale=np.ones(1), sampleCount=np.array([n]),
        eegOffset=np.zeros(1),
    )


def evt(offset_s, label="", annotation=None, idstr="Annotation", duration=0.0, seg=None, date=None):
    return EventItem(
        dateOLE=0.0, dateFraction=0.0, date=date or T0 + timedelta(seconds=offset_s),
        duration=duration, user="", GUID="{A5A95612-A7F8-11CF-831A-0800091B5BDA}", label=label,
        IDStr=idstr, annotation=annotation, segmentIndex=seg,
    )


def sleep(epochs):
    return [SleepScoreInfo(algorithm="", epoch_duration=30,
                           epochs=[SleepEpoch(stage=s, duration=d, index=i) for s, d, i in epochs])]


def user_tals(path):
    """[(onset_seconds, [texts])] of non-timekeeping TALs, via the oracle."""
    doc = decode(path)
    return [(a[0], a[2]) for a in doc.annotations if a[2] and a[2] != [""]]


# ===========================================================================
# AMP / CAL / RAW / PAD  -- numeric boundaries and interactions
# ===========================================================================
@pytest.mark.parametrize("coalesce", COALESCE)
def test_B_AMP_1_int16_extremes_roundtrip_exactly_end_to_end(tmp_path, monkeypatch, coalesce):
    """int16 min/max with unit gain survive reader+writer exactly (pinned correct behaviour;
    the clip in edf_writer.py:545 never triggers because bounds come from the data)."""
    raw = np.array([-32768, -1, 0, 1, 32767], "<i2")
    h = ModernBuilder(tmp_path).build([raw], fs=5.0)
    monkeypatch.setenv("NICOLET_E2EDF_COALESCE_READS", "1" if coalesce else "0")
    out = convert_with(monkeypatch, tmp_path, h)
    sig = decode(out).data_signals()[0]
    np.testing.assert_allclose(sig.physical, raw.astype(float), atol=0.5 * lsb_of(sig) + 1e-9)
    assert (sig.digital.min(), sig.digital.max()) == (-32768, 32767)


def test_B_AMP_2_single_sample_channel_and_zero_length_pinned(tmp_path):
    """One sample at 4 Hz: record holds 1 real + 3 FABRICATED samples (PAD #142 pinned);
    zero samples is refused loudly (pinned correct)."""
    out = tmp_path / "one.edf"
    edf_writer.write_edf(out, np.array([[7.5]]), 4.0, ["C1"])
    sig = decode(out).data_signals()[0]
    assert len(sig.physical) == 4 and sig.physical[0] == pytest.approx(7.5, abs=1e-3)
    assert sig.physical[1:] == pytest.approx([8.0] * 3, abs=1e-2)  # digital-0 midpoint of 7.5..8.5
    with pytest.raises(ValueError):
        edf_writer.write_edf(tmp_path / "zero.edf", np.zeros((0, 1)), 4.0, ["C1"])


@xf("B-AMP-3 [EXT #134 x #136; parent AMP-2/CAL-01]: bounds with >8 characters are truncated by _pad: "
    "a NEGATIVE bound <= -1e7 (9 chars) and a positive bound >= 1e8 are written 10x too small; CAL-01 admits "
    "eeg_offset up to 1e9, so a valid large offset reaches this")
@pytest.mark.parametrize("offset", [-2e7, 2e8])
def test_B_AMP_3_large_offset_bound_not_truncated_end_to_end(tmp_path, monkeypatch, offset):
    raw = np.array([0, 50, 100, 150], "<i2")
    h = ModernBuilder(tmp_path).build([raw], offsets=[offset], fs=4.0)
    out = convert_with(monkeypatch, tmp_path, h)
    sig = decode(out).data_signals()[0]
    truth = raw.astype(float) + offset
    err = float(np.max(np.abs(sig.physical - truth)))
    assert err <= 0.5 * lsb_of(sig) + 1e-6, (
        f"offset {offset:g}: serialized bounds {sig.physmin_text!r}..{sig.physmax_text!r}; max decode error {err:g}")


@xf("B-AMP-4 [EXT #134 (boundary); parent AMP-2]: EDF n_signals is a 4-char field; 10000 channels are written "
    "as '1000' (and header_bytes accordingly) with no error; the writer must refuse")
def test_B_AMP_4_channel_count_at_field_limit(tmp_path):
    ok = tmp_path / "ok.edf"
    edf_writer.write_edf(ok, np.zeros((2, 9999), np.float32), 1.0, [f"C{i}" for i in range(9999)])
    assert decode(ok).header["n_signals"].strip() == "9999"  # exactly-at-limit is fine (pinned)
    big = tmp_path / "big.edf"
    with pytest.raises(ValueError):
        edf_writer.write_edf(big, np.zeros((2, 10000), np.float32), 1.0, [f"C{i}" for i in range(10000)])
        pytest.fail(f"10000 channels accepted; n_signals field = {big.read_bytes()[252:256]!r}")


def _nonfinite_scale_header(tmp_path, scale):
    h = ModernBuilder(tmp_path).build([np.array([10, 20, 30, 40], "<i2"), np.array([1, 2, 3, 4], "<i2")],
                                      scales=[scale, 1.0], fs=4.0)
    return h


@pytest.mark.parametrize("scale", [float("nan"), float("inf")])
def test_B_CAL_1_nonfinite_gain_is_reachable_through_the_sanity_gate(scale):
    """header.py:1326: a TS table passes `_ts_entries_sane` when at least half the entries are
    valid, so ONE non-finite resolution survives; _read_segments keeps it (np.allclose(nan,0) is False)."""
    mk = lambda r: TSEntry("A", "A", "R", 0.0, 0.0, 10.0, r, "", False, 0.0)
    assert hdr._ts_entries_sane([mk(scale), mk(1.0)]) is True


@xf("B-CAL-1b [EXT #136; parent CAL-01]: a NaN/inf channel gain is not rejected (data.py:450 only tests isclose(0)); "
    "the channel becomes NaN/inf, the writer zeroes it, and the EDF carries a flat all-zero channel with no error")
@pytest.mark.parametrize("scale", [float("nan"), float("inf")])
def test_B_CAL_1b_nonfinite_gain_must_not_become_flat_zero_channel(tmp_path, monkeypatch, scale):
    h = _nonfinite_scale_header(tmp_path, scale)
    try:
        out = convert_with(monkeypatch, tmp_path, h)
    except (ValueError, RuntimeError):
        return  # loud rejection is the correct behaviour
    bad = decode(out).data_signals()[0]
    assert np.ptp(bad.physical) > 1.0, (
        f"gain={scale}: channel written as constant {bad.physical[:3]} (bounds {bad.physmin_text}..{bad.physmax_text}), no error")


@pytest.mark.parametrize("coalesce", COALESCE)
def test_B_CAL_2_negative_gain_sign_preserved_pinned(tmp_path, monkeypatch, coalesce):
    """A negative resolution is applied as-is (no abs()); the sign inversion is preserved to the EDF."""
    raw = np.array([1, 2, 3, 4], "<i2")
    h = ModernBuilder(tmp_path).build([raw], scales=[-2.0], fs=4.0)
    monkeypatch.setenv("NICOLET_E2EDF_COALESCE_READS", "1" if coalesce else "0")
    out = convert_with(monkeypatch, tmp_path, h)
    sig = decode(out).data_signals()[0]
    np.testing.assert_allclose(sig.physical, -2.0 * raw, atol=0.5 * lsb_of(sig) + 1e-9)


@xf("B-CAL-3 [EXT #136; parent CAL-01]: data.py:458 stores raw*gain+offset in a float32 array, so at offset 1e7 "
    "(float32 spacing 1.0) distinct raw codes collapse INSIDE the reader, upstream of any writer/AMP fix. Asserted at the "
    "reader boundary because the 8-char header bound (AMP-2) and sub-unit span (AMP-1) would otherwise confound an EDF-level check")
@pytest.mark.parametrize("coalesce", COALESCE)
def test_B_CAL_3_float32_reader_collapses_distinct_codes(tmp_path, coalesce):
    raw = np.arange(10, dtype="<i2")
    h = ModernBuilder(tmp_path).build([raw], scales=[0.5], offsets=[1e7], fs=10.0)
    got = read_nervus_data(h.filename, h, coalesce_reads=coalesce)[0]
    truth = raw * 0.5 + 1e7
    assert len(set(got.tolist())) == len(set(truth.tolist())) == 10, (
        f"{len(set(got.tolist()))} distinct values from 10 distinct codes; max error {float(np.max(np.abs(got - truth))):g} uV")


def test_B_CAL_3_reference_float64_keeps_distinct_codes():
    truth = np.arange(10) * 0.5 + 1e7
    assert len(set(truth.astype(np.float64).tolist())) == 10  # same assertion, float64 reference passes


@pytest.mark.parametrize("coalesce", COALESCE)
def test_B_RAW_1_sample_window_bounds_pinned(tmp_path, coalesce):
    """endsample beyond the data is silently clamped; begsample == total+1 gives an empty read;
    begsample > total+1 raises an (opaque) numpy ValueError -- never partial zeros."""
    h = ModernBuilder(tmp_path).build([np.arange(1, 9, dtype="<i2")], fs=4.0)
    full = read_nervus_data(h.filename, h, begsample=1, endsample=8, coalesce_reads=coalesce)
    assert full[0].tolist() == list(map(float, range(1, 9)))
    over = read_nervus_data(h.filename, h, begsample=7, endsample=1000, coalesce_reads=coalesce)
    assert over[0].tolist() == [7.0, 8.0]  # silently clamped
    empty = read_nervus_data(h.filename, h, begsample=9, endsample=9, coalesce_reads=coalesce)
    assert empty.shape == (1, 0)
    with pytest.raises(ValueError):
        read_nervus_data(h.filename, h, begsample=12, endsample=20, coalesce_reads=coalesce)
    with pytest.raises(ValueError):
        read_nervus_data(h.filename, h, begsample=0, endsample=3, coalesce_reads=coalesce)


@pytest.mark.parametrize("coalesce", COALESCE)
def test_B_RAW_2_zero_length_middle_segment_keeps_later_samples_aligned(tmp_path, monkeypatch, coalesce):
    """Multi-segment edge: counts [4, 0, 4].  First/last sample of every segment land at the
    right global index (pinned correct; reader is alignment-safe for empty segments)."""
    path, h = build_modern(tmp_path, [
        dict(labels=["A", "B"], rates=[4.0, 4.0], dur=1.0),
        dict(labels=["A", "B"], rates=[4.0, 4.0], counts=[0, 0], dur=0.0),
        dict(labels=["A", "B"], rates=[4.0, 4.0], dur=1.0),
    ])
    got = read_nervus_data(path, h, coalesce_reads=coalesce)
    assert got.shape == (2, 8)
    for slot in (0, 1):
        np.testing.assert_array_equal(got[slot, :4], val(0, slot, 4))
        np.testing.assert_array_equal(got[slot, 4:], val(2, slot, 4))
    # per-segment window reads agree with the slices of the full read
    for beg, end, sl in [(1, 4, slice(0, 4)), (5, 8, slice(4, 8))]:
        part = read_nervus_data(path, h, begsample=beg, endsample=end, coalesce_reads=coalesce)
        np.testing.assert_array_equal(part, got[:, sl])


@xf("B-RAW-3 [EXT #135 x #142; parent RAW-02/IO x AMP-2]: the zero-fill of a truncated stream is a physical 0.0 that is "
    "INCLUDED in the EDF physical bounds: data around 1000-1100 uV acquires bounds 0..1100, coarsening the real samples' "
    "resolution ~11x AND hiding the fill inside the range")
def test_B_RAW_3_zero_fill_must_not_widen_physical_range(tmp_path, monkeypatch):
    raw = np.arange(1000, 1100, dtype="<i2")
    h = ModernBuilder(tmp_path).build([raw], fs=10.0, truncate_bytes=100)  # last 50 samples missing
    h.Segments[0].sampleCount = np.array([100])
    out = convert_with(monkeypatch, tmp_path, h)
    sig = decode(out).data_signals()[0]
    ideal = (raw.max() - raw.min()) / 65535.0
    assert lsb_of(sig) <= 2 * ideal, (
        f"bounds {sig.physmin_text}..{sig.physmax_text}: lsb {lsb_of(sig):.5f} vs ideal {ideal:.5f} uV (zero-fill stretched the range)")


@xf("B-PAD-1 [EXT #137 x #142; parent RATE-1 x PAD]: a fractional rate rounded UP (99.5 -> 100 samples/record) makes the "
    "writer ADD samples: 995 real samples become 1000, the last 5 are digital-0 midpoint fabrications, and the timebase is 0.5% off")
def test_B_PAD_1_rate_rounding_up_fabricates_tail_samples(tmp_path):
    x = np.arange(995, dtype=np.float32)
    out = tmp_path / "r995.edf"
    edf_writer.write_edf(out, [x], [99.5], ["C1"])
    sig = decode(out).data_signals()[0]
    assert len(sig.physical) == 995 and sig.spr / 99.5 == pytest.approx(1.0), (
        f"declared {sig.spr} samples/s, {len(sig.physical)} samples stored for 995 real; tail {sig.physical[-3:]}")


# ===========================================================================
# EDF header / record geometry boundaries
# ===========================================================================
@xf("B-EDF-1 [EXT #155 x #154; parent EDF x ANN-N1]: 30 ch x 1024 Hz is EXACTLY 61,440 data bytes per record (at the EDF+ "
    "limit), but the always-on annotation signal (convert_file passes annotations=[]) adds 16 bytes -> 61,456")
def test_B_EDF_1_record_size_exactly_at_limit_with_annotation_signal(tmp_path):
    data = np.zeros((1024, 30), np.float32)
    plain = tmp_path / "plain.edf"
    edf_writer.write_edf(plain, data, 1024.0, [f"C{i}" for i in range(30)])
    assert decode(plain).record_bytes == 61440  # exactly at the limit without annotations (pinned)
    withann = tmp_path / "ann.edf"
    edf_writer.write_edf(withann, data, 1024.0, [f"C{i}" for i in range(30)], annotations=[])
    rb = decode(withann).record_bytes
    assert rb <= 61440, f"record size {rb} B exceeds the EDF+ 61,440 B limit by {rb - 61440} B (annotation signal)"


@xf("B-EDF-2 [EXT #159; parent DATE-01]: years < 1000 (reachable from a corrupt OLE date, not clamped by _safe_posix_datetime) "
    "are not zero-padded to 4 digits ('Startdate 02-JAN-5', patient birthdate '01-JAN-1'): invalid EDF+ identification")
@pytest.mark.parametrize("where", ["recording", "birthdate"])
def test_B_EDF_2_year_below_1000_is_four_digits(tmp_path, where):
    out = tmp_path / "y.edf"
    meta = {"PatientBirthDate": "0001-01-01"} if where == "birthdate" else None
    edf_writer.write_edf(out, np.zeros((4, 1), np.float32), 1.0, ["C1"], meta,
                         recording_start=datetime(5, 1, 2, 3, 4, 5))
    hdr_ = decode(out).header
    field = hdr_["recording"] if where == "recording" else hdr_["patient"]
    assert re.search(r"\b\d{2}-[A-Z]{3}-\d{4}\b", field), f"{where} field {field.strip()!r}"


def test_B_EDF_3_year_edges_pinned(tmp_path):
    """Two-digit start-date year: 1985..2084 window is NOT applied by the writer (strftime %y);
    1999->'99', 2000->'00', 2084->'84', 2085->'85' (would be read as 1985) -- pinned for the reader-side rule."""
    rows = {}
    for y in (1984, 1985, 1999, 2000, 2084, 2085):
        out = tmp_path / f"{y}.edf"
        edf_writer.write_edf(out, np.zeros((2, 1), np.float32), 1.0, ["C1"], recording_start=datetime(y, 6, 1))
        rows[y] = decode(out).header["startdate"].strip()
    assert rows == {1984: "01.06.84", 1985: "01.06.85", 1999: "01.06.99", 2000: "01.06.00",
                    2084: "01.06.84", 2085: "01.06.85"}
    # 1984 and 2084 (and 1985 / 2085) are indistinguishable in the fixed header; the full year survives only in the
    # recording field, which EDF+ readers must prefer -- pinned, not a defect by itself.


# ===========================================================================
# DSP / RATE / ECG / library-vs-CLI entry points
# ===========================================================================
def _tone(amp, f_hz, fs):
    return lambda seg, slot, n: amp * np.sin(2 * np.pi * f_hz * np.arange(n) / fs)


def _rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, float) ** 2)))


def _sos_bandpass(waveform, fs, lowcut, highcut):
    """Reference fix: identical (clamped) normalised cutoffs, second-order sections."""
    from scipy import signal

    nyq = fs / 2.0
    clamp = lambda v: max(0.001, min(v / nyq, 0.999))
    if lowcut is not None and highcut is not None:
        sos = signal.butter(4, [clamp(lowcut), clamp(highcut)], btype="band", output="sos")
    elif lowcut is not None:
        sos = signal.butter(4, clamp(lowcut), btype="high", output="sos")
    else:
        sos = signal.butter(4, clamp(highcut), btype="low", output="sos")
    out = np.zeros_like(waveform)
    for i in range(waveform.shape[1]):
        out[:, i] = signal.sosfiltfilt(sos, waveform[:, i])
    return out


def _bandpass_gain(fn, fs, seconds=20.0, lo=0.5, hi=70.0):
    n = int(fs * seconds)
    x = (50.0 * np.sin(2 * np.pi * 10.0 * np.arange(n) / fs)).astype(np.float32)[:, None]
    y = fn(x, fs, lo, hi)
    mid = y[n // 4: 3 * n // 4, 0]
    return bool(np.isfinite(y).all()), _rms(mid[np.isfinite(mid)]) / _rms(x[n // 4: 3 * n // 4, 0]) if np.isfinite(mid).any() else float("nan")


@pytest.mark.parametrize("fs", [256.0, 2000.0, 4000.0])
def test_B_DSP_1_bandpass_stable_up_to_4khz_pinned(fs):
    finite, gain = _bandpass_gain(cli._bandpass_filter, fs)
    assert finite and gain == pytest.approx(1.0, abs=0.05)


@xf("B-DSP-1 [NEW; parent DSP-02 x PAD #142]: _bandpass_filter designs butter() in transfer-function (b,a) form; a 0.5-70 Hz "
    "bandpass at >= 5 kHz is numerically unstable (inf/NaN or +-1e7 garbage) while sosfiltfilt with the same clamped cutoffs is exact; "
    "edf_writer.py:329 then zeroes the non-finite samples, so the failure is silent. Severity depends on whether --lowcut/--highcut "
    "were ever used for high-rate recordings (historical option inventory)")
@pytest.mark.parametrize("fs", [5000.0, 8000.0])
def test_B_DSP_1_bandpass_numerically_unstable_at_high_rate(fs):
    finite, gain = _bandpass_gain(cli._bandpass_filter, fs)
    assert finite and gain == pytest.approx(1.0, abs=0.05), f"fs={fs:g}: finite={finite}, passband gain={gain}"


@pytest.mark.parametrize("fs", [5000.0, 8000.0])
def test_B_DSP_1_reference_sos_design_is_stable(fs):
    finite, gain = _bandpass_gain(_sos_bandpass, fs)
    assert finite and gain == pytest.approx(1.0, abs=0.05)


def _tone_recording(tmp_path, fs, seconds):
    return build_modern(tmp_path, [dict(labels=["C1"], rates=[fs], dur=seconds, gen=_tone(1000.0, 10.0, fs))], fs_ts=fs)


def _e2e_tone_ok(sig, seconds):
    x = sig.physical[len(sig.physical) // 4: 3 * len(sig.physical) // 4]  # central half: avoid filtfilt edge transients
    ptp = float(np.ptp(x))
    return bool(np.isfinite(ptp) and 1900.0 <= ptp <= 2100.0), ptp


@xf("B-DSP-2 [NEW; parent DSP-02 x PAD #142]: end-to-end (real reader, convert_file --lowcut/--highcut at 5 kHz): the EDF channel is "
    "unstable-filter garbage or flat zero (non-finite samples zeroed by the writer), with no error or log")
@pytest.mark.parametrize("seconds", [4.0, 20.0])
def test_B_DSP_2_highrate_bandpass_end_to_end(tmp_path, monkeypatch, seconds):
    _p, h = _tone_recording(tmp_path, 5000.0, seconds)
    _out, res = run_convert(tmp_path, monkeypatch, h, lowcut=0.5, highcut=70.0)
    sig = decode(res).data_signals()[0]
    ok, ptp = _e2e_tone_ok(sig, seconds)
    assert ok, f"{seconds:g} s @5 kHz: decoded peak-to-peak {ptp:g} uV (input 2000)"


def test_B_DSP_2_reference_sos_end_to_end_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_bandpass_filter", _sos_bandpass)
    _p, h = _tone_recording(tmp_path, 5000.0, 20.0)
    _out, res = run_convert(tmp_path, monkeypatch, h, lowcut=0.5, highcut=70.0)
    ok, ptp = _e2e_tone_ok(decode(res).data_signals()[0], 20.0)
    assert ok, ptp


@xf("B-DSP-3 [EXT #141; parent DSP-02]: garbage cutoffs are clamped into a valid filter instead of rejected: highcut=0 / negative / NaN "
    "becomes a 0.001*Nyquist low-pass (signal destroyed), lowcut=NaN becomes a 0.001*Nyquist high-pass")
@pytest.mark.parametrize("lowcut,highcut", [(None, 0.0), (None, -5.0), (None, float("nan")), (float("nan"), None)])
def test_B_DSP_3_invalid_cutoff_must_be_rejected(lowcut, highcut):
    fs = 256.0
    x = (50.0 * np.sin(2 * np.pi * 10.0 * np.arange(2560) / fs)).astype(np.float32)[:, None]
    try:
        y = cli._bandpass_filter(x, fs, lowcut, highcut)
    except ValueError:
        return
    pytest.fail(f"lowcut={lowcut} highcut={highcut} accepted; output rms {_rms(y[600:1900]):.3g} vs input {_rms(x[600:1900]):.3g}")


def test_B_DSP_3_cutoff_ordering_after_clamp_is_loud_pinned():
    x = np.zeros((2560, 1), np.float32)
    with pytest.raises(ValueError):  # both edges clamp to 0.999 -> low >= high
        cli._bandpass_filter(x, 100.0, 50.0, 60.0)
    with pytest.raises(ValueError):  # filtfilt padlen: input shorter than the filter transient
        cli._bandpass_filter(np.zeros((5, 1), np.float32), 256.0, 1.0, 40.0)


def _two_rate_tone_recording(tmp_path):
    g0, g1 = _tone(100.0, 30.0, 256.0), _tone(100.0, 30.0, 128.0)
    gen = lambda seg, slot, n: (g0 if seg == 0 else g1)(seg, slot, n)
    return build_modern(tmp_path, [
        dict(labels=["C1"], rates=[256.0], dur=10.0, gen=gen),
        dict(labels=["C1"], rates=[128.0], dur=10.0, gen=gen),
    ], fs_ts=256.0)


def _seg2_gain(sig):
    x = sig.physical
    return _rms(x[2560 + 320: 2560 + 960]) / (100.0 / math.sqrt(2.0))


@xf("B-DSP-4 [EXT #138 x #141; parent RATE-2 x DSP-02]: default path with rates 256 Hz then 128 Hz: the low-pass is designed for the "
    "FIRST segment's rate and applied to the whole concatenation, so a true 30 Hz tone in the 128 Hz segment (inside a 40 Hz low-pass) "
    "is attenuated ~70x -- on top of the RATE-2 relabelling")
def test_B_DSP_4_filter_uses_first_segment_rate_for_later_segments(tmp_path, monkeypatch):
    _p, h = _two_rate_tone_recording(tmp_path)
    _out, res = run_convert(tmp_path, monkeypatch, h, highcut=40.0)
    gain = _seg2_gain(decode(res).data_signals()[0])
    assert gain > 0.9, f"segment-2 30 Hz passband gain {gain:.3f} (expected ~1)"


def test_B_DSP_4_reference_per_segment_design_passes():
    x = _tone(100.0, 30.0, 128.0)(1, 0, 1280).astype(np.float32)[:, None]
    y = cli._bandpass_filter(x, 128.0, None, 40.0)  # filter designed with the segment's own rate
    assert _rms(y[320:960, 0]) / (100.0 / math.sqrt(2.0)) > 0.9


@xf("B-DSP-5 [EXT #140; parent DSP-01 x RAW-02]: resampling an EMPTY waveform fabricates one zero sample (max(...,1)); "
    "without --resample-to the same empty input is refused by write_edf, so the option changes the failure into a fake 1-sample record")
@pytest.mark.parametrize("fn", ["waveform", "vector"])
def test_B_DSP_5_resample_of_empty_input_must_stay_empty(fn):
    if fn == "waveform":
        out = cli._resample_waveform(np.zeros((0, 2), np.float32), 256.0, 128.0)
        n = out.shape[0]
    else:
        n = cli._resample_vector(np.zeros(0, np.float32), 256.0, 128.0).shape[0]
    assert n == 0, f"{n} fabricated sample(s) from an empty input"


def test_B_DSP_6_single_sample_resample_is_replication_pinned():
    out = cli._resample_waveform(np.array([[5.0]], np.float32), 1.0, 4.0)
    assert out.shape == (4, 1) and out.ravel().tolist() == [5.0] * 4  # 3 fabricated copies (n_samples == 1 branch)
    same = cli._resample_waveform(np.array([[5.0]], np.float32), 4.0, 4.0)
    assert same.shape == (1, 1)


def _corr(sig):
    return float(np.corrcoef(sig.physical, np.arange(len(sig.physical)))[0, 1])


@pytest.mark.parametrize("path_kind", ["whole", "native_multirate", "mixed_resample", "split"])
def test_B_ECG_1_polarity_negated_exactly_once_on_every_execution_path(tmp_path, monkeypatch, path_kind):
    """Alternative execution paths (cli.py:1618/1648/1735/1779): a native 'EKG' ramp must be inverted in
    whole-file, native multi-rate, mixed-resample and split-by-segment output alike; 'Fz' never."""
    if path_kind == "split":
        segs = [dict(labels=["EKG", "Fz"], rates=[10.0, 10.0], dur=4.0)] * 2
        kw = dict(split_by_segment=True)
    elif path_kind == "whole":
        segs, kw = [dict(labels=["EKG", "Fz"], rates=[10.0, 10.0], dur=4.0)], {}
    else:
        segs = [dict(labels=["EKG", "Fz"], rates=[10.0, 20.0], dur=4.0)]
        kw = dict(resample_to=10.0) if path_kind == "mixed_resample" else {}
    _p, h = build_modern(tmp_path, segs)
    out, res = run_convert(tmp_path, monkeypatch, h, **kw)
    files = sorted(out.glob("*.edf"))
    assert len(files) == (2 if path_kind == "split" else 1)
    for f in files:
        sigs = {s.label: s for s in decode(f).data_signals()}
        assert _corr(sigs["EKG"]) < -0.99 and _corr(sigs["Fz"]) > 0.99, f"{path_kind}: {f.name}"


@xf("B-ECG-2 [EXT #146; parent ECG-N1 x LABEL]: polarity is decided on the label BEFORE the writer strips non-ASCII: 'EKG<AE>' is not "
    "recognised (no negation) yet is exported as the label 'EKG' -- an unnegated channel presented as the corrected ECG")
def test_B_ECG_2_label_ascii_stripped_after_polarity_decision(tmp_path, monkeypatch):
    _p, h = build_modern(tmp_path, [dict(labels=["EKGÆ", "Fz"], dur=4.0)])
    _out, res = run_convert(tmp_path, monkeypatch, h)
    sigs = {s.label: s for s in decode(res).data_signals()}
    assert "EKG" in sigs, sorted(sigs)
    assert _corr(sigs["EKG"]) < -0.99, f"exported 'EKG' channel correlation {_corr(sigs['EKG']):+.3f} (not negated)"


def test_B_ECG_2_nul_padded_label_is_negated_pinned(tmp_path, monkeypatch):
    _p, h = build_modern(tmp_path, [dict(labels=["EKG\x00junk", "Fz"], dur=4.0)])
    _out, res = run_convert(tmp_path, monkeypatch, h)
    sigs = {s.label: s for s in decode(res).data_signals()}
    assert _corr(sigs["EKG"]) < -0.99


@xf("B-LIB-1 [EXT #137; parent RATE-1]: the library/TUI entry point skips the CLI's _parse_integer_hz guard: convert_file(resample_to=12.5) "
    "resamples to 12.5 Hz and write_edf declares 12 samples/s (rounded) -> 50 samples become 48, timebase 4% off. The TUI wizard "
    "(tui.py:276 float(raw)) takes the same unguarded route")
def test_B_LIB_1_fractional_resample_target_rejected_by_library_entry(tmp_path, monkeypatch):
    _p, h = build_modern(tmp_path, [dict(labels=["C1"], dur=4.0)])
    try:
        _out, res = run_convert(tmp_path, monkeypatch, h, resample_to=12.5)
    except (ValueError, RuntimeError):
        return
    sig = decode(res).data_signals()[0]
    pytest.fail(f"accepted: declared {sig.spr} samples/s, {len(sig.physical)} samples stored for 50 resampled at 12.5 Hz")


@pytest.mark.parametrize("value", ["12.5", "nan", "inf", "0", "-4", "1e-9"])
def test_B_LIB_2_cli_rejects_non_integer_or_invalid_resample_target_pinned(value, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["--in", "x", "--out", "y", "--resample-to", value])
    assert exc.value.code == 2


def test_B_LIB_3_tui_entry_point_not_exercisable_here():
    pytest.skip("needs a TTY and the optional 'rich' package (not installed): tui.py:276 parses the wizard resample prompt with "
                "float() (no integer guard, see B-LIB-1) and tui.py:723 returns exit code 1 on ANY failed file while cli.main returns 0 "
                "when at least one file converted (#156): measure by running the wizard on a 2-file folder with one corrupt file")


# ===========================================================================
# EVENT / HYPNO / TIME / SEGMENT  -- boundaries and interactions
# ===========================================================================
def _tal_durations(path):
    """Raw duration fields (text between 0x15 and 0x14) of every TAL, straight from the file bytes."""
    raw = Path(path).read_bytes()
    return [m.decode("ascii", "replace") for m in re.findall(rb"\x15([^\x14\x00]*)\x14", raw[int(raw[184:192]):])]


def _write_with_duration(tmp_path, duration, name="d.edf"):
    out = tmp_path / name
    edf_writer.write_edf(out, np.zeros((10, 1), np.float32), 1.0, ["C1"], None,
                         recording_start=T0, annotations=[evt(2, label="x", annotation="y", duration=duration)])
    return out


@xf("B-EVT-1 [EXT #153; parent ANN]: edf_writer.py:173 only tests duration > 0, so +inf is serialised as the TAL duration 'inf' "
    "(EDF+ requires decimal digits); the raw event duration double is never validated by header.py:_read_events")
def test_B_EVT_1_nonfinite_duration_not_written_into_tal(tmp_path):
    out = _write_with_duration(tmp_path, float("inf"))
    bad = [d for d in _tal_durations(out) if not re.fullmatch(r"\d+(\.\d+)?", d)]
    assert not bad, f"non-numeric TAL duration field(s): {bad}"


def test_B_EVT_1_nan_duration_dropped_and_huge_written_verbatim_pinned(tmp_path):
    assert _tal_durations(_write_with_duration(tmp_path, float("nan"), "n.edf")) == []  # NaN > 0 is False: silently omitted
    huge = _tal_durations(_write_with_duration(tmp_path, 1e30, "h.edf"))
    assert len(huge) == 1 and len(huge[0].split(".")[0]) == 31  # absurd duration (>> recording) passes through unchecked


def _packet_events(duration, offset_s=40.0, text="GOOD"):
    pk = E.evt_packet(T0.replace(tzinfo=None) + timedelta(seconds=offset_s), label="", text=text, duration=duration)
    return E.read_events_from(pk, segments=[seg1hz(0, 100)])


def _strict_json(path):
    def _reject(const):
        raise ValueError(f"non-standard JSON constant {const}")

    return json.loads(Path(path).read_text(), parse_constant=_reject)


@xf("B-EVT-2 [NEW; parent EVENT/JSON-02 x ANN]: a raw event duration of NaN/inf (a double read unvalidated from the packet) is written "
    "to the JSON sidecar as the tokens NaN / Infinity (not valid JSON; strict parsers reject the whole sidecar) while the EDF drops "
    "NaN and (see B-EVT-1) writes 'inf': the two outputs also disagree")
@pytest.mark.parametrize("duration", [float("nan"), float("inf")])
def test_B_EVT_2_json_sidecar_is_strict_json_with_nonfinite_event_duration(tmp_path, monkeypatch, duration):
    events = _packet_events(duration)
    assert len(events) == 1 and not math.isfinite(events[0].duration)  # real packet parse keeps it (reachable)
    rc, out = run_main_events(monkeypatch, tmp_path, [seg1hz(0, 100)], events, extra=("--json-sidecar",))
    assert rc == 0
    _strict_json(out / "case.json")


def test_B_EVT_2_reference_finite_duration_gives_strict_json(tmp_path, monkeypatch):
    events = _packet_events(5.0)
    rc, out = run_main_events(monkeypatch, tmp_path, [seg1hz(0, 100)], events, extra=("--json-sidecar",))
    payload = _strict_json(out / "case.json")
    assert payload["annotations"][0]["duration_seconds"] == 5.0
    assert _tal_durations(next(out.glob("*.edf"))) == ["5.000000"]


def _nan_dated_stream():
    pk = bytearray(E.evt_packet(T0.replace(tzinfo=None) + timedelta(seconds=50), label="", text="BADDATE"))
    pk[32:40] = struct.pack("<d", float("nan"))  # date_ole double of the packet (offset 24 header + 8 eventID)
    return bytes(pk) + E.evt_packet(T0.replace(tzinfo=None) + timedelta(seconds=40), label="", text="GOOD")


@xf("B-EVT-3 [EXT #150 x #159; parent EVENT x DATE-01]: an event whose date double is NaN becomes 1970-01-01 (header._safe_posix_datetime), "
    "gets segmentIndex 0, and _adjust_events_for_gaps clamps the negative offset to 0: the corrupt event is exported as a genuine "
    "annotation at 0.0 s with no log")
def test_B_EVT_3_corrupt_event_date_must_not_be_exported_at_zero(tmp_path, monkeypatch):
    events = E.read_events_from(_nan_dated_stream(), segments=[seg1hz(0, 100)])
    assert {e.annotation: e.date.year for e in events} == {"BADDATE": 1970, "GOOD": 2021}
    rc, out = run_main_events(monkeypatch, tmp_path, [seg1hz(0, 100)], events)
    tals = user_tals(next(out.glob("*.edf")))
    assert (40.0, ["GOOD"]) in tals  # the valid event is kept (pinned)
    assert (0.0, ["BADDATE"]) not in tals, f"corrupt-date event exported as {tals}"


def _gap_segments():
    return [seg1hz(0, 100), seg1hz(150, 100)]  # original clock: 0-100, GAP 100-150, 150-250; data = 200 s


def _hypno_onsets(path):
    return [o for o, _t in user_tals(path)]


def test_B_EVT_4_hypnogram_epochs_whole_vs_split_pinned(tmp_path, monkeypatch):
    """Interaction SEG gap x HYPNO x EDF record size: 9 epochs (onsets 0..240 s) on a 200 s file.
    Split mode is gap-correct (segment-relative) but silently DROPS the epoch that starts in the removed gap (120 s);
    whole-file mode keeps all 9 on the original clock, two of them (210, 240 s) beyond the 200 s of data."""
    scores = sleep([(2, 30, i) for i in range(1, 10)])
    (tmp_path / "w").mkdir()
    rc, out = run_main_events(monkeypatch, tmp_path / "w", _gap_segments(), [], scores)
    assert _hypno_onsets(next(out.glob("*.edf"))) == [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0]
    assert decode(next(out.glob("*.edf"))).n_records_actual == 200
    (tmp_path / "s").mkdir()
    rc, out = run_main_events(monkeypatch, tmp_path / "s", _gap_segments(), [], scores, extra=("--split-by-segment",))
    assert _hypno_onsets(out / "case_seg1.edf") == [0.0, 30.0, 60.0, 90.0]
    assert _hypno_onsets(out / "case_seg2.edf") == [0.0, 30.0, 60.0, 90.0]  # 8 of 9 epochs: the one at 120 s is gone


@xf("B-EVT-4b [EXT #148; parent HYPNO-2 x EVENT-02]: the split-mode filter (cli.py:1667-1669) drops hypnogram epochs that start inside a "
    "removed gap while whole-file mode keeps them: dispositions differ per option and nothing is logged")
def test_B_EVT_4b_dropped_gap_epochs_must_be_reported(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    scores = sleep([(2, 30, i) for i in range(1, 10)])
    rc, out = run_main_events(monkeypatch, tmp_path, _gap_segments(), [], scores, extra=("--split-by-segment", "--verbose"))
    kept = len(_hypno_onsets(out / "case_seg1.edf")) + len(_hypno_onsets(out / "case_seg2.edf"))
    mentions = [r.getMessage() for r in caplog.records if re.search(r"sleep|epoch|hypno", r.getMessage(), re.I)]
    assert kept == 9 or mentions, f"{9 - kept} epoch(s) lost, {len(mentions)} log message(s) about them"


def test_B_EVT_5_hypnogram_empty_and_single_epoch_boundaries_pinned():
    assert cli._sleep_stage_events([], T0) == []
    assert cli._sleep_stage_events(sleep([]), T0) == []  # scorer with zero epochs
    one = cli._sleep_stage_events(sleep([(0, 30, 1)]), T0)
    assert [(e.label, (e.date - T0).total_seconds(), e.duration) for e in one] == [("Sleep stage W", 0.0, 30.0)]
    assert cli._sleep_stage_events(sleep([(0, 30, 1)]), None) == []  # no recording start -> silently no hypnogram


def test_B_EVT_5_absurd_epoch_index_is_exported_unchecked_pinned(tmp_path, monkeypatch):
    """epoch index up to 2**32-1 passes _try_parse_hypno; the event lands years after the recording, in the last record (#148 x #154)."""
    scores = sleep([(2, 30, 1), (2, 30, 2**32 - 1)])
    rc, out = run_main_events(monkeypatch, tmp_path, [seg1hz(0, 100)], [], scores)
    onsets = _hypno_onsets(next(out.glob("*.edf")))
    assert onsets == [0.0, 30.0 * (2**32 - 2)]


def test_B_EVT_6_event_exactly_on_segment_boundary_goes_to_exactly_one_split_file(tmp_path, monkeypatch):
    e = evt(150, label="Mark", idstr="Mark", seg=1)  # exactly the first instant of segment 2
    rc, out = run_main_events(monkeypatch, tmp_path, _gap_segments(), [e], extra=("--split-by-segment",))
    assert user_tals(out / "case_seg1.edf") == [] and user_tals(out / "case_seg2.edf") == [(0.0, ["Mark"])]


@xf("B-EVT-7 [EXT #158; parent SEG-01 (segment order not validated) x EVENT]: with out-of-order segment dates header._read_events assigns the "
    "event the wrong segmentIndex (scan breaks at the first later-dated segment) and _segment_events selects by index OR date, so the same event "
    "is written to BOTH split files, once at a negative onset")
def test_B_EVT_7_out_of_order_segments_do_not_duplicate_events(tmp_path, monkeypatch):
    segs = [seg1hz(100, 10), seg1hz(0, 10)]  # accepted as-is by _read_segments (pinned elsewhere)
    events = E.read_events_from(E.evt_packet(T0.replace(tzinfo=None) + timedelta(seconds=5), label="", text="noteB"), segments=segs)
    rc, out = run_main_events(monkeypatch, tmp_path, segs, events, extra=("--split-by-segment",))
    placed = {f.name: user_tals(f) for f in sorted(out.glob("*.edf"))}
    n = sum(len(v) for v in placed.values())
    assert n == 1, f"one source event written {n} times: {placed}"


@xf("B-EVT-8 [EXT #158; parent SEG-N1 x HYPNO-2/EVENT; LATENT: the real reader derives sampleCount from duration, so duration 0 normally "
    "means no samples (see B-SPL-2); reachable only with an inconsistent header]: cli.py:1667 and _segment_events treat duration 0 as 'unknown': "
    "ALL hypnogram epochs are copied into that segment's file (negative onsets) and its own events are dropped")
def test_B_EVT_8_zero_duration_segment_in_split_mode(tmp_path, monkeypatch):
    s0, s1 = seg1hz(0, 100), seg1hz(150, 100)
    s1.duration = 0.0
    e1 = evt(160, label="Mark", idstr="Mark", seg=1)
    rc, out = run_main_events(monkeypatch, tmp_path, [s0, s1], [e1], sleep([(2, 30, i) for i in range(1, 4)]),
                              extra=("--split-by-segment",))
    f2 = out / "case_seg2.edf"
    onsets = _hypno_onsets(f2)
    assert all(o >= 0 for o in onsets) and (10.0, ["Mark"]) in user_tals(f2), f"seg2 onsets {onsets}, tals {user_tals(f2)}"


def _wall_clock(path):
    h = decode(path).header
    return h["startdate"].strip(), h["starttime"].strip()


def test_B_SPL_1_split_equals_whole_samplewise_including_boundaries(tmp_path, monkeypatch):
    """Alternative path equivalence (uniform rate, 2 channels, 6 s gap): every split file equals the matching slice of the
    whole-file EDF at the first and last sample of each segment, and carries its own start time."""
    segs = [dict(labels=["A", "B"], rates=[10.0, 10.0], dur=4.0), dict(labels=["A", "B"], rates=[10.0, 10.0], dur=4.0, start_s=10.0)]
    _p, h = build_modern(tmp_path / "w", segs)
    _o, whole = run_convert(tmp_path / "w", monkeypatch, h)
    _p, h2 = build_modern(tmp_path / "s", segs)
    out2, _res = run_convert(tmp_path / "s", monkeypatch, h2, split_by_segment=True)
    w = {s.label: s.physical for s in decode(whole).data_signals()}
    for k, name in enumerate(["rec_seg1.edf", "rec_seg2.edf"]):
        doc = decode(out2 / name)
        for s in doc.data_signals():
            truth = val(k, 0 if s.label == "A" else 1, 40)  # known answer, independent of either converter output
            assert len(s.physical) == 40
            np.testing.assert_allclose(s.physical, truth, atol=0.5 * lsb_of(s) + 1e-6)  # split file
            np.testing.assert_allclose(w[s.label][k * 40:(k + 1) * 40], truth, atol=0.5 * lsb_of(s) + 1e-2)  # whole-file slice
    assert _wall_clock(out2 / "rec_seg1.edf")[1] == "08.30.00" and _wall_clock(out2 / "rec_seg2.edf")[1] == "08.30.10"


@xf("B-SPL-2 [NEW; parent SEG-01/RATE-3 x OPS]: split-by-segment aborts on the first zero-sample segment (write_edf raises "
    "'Sampling frequency and data must be non-zero' mid-loop): the earlier segment file stays, every LATER valid segment is never written; "
    "the same header converts completely in whole-file mode")
def test_B_SPL_2_empty_segment_must_not_abort_remaining_segments(tmp_path, monkeypatch):
    segs = [dict(labels=["A"], rates=[10.0], dur=4.0), dict(labels=["A"], rates=[10.0], counts=[0], dur=0.0),
            dict(labels=["A"], rates=[10.0], dur=4.0)]
    _p, h = build_modern(tmp_path, segs)
    err = None
    try:
        out, _res = run_convert(tmp_path, monkeypatch, h, split_by_segment=True)
    except Exception as exc:  # noqa: BLE001
        err = exc
    files = sorted(p.name for p in (tmp_path / "out").glob("*.edf"))
    assert "rec_seg3.edf" in files, f"written {files}; error {err!r}"


def test_B_SPL_2_whole_file_mode_handles_the_same_empty_segment_pinned(tmp_path, monkeypatch):
    segs = [dict(labels=["A"], rates=[10.0], dur=4.0), dict(labels=["A"], rates=[10.0], counts=[0], dur=0.0),
            dict(labels=["A"], rates=[10.0], dur=4.0)]
    _p, h = build_modern(tmp_path, segs)
    _o, res = run_convert(tmp_path, monkeypatch, h)
    sig = decode(res).data_signals()[0]
    np.testing.assert_allclose(sig.physical, np.concatenate([val(0, 0, 40), val(2, 0, 40)]), atol=0.5 * lsb_of(sig) + 1e-6)


def test_B_SPL_3_split_flag_with_one_segment_writes_unsuffixed_name_pinned(tmp_path, monkeypatch):
    """--split-by-segment only splits when len(segments) > 1; a batch relying on '_seg1' names would miss single-segment files."""
    _p, h = build_modern(tmp_path, [dict(labels=["A"], rates=[10.0], dur=4.0)])
    out, res = run_convert(tmp_path, monkeypatch, h, split_by_segment=True)
    assert sorted(p.name for p in out.glob("*.edf")) == ["rec.edf"] and res.name == "rec.edf"


def test_B_DATE_TS_1_corrupt_segment_date_selects_earliest_tsinfo_pinned():
    """Interaction DATE-01 x TS-02: an invalid segment date (-> 1970) is older than every dated TS packet, so
    _select_tsinfo_for_segment returns the FIRST packet (labels/gains of the wrong epoch of the recording) without a signal."""
    early = [TSEntry("EARLY", "EARLY", "R", 0.0, 0.0, 256.0, 0.07, "", False, 0.0)]
    late = [TSEntry("LATE", "LATE", "R", 0.0, 0.0, 512.0, 0.07, "", False, 0.0)]
    packets = [{"date": T0, "entries": early}, {"date": T0 + timedelta(hours=1), "entries": late}]
    good = hdr._select_tsinfo_for_segment(T0 + timedelta(hours=2), packets)
    bad = hdr._select_tsinfo_for_segment(hdr._ole_to_datetime(float("nan")), packets)
    assert good[0].label == "LATE" and bad[0].label == "EARLY"


# ===========================================================================
# OPS / JSON / ID / time-zone / encoding  -- alternative entry points and silent modes
# ===========================================================================
def _plan_names(monkeypatch, cwd, args):
    """Run cli.main with convert_file stubbed; return the output file names it planned."""
    seen = []
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(cli, "convert_file", lambda src, out_dir, rules, *, output_path=None, **kw: seen.append(Path(output_path).name))
    assert cli.main(args) == 0
    return sorted(seen)


@xf("B-OPS-1 [EXT #156; parent DISC-01]: colliding output names get a digest of str(source_path) (cli.py:1888), i.e. of the SPELLING of the path: "
    "the same two sources named relatively vs absolutely produce different output file names, so a re-run with another spelling creates "
    "a second set of EDFs instead of replacing the first")
def test_B_OPS_1_collision_digest_must_not_depend_on_path_spelling(tmp_path, monkeypatch):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "x.e").write_bytes(b"\x00")
    absolute = _plan_names(monkeypatch, tmp_path, ["--in", str(tmp_path / "a" / "x.e"), str(tmp_path / "b" / "x.e"), "--out", str(tmp_path / "o")])
    relative = _plan_names(monkeypatch, tmp_path, ["--in", "a/x.e", "b/x.e", "--out", "o"])
    assert all(re.fullmatch(r"x_[0-9A-F]{8}\.edf", n) for n in absolute + relative)  # collision handling itself works (pinned)
    assert absolute == relative, f"absolute {absolute} vs relative {relative}"


def test_B_OPS_2_same_input_listed_twice_is_converted_twice_pinned(tmp_path, monkeypatch):
    (tmp_path / "x.e").write_bytes(b"\x00")
    names = _plan_names(monkeypatch, tmp_path, ["--in", "x.e", "x.e", "--out", "o"])
    assert len(names) == 2 and names[0] == names[1] and re.fullmatch(r"x_[0-9A-F]{8}\.edf", names[0])
    # one source, two identical (digest-suffixed) targets: converted twice, second silently overwrites the first


@xf("B-ID-1 [NEW; parent ID/ID-02 x JSON-02, privacy]: the JSON sidecar always embeds the ABSOLUTE source_file and edf_file paths; file/folder names "
    "frequently encode identifiers, so a pseudonymised EDF header (patient rules) still ships the identifier in the sidecar. "
    "(Policy decision needed: relative/hashed paths.)")
def test_B_ID_1_sidecar_must_not_embed_absolute_source_path(tmp_path, monkeypatch):
    folder = tmp_path / "patient_ABC123"
    folder.mkdir()
    rules = tmp_path / "rules.json"
    rules.write_text(json.dumps([{"glob": "*", "PatientName": "X", "PatientID": "SUBJ01", "PatientBirthDate": ""}]))
    rc, out = run_main_events(monkeypatch, folder, [seg1hz(0, 10)], [], extra=("--json-sidecar", "--patient-json", str(rules)))
    assert rc == 0
    edf = next(out.glob("*.edf")).read_bytes()[:256]
    assert b"SUBJ01" in edf and b"ABC123" not in edf  # the EDF header IS pseudonymised (pinned)
    text = (out / "case.json").read_text()
    assert "ABC123" not in text, f"sidecar paths: {[json.loads(text)[k] for k in ('source_file', 'edf_file')]}"


def test_B_ID_2_non_string_override_in_patient_json_fails_loudly_pinned(tmp_path, monkeypatch):
    """A numeric PatientID in a patient-json rule (JSON number) is not coerced: _sanitize_subfield calls str.replace -> AttributeError,
    surfaced per file as 'Failed to convert' (exit 1 for a single file). Loud, but unvalidated input (EXT #160)."""
    rules = tmp_path / "r.json"
    rules.write_text(json.dumps([{"glob": "*", "PatientID": 12345}]))
    (tmp_path / "x").mkdir()
    rc, _out = run_main_events(monkeypatch, tmp_path / "x", [seg1hz(0, 10)], [], extra=("--patient-json", str(rules)))
    assert rc == 1


def test_B_TZ_1_wallclock_is_stamped_utc_pinned(tmp_path, monkeypatch):
    """Time zone: the OLE wall clock is treated as UTC (+00:00 in the sidecar, digits unchanged in the EDF header); there is no DST handling
    because no conversion exists.  Pinned so a change is noticed."""
    rc, out = run_main_events(monkeypatch, tmp_path, [seg1hz(0, 10)], [], extra=("--json-sidecar",))
    assert json.loads((out / "case.json").read_text())["start_time"] == "2021-05-05T08:30:00+00:00"
    assert _wall_clock(next(out.glob("*.edf"))) == ("05.05.21", "08.30.00")


def test_B_TZ_2_vendor_clock_zone_unverified():
    pytest.skip("needs the vendor viewer: for one SUMMER (DST) and one WINTER recording read the study start time shown by the vendor viewer/export "
                "and compare with the JSON start_time and EDF start time (converter stamps the OLE wall clock as +00:00 and never applies a zone); "
                "records whether the OLE value is local wall-clock or UTC and whether a DST shift appears")


def test_B_LOC_1_json_sidecar_is_ascii_safe_regardless_of_locale(tmp_path, monkeypatch):
    """_write_json_sidecar uses write_text() without an encoding, which is safe only because json.dumps escapes non-ASCII
    (ensure_ascii default).  Pinned: the file is pure ASCII and round-trips non-ASCII text."""
    text = "Ünïcode 日本 Øyne"
    rc, out = run_main_events(monkeypatch, tmp_path, [seg1hz(0, 10)], [evt(3, annotation=text)], extra=("--json-sidecar",))
    raw = (out / "case.json").read_bytes()
    assert raw.isascii()
    assert json.loads(raw)["annotations"][0]["text"] == text


# ===========================================================================
# Legacy readers (.e zero-index route and .eeg route): alternative execution paths
# ===========================================================================
@pytest.mark.parametrize("suffix", [".e", ".eeg"])
@pytest.mark.parametrize("opts", [[], ["--resample-to", "8"], ["--split-by-segment", "--json-sidecar"]])
def test_B_LEG_1_legacy_routes_end_to_end_known_answer(tmp_path, suffix, opts):
    """Real cli.main on a synthetic legacy file (header route, reader, writer, option branches): decoded EDF == raw*conv."""
    raw = np.array([[1, -2], [3, 4], [100, -100], [-32768, 32767], [0, 5], [7, 8], [9, 10], [11, 12]], "<i2")
    conv = [0.5, 2.0]
    p = LegacyBuilder(tmp_path).build(raw, conv, fs=4, name="leg" + suffix)
    out = tmp_path / "out"
    assert cli.main(["--in", str(p), "--out", str(out), *opts]) == 0
    edf = out / "leg.edf"
    assert edf.exists() and not list(out.glob("*_seg*"))  # a single legacy segment never gets a _segN suffix
    sigs = decode(edf).data_signals()
    assert [s.label for s in sigs] == ["C1", "C2"]
    truth = (raw * np.array(conv, np.float32)).T.astype(float)
    for s, t in zip(sigs, truth):
        if "--resample-to" in opts:
            assert len(s.physical) == 16 and s.spr == 8
        else:
            assert s.spr == 4 and len(s.physical) == 8
            np.testing.assert_allclose(s.physical, t, atol=0.5 * lsb_of(s) + 1e-6)


def _legacy_with_annotations(tmp_path, kinds, name="ann.e"):
    """LegacyBuilder file + annotation section id 4.  kinds: sequence of 3 (valid text annotation) or other int (unknown record type)."""
    rec3 = lambda comment: (struct.pack("<HHH3H3H3H3H", 3, 0, 0, 15, 14, 13, 2, 1, 2021, 0, 0, 0, 0, 0, 0)
                            + comment.encode().ljust(42, b"\x00") + bytes(128) + b"LOC".ljust(20, b"\x00") + bytes(72))
    payload = b"".join(rec3(f"note{i}") if k == 3 else struct.pack("<H", k) + bytes(40) for i, k in enumerate(kinds))
    raw = np.arange(8, dtype="<i2").reshape(4, 2)
    p = LegacyBuilder(tmp_path).build(raw, [1.0, 1.0], extra_locs=[(4, 30_000, len(payload))], name=name)
    img = bytearray(p.read_bytes())
    img[30_000:30_000 + len(payload)] = payload
    struct.pack_into("<h", img, 336, 1)
    struct.pack_into("<10sHHHIHH", img, 338, b"ANNOT", 0, 4, 292, len(kinds), 0, 0)
    p.write_bytes(bytes(img))
    return p


@pytest.mark.parametrize("mod", [legacy, legacy_eeg], ids=["legacy", "legacy_eeg"])
def test_B_LEG_2_legacy_annotations_parse_pinned(tmp_path, mod):
    ev = mod.read_legacy_header(_legacy_with_annotations(tmp_path, [3, 3])).Events
    assert [e.annotation for e in ev] == ["note0", "note1"]


@xf("B-LEG-2b [NEW; parent EVENT/RAW-02 legacy]: legacy _read_annotations stops at the first record type it does not know (`else: break`, "
    "legacy.py:149 / legacy_eeg.py:152) although the section table declares more records: every later annotation is lost, with no "
    "warning and no comparison of parsed vs declared record count. Whether unknown types occur in real legacy files needs a source census")
@pytest.mark.parametrize("mod", [legacy, legacy_eeg], ids=["legacy", "legacy_eeg"])
def test_B_LEG_2b_unknown_annotation_record_type_must_not_silently_truncate(tmp_path, mod, caplog):
    caplog.set_level(logging.WARNING)
    hdr_ = mod.read_legacy_header(_legacy_with_annotations(tmp_path, [3, 99, 3]))
    declared = 3
    assert len(hdr_.Events) == declared or any(r.levelno >= logging.WARNING for r in caplog.records), (
        f"{len(hdr_.Events)} of {declared} declared annotation records parsed, {len(caplog.records)} log records")


def test_B_EVT_9_video_marker_threshold_is_a_magic_count_pinned():
    """cli.py:1520-1528: 'Video Start/Stop' and 'Us. start' markers are dropped unless the file holds >= 10 video markers, so the fate of
    one marker depends on how many OTHER video markers exist (9 -> all dropped, 10 -> all kept).  Boundary pinned (EXT #151)."""
    video = "{32F2469E-6792-4CAD-8E11-B7747688BB8B}"

    def markers(n):
        return [EventItem(dateOLE=0.0, dateFraction=0.0, date=T0 + timedelta(seconds=i), duration=0.0, user="", GUID=video,
                          label="", IDStr="Video Start", segmentIndex=0) for i in range(n)]

    kept = lambda n: len(cli._adjust_events_for_gaps(markers(n), [seg1hz(0, 100)], T0))
    assert (kept(9), kept(10)) == (0, 10)
