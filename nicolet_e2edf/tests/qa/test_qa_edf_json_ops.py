"""QA: EDF/EDF+ serialization, JSON sidecar, OPS (batch/atomicity) at 8f2869f.

Conventions: CONFIRMED defect -> xfail(strict) asserting the CORRECT behaviour;
behaves-correctly / pinned behaviour -> plain test; needs real source -> skip.
Independent oracle: nicolet_e2edf/tests/qa/edf_oracle.py (raw binary decoder).
"""

from __future__ import annotations

import json
import logging
import os
import types as _types
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from nicolet_e2edf.nicolet import cli, edf_writer
from nicolet_e2edf.nicolet.edf_writer import write_edf
from nicolet_e2edf.nicolet.types import EventItem, NervusHeader, SegmentInfo
from nicolet_e2edf.tests.qa import edf_oracle as oracle

T0 = datetime(2021, 5, 5, 8, 30, 0)


def _ev(sec: float, *, label="Lbl", ident="IDX", annotation=None, duration=0.0, user="u1"):
    from datetime import timedelta

    return EventItem(
        dateOLE=0.0, dateFraction=0.0, date=T0 + timedelta(seconds=sec), duration=duration,
        user=user, GUID="{G}", label=label, IDStr=ident, annotation=annotation,
    )


def _write(tmp: Path, data, sfreq, names=None, name="o.edf", **kw):
    names = names or [f"C{i}" for i in range(np.shape(data)[1] if not isinstance(sfreq, list) else len(sfreq))]
    kw.setdefault("recording_start", T0)
    p = tmp / name
    write_edf(p, data, sfreq, names, **kw)
    return p


# ---------------------------------------------------------------- oracle self-test
def test_oracle_matches_mne_second_reader(tmp_path):
    mne = pytest.importorskip("mne")
    rng = np.random.default_rng(0)
    x = rng.normal(0, 50, (500, 2))
    p = _write(tmp_path, x, 250.0, annotations=[_ev(1.0, annotation="hello")])
    doc = oracle.decode(p)
    assert doc.problems == []
    raw = mne.io.read_raw_edf(p, preload=True, verbose="ERROR")
    for i in range(2):
        assert np.allclose(raw.get_data()[i] * 1e6, doc.signals[i].physical, atol=1e-6)
    assert any("hello" in " ".join(t) for _, _, t in doc.annotations)


def test_compliance_module_skip_is_visible():
    """test_edf_compliance.py is entirely skipped without pyedflib (module-level importorskip)."""
    try:
        import pyedflib  # noqa: F401
        pytest.skip("pyedflib present: compliance module runs")
    except ImportError:
        src = Path(__file__).parents[1].joinpath("test_edf_compliance.py").read_text()
        assert 'pytest.importorskip("pyedflib"' in src  # whole module skipped in this env


# ---------------------------------------------------------------- EDF: record geometry
def test_edf_record_size_64ch_512hz_readable_and_geometry(tmp_path):
    """Pins what is emitted: 1 s records, 64 ch x 512 Hz x 2 B = 65536 B before TAL. Readable by
    both mne and oracle (readable != compliant; see next test)."""
    mne = pytest.importorskip("mne")
    n = 512 * 2
    x = np.random.default_rng(1).normal(0, 20, (n, 64))
    p = _write(tmp_path, x, 512.0, annotations=[])
    doc = oracle.decode(p)
    assert doc.problems == []
    assert doc.record_bytes == 65536 + 2 * doc.signals[-1].spr
    assert doc.header["record_duration"].strip() == "1"
    raw = mne.io.read_raw_edf(p, preload=False, verbose="ERROR")
    assert raw.n_times == n


@pytest.mark.xfail(strict=True, reason="EDF: no 61440-byte EDF+ record-size guard; 64ch@512Hz records are 65540 B")
def test_edf_record_size_within_edfplus_limit_64ch_512hz(tmp_path):
    x = np.zeros((1024, 64)) + np.arange(64)
    p = _write(tmp_path, x, 512.0, annotations=[])
    assert oracle.decode(p).record_bytes <= 61440


def test_edf_record_size_limit_fixed_by_longer_record_reference(tmp_path):
    """Mutation sanity: with 0.5 s-style splitting not available, show a smaller geometry passes
    the same oracle assertion (32 ch @ 512 Hz)."""
    x = np.zeros((1024, 32)) + np.arange(32)
    p = _write(tmp_path, x, 512.0, annotations=[])
    assert oracle.decode(p).record_bytes <= 61440


@pytest.mark.xfail(strict=True, reason="EDF-04: many events in one record inflate EVERY record past 61440 B with only 3 channels")
def test_edf_worst_case_annotation_payload_reserved_in_every_record(tmp_path):
    ev = [_ev(2.2, annotation=f"event number {i:05d} with some text") for i in range(1500)]
    x = np.random.default_rng(2).normal(0, 5, (256 * 6, 3))
    p = _write(tmp_path, x, 256.0, annotations=ev)
    doc = oracle.decode(p)
    assert doc.problems == []
    # observed: annotation signal ~ 75 kB in EVERY one of the 6 records (6x file inflation)
    assert doc.record_bytes <= 61440


def test_edf_annotation_reservation_is_uniform_and_pinned(tmp_path):
    ev = [_ev(2.2, annotation=f"event {i}") for i in range(50)]
    x = np.random.default_rng(2).normal(0, 5, (256 * 6, 3))
    p = _write(tmp_path, x, 256.0, annotations=ev)
    doc = oracle.decode(p)
    ann = doc.signals[-1]
    assert ann.is_annotation and ann.spr > 500  # reserved for all 6 records
    assert doc.n_records_actual == 6 and doc.timekeeper_ok
    # events recovered by independent TAL parse
    texts = [t for _, _, t in doc.annotations if t]
    assert len(texts) == 50


def test_edfplus_c_without_annotations_none_writes_plain_edf(tmp_path):
    """Register hypothesis (EDF+C without annotation channel) is NOT true: annotations=None writes
    a plain EDF with blank reserved field.  (cli always passes a list so EDF+C always has a TAL signal.)"""
    p = _write(tmp_path, np.ones((256, 1)) * np.arange(256)[:, None], 256.0, annotations=None)
    doc = oracle.decode(p)
    assert doc.edfplus_kind == "" and doc.header["reserved"].strip() == ""
    assert not any(s.is_annotation for s in doc.signals)


def test_edfplus_c_with_empty_annotations_has_timekeeper_every_record(tmp_path):
    p = _write(tmp_path, np.random.default_rng(3).normal(size=(256 * 3 + 5, 1)), 256.0, annotations=[])
    doc = oracle.decode(p)
    assert doc.edfplus_kind == "EDF+C" and doc.timekeeper_ok and doc.n_records_actual == 4
    onsets = [o for o, _, t in doc.annotations]
    assert onsets == [0.0, 1.0, 2.0, 3.0]
    assert doc.signals[-1].label == "EDF Annotations"
    assert doc.signals[-1].digmin == -32768 and doc.signals[-1].digmax == 32767


def test_edf_events_event_onset_and_duration_roundtrip(tmp_path):
    p = _write(tmp_path, np.random.default_rng(4).normal(size=(256 * 5, 1)), 256.0,
               annotations=[_ev(3.25, label="L", annotation="A", duration=2.5)])
    doc = oracle.decode(p)
    hit = [a for a in doc.annotations if a[2]]
    assert hit == [(3.25, 2.5, ["L: A"])]


@pytest.mark.xfail(strict=True, reason="EDF-04N1: control chars (0x14/0x00/0x15) in event text are written into the TAL unescaped and corrupt it")
def test_edf_event_text_with_tal_delimiters_is_sanitized(tmp_path):
    p = _write(tmp_path, np.random.default_rng(5).normal(size=(256 * 3, 1)), 256.0,
               annotations=[_ev(1.0, label=None, ident=None, annotation="a\x14b\x00c\x15d")])
    doc = oracle.decode(p)
    texts = [t for _, _, t in doc.annotations if t]
    assert doc.problems == [] and len(texts) == 1 and len(texts[0]) == 1


def test_edf_event_outside_recording_is_clamped_into_edge_records(tmp_path):
    """Pins: event at +100 s in a 3 s file is stored in the LAST record with onset 100 (beyond end)."""
    p = _write(tmp_path, np.random.default_rng(6).normal(size=(256 * 3, 1)), 256.0,
               annotations=[_ev(100.0, annotation="late")])
    doc = oracle.decode(p)
    late = [a for a in doc.annotations if a[2]]
    assert late[0][0] == 100.0 and doc.n_records_actual == 3


# ---------------------------------------------------------------- EDF-03 scaling
def _max_err(doc, x, ch=0):
    return float(np.max(np.abs(doc.signals[ch].physical - x[: len(doc.signals[ch].physical), ch][: len(x)])))


def test_edf_exact_decode_error_within_half_lsb_normal_range(tmp_path):
    x = np.random.default_rng(7).uniform(-300, 300, (512, 1))
    doc = oracle.decode(_write(tmp_path, x, 256.0, annotations=[]))
    lsb = 600 / 65535
    assert np.max(np.abs(doc.signals[0].physical - x[:, 0])) <= 0.5 * lsb + 1e-3  # 3-dec bound text


def _subunit_case(tmp_path, writer=write_edf):
    x = np.linspace(-0.1, 0.1, 512)[:, None]  # 0.2 uV range
    p = tmp_path / "s.edf"
    writer(p, x, 256.0, ["C0"], recording_start=T0, annotations=[])
    doc = oracle.decode(p)
    return x, doc


@pytest.mark.xfail(strict=True, reason="EDF-03: physical_diff clamped to >=1.0 for ranges <1 uV: serialized bounds disagree with encoding -> amplitudes shrunk (factor=range)")
def test_edf_subunit_range_decodes_to_true_amplitude(tmp_path):
    x, doc = _subunit_case(tmp_path)
    assert np.max(np.abs(doc.signals[0].physical - x[:, 0])) <= 0.001


def test_edf_subunit_range_fixed_in_memory_reference_passes(tmp_path, monkeypatch):
    """Mutation sanity: drop only the np.maximum(...,1.0) clamp -> same assertion passes."""
    class _NP(_types.SimpleNamespace):
        def __getattr__(self, k):
            return getattr(np, k)

        @staticmethod
        def maximum(a, b):
            return a if (np.isscalar(b) and b == 1.0) else np.maximum(a, b)

    monkeypatch.setattr(edf_writer, "np", _NP())
    x, doc = _subunit_case(tmp_path)
    assert np.max(np.abs(doc.signals[0].physical - x[:, 0])) <= 0.001


def test_edf_subunit_range_observed_shrink_factor_pinned(tmp_path):
    x, doc = _subunit_case(tmp_path)
    # decoded span / true span == range (0.2) because scale used diff=1.0
    span = doc.signals[0].physical.max() - doc.signals[0].physical.min()
    assert span == pytest.approx(0.2 * 0.2, rel=1e-3)


def test_edf_constant_signal_gets_plus_one_range_pinned(tmp_path):
    x = np.full((256, 1), 7.0)
    doc = oracle.decode(_write(tmp_path, x, 256.0, annotations=[]))
    s = doc.signals[0]
    assert (s.physmin, s.physmax) == (7.0, 8.0)
    assert np.allclose(s.physical, 7.0)


def test_edf_constant_extreme_float32_physmax_not_greater(tmp_path):
    x = np.full((256, 1), 3.0e38, dtype=np.float32)
    p = _write(tmp_path, x, 256.0, annotations=[])
    s = oracle.decode(p).signals[0]
    assert not (s.physmax > s.physmin)  # spec requires physmax > physmin: violated (documented)


@pytest.mark.xfail(strict=True, reason="EDF-03: >8-char physical bound (>=1e8) is truncated by _pad ('100000000'->'10000000'): serialized bound off by 10x")
def test_edf_large_bound_not_truncated(tmp_path):
    x = np.linspace(0, 123456789.0, 256)[:, None]
    doc = oracle.decode(_write(tmp_path, x, 256.0, annotations=[]))
    assert doc.signals[0].physmax == pytest.approx(123456789.0, rel=1e-3)


@pytest.mark.xfail(strict=True, reason="EDF-03: bounds serialized to 8 chars (-1234.5678 -> -1234.6) while data encoded with full-precision bounds: decode error > 0.5 LSB")
def test_edf_serialized_bound_precision_exact_decode(tmp_path):
    x = np.linspace(-1234.5678, 1234.5678, 2048)[:, None]
    doc = oracle.decode(_write(tmp_path, x, 256.0, annotations=[]))
    lsb = (x.max() - x.min()) / 65535
    assert np.max(np.abs(doc.signals[0].physical - x[:, 0])) <= 0.5 * lsb + 1e-9


def test_edf_outlier_degrades_resolution_pinned(tmp_path):
    rng = np.random.default_rng(8)
    x = rng.normal(0, 10, (512, 1))
    x[100, 0] = 1e5
    doc = oracle.decode(_write(tmp_path, x, 256.0, annotations=[]))
    lsb = 1e5 / 65535
    err = np.abs(doc.signals[0].physical - x[:, 0])
    assert err.max() <= 0.5 * lsb + 1e-3 and lsb > 1.4  # LSB 1.5 uV vs typical source 0.0x uV
    assert len(np.unique(doc.signals[0].digital[x[:, 0] < 100])) < 60  # 10 uV noise collapses to few codes


@pytest.mark.xfail(strict=True, reason="EDF-03: non-finite samples silently replaced by 0.0 with no warning/log/flag")
def test_edf_nonfinite_is_not_silent(tmp_path, caplog):
    x = np.random.default_rng(9).uniform(100, 200, (256, 1))
    x[10, 0] = np.nan
    p = tmp_path / "n.edf"
    with warnings.catch_warnings(record=True) as w, caplog.at_level(logging.DEBUG):
        warnings.simplefilter("always")
        try:
            write_edf(p, x, 256.0, ["C0"], recording_start=T0, annotations=[])
            raised = False
        except ValueError:
            raised = True
    assert raised or w or caplog.records


def test_edf_nonfinite_becomes_zero_and_stretches_range_pinned(tmp_path):
    x = np.random.default_rng(9).uniform(100, 200, (256, 1))
    x[10, 0] = np.nan
    s = oracle.decode(_write(tmp_path, x, 256.0, annotations=[])).signals[0]
    assert s.physical[10] == pytest.approx(0.0, abs=0.01)
    assert s.physmin == 0.0  # fabricated 0 uV now defines the range minimum


def test_edf_pad_decodes_to_mid_scale_not_zero_asymmetric_range(tmp_path):
    """Partial last record is zero-padded in DIGITAL domain: for 10..110 uV data pad == ~60 uV."""
    mne = pytest.importorskip("mne")
    n = 256 * 4 + 100
    x = np.linspace(10, 110, n)[:, None]
    p = _write(tmp_path, x, 256.0, annotations=[])
    doc = oracle.decode(p)
    s = doc.signals[0]
    assert len(s.physical) == 256 * 5 and doc.n_records_actual == 5
    pad = s.physical[n:]
    assert len(pad) == 156
    assert np.allclose(pad, 60.0, atol=0.01)  # fabricated 60 uV, not 0 and not NaN
    raw = mne.io.read_raw_edf(p, preload=False, verbose="ERROR")
    assert raw.n_times == 256 * 5  # readers see 56 phantom samples; EDF holds no valid-extent field


# ---------------------------------------------------------------- EDF header / fields
@pytest.mark.xfail(strict=True, reason="EDF-N1: write_edf accepts fractional Hz (rounds spr, drops tail, rate mislabelled); _require_integer_sampling_rate never called; CHANGELOG says writer 'writes native fractional rates' (false); reachable via multirate branch")
def test_edf_fractional_rate_rejected_by_writer(tmp_path):
    x = np.random.default_rng(10).normal(size=(500, 1))
    with pytest.raises(ValueError):
        write_edf(tmp_path / "f.edf", x, 256.4, ["C0"], recording_start=T0, annotations=[])


def test_edf_fractional_rate_effective_rate_changes_pinned(tmp_path):
    x = np.random.default_rng(10).normal(size=(2564, 1))  # 10.0 s at 256.4 Hz
    p = _write(tmp_path, x, 256.4, annotations=[])
    doc = oracle.decode(p)
    assert doc.signals[0].spr == 256
    # declared 256 Hz (true 256.4): 10 records x 256 = 2560 < 2564 -> last 4 samples silently DROPPED
    assert doc.n_records_actual == 10 and len(doc.signals[0].physical) == 2560 < len(x)
    assert np.allclose(doc.signals[0].physical[:2560], x[:2560, 0], atol=0.01)


@pytest.mark.xfail(strict=True, reason="EDF-N2: >80-char patient/recording fields truncated mid-way, losing sex/birthdate/name subfields -> invalid EDF+ identification")
def test_edf_long_ids_keep_structured_subfields(tmp_path):
    p = _write(tmp_path, np.zeros((256, 1)) + np.arange(256)[:, None], 256.0, annotations=[],
               patient_meta={"PatientID": "P" * 100, "PatientName": "A B", "PatientSex": "F",
                             "StudyDescription": "S" * 90})
    doc = oracle.decode(p)
    assert len(doc.header["patient"].split()) >= 4
    assert doc.header["recording"].split()[0] == "Startdate" and len(doc.header["recording"].split()) >= 5


def test_edf_unicode_is_silently_dropped_pinned(tmp_path):
    p = _write(tmp_path, np.arange(256.0)[:, None], 256.0, names=["ØåFz"], annotations=[],
               patient_meta={"PatientName": "Søren", "PatientID": "ID1"})
    doc = oracle.decode(p)
    assert doc.problems == []
    assert doc.signals[0].label == "Fz"
    assert doc.header["patient"].split()[3] == "Sren"


@pytest.mark.xfail(strict=True, reason="EDF-N3: labels truncated to 16 chars after disambiguation -> duplicate EDF labels")
def test_edf_labels_unique_after_truncation(tmp_path):
    names = ["A_VERY_LONG_LABEL_1", "A_VERY_LONG_LABEL_2"]
    p = _write(tmp_path, np.arange(256.0)[:, None] * np.ones((1, 2)), 256.0, names=names, annotations=[])
    labels = [s.label for s in oracle.decode(p).data_signals()]
    assert len(set(labels)) == 2


def test_edf_header_fields_widths_numeric_and_counts(tmp_path):
    p = _write(tmp_path, np.random.default_rng(11).normal(size=(700, 3)), 250.0, annotations=[_ev(1, annotation="x")],
               patient_meta={"PatientID": "A1", "PatientSex": "male", "PatientBirthDate": "1980-02-03"})
    doc = oracle.decode(p)
    assert doc.problems == []
    assert len(p.read_bytes()) == int(doc.header["header_bytes"]) + doc.n_records_actual * doc.record_bytes
    assert doc.header["startdate"].strip() == "05.05.21" and doc.header["starttime"].strip() == "08.30.00"
    assert doc.header["patient"].startswith("A1 M 03-FEB-1980 ")
    assert doc.header["recording"].startswith("Startdate 05-MAY-2021 ")
    assert doc.n_records_actual == 3  # 2.8 s -> ceil


def test_edf_year_before_1985_two_digit_clip_pinned(tmp_path):
    p = _write(tmp_path, np.arange(256.0)[:, None], 256.0, annotations=[], recording_start=datetime(1984, 6, 1))
    doc = oracle.decode(p)
    assert doc.header["startdate"].strip() == "01.06.84"  # EDF clip 85..99->19xx, 00..84->20xx: reads as 2084
    assert "01-JUN-1984" in doc.header["recording"]  # EDF+ full year preserved here


def test_edf_mixed_rate_native_roundtrip_and_zero_pad(tmp_path):
    a = np.random.default_rng(12).normal(0, 30, 1000)
    b = np.random.default_rng(13).normal(0, 30, 125)
    p = tmp_path / "m.edf"
    write_edf(p, [a, b], [250.0, 25.0], ["A", "B"], recording_start=T0, annotations=[])
    doc = oracle.decode(p)
    assert doc.problems == [] and doc.n_records_actual == 5  # b (5 s) drives the record count
    assert [s.spr for s in doc.data_signals()] == [250, 25]
    assert np.max(np.abs(doc.signals[0].physical[:1000] - a)) < 0.01
    assert np.max(np.abs(doc.signals[1].physical[:125] - b)) < 0.01
    assert len(doc.signals[0].physical) == 1250 and np.allclose(doc.signals[0].physical[1000:], doc.signals[0].physical[1000])


def test_edf_mixed_rate_short_channel_loses_tail_if_rate_mismatched(tmp_path):
    """Channel b: 125 samples @25 Hz = 5 s but a is 4 s -> 5 records needed; check data not truncated."""
    a = np.random.default_rng(12).normal(0, 30, 1000)
    b = np.random.default_rng(13).normal(0, 30, 125)
    p = tmp_path / "m.edf"
    write_edf(p, [a, b], [250.0, 25.0], ["A", "B"], recording_start=T0, annotations=None)
    doc = oracle.decode(p)
    assert doc.n_records_actual == 5
    assert np.max(np.abs(doc.signals[1].physical[:125] - b)) < 0.01


# ---------------------------------------------------------------- OPS helpers
def _fake_env(monkeypatch, tmp_path, names=("C3",), data=None, fs=128.0, events=(), nseg=1,
              chinfo=None, excluded=(), multirate=None):
    nch = len(names)
    data = data if data is not None else np.tile(np.arange(256.0), (nch, 1)) * 1.0
    h = NervusHeader(filename=tmp_path / "case.e")
    h.matchingChannels = list(range(1, nch + 1))
    h.targetSamplingRate = fs
    h.Segments = [
        SegmentInfo(dateOLE=0.0, date=T0 + __import__("datetime").timedelta(seconds=300 * i), duration=data.shape[1] / fs,
                    chName=list(names), refName=["REF"] * nch, samplingRate=np.array([fs] * nch),
                    scale=np.ones(nch), sampleCount=np.array([data.shape[1]] * nch))
        for i in range(nseg)
    ]
    if chinfo is not None:
        h.ChannelInfo = chinfo
    h.excludedChannels = list(excluded)
    h.startDateTime = T0
    h.Events = list(events)
    monkeypatch.setattr(cli, "read_nervus_header", lambda p, **k: ({"Fs": fs}, h))
    monkeypatch.setattr(cli, "read_nervus_data", lambda p, hh, channels=None, begsample=None, endsample=None: data.astype(np.float32))
    monkeypatch.setattr(cli, "_read_segment_waveform", lambda p, hh, ch, i: data.T.astype(np.float32) + 1000 * i)
    if multirate is not None:
        monkeypatch.setattr(cli, "_sampling_rate_variation", lambda hh, ch: (True, False))
        monkeypatch.setattr(cli, "_read_channels_native_multirate", lambda p, hh, ch: multirate)
    return h


def _src(tmp_path, name="case.e"):
    p = tmp_path / name
    p.write_bytes(b"\x00")
    return p


# ---------------------------------------------------------------- OPS
def test_ops_partial_batch_failure_exit_code_pinned(monkeypatch, tmp_path):
    _fake_env(monkeypatch, tmp_path)
    good, bad = _src(tmp_path, "good.e"), _src(tmp_path, "bad.e")
    real = cli.convert_file

    def _cf(inp, *a, **k):
        if inp.name == "bad.e":
            raise RuntimeError("boom")
        return real(inp, *a, **k)

    monkeypatch.setattr(cli, "convert_file", _cf)
    rc = cli.main(["--in", str(good), str(bad), "--out", str(tmp_path / "out")])
    assert (tmp_path / "out" / "good.edf").exists() and not (tmp_path / "out" / "bad.edf").exists()
    assert rc == 0  # observed (defect OPS): partial failure reported as success


@pytest.mark.xfail(strict=True, reason="OPS: exit code is 0 when >=1 file converted although others failed")
def test_ops_partial_batch_failure_must_be_nonzero(monkeypatch, tmp_path):
    _fake_env(monkeypatch, tmp_path)
    good, bad = _src(tmp_path, "good.e"), _src(tmp_path, "bad.e")
    real = cli.convert_file
    monkeypatch.setattr(cli, "convert_file", lambda inp, *a, **k: (_ for _ in ()).throw(RuntimeError("x")) if inp.name == "bad.e" else real(inp, *a, **k))
    assert cli.main(["--in", str(good), str(bad), "--out", str(tmp_path / "out")]) != 0


def test_ops_partial_batch_nonzero_reference_passes(monkeypatch, tmp_path):
    """Mutation sanity: a 3-line reference main loop that tracks failures returns nonzero."""
    _fake_env(monkeypatch, tmp_path)
    good, bad = _src(tmp_path, "good.e"), _src(tmp_path, "bad.e")
    fails = 0
    for p in (good, bad):
        try:
            if p.name == "bad.e":
                raise RuntimeError
            cli.convert_file(p, tmp_path / "out", [], output_path=tmp_path / "out" / (p.stem + ".edf"))
        except Exception:
            fails += 1
    assert (1 if fails else 0) != 0


def _interrupting_build(monkeypatch, fail_at=3):
    real = edf_writer._build_annotation_signal
    state = {"n": 0}

    def _b(*a, **k):
        state["n"] += 1
        if state["n"] == fail_at:
            raise OSError("disk full (simulated)")
        return real(*a, **k)

    monkeypatch.setattr(edf_writer, "_build_annotation_signal", _b)


def _good_then_interrupted(tmp_path, monkeypatch, writer):
    dest = tmp_path / "d.edf"
    x = np.random.default_rng(14).normal(size=(256 * 6, 2))
    write_edf(dest, x, 256.0, ["A", "B"], recording_start=T0, annotations=[])
    good = dest.read_bytes()
    _interrupting_build(monkeypatch)
    with pytest.raises(OSError):
        writer(dest, x * 2, 256.0, ["A", "B"], recording_start=T0, annotations=[])
    return good, dest


@pytest.mark.xfail(strict=True, reason="OPS: edf_writer.py:515 opens destination directly; interrupted rewrite destroys previous good EDF and leaves truncated file")
def test_ops_interrupted_write_preserves_previous_file(tmp_path, monkeypatch):
    good, dest = _good_then_interrupted(tmp_path, monkeypatch, write_edf)
    assert dest.read_bytes() == good


def test_ops_interrupted_write_leaves_truncated_file_observed(tmp_path, monkeypatch):
    good, dest = _good_then_interrupted(tmp_path, monkeypatch, write_edf)
    after = dest.read_bytes()
    doc_hdr_n = int(after[236:244])
    assert doc_hdr_n == 6 and len(after) < len(good)  # header claims 6 records, body is partial
    oracle_problems = oracle.decode(dest).problems
    assert any("n_records" in p or "whole number" in p for p in oracle_problems)


def test_ops_interrupted_write_atomic_reference_passes(tmp_path, monkeypatch):
    def atomic(dest, *a, **k):
        tmp = Path(str(dest) + ".part")
        try:
            write_edf(tmp, *a, **k)
            os.replace(tmp, dest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    good, dest = _good_then_interrupted(tmp_path, monkeypatch, atomic)
    assert dest.read_bytes() == good


def test_ops_second_invocation_silently_overwrites_same_output_name(monkeypatch, tmp_path):
    _fake_env(monkeypatch, tmp_path, data=np.tile(np.arange(256.0), (1, 1)))
    a = tmp_path / "A" / "case.e"
    b = tmp_path / "B" / "case.e"
    for p in (a, b):
        p.parent.mkdir()
        p.write_bytes(b"\x00")
    out = tmp_path / "out"
    assert cli.main(["--in", str(a), "--out", str(out), "--json-sidecar"]) == 0
    first = (out / "case.edf").read_bytes()
    _fake_env(monkeypatch, tmp_path, data=np.tile(np.arange(256.0) * 3, (1, 1)))
    assert cli.main(["--in", str(b), "--out", str(out), "--json-sidecar"]) == 0
    assert (out / "case.edf").read_bytes() != first  # overwritten: no refusal, no warning, no provenance of A kept
    assert json.loads((out / "case.json").read_text())["source_file"].endswith(os.path.join("B", "case.e"))


@pytest.mark.xfail(strict=True, reason="OPS: JSON sidecar written non-atomically after EDF; failure leaves EDF without JSON (and exit code 0 for others)")
def test_ops_json_failure_leaves_no_orphan_edf(monkeypatch, tmp_path):
    _fake_env(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "_write_json_sidecar", lambda *a, **k: (_ for _ in ()).throw(OSError("ro fs")))
    out = tmp_path / "out"
    cli.main(["--in", str(_src(tmp_path)), "--out", str(out), "--json-sidecar"])
    assert not (out / "case.edf").exists() or (out / "case.json").exists()


def test_ops_json_write_is_direct_write_text(monkeypatch, tmp_path):
    """Pins cli.py:1498 behaviour: sidecar path written in place (no temp+rename)."""
    src = Path(cli.__file__).read_text()
    assert "sidecar_path.write_text(json.dumps(payload, indent=2))" in src
    assert "os.replace" not in src and ".part" not in src


# ---------------------------------------------------------------- JSON-02
def _json_run(monkeypatch, tmp_path, extra=(), **env):
    h = _fake_env(monkeypatch, tmp_path, **env)
    out = tmp_path / "out"
    assert cli.main(["--in", str(_src(tmp_path)), "--out", str(out), "--json-sidecar", *extra]) == 0
    return h, out


def test_json02_matches_edf_for_simple_single_rate(monkeypatch, tmp_path):
    ev = [_ev(1.0, label="L", ident="I", annotation="note", duration=1.0)]
    _, out = _json_run(monkeypatch, tmp_path, names=("C3", "C4"), data=np.random.default_rng(15).normal(0, 20, (2, 300)), events=ev)
    j = json.loads((out / "case.json").read_text())
    d = oracle.decode(out / "case.edf")
    assert j["sampling_rate_hz"] == d.data_signals()[0].spr == 128
    assert j["channel_count"] == len(d.data_signals()) == 2
    assert j["sample_count"] == 300 and j["duration_seconds"] == pytest.approx(300 / 128)
    assert [c["name"] for c in j["channels"]] == [s.label for s in d.data_signals()]


@pytest.mark.xfail(strict=True, reason="JSON-02: scalar sampling_rate_hz (first channel) and max sample_count with no per-channel rate/count in multi-rate export")
def test_json02_multirate_has_per_channel_rate_and_count(monkeypatch, tmp_path):
    a, b = np.random.default_rng(16).normal(0, 20, 1000), np.random.default_rng(17).normal(0, 20, 125)
    mr = ([a.astype(np.float32), b.astype(np.float32)], [250.0, 25.0])
    _, out = _json_run(monkeypatch, tmp_path, names=("A", "B"), fs=250.0, data=np.zeros((2, 10)), multirate=mr)
    j = json.loads((out / "case.json").read_text())
    d = oracle.decode(out / "case.edf")
    assert [s.spr for s in d.data_signals()] == [250, 25]
    rates = [c.get("sampling_rate_hz") for c in j["channels"]]
    counts = [c.get("sample_count") for c in j["channels"]]
    assert rates == [250.0, 25.0] and counts == [1000, 125]


def test_json02_multirate_scalar_rate_observed(monkeypatch, tmp_path):
    a, b = np.random.default_rng(16).normal(0, 20, 1000), np.random.default_rng(17).normal(0, 20, 125)
    mr = ([a.astype(np.float32), b.astype(np.float32)], [250.0, 25.0])
    _, out = _json_run(monkeypatch, tmp_path, names=("A", "B"), fs=250.0, data=np.zeros((2, 10)), multirate=mr)
    j = json.loads((out / "case.json").read_text())
    assert j["sampling_rate_hz"] == 250.0 and j["sample_count"] == 1000 and "sampling_rate_hz" not in j["channels"][1]
    assert j["duration_seconds"] == 4.0  # second channel's own duration is 5.0 s: not represented


def test_json02_multirate_slow_fractional_channel_cli_reachable(monkeypatch, tmp_path):
    """EDF-N1 via cli: only first channel's Fs is integer-checked; 2nd channel 2.5 Hz is rounded to 2 spr."""
    a, b = np.arange(512.0, dtype=np.float32), np.arange(5.0, dtype=np.float32)
    mr = ([a, b], [256.0, 2.5])
    _, out = _json_run(monkeypatch, tmp_path, names=("A", "B"), fs=256.0, data=np.zeros((2, 10)), multirate=mr)
    d = oracle.decode(out / "case.edf")
    assert d.data_signals()[1].spr == 2  # 2.5 Hz declared as 2 Hz, no error, JSON keeps first rate only


@pytest.mark.xfail(strict=True, reason="JSON-02: JSON channel names are pre-serialization (untruncated) and differ from EDF labels")
def test_json02_names_match_edf_labels(monkeypatch, tmp_path):
    _, out = _json_run(monkeypatch, tmp_path, names=("ABCDEFGHIJKLMNOPQRSTUV",))
    j = json.loads((out / "case.json").read_text())
    d = oracle.decode(out / "case.edf")
    assert [c["name"] for c in j["channels"]] == [s.label for s in d.data_signals()]


@pytest.mark.xfail(strict=True, reason="JSON-02: excluded_channels comes from header match mask, not the channels actually dropped (ChannelInfo bOn=False)")
def test_json02_excluded_channels_reflect_actual_export(monkeypatch, tmp_path):
    info = [{"bOn": True}, {"bOn": False}, {"bOn": True}]
    _, out = _json_run(monkeypatch, tmp_path, names=("A", "B", "C"), chinfo=info, excluded=[],
                       data=np.tile(np.arange(256.0), (3, 1)))
    j = json.loads((out / "case.json").read_text())
    d = oracle.decode(out / "case.edf")
    assert len(d.data_signals()) == 2  # channel 2 really dropped
    assert 2 in j["excluded_channels"]


@pytest.mark.xfail(strict=True, reason="JSON-02: n_segments is the full original count and no segment index in split-by-segment sidecars")
def test_json02_split_output_identifies_its_segment(monkeypatch, tmp_path):
    _, out = _json_run(monkeypatch, tmp_path, extra=("--split-by-segment",), nseg=2)
    j2 = json.loads((out / "case_seg2.json").read_text())
    assert (out / "case_seg2.edf").exists()
    assert j2.get("segment_index") == 2 or j2["n_segments"] == 1


def test_json02_split_observed_n_segments_full_and_start_per_segment(monkeypatch, tmp_path):
    _, out = _json_run(monkeypatch, tmp_path, extra=("--split-by-segment",), nseg=2)
    j1 = json.loads((out / "case_seg1.json").read_text())
    j2 = json.loads((out / "case_seg2.json").read_text())
    assert j1["n_segments"] == j2["n_segments"] == 2
    assert j2["start_time"] == "2021-05-05T08:35:00"
    d2 = oracle.decode(out / "case_seg2.edf")
    assert d2.header["starttime"].strip() == "08.35.00"
    assert d2.signals[0].physical[0] == pytest.approx(1000.0, abs=0.1)  # right segment data in right file


@pytest.mark.xfail(strict=True, reason="JSON-02: annotation-bearing events lose ID/label in JSON; no event keeps user")
def test_json02_text_event_keeps_id_label_user(monkeypatch, tmp_path):
    ev = [_ev(1.0, label="LBL", ident="IDX", annotation="note", user="tech7")]
    _, out = _json_run(monkeypatch, tmp_path, events=ev)
    a = json.loads((out / "case.json").read_text())["annotations"][0]
    assert a.get("type") == "IDX" and a.get("label") == "LBL" and a.get("user") == "tech7"


def test_json02_event_inventory_counts_vs_edf_observed(monkeypatch, tmp_path):
    ev = [_ev(1.0, label="L", ident="I", annotation="note"),
          _ev(2.0, label="-", ident="UNKNOWN"),  # noise filtered out of JSON only
          _ev(3.0, label="Sys", ident="SYS")]
    _, out = _json_run(monkeypatch, tmp_path, events=ev)
    j = json.loads((out / "case.json").read_text())
    d = oracle.decode(out / "case.edf")
    edf_events = [a for a in d.annotations if a[2]]
    # UNKNOWN/'-' event is absent from both (dropped upstream of the writer): inventories agree here
    assert j["annotation_count"] + j["event_count"] == 2
    assert len(edf_events) == 2


# ---------------------------------------------------------------- VAL / docs
@pytest.mark.skip(reason="needs Computerome: VAL-01/VAL-02 (unrecovered register text; cannot characterise from code)")
def test_val01_val02_unrecovered():
    pass


@pytest.mark.skip(reason="needs Computerome: VAL-03 pairing refusal counts (see report spec)")
def test_val03_pairing_refusal_counts():
    pass


def test_docs_claims_vs_behaviour(tmp_path):
    root = Path(__file__).parents[3]
    changelog = (root / "CHANGELOG.md").read_text()
    # CHANGELOG: "the PSG revision deliberately writes native fractional rates" and keeps a known-failing test.
    assert "deliberately writes native fractional rates" in changelog
    # Behaviour: no fractional rate is written; header declares round(rate) samples per 1 s record (rate mislabelled,
    # tail samples dropped; see test_edf_fractional_rate_effective_rate_changes_pinned).
    p = _write(tmp_path, np.arange(2564.0)[:, None], 256.4, annotations=[])
    d = oracle.decode(p)
    assert d.signals[0].spr == 256 and d.header["record_duration"].strip() == "1"
    # edf_writer docstring claim: 1-second records "stay well under size limits" is false for 64ch@512Hz
    assert "well under size limits" in Path(edf_writer.__file__).read_text()
    assert 64 * 512 * 2 > 61440
    # CHANGELOG "Not verified by this release" statement for 0.4.0 vectorised writer is present (cannot verify here)
    assert "Not verified by this release" in changelog
