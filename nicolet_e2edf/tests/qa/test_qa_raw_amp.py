"""QA: raw sample decoding, calibration and EDF amplitude (RAW-01/02, CAL-01, IO,
AMP-1/AMP-2, UNIT, ECG, PAD data path, legacy calibration).

Pinned release 8f2869f.  Conventions:
  * plain test            -> behaviour verified / pinned as coded
  * xfail(strict=True)    -> CONFIRMED defect; the test asserts the CORRECT
                             behaviour and will flip to XPASS (fail) when fixed
  * skip("needs Computerome") -> hypothesis needing real source data

The independent oracle (edf_oracle.decode) parses the EDF header text and int16
records without edf_writer/mne/pyedflib.
"""

from __future__ import annotations

import inspect
import json
import struct
import types as pytypes
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from nicolet_e2edf.nicolet import cli, edf_writer, header as hdr_mod, legacy, legacy_eeg
from nicolet_e2edf.nicolet.data import _lookup_static_index, read_nervus_data
from nicolet_e2edf.nicolet.edf_writer import write_edf
from nicolet_e2edf.nicolet.types import (
    MainIndexEntry,
    NervusHeader,
    SegmentInfo,
    StaticPacket,
    TSEntry,
)
from nicolet_e2edf.tests.qa.edf_oracle import decode

COALESCE = [False, True]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def lsb_of(sig) -> float:
    return (sig.physmax - sig.physmin) / (sig.digmax - sig.digmin)


def max_err(sig, truth: np.ndarray) -> float:
    return float(np.max(np.abs(sig.physical[: len(truth)] - np.asarray(truth, float))))


def half_lsb_ok(sig, truth) -> bool:
    return max_err(sig, truth) <= 0.5 * lsb_of(sig) * (1 + 1e-6) + 1e-12


def write_one(tmp_path: Path, x, fs=None, writer=write_edf, dtype=np.float64, name="a.edf"):
    x = np.asarray(x, dtype=dtype).reshape(-1, 1)
    out = tmp_path / name
    writer(out, x, float(len(x)) if fs is None else fs, ["C1"])
    doc = decode(out)
    return doc, doc.data_signals()[0], x[:, 0].astype(np.float64)


def write_native(tmp_path: Path, arrays, rates, writer=write_edf, name="n.edf"):
    out = tmp_path / name
    writer(out, [np.asarray(a, np.float32) for a in arrays], list(rates), [f"C{i+1}" for i in range(len(arrays))])
    return decode(out)


def fixed_writer():
    """Build an in-memory copy of edf_writer with the upstream 0.4.3 AMP fix applied
    (mutation sanity: proves the AMP tests are satisfiable and not bad tests)."""
    src = inspect.getsource(edf_writer)
    helper = '''
def _edf_header_float(value, length=8):
    return float(_format_float(float(value), length).decode("ascii").strip())


def _edf_physical_bound(value, *, lower):
    text = _format_float(float(value), 8).decode("ascii").strip()
    stored = float(text)
    needs = stored > value if lower else stored < value
    if not needs:
        return stored
    decimals = len(text.partition(".")[2]) if "." in text else 0
    step = 10.0 ** -decimals
    direction = -1.0 if lower else 1.0
    for _ in range(4):
        stored = _edf_header_float(stored + direction * step)
        if (lower and stored <= value) or (not lower and stored >= value):
            return stored
    raise ValueError("Unable to represent an outward EDF physical bound")


def _channel_label('''
    assert src.count("\ndef _channel_label(") == 1
    src = src.replace("\ndef _channel_label(", helper, 1)
    old = "    physical_diff = np.maximum(physical_max - physical_min, 1.0)\n"
    new = (
        "    physical_min = np.asarray([_edf_physical_bound(v, lower=True) for v in physical_min])\n"
        "    physical_max = np.asarray([_edf_physical_bound(v, lower=False) for v in physical_max])\n"
        "    equal_mask = physical_min == physical_max\n"
        "    if np.any(equal_mask):\n"
        "        physical_max = np.where(equal_mask, physical_min + 1.0, physical_max)\n"
        "    physical_diff = physical_max - physical_min\n"
    )
    assert src.count(old) == 1
    src = src.replace(old, new, 1)
    mod = pytypes.ModuleType("nicolet_e2edf.nicolet._edf_writer_fixed")
    mod.__package__ = "nicolet_e2edf.nicolet"
    mod.__file__ = edf_writer.__file__
    exec(compile(src, "edf_writer_fixed", "exec"), mod.__dict__)
    return mod.write_edf


# ---------------------------------------------------------------------------
# AMP-1  (CONFIRMED, silent-corruption): physical span floored at 1 for encoding,
# but the true (<1) span is declared in the header -> amplitude squashed by `span`.
# edf_writer.py:421-435 (`np.maximum(physical_max - physical_min, 1.0)` at 435)
# ---------------------------------------------------------------------------
AMP1 = pytest.mark.xfail(strict=True, reason="AMP-1: encoding span floored at 1.0 while header declares true span<1; decoded amplitude scaled by the span")


@AMP1
@pytest.mark.parametrize("span", [0.023, 0.3, 0.99])
def test_amp1_subunit_span_uniform_path(tmp_path, span):
    # upstream test_subunit_uv_round_trip_within_half_lsb (ported; oracle instead of pyedflib)
    _doc, sig, truth = write_one(tmp_path, np.linspace(0, span, 8), 8.0)
    assert 0 < sig.physmax - sig.physmin < 1.0
    assert half_lsb_ok(sig, truth), (max_err(sig, truth), lsb_of(sig))


@AMP1
def test_amp1_subunit_span_native_path(tmp_path):
    # native path (different per-channel rates)
    a = np.linspace(-0.4, -0.1, 8)
    b = np.arange(16.0)
    doc = write_native(tmp_path, [a, b], [8.0, 16.0])
    sa = doc.data_signals()[0]
    assert half_lsb_ok(sa, a.astype(np.float32).astype(np.float64)), max_err(sa, a)


def test_amp1_quantified_amplitude_ratio_equals_span(tmp_path):
    """Pin the measured defect: decoded peak-to-peak == true p2p * span (span<1)."""
    for span in (0.023, 0.3, 0.99):
        _d, sig, truth = write_one(tmp_path, np.linspace(0, span, 8), 8.0)
        ratio = np.ptp(sig.physical[:8]) / np.ptp(truth)
        assert ratio == pytest.approx(sig.physmax - sig.physmin, rel=1e-3)
        assert ratio < 1.0
    # worst absolute error for span 0.3 is 70% of the signal amplitude
    _d, sig, truth = write_one(tmp_path, np.linspace(0, 0.3, 8), 8.0)
    assert max_err(sig, truth) == pytest.approx(0.21, abs=1e-3)


def test_amp1_span_ge_1_is_unaffected(tmp_path):
    """Normal EEG-sized channel: floor never triggers; within half an LSB + header rounding."""
    x = np.linspace(-200, 200, 16)
    _d, sig, truth = write_one(tmp_path, x, 16.0)
    assert half_lsb_ok(sig, truth)


def test_amp1_constant_channel_forced_unit_span(tmp_path):
    # upstream test_constant_channel_still_decodes
    _d, sig, truth = write_one(tmp_path, np.full(8, 12.5), 8.0)
    assert sig.physmax - sig.physmin == 1.0
    assert half_lsb_ok(sig, truth)


def test_amp1_annotation_channel_header_and_bytes(tmp_path):
    # upstream test_annotation_channel_header_and_bytes_unchanged (golden bytes from 0.4.2)
    from nicolet_e2edf.nicolet.types import EventItem

    data = np.array([[100.0], [-50.0], [200.0], [0.0]])
    start = datetime(2020, 1, 2, 3, 4, 5)
    ev = EventItem(dateOLE=0.0, dateFraction=0.0, date=start, duration=0.0, user="test",
                   GUID="{TEST}", label="TestEvent", IDStr="Event", annotation="hello")
    out = tmp_path / "ann.edf"
    write_edf(out, data, 4.0, ["C3"], recording_start=start, annotations=[ev])
    doc = decode(out)
    assert (doc.signals[1].physmin, doc.signals[1].physmax) == (-1.0, 1.0)
    payload = out.read_bytes()
    assert payload[256 + 2 * 256 + 8:].hex() == (
        "2b301414002b302e30303030303014546573744576656e743a2068656c6c6f140000"
    )


def test_amp1_mutation_sanity_upstream_fix_passes(tmp_path):
    """The identical assertions pass against a hand-patched in-memory writer."""
    fixed = fixed_writer()
    for span in (0.023, 0.3, 0.99):
        _d, sig, truth = write_one(tmp_path, np.linspace(0, span, 8), 8.0, writer=fixed, name=f"f{span}.edf")
        assert half_lsb_ok(sig, truth)
    a = np.linspace(-0.4, -0.1, 8)
    doc = write_native(tmp_path, [a, np.arange(16.0)], [8.0, 16.0], writer=fixed, name="fn.edf")
    assert half_lsb_ok(doc.data_signals()[0], a.astype(np.float32).astype(np.float64))


def test_amp1_header_screen_is_not_proof():
    pytest.skip("needs Computerome: AMP-1 exposure screen; see report (parse physmin/physmax of converted EDFs; count channels with 0<span<1)")


# ---------------------------------------------------------------------------
# AMP-2  (CONFIRMED): the header bounds written (8-char field, 3 decimals, or 1
# decimal / integer for wide values, truncation by _pad) differ from the in-memory
# bounds used for encoding.  edf_writer.py:121-140, 469-470 vs 421-435.
# ---------------------------------------------------------------------------
AMP2 = pytest.mark.xfail(strict=True, reason="AMP-2: encoding uses unrounded bounds, header stores rounded/truncated 8-char bounds; decode error exceeds 0.5 LSB")

AMP2_CASES = {
    "upstream_10.0004": [10.0004, 11.0, 12.34567, 10.5],
    "upstream_large_neg": [-14097.13603971, -13605.90261275, -13690.65661762, -14042.91978912],
    "neg_1234.5432": [-1234.5432, 0.0, 500.1234, 10.0],
}


@AMP2
@pytest.mark.parametrize("case", sorted(AMP2_CASES))
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_amp2_decode_within_half_lsb_of_exact_header_bounds(tmp_path, case, dtype):
    _d, sig, truth = write_one(tmp_path, AMP2_CASES[case], 4.0, dtype=dtype)
    assert half_lsb_ok(sig, truth), (case, max_err(sig, truth), lsb_of(sig))


def test_amp2_quantified_error_bound(tmp_path):
    """Pin the measured relation: err <= 0.5*lsb + |d_min| + |d_span| (the header
    rounding), and for a typical 300 uV-span channel the extra term is <= ~0.001 uV
    (<~20% of an LSB).  Wide / negative-thousand ranges lose decimals (1 decimal)."""
    rng = np.random.default_rng(0)
    worst_ratio = 0.0
    for scale in (50, 200, 1000, 5000):
        x = rng.normal(0, scale, 512)
        _d, sig, truth = write_one(tmp_path, x, 512.0, name=f"q{scale}.edf")
        dmin = abs(sig.physmin - truth.min())
        dspan = abs((sig.physmax - sig.physmin) - (truth.max() - truth.min()))
        err = max_err(sig, truth)
        assert err <= 0.5 * lsb_of(sig) + dmin + dspan + 1e-9
        worst_ratio = max(worst_ratio, err / lsb_of(sig))
    # >0.5 LSB (not exact-half-LSB) is observed for at least one realistic channel
    assert worst_ratio > 0.5


@AMP2
def test_amp2_header_pmin_lt_pmax_when_span_below_rounding(tmp_path):
    """Span 1e-5 uV: both bounds serialise to '0' -> pmin == pmax (invalid EDF, zero scale)."""
    _d, sig, _t = write_one(tmp_path, np.linspace(0, 1e-5, 8), 8.0)
    assert sig.physmin < sig.physmax


@AMP2
@pytest.mark.parametrize("lo,hi", [(0.0, 1e8), (-2e7, 2e7), (1e9, 1e9 + 3)])
def test_amp2_8char_width_truncation_corrupts_bounds(tmp_path, lo, hi):
    """_format_float falls back to str(int(v)) and _pad silently truncates to 8
    chars: 1e8 -> '10000000' (x0.1), -2e7 -> '-2000000'.  Decoded amplitude is wrong
    by orders of magnitude with no error."""
    x = np.linspace(lo, hi, 16)
    _d, sig, truth = write_one(tmp_path, x, 16.0)
    assert half_lsb_ok(sig, truth) or max_err(sig, truth) < 0.01 * (hi - lo), (
        sig.physmin_text, sig.physmax_text, max_err(sig, truth))


def test_amp2_width_truncation_measured(tmp_path):
    """Pin exact observed truncation text and thresholds (+/- sides differ)."""
    for v, text in [(1e8, "10000000"), (-1e7, "-1000000"), (123456789.0, "12345678")]:
        assert edf_writer._format_float(v, 8).decode().strip() == text
    # largest values that still fit
    assert edf_writer._format_float(99999999.0, 8).decode().strip() == "99999999"
    assert edf_writer._format_float(-9999999.0, 8).decode().strip() == "-9999999"
    # 3 decimals preserved only while len<=8: 4 digits positive / 3 digits negative
    assert edf_writer._format_float(1234.5678, 8).decode().strip() == "1234.568"
    assert edf_writer._format_float(-1234.5678, 8).decode().strip() == "-1234.6"
    assert edf_writer._format_float(-1234.5432, 8).decode().strip() == "-1234.5"  # inward for a min


def test_amp2_mutation_sanity_upstream_fix_passes(tmp_path):
    fixed = fixed_writer()
    for name, case in AMP2_CASES.items():
        for dtype in (np.float64, np.float32):
            _d, sig, truth = write_one(tmp_path, case, 4.0, writer=fixed, dtype=dtype, name=f"{name}{dtype.__name__}.edf")
            assert half_lsb_ok(sig, truth), (name, dtype)


def test_amp2_upstream_fix_does_not_cover_width_truncation(tmp_path):
    """Finding: the upstream 0.4.3 fix still truncates 9+ char bounds (1e8)."""
    fixed = fixed_writer()
    try:
        _d, sig, truth = write_one(tmp_path, np.linspace(0, 1e8, 16), 16.0, writer=fixed, name="w.edf")
    except ValueError:
        return  # raising is acceptable (loud)
    assert not half_lsb_ok(sig, truth)


# ---------------------------------------------------------------------------
# UNIT (CONFIRMED metadata / needs source): all signals 'uV', empty transducer/prefilter
# edf_writer.py:464-475
# ---------------------------------------------------------------------------
def test_unit_all_signals_uv_and_blank_transducer_prefilter(tmp_path):
    assert "unit" not in " ".join(inspect.signature(write_edf).parameters)
    doc = write_native(tmp_path, [np.arange(8.0), np.arange(8.0) * 3], [8.0, 8.0])
    assert [s.dimension for s in doc.data_signals()] == ["uV", "uV"]
    raw = (tmp_path / "n.edf").read_bytes()
    ns = 2
    transducer = raw[256 + 16 * ns : 256 + 16 * ns + 80 * ns]
    prefilter_off = 256 + ns * (16 + 80 + 8 + 8 + 8 + 8 + 8)
    assert transducer.strip() == b""
    assert raw[prefilter_off : prefilter_off + 80 * ns].strip() == b""


def test_unit_pipeline_labels_spo2_and_temp_as_uv(tmp_path, monkeypatch):
    """Whatever the channel type, the pipeline stamps 'uV' (no per-channel unit mapping).
    Whether SpO2/Temp/Resp numbers really are uV is NEEDS-COMPUTEROME."""
    raws = [np.array([95, 96, 97, 98], "<i2"), np.array([360, 361, 362, 363], "<i2")]
    h = ModernBuilder(tmp_path).build(raws, scales=[1.0, 0.1], labels=["SpO2", "Temp"], fs=4.0)
    out = convert_with(monkeypatch, tmp_path, h)
    doc = decode(out)
    assert [s.label for s in doc.data_signals()] == ["SpO2", "Temp"]
    assert [s.dimension for s in doc.data_signals()] == ["uV", "uV"]


def test_unit_header_filter_info_is_dropped(tmp_path, monkeypatch):
    """TSEntry carries lowcut/hiCut/notch; the EDF prefilter field stays empty."""
    h = ModernBuilder(tmp_path).build([np.arange(4, dtype="<i2")], scales=[1.0], labels=["Fp1"], fs=4.0)
    h.TSInfo[0].lowcut, h.TSInfo[0].hiCut, h.TSInfo[0].notch = 0.5, 70.0, True
    out = convert_with(monkeypatch, tmp_path, h)
    raw = out.read_bytes()
    ns = 2
    off = 256 + ns * (16 + 80 + 8 + 8 + 8 + 8 + 8)
    assert raw[off : off + 80].strip() == b""


# ---------------------------------------------------------------------------
# synthetic modern .e builder (data.py read path)
# ---------------------------------------------------------------------------
class ModernBuilder:
    def __init__(self, tmp_path: Path):
        self.tmp = tmp_path
        self.counter = 0

    def build(self, raws, scales=None, offsets=None, labels=None, fs=4.0, chunks=None,
              file_order=None, counts=None, truncate_bytes=0, static_tags=None,
              section_index_by_channel=None, extra_index=None, section_len=None):
        """raws: per channel int16 array.  chunks: per channel list of int16/bytes chunks
        (overrides raws splitting).  Sections live in the file in `file_order` (list of
        (ch, k)); MainIndex lists them in logical order."""
        n_ch = len(raws)
        scales = scales if scales is not None else [1.0] * n_ch
        offsets = offsets if offsets is not None else [0.0] * n_ch
        labels = labels or [f"C{i+1}" for i in range(n_ch)]
        chunks = chunks or [[np.asarray(r, "<i2")] for r in raws]
        blobs = {}
        for ci, cl in enumerate(chunks):
            for k, ch in enumerate(cl):
                blobs[(ci, k)] = ch.tobytes() if isinstance(ch, np.ndarray) else bytes(ch)
        order = file_order or [(ci, k) for ci in range(n_ch) for k in range(len(chunks[ci]))]
        image = bytearray(b"\xee" * 16)
        offs = {}
        for key in order:
            offs[key] = len(image)
            image += blobs[key] + b"\xee" * 6
        sec_idx = section_index_by_channel or [ci + 1 for ci in range(n_ch)]
        main = []
        for ci in range(n_ch):
            for k in range(len(chunks[ci])):
                ln = len(blobs[(ci, k)]) if section_len is None else section_len(ci, k, len(blobs[(ci, k)]))
                main.append(MainIndexEntry(sectionIdx=sec_idx[ci], offset=offs[(ci, k)], blockL=ln, sectionL=ln))
        main += extra_index or []
        if truncate_bytes:
            image = image[:-truncate_bytes]
        self.counter += 1
        path = self.tmp / f"m{self.counter}.e"
        path.write_bytes(bytes(image))
        total = [sum(len(blobs[(ci, k)]) // 2 for k in range(len(chunks[ci]))) for ci in range(n_ch)]
        cnt = np.array(counts if counts is not None else total, dtype=int)
        h = NervusHeader(filename=path)
        tags = static_tags or [str(i) for i in range(n_ch)]
        h.StaticPackets = [StaticPacket(tag=t, index=sec_idx[i], IDStr=t) for i, t in enumerate(tags)]
        h.MainIndex = main
        h.TSInfo = [TSEntry(label=labels[i], activeSensor=labels[i], refSensor="Ref", lowcut=0.0, hiCut=0.0,
                            samplingRate=fs, resolution=scales[i], specialMark="", notch=False,
                            eeg_offset=offsets[i]) for i in range(n_ch)]
        h.Segments = [SegmentInfo(dateOLE=0.0, date=datetime(2021, 1, 1, 0, 0, 0), duration=float(cnt.max()) / fs,
                                  chName=list(labels), refName=["Ref"] * n_ch,
                                  samplingRate=np.full(n_ch, fs), scale=np.array(scales, float),
                                  sampleCount=cnt, eegOffset=np.array(offsets, float))]
        h.matchingChannels = list(range(1, n_ch + 1))
        h.targetSamplingRate = fs
        h.startDateTime = datetime(2021, 1, 1, 0, 0, 0)
        h.format = "nicolet-e"
        return h


def convert_with(monkeypatch, tmp_path, header, **kw):
    monkeypatch.setattr(cli, "read_nervus_header", lambda p, **_k: ({"Fs": float(header.targetSamplingRate)}, header))
    out_dir = tmp_path / "out"
    return cli.convert_file(header.filename, out_dir, [], **kw)


# ---------------------------------------------------------------------------
# RAW-01: static packet numeric-tag lookup, section order, odd lengths, known-answer
# data.py:46-117, 355-460
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("coalesce", COALESCE)
def test_raw01_known_answer_scale_offset_two_channels(tmp_path, coalesce):
    r0 = np.array([-32768, -1, 0, 1, 32767], "<i2")
    r1 = np.array([5, 10, 15, 20, 25], "<i2")
    h = ModernBuilder(tmp_path).build([r0, r1], scales=[0.5, 2.0], offsets=[10.0, -3.0], fs=5.0)
    got = read_nervus_data(h.filename, h, coalesce_reads=coalesce)
    exp = np.stack([r0 * 0.5 + 10.0, r1 * 2.0 - 3.0])
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, exp, rtol=0, atol=0)  # exactly representable


@pytest.mark.parametrize("coalesce", COALESCE)
def test_raw01_sections_concatenate_in_mainindex_order_not_file_order(tmp_path, coalesce):
    a, b, c = (np.arange(0, 4, dtype="<i2"), np.arange(100, 104, dtype="<i2"), np.arange(200, 204, dtype="<i2"))
    # file order c, a, b; main-index (logical) order a, b, c
    h = ModernBuilder(tmp_path).build([a], chunks=[[a, b, c]], file_order=[(0, 2), (0, 0), (0, 1)], fs=12.0)
    got = read_nervus_data(h.filename, h, coalesce_reads=coalesce)[0]
    np.testing.assert_array_equal(got, np.concatenate([a, b, c]).astype(np.float32))


@pytest.mark.parametrize("coalesce", COALESCE)
def test_raw01_other_channel_sections_interleaved_in_index_are_ignored(tmp_path, coalesce):
    a1, b1, a2 = np.arange(4, dtype="<i2"), np.arange(50, 54, dtype="<i2"), np.arange(4, 8, dtype="<i2")
    bld = ModernBuilder(tmp_path)
    h = bld.build([a1, b1], chunks=[[a1, a2], [b1, b1]], fs=8.0)
    # interleave: A1 B1 A2 B2 in the MainIndex
    e = h.MainIndex
    h.MainIndex = [e[0], e[2], e[1], e[3]]
    got = read_nervus_data(h.filename, h, coalesce_reads=coalesce)
    np.testing.assert_array_equal(got[0], np.arange(8, dtype=np.float32))


def test_raw01_static_lookup_takes_first_match_silently(tmp_path):
    """Duplicate numeric tag for one channel: first packet wins, no error (pinned)."""
    h = ModernBuilder(tmp_path).build([np.arange(4, dtype="<i2")], fs=4.0)
    h.StaticPackets = [StaticPacket("0", 9, "dup"), StaticPacket(" 0 ", 1, "real")]
    assert _lookup_static_index(h, 0) == 9
    got = read_nervus_data(h.filename, h)
    assert got.shape == (1, 4) and not got.any()  # section 9 is absent -> zeros, silent (see IO tests)


def test_raw01_static_lookup_missing_is_loud(tmp_path):
    h = ModernBuilder(tmp_path).build([np.arange(4, dtype="<i2")], fs=4.0)
    h.StaticPackets = []
    with pytest.raises(KeyError):
        read_nervus_data(h.filename, h)


@pytest.mark.parametrize("coalesce", COALESCE)
def test_raw01_odd_section_length_drops_last_byte_and_keeps_alignment(tmp_path, coalesce):
    a, b = np.arange(1, 4, dtype="<i2"), np.arange(10, 13, dtype="<i2")
    # first section declared 7 bytes (3 samples + 1 stray byte); second 6 bytes
    h = ModernBuilder(tmp_path).build(
        [a], chunks=[[a.tobytes() + b"\x7f", b]], section_len=lambda ci, k, n: 7 if k == 0 else n, fs=6.0)
    got = read_nervus_data(h.filename, h, coalesce_reads=coalesce)[0]
    np.testing.assert_array_equal(got, np.array([1, 2, 3, 10, 11, 12], np.float32))


def test_raw01_odd_length_unknown_prevalence():
    pytest.skip("needs Computerome: RAW-01 odd sectionL prevalence -- for every MainIndex entry of every channel-data sectionIdx "
                "count entries with sectionL % 2 == 1; denominator = all channel-data sections; also check sum(sectionL//2) per "
                "channel == sum(Segments.sampleCount[ch]) (declared vs stored extent); read-only header fields only")


def test_raw01_unsorted_channel_request_is_returned_sorted(tmp_path):
    r = [np.full(4, 1, "<i2"), np.full(4, 2, "<i2")]
    h = ModernBuilder(tmp_path).build(r, fs=4.0)
    got = read_nervus_data(h.filename, h, channels=[2, 1])
    assert got[:, 0].tolist() == [1.0, 2.0]  # pinned: caller's order is NOT honoured


# ---------------------------------------------------------------------------
# RAW-02 / IO (CONFIRMED, silent-corruption): short / missing streams read as zeros,
# no error, no record.  data.py:355-460 (np.zeros at 387; `break` at 440,445)
# ---------------------------------------------------------------------------
IO = pytest.mark.xfail(strict=True, reason="IO/RAW-02: truncated or missing waveform stream is silently returned as zeros (no raise, no missingness record)")


@IO
@pytest.mark.parametrize("coalesce", COALESCE)
def test_io_truncated_stream_must_not_silently_zero(tmp_path, coalesce):
    r = np.arange(100, 108, dtype="<i2")
    h = ModernBuilder(tmp_path).build([r], offsets=[50.0], fs=8.0, truncate_bytes=6 + 6)  # drops pad + last 3 samples
    try:
        got = read_nervus_data(h.filename, h, coalesce_reads=coalesce)[0]
    except Exception:
        return  # loud failure is correct
    # missing samples must not be indistinguishable zeros
    assert not np.any(got[5:] == 0.0)


@pytest.mark.parametrize("coalesce", COALESCE)
def test_io_truncated_stream_pinned_observation(tmp_path, coalesce):
    r = np.arange(100, 108, dtype="<i2")
    h = ModernBuilder(tmp_path).build([r], offsets=[50.0], fs=8.0, truncate_bytes=6 + 6)
    got = read_nervus_data(h.filename, h, coalesce_reads=coalesce)[0]
    np.testing.assert_array_equal(got[:5], (r[:5] + 50.0).astype(np.float32))
    assert got[5:].tolist() == [0.0, 0.0, 0.0]  # physical 0.0, NOT the offset (50.0): not even the 'zero ADC' value


@IO
@pytest.mark.parametrize("coalesce", COALESCE)
def test_io_missing_sections_must_not_silently_zero(tmp_path, coalesce):
    h = ModernBuilder(tmp_path).build([np.arange(1, 9, dtype="<i2")], fs=8.0)
    h.MainIndex = []  # channel section absent from the index
    try:
        got = read_nervus_data(h.filename, h, coalesce_reads=coalesce)
    except Exception:
        return
    assert got.any()


@IO
@pytest.mark.parametrize("coalesce", COALESCE)
def test_io_declared_samples_exceed_stored_must_not_silently_zero(tmp_path, coalesce):
    r = np.arange(1, 5, dtype="<i2")
    h = ModernBuilder(tmp_path).build([r], fs=4.0, counts=[10])  # header says 10, stream has 4
    try:
        got = read_nervus_data(h.filename, h, coalesce_reads=coalesce)[0]
    except Exception:
        return
    assert not np.any(got[4:] == 0.0)


def test_io_truncated_stream_reaches_edf_as_midpoint_tail(tmp_path, monkeypatch):
    """End-to-end consequence: zero-filled tail is written to the EDF without any flag.
    Signal positive 1000..1007 -> tail decodes ~0.0 inside the range [0,1007] (pmin dragged to 0)."""
    r = np.arange(1000, 1008, dtype="<i2")
    h = ModernBuilder(tmp_path).build([r], fs=8.0, truncate_bytes=6 + 6)
    out = convert_with(monkeypatch, tmp_path, h)
    doc = decode(out)
    sig = doc.data_signals()[0]
    assert sig.physmin == 0.0  # the zeros stretched the physical range
    assert np.allclose(sig.physical[5:8], 0.0, atol=lsb_of(sig))
    assert not any("trunc" in p.lower() for p in doc.problems)


def test_io_short_read_break_leaves_later_segments_zero(tmp_path):
    """data.py:440 `if raw.size == 0: break` exits the per-channel segment loop; later
    segments stay zero even if their bytes exist (pinned; benign only for trailing truncation)."""
    r = np.arange(1, 9, dtype="<i2")
    h = ModernBuilder(tmp_path).build([r], fs=4.0)
    seg0 = h.Segments[0]
    seg0.sampleCount = np.array([4]); seg0.duration = 1.0
    seg1 = SegmentInfo(dateOLE=0.0, date=seg0.date, duration=1.0, chName=["C1"], refName=["Ref"],
                       samplingRate=np.array([4.0]), scale=np.array([1.0]), sampleCount=np.array([4]), eegOffset=np.array([0.0]))
    h.Segments = [seg0, seg1]
    # logical section 0 points past EOF -> empty read in segment 0, segment 1 bytes are fine but at other offset
    good = h.MainIndex[0]
    h.MainIndex = [MainIndexEntry(good.sectionIdx, 10_000, 8, 8), MainIndexEntry(good.sectionIdx, good.offset + 8, 8, 8)]
    got = read_nervus_data(h.filename, h)[0]
    assert got.tolist() == [0.0] * 8  # pinned: the break leaves segment 1 zero although its 8 bytes are intact


def test_io_segment_fallback_pad_uses_physical_zero(tmp_path):
    """cli._read_segment_waveform per-channel fallback pads ragged channels with physical 0.0."""
    h = ModernBuilder(tmp_path).build([np.arange(1, 9, dtype="<i2"), np.arange(1, 5, dtype="<i2")], offsets=[100.0, 100.0], fs=8.0)
    h.Segments[0].sampleCount = np.array([8, 4])
    w = cli._read_segment_waveform(h.filename, h, [1, 2], 0)
    assert w.shape == (8, 2)
    assert w[:4, 1].tolist() == [101, 102, 103, 104] and w[4:, 1].tolist() == [0.0] * 4


# ---------------------------------------------------------------------------
# CAL-01: near-zero scale -> 1; invalid offset -> 0; float32 precision
# data.py:~420-432 (reader), header.py:1497 (segment), TS validity 1330
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("coalesce", COALESCE)
def test_cal01_scale_zero_replaced_by_one_pinned(tmp_path, coalesce):
    h = ModernBuilder(tmp_path).build([np.array([1, 2, 3], "<i2")], scales=[0.0], fs=3.0)
    got = read_nervus_data(h.filename, h, coalesce_reads=coalesce)[0]
    assert got.tolist() == [1.0, 2.0, 3.0]  # raw ADC counts silently returned as 'uV'


@pytest.mark.xfail(strict=True, reason="CAL-01: valid small gain (<=1e-8, e.g. unit V) is treated as zero and replaced by 1 -> x1e9 amplitude")
@pytest.mark.parametrize("coalesce", COALESCE)
def test_cal01_valid_small_scale_must_be_applied(tmp_path, coalesce):
    h = ModernBuilder(tmp_path).build([np.array([1000, 2000, -3000], "<i2")], scales=[5e-9], fs=3.0)
    got = read_nervus_data(h.filename, h, coalesce_reads=coalesce)[0]
    np.testing.assert_allclose(got, [5e-6, 1e-5, -1.5e-5], rtol=1e-4)


def test_cal01_scale_just_above_threshold_is_applied(tmp_path):
    h = ModernBuilder(tmp_path).build([np.array([1000], "<i2")], scales=[2e-8], fs=1.0)
    assert read_nervus_data(h.filename, h)[0, 0] == pytest.approx(2e-5, rel=1e-6)


def test_cal01_segment_level_all_zero_scales_become_ones():
    """header.py:1497: np.allclose(scale, 0) over ALL channels -> all ones (np.allclose atol 1e-8)."""
    import io
    seg_static = StaticPacket("SegmentStream", 1, "SegmentStream")
    body = struct.pack("<d", 44000.0) + bytes(8) + struct.pack("<d", 1.0) + bytes(128)
    main = [MainIndexEntry(1, 0, len(body), len(body))]

    def ts(res):
        return [TSEntry("A", "A", "R", 0.0, 0.0, 10.0, res, "", False, 0.0),
                TSEntry("B", "B", "R", 0.0, 0.0, 10.0, res, "", False, 0.0)]

    for res, expect in [(0.0, [1.0, 1.0]), (1e-9, [1.0, 1.0]), (1e-9, None)]:
        segs = hdr_mod._read_segments(io.BytesIO(body), [seg_static], main, [{"entries": ts(res), "date": None}])
        assert len(segs) == 1
        if expect is not None:
            assert segs[0].scale.tolist() == expect
    # a legit all-1e-9 gain is therefore 1.0e9x too large; mixed vector keeps per-channel value
    mixed = [TSEntry("A", "A", "R", 0.0, 0.0, 10.0, 1e-9, "", False, 0.0), TSEntry("B", "B", "R", 0.0, 0.0, 10.0, 0.07, "", False, 0.0)]
    segs = hdr_mod._read_segments(io.BytesIO(body), [seg_static], main, [{"entries": mixed, "date": None}])
    assert segs[0].scale.tolist() == [1e-9, 0.07]  # kept here, but data.py replaces 1e-9 by 1 per channel (tests above)


@pytest.mark.parametrize("coalesce", COALESCE)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 2e9, -2e9])
def test_cal01_invalid_offset_replaced_by_zero_pinned(tmp_path, coalesce, bad):
    h = ModernBuilder(tmp_path).build([np.array([1, 2], "<i2")], offsets=[bad], fs=2.0)
    got = read_nervus_data(h.filename, h, coalesce_reads=coalesce)[0]
    assert got.tolist() == [1.0, 2.0]  # offset silently dropped


def test_cal01_offset_validity_threshold_unknown():
    pytest.skip("needs Computerome: CAL-01 offset/scale prevalence -- per file over all TSInfo entries (all TS packets/segments): "
                "count entries with |resolution|<=1e-8 (incl. 0), non-finite or |eeg_offset|>1e9 (data.py drop), and entries where "
                "the double read of eeg_offset is out of range so the float32 fallback at header.py:1381 fired; also histogram of "
                "nonzero eeg_offset (denominator: all channels).  Compare raw ADC extremes*scale+offset with the vendor viewer/export "
                "for one file per amplifier type")


@pytest.mark.parametrize("coalesce", COALESCE)
def test_cal01_float32_precision_ordinary_offsets_ok(tmp_path, coalesce):
    r = np.array([-32768, -12345, 0, 7, 32767], "<i2")
    h = ModernBuilder(tmp_path).build([r], scales=[0.0715], offsets=[0.0], fs=5.0)
    got = read_nervus_data(h.filename, h, coalesce_reads=coalesce)[0]
    np.testing.assert_allclose(got, r * 0.0715, rtol=6e-8, atol=0)  # float32 relative precision


@pytest.mark.xfail(strict=True, reason="CAL-01: float32 output loses precision at large eeg_offset (offset 1e7: spacing 1.0 > many LSBs)")
@pytest.mark.parametrize("coalesce", COALESCE)
def test_cal01_float32_extreme_offset_within_half_lsb(tmp_path, coalesce):
    r = np.arange(0, 20, dtype="<i2")
    scale, off = 0.0715, 1.0e7
    h = ModernBuilder(tmp_path).build([r], scales=[scale], offsets=[off], fs=20.0)
    got = read_nervus_data(h.filename, h, coalesce_reads=coalesce)[0].astype(np.float64)
    assert np.max(np.abs(got - (r * scale + off))) <= 0.5 * scale


def test_cal01_float32_error_measured(tmp_path):
    r = np.arange(0, 20, dtype="<i2")
    errs = {}
    for off in (0.0, 1e3, 1e5, 1e6, 1e7):
        h = ModernBuilder(tmp_path).build([r], scales=[0.0715], offsets=[off], fs=20.0)
        got = read_nervus_data(h.filename, h)[0].astype(np.float64)
        errs[off] = np.max(np.abs(got - (r * 0.0715 + off)))
    assert errs[0.0] < 1e-6
    assert errs[1e3] < 0.0715 / 2  # 6e-5 : fine
    assert errs[1e6] > 0.0715 / 2 * 0.1  # spacing 0.0625
    assert errs[1e7] > 0.0715 / 2  # > half an LSB (spacing 1.0)


def test_cal01_float32_mutation_sanity_float64_reference(tmp_path):
    """A float64 reference decode of the same bytes meets the half-LSB bound (test is satisfiable)."""
    r = np.arange(0, 20, dtype="<i2")
    scale, off = 0.0715, 1.0e7
    h = ModernBuilder(tmp_path).build([r], scales=[scale], offsets=[off], fs=20.0)
    raw = np.fromfile(h.filename, dtype="<i2", count=20, offset=16)
    ref = raw * scale + off
    assert np.max(np.abs(ref - (r * scale + off))) <= 0.5 * scale


def test_cal01_coalesced_equals_baseline_but_this_is_not_correctness(tmp_path):
    rng = np.random.default_rng(3)
    r = [rng.integers(-3000, 3000, 64).astype("<i2") for _ in range(3)]
    h = ModernBuilder(tmp_path).build(r, scales=[0.07, 0.5, 1.0], offsets=[0, 2.5, -7], fs=64.0)
    a = read_nervus_data(h.filename, h, coalesce_reads=False)
    b = read_nervus_data(h.filename, h, coalesce_reads=True)
    np.testing.assert_array_equal(a, b)
    exp = np.stack([r[i] * s + o for i, (s, o) in enumerate([(0.07, 0), (0.5, 2.5), (1.0, -7)])])
    np.testing.assert_allclose(a, exp, atol=1e-4)


# ---------------------------------------------------------------------------
# ECG polarity (cli.py:1308-1338): applied exactly as coded, not recorded
# ---------------------------------------------------------------------------
def test_ecg_indices_exact_labels_only():
    labels = ["EKG", "ecg", " Ecg ", "EKG-Ref", "ECG1", "EKG2", "ECG_2", "ekg", "Fp1"]
    assert cli._ecg_channel_indices(labels) == [0, 1, 2, 7]


def test_ecg_negation_2d_and_list_exact():
    x = np.arange(12, dtype=np.float32).reshape(4, 3) + 1
    y = cli._apply_ecg_polarity_correction(x, [1])
    assert np.array_equal(y[:, 1], -x[:, 1]) and np.array_equal(y[:, [0, 2]], x[:, [0, 2]])
    assert y is not x and x[0, 1] == 2  # input not mutated
    lst = [np.arange(3.0), np.arange(3.0) + 1]
    out = cli._apply_ecg_polarity_correction(lst, [0])
    assert np.array_equal(out[0], -np.arange(3.0)) and np.array_equal(out[1], lst[1])


def test_ecg_pipeline_applied_once_and_not_recorded(tmp_path, monkeypatch):
    ek = np.array([10, 20, -30, 40], "<i2")
    ey = np.array([1, 2, 3, 4], "<i2")
    h = ModernBuilder(tmp_path).build([ek, ey], scales=[2.0, 2.0], labels=["EKG", "Fp1"], fs=4.0)
    out = convert_with(monkeypatch, tmp_path, h, json_sidecar=True)
    doc = decode(out)
    s_ekg, s_fp1 = doc.data_signals()
    assert half_lsb_ok(s_ekg, -(ek * 2.0))
    assert half_lsb_ok(s_fp1, ey * 2.0)
    side = json.loads(out.with_suffix(".json").read_text()) if out.with_suffix(".json").exists() else {}
    blob = json.dumps(side).lower() + out.read_bytes()[:2048].decode("ascii", "ignore").lower()
    assert "polarity" not in blob and "invert" not in blob and "negat" not in blob


def test_ecg_n1_label_recovered_to_ekg_after_polarity_decision(tmp_path, monkeypatch):
    """ECG-N1 (inconsistency): polarity indices are computed from the PRE-recovery labels
    (cli.py:1622 before 1624).  SSE numeric labels '1'..'64' are recovered to ... 'EKG' for
    channel 64, which is therefore labelled EKG in the EDF but NOT negated, while a file that
    carries a literal 'EKG' label is negated.  Pinned; polarity truth needs the vendor viewer."""
    n = 64
    raws = [np.full(4, 3, "<i2") for _ in range(n)]
    sse = tmp_path / "SSE" / "Arkiv"
    sse.mkdir(parents=True)
    h = ModernBuilder(sse).build(raws, labels=[str(i + 1) for i in range(n)], fs=4.0)
    out = convert_with(monkeypatch, tmp_path, h)
    doc = decode(out)
    labels = [s.label for s in doc.data_signals()]
    assert labels[-1] == "EKG"
    assert np.allclose(doc.data_signals()[-1].physical[:4], 3.0, atol=0.01)  # NOT negated
    assert cli._ecg_channel_indices([str(i + 1) for i in range(n)]) == []


# ---------------------------------------------------------------------------
# PAD (data-path + writer half): edf_writer.py:545-575, 324-327
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("path", ["uniform_partial_record", "native_ragged"])
def test_pad_tail_is_digital_zero_which_decodes_to_range_midpoint(tmp_path, path):
    if path == "uniform_partial_record":
        x = np.linspace(100, 300, 6)  # fs 4 -> 2 records, 2 pad samples
        out = tmp_path / "p.edf"
        write_edf(out, x.reshape(-1, 1), 4.0, ["C1"])
        sig = decode(out).data_signals()[0]
        pad = sig.physical[6:8]
        dig = sig.digital[6:8]
    else:
        a, b = np.linspace(100, 300, 8), np.linspace(100, 300, 5)  # different lengths -> native path
        doc = write_native(tmp_path, [a, b], [4.0, 4.0])
        sig = doc.data_signals()[1]
        pad = sig.physical[5:8]
        dig = sig.digital[5:8]
    assert dig.tolist() == [0] * len(dig)
    mid = (sig.physmin + sig.physmax) / 2
    assert np.allclose(pad, mid, atol=lsb_of(sig))  # looks like a plausible ~200 uV signal, not 0 and not missing
    assert not np.allclose(pad, 0.0, atol=1.0)


def test_pad_ragged_tail_is_not_flagged_or_excluded(tmp_path):
    a, b = np.linspace(100, 300, 8), np.linspace(100, 300, 5)
    doc = write_native(tmp_path, [a, b], [4.0, 4.0])
    assert doc.header["n_records_int"] == 2 and doc.n_records_actual == 2  # padded to whole records, no flag
    assert doc.problems == []


@pytest.mark.xfail(strict=True, reason="PAD-N1/AMP-2: non-finite samples are zeroed BEFORE bounds are computed, stretching the physical range to include 0 and wasting resolution")
def test_pad_nan_must_not_stretch_physical_range(tmp_path):
    x = np.array([100.0, 150.0, np.nan, 200.0, np.inf, 120.0])
    out = tmp_path / "nan.edf"
    write_edf(out, x.reshape(-1, 1), 6.0, ["C1"])
    sig = decode(out).data_signals()[0]
    assert sig.physmin >= 100.0


def test_pad_nan_pinned_zeroed_silently(tmp_path):
    x = np.array([100.0, 150.0, np.nan, 200.0, -np.inf, 120.0])
    out = tmp_path / "nan2.edf"
    write_edf(out, x.reshape(-1, 1), 6.0, ["C1"])
    sig = decode(out).data_signals()[0]
    assert sig.physical[2] == pytest.approx(0.0, abs=lsb_of(sig))
    assert sig.physical[4] == pytest.approx(0.0, abs=lsb_of(sig))
    assert sig.physmin == 0.0  # range now includes 0


# ---------------------------------------------------------------------------
# Legacy calibration (legacy.py:348+, legacy_eeg.py:351+)
# ---------------------------------------------------------------------------
class LegacyBuilder:
    """Synthetic pre-2012 .e/.eeg: sections table @336, location table @24914,
    start-time loc 0, channel loc 1, waveform in the HIGHEST location id."""

    def __init__(self, tmp_path: Path):
        self.tmp = tmp_path

    def build(self, raw: np.ndarray, conv, fs=4, extra_locs=(), data_id=6, trailing_bytes=0,
              truncate_bytes=0, name="leg.e"):
        n_traces = raw.shape[1]
        img = bytearray(40_000)
        struct.pack_into("<h", img, 336, 0)
        locs = []
        loc0, loc1, data_start = 26_000, 26_200, 27_000
        struct.pack_into("<6H", img, loc0, 10, 20, 30, 1, 2, 2021)  # time reversed -> 30:20:10; date a,b,c
        locs.append((0, loc0, 36))
        struct.pack_into("<hhh", img, loc1, fs, n_traces, n_traces)
        pos = loc1 + 6
        for i in range(n_traces):
            struct.pack_into("<6sH6sf7Hf3f", img, pos, f"C{i+1}".encode(), 0, b"Ref", 1.0, *([0] * 7), conv[i], 0.0, 0.0, 0.0)
            pos += 48
        locs.append((1, loc1, pos - loc1))
        payload = raw.astype("<i2").tobytes() + bytes(trailing_bytes)
        img[data_start : data_start + len(payload)] = payload
        locs.append((data_id, data_start, len(payload)))
        for loc_id, start, ln in extra_locs:
            locs.append((loc_id, start, ln))
        struct.pack_into("<ih", img, 24_914, 0, len(locs))
        p = 24_914 + 6
        for loc_id, start, ln in locs:
            struct.pack_into("<hii", img, p, loc_id, start, ln)
            p += 10
        end = max([data_start + len(payload)] + [st + ln for _i, st, ln in extra_locs]) - truncate_bytes
        path = self.tmp / name
        path.write_bytes(bytes(img[:end]))
        return path


LEG_MODS = [legacy, legacy_eeg]


@pytest.mark.parametrize("mod", LEG_MODS, ids=["legacy", "legacy_eeg"])
def test_legacy_interleaved_known_answer_with_conv(tmp_path, mod):
    raw = np.array([[1, -2, 100], [3, 4, -100], [32767, -32768, 0]], "<i2")  # samples x traces
    conv = [0.5, 2.0, 0.25]
    p = LegacyBuilder(tmp_path).build(raw, conv)
    h = mod.read_legacy_header(p)
    got = read_nervus_data(p, h)
    np.testing.assert_allclose(got, (raw * np.array(conv, np.float32)).T, rtol=0, atol=1e-6)
    assert h.Segments[0].sampleCount.tolist() == [3, 3, 3]


@pytest.mark.parametrize("mod", LEG_MODS, ids=["legacy", "legacy_eeg"])
def test_legacy_remainder_bytes_discarded_silently(tmp_path, mod):
    raw = np.arange(12, dtype="<i2").reshape(4, 3)
    p = LegacyBuilder(tmp_path).build(raw, [1.0] * 3, trailing_bytes=4)  # 4 stray bytes (<1 frame of 3 traces=6B)
    h = mod.read_legacy_header(p)
    assert h.LegacyInfo["nrValues"] == 4  # 28 // 6 = 4; the 4 trailing bytes vanish (no warning)
    assert read_nervus_data(p, h).shape == (3, 4)


@pytest.mark.parametrize("mod", LEG_MODS, ids=["legacy", "legacy_eeg"])
def test_legacy_highest_location_id_is_taken_as_waveform_pinned(tmp_path, mod):
    """A trailing non-waveform section with a higher id silently becomes 'the waveform'."""
    raw = np.arange(12, dtype="<i2").reshape(4, 3)
    blob_start = 30_000
    p = LegacyBuilder(tmp_path).build(raw, [1.0] * 3, extra_locs=[(9, blob_start, 600)], data_id=6)
    # re-open: header now decodes id 9 (zeros region) as the waveform
    h = mod.read_legacy_header(p)
    assert h.LegacyInfo["dataStart"] == blob_start and h.LegacyInfo["nrValues"] == 100
    got = read_nervus_data(p, h)
    assert got.shape == (3, 100) and not got.any()  # all zeros -> real data not read


def test_legacy_waveform_location_assumption_unverified():
    pytest.skip("needs Computerome: RAW-02 legacy -- for each legacy .e/.eeg read the location table (24914+6: id,start,len x n_sec) "
                "and record (a) whether the waveform location is always the max id, (b) ids/lengths of all other locations, "
                "(c) max-id start+length vs file size, (d) length % (2*nr_traces) remainder; denominator = all legacy files; "
                "then compare decoded sample 0..N with the vendor export")


@pytest.mark.xfail(strict=True, reason="RAW-02 legacy: file shorter than the declared location length is returned as zero-filled samples, silently")
@pytest.mark.parametrize("mod", LEG_MODS, ids=["legacy", "legacy_eeg"])
def test_legacy_truncated_file_must_not_silently_zero(tmp_path, mod):
    raw = (np.arange(24, dtype="<i2").reshape(8, 3) + 1)
    p = LegacyBuilder(tmp_path).build(raw, [1.0] * 3, truncate_bytes=18)  # last 3 frames missing
    h = mod.read_legacy_header(p)
    try:
        got = read_nervus_data(p, h)
    except Exception:
        return
    assert not np.any(got[:, 5:] == 0.0)


@pytest.mark.parametrize("mod", LEG_MODS, ids=["legacy", "legacy_eeg"])
def test_legacy_truncated_pinned_observation(tmp_path, mod):
    raw = (np.arange(24, dtype="<i2").reshape(8, 3) + 1)
    p = LegacyBuilder(tmp_path).build(raw, [1.0] * 3, truncate_bytes=18)
    h = mod.read_legacy_header(p)
    got = read_nervus_data(p, h)
    assert got.shape == (3, 8) and np.all(got[:, 5:] == 0.0) and np.all(got[:, :5] != 0.0)


@pytest.mark.parametrize("mod", LEG_MODS, ids=["legacy", "legacy_eeg"])
def test_legacy_conv_zero_and_tiny_replaced_by_one_pinned(tmp_path, mod):
    raw = np.array([[10, 10, 10]], "<i2")
    p = LegacyBuilder(tmp_path).build(raw, [0.0, 1e-9, 0.5])
    h = mod.read_legacy_header(p)
    assert h.LegacyInfo["conv"] == [1.0, 1.0, 0.5]
    assert read_nervus_data(p, h)[:, 0].tolist() == [10.0, 10.0, 5.0]


@pytest.mark.parametrize("mod", LEG_MODS, ids=["legacy", "legacy_eeg"])
def test_legacy_nan_conv_propagates_nan_then_writer_zeroes(tmp_path, mod):
    raw = np.array([[10, 10], [20, 20]], "<i2")
    p = LegacyBuilder(tmp_path).build(raw, [float("nan"), 1.0])
    h = mod.read_legacy_header(p)
    got = read_nervus_data(p, h)
    assert np.isnan(got[0]).all() and not np.isnan(got[1]).any()
    out = tmp_path / "nan.edf"
    write_edf(out, got.T.astype(np.float32), 4.0, ["A", "B"])
    sig = decode(out).data_signals()[0]
    assert np.allclose(sig.physical[:2], 0.0, atol=lsb_of(sig))  # NaN channel written as flat 0 uV, no error


@pytest.mark.xfail(strict=True, reason="RAW-02 legacy: channel indices >= nr_traces are silently dropped -> fewer rows than requested channels")
@pytest.mark.parametrize("mod", LEG_MODS, ids=["legacy", "legacy_eeg"])
def test_legacy_out_of_range_channel_must_raise(tmp_path, mod):
    raw = np.arange(6, dtype="<i2").reshape(2, 3)
    p = LegacyBuilder(tmp_path).build(raw, [1.0] * 3)
    h = mod.read_legacy_header(p)
    try:
        got = read_nervus_data(p, h, channels=[1, 2, 3, 4])
    except Exception:
        return
    assert got.shape[0] == 4


@pytest.mark.parametrize("mod", LEG_MODS, ids=["legacy", "legacy_eeg"])
def test_legacy_mult_field_ignored_only_conv_used(tmp_path, mod):
    """The per-trace 'mult' float is parsed but unused; scale = conv only (pinned)."""
    raw = np.array([[10, 10, 10]], "<i2")
    p = LegacyBuilder(tmp_path).build(raw, [2.0, 2.0, 2.0])
    h = mod.read_legacy_header(p)
    assert "mult" not in h.LegacyInfo and h.LegacyInfo["conv"] == [2.0, 2.0, 2.0]
    assert read_nervus_data(p, h)[:, 0].tolist() == [20.0, 20.0, 20.0]
