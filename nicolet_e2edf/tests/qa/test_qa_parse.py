"""QA: DISC / PARSE / TS / SEG / DATE / ID / DUR / TIME (pinned release 8f2869f).

Outcome classes used below:
  * CONFIRMED defect -> asserts the CORRECT behaviour, xfail(strict=True) so it flips when fixed.
  * NOT-A-DEFECT / pinned behaviour -> plain passing test.
  * NEEDS-COMPUTEROME -> skip with the read-only measurement spelled out.
Every identifier used here is synthetic.  Private minimal EDF decoder (independent of
edf_writer / mne / pyedflib) lives in this file.
"""

from __future__ import annotations

import io
import json
import logging
import math
import struct
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from nicolet_e2edf.nicolet import cli, edf_writer
from nicolet_e2edf.nicolet import header as hdr
from nicolet_e2edf.nicolet import legacy, legacy_eeg
from nicolet_e2edf.nicolet.types import (
    EventItem,
    MainIndexEntry,
    NervusHeader,
    SegmentInfo,
    StaticPacket,
    TSEntry,
)

UTC = timezone.utc
T0 = datetime(2021, 5, 5, 8, 30, 0, tzinfo=UTC)
TS_GUID = "{A271CCCB-515D-4590-B6A1-DC170C8D6EE2}"


# ---------------------------------------------------------------------------
# Private EDF decoder (header + int16 records + TAL), no converter imports
# ---------------------------------------------------------------------------
class Edf:
    def __init__(self, path: Path) -> None:
        raw = Path(path).read_bytes()
        self.raw = raw
        text = lambda a, b: raw[a:b].decode("ascii")  # noqa: E731
        self.patient = text(8, 88).rstrip()
        self.recording = text(88, 168).rstrip()
        self.startdate = text(168, 176)
        self.starttime = text(176, 184)
        self.reserved = text(192, 236).strip()
        self.n_records = int(text(236, 244))
        self.record_duration = float(text(244, 252))
        self.ns = int(text(252, 256))
        base = 256
        self.labels = [text(base + 16 * i, base + 16 * i + 16).strip() for i in range(self.ns)]
        spr_off = base + self.ns * (16 + 80 + 8 + 8 + 8 + 8 + 8 + 80)
        self.spr = [int(text(spr_off + 8 * i, spr_off + 8 * i + 8)) for i in range(self.ns)]
        self.header_bytes = 256 + 256 * self.ns
        self.rec_bytes = 2 * sum(self.spr)

    def header_start(self) -> datetime:
        dd, mm, yy = (int(x) for x in self.startdate.split("."))
        year = 1900 + yy if yy >= 85 else 2000 + yy  # EDF clipping rule
        hh, mi, ss = (int(x) for x in self.starttime.split("."))
        return datetime(year, mm, dd, hh, mi, ss, tzinfo=UTC)

    def recording_year(self) -> int:
        # "Startdate DD-MMM-YYYY ..."
        return int(self.recording.split()[1].split("-")[2])

    def annotation_index(self) -> int:
        return self.labels.index("EDF Annotations")

    def tals(self):
        """[(record, onset_seconds, [texts])] ; first TAL of each record is the time keeper."""
        ai = self.annotation_index()
        out = []
        pre = 2 * sum(self.spr[:ai])
        for r in range(self.n_records):
            off = self.header_bytes + r * self.rec_bytes + pre
            blob = self.raw[off : off + 2 * self.spr[ai]]
            for tal in blob.split(b"\x00"):
                if not tal:
                    continue
                parts = tal.split(b"\x14")
                onset = parts[0].split(b"\x15")[0]
                out.append((r, float(onset), [p.decode("utf-8") for p in parts[1:] if p]))
        return out

    def event_tals(self):
        seen_record: set[int] = set()
        res = []
        for r, onset, texts in self.tals():
            if r not in seen_record:
                seen_record.add(r)
                continue  # time keeper
            res.append((r, onset, texts))
        return res

    def timekeeper0(self) -> float:
        return [o for r, o, _ in self.tals() if r == 0][0]


# ---------------------------------------------------------------------------
# Fake-header scaffolding for cli.main / cli.convert_file
# ---------------------------------------------------------------------------
def make_header(
    path: Path,
    *,
    rates=(4.0,),
    segs=((T0, 4.0),),
    events=(),
    patient=None,
    sample_counts=None,
) -> NervusHeader:
    n = len(rates)
    segments = []
    for k, (date, dur) in enumerate(segs):
        counts = (
            np.array(sample_counts[k])
            if sample_counts is not None
            else np.rint(np.array(rates) * dur).astype(int)
        )
        segments.append(
            SegmentInfo(
                dateOLE=0.0,
                date=date,
                duration=dur,
                chName=[f"C{i + 1}" for i in range(n)],
                refName=["Ref"] * n,
                samplingRate=np.array(rates, dtype=float),
                scale=np.ones(n),
                sampleCount=counts,
                eegOffset=np.zeros(n),
            )
        )
    h = NervusHeader(filename=path)
    h.Segments = segments
    h.startDateTime = segs[0][0]
    h.matchingChannels = list(range(1, n + 1))
    h.targetSamplingRate = float(rates[0])
    h.Events = list(events)
    h.PatientInfo = patient
    return h


def ev(date, text="EVT", seg=None, dur=0.0) -> EventItem:
    return EventItem(
        dateOLE=0.0, dateFraction=0.0, date=date, duration=dur, user="u",
        GUID="{TEST}", label=text, IDStr="Annotation", annotation=None, segmentIndex=seg,
    )


@pytest.fixture
def patch_cli(monkeypatch):
    """Install a fake reader. Returns a dict the test fills: factory(path)->header, data."""
    state = {"factory": None, "data": None, "seg": None}

    def fake_read_header(path, **_kw):
        h = state["factory"](Path(path))
        return {"Fs": float(h.targetSamplingRate)}, h

    def fake_read_data(path, header, channels=None, begsample=None, endsample=None):
        d = state["data"](Path(path))
        return d

    monkeypatch.setattr(cli, "read_nervus_header", fake_read_header)
    monkeypatch.setattr(cli, "read_nervus_data", fake_read_data)
    monkeypatch.setattr(
        cli, "_read_segment_waveform",
        lambda p, h, ch, i: state["seg"](Path(p), i),
    )
    return state


# ===========================================================================
# DISC-01  discovery
# ===========================================================================
def _touch(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x00")
    return p


def _names(paths) -> set[str]:
    return {str(p) for p in paths}


def _assert_finds_uppercase(discover, root: Path) -> None:
    for n in ("lower.e", "UPPER.E", "UPPER2.EEG", "lower2.eeg"):
        _touch(root / n)
    found = {p.name for p in discover(root, "*.e")}
    assert found == {"lower.e", "UPPER.E", "UPPER2.EEG", "lower2.eeg"}


@pytest.mark.xfail(strict=True, reason="DISC-01: uppercase .E/.EEG are not discovered by the default '*.e' glob")
def test_disc01_uppercase_extensions_discovered(tmp_path):
    _assert_finds_uppercase(cli._discover_inputs, tmp_path)


def test_disc01_mutation_case_insensitive_discovery_passes(tmp_path):
    def fixed(root, pattern):
        return sorted(p for p in root.iterdir() if p.suffix.lower() in (".e", ".eeg"))

    _assert_finds_uppercase(fixed, tmp_path)


def test_disc01_default_glob_is_nonrecursive_nested_files_skipped_silently(tmp_path):
    """Pinned (CONDITIONAL on corpus layout): nested dirs are skipped without any warning."""
    _touch(tmp_path / "top.e")
    _touch(tmp_path / "sub" / "deep" / "nested.e")
    found = cli._discover_inputs(tmp_path, "*.e")
    assert {p.name for p in found} == {"top.e"}
    # explicit recursive glob does work and preserves the relative tree in the output path
    rec = cli._discover_inputs(tmp_path, "**/*.e")
    assert {p.name for p in rec} == {"top.e", "nested.e"}
    nested = tmp_path / "sub" / "deep" / "nested.e"
    assert cli._candidate_output_path(nested, tmp_path / "out", tmp_path) == (
        tmp_path / "out" / "sub" / "deep" / "nested.edf"
    )


def test_disc01_same_stem_e_and_eeg_get_distinct_digest_names(tmp_path, patch_cli):
    """NOT-A-DEFECT: collision inside one invocation is resolved with a path digest."""
    _touch(tmp_path / "in" / "case.e")
    _touch(tmp_path / "in" / "case.eeg")
    patch_cli["factory"] = lambda p: make_header(p)
    patch_cli["data"] = lambda p: np.arange(8, dtype=np.float32).reshape(1, 8)
    out = tmp_path / "out"
    assert cli.main(["--in", str(tmp_path / "in"), "--out", str(out)]) == 0
    names = sorted(p.name for p in out.glob("*.edf"))
    assert len(names) == 2 and all(n.startswith("case_") for n in names)


def test_disc01_cross_invocation_overwrite_is_silent_documented(tmp_path, patch_cli):
    """Two different sources with the same stem, converted in two invocations into the same
    --out. The digest only protects within one invocation."""
    _touch(tmp_path / "a" / "rec.e")
    _touch(tmp_path / "b" / "rec.e")
    patch_cli["factory"] = lambda p: make_header(p)
    patch_cli["data"] = lambda p: np.full((1, 8), 10.0 if "/a/" in str(p) else 99.0, np.float32)
    out = tmp_path / "out"
    assert cli.main(["--in", str(tmp_path / "a" / "rec.e"), "--out", str(out)]) == 0
    assert cli.main(["--in", str(tmp_path / "b" / "rec.e"), "--out", str(out)]) == 0
    assert (out / "rec.edf").exists()
    assert len(list(out.glob("*.edf"))) == 1  # b/rec.e replaced a/rec.e


@pytest.mark.xfail(strict=True, reason="DISC-01: second invocation silently overwrites the first source's EDF (no existence guard)")
def test_disc01_cross_invocation_must_not_destroy_earlier_output(tmp_path, patch_cli):
    _touch(tmp_path / "a" / "rec.e")
    _touch(tmp_path / "b" / "rec.e")
    patch_cli["factory"] = lambda p: make_header(p)
    patch_cli["data"] = lambda p: np.full((1, 8), 10.0 if "/a/" in str(p) else 99.0, np.float32)
    out = tmp_path / "out"
    rc1 = cli.main(["--in", str(tmp_path / "a" / "rec.e"), "--out", str(out)])
    rc2 = cli.main(["--in", str(tmp_path / "b" / "rec.e"), "--out", str(out)])
    assert rc1 == 0
    assert rc2 != 0 or len(list(out.glob("*.edf"))) == 2


def _split_collision_setup(tmp_path, patch_cli):
    _touch(tmp_path / "in" / "rec.e")
    _touch(tmp_path / "in" / "rec_seg1.e")
    two = ((T0, 4.0), (T0 + timedelta(seconds=10), 4.0))

    def factory(p):
        return make_header(p, segs=two if p.stem == "rec" else ((T0, 4.0),))

    patch_cli["factory"] = factory
    patch_cli["data"] = lambda p: np.zeros((1, 16), np.float32)
    patch_cli["seg"] = lambda p, i: np.full((16, 1), 5.0 if p.stem == "rec" else 77.0, np.float32)


@pytest.mark.xfail(strict=True, reason="DISC-01: generated _seg{N} split names are not part of collision detection; rec_seg1.e overwrites rec's segment 1")
def test_disc01_split_name_collision(tmp_path, patch_cli):
    _split_collision_setup(tmp_path, patch_cli)
    out = tmp_path / "out"
    rc = cli.main(["--in", str(tmp_path / "in"), "--out", str(out), "--split-by-segment"])
    assert rc == 0
    # rec -> rec_seg1, rec_seg2 ; rec_seg1 (single segment) -> rec_seg1 : must be 3 distinct files
    assert len(list(out.glob("*.edf"))) == 3


@pytest.mark.xfail(strict=True, reason="DISC-01/ops: exit code is 0 although some inputs failed; no failure manifest")
def test_disc01_partial_batch_failure_exit_code(tmp_path, patch_cli):
    _touch(tmp_path / "in" / "good.e")
    _touch(tmp_path / "in" / "bad.e")

    def factory(p):
        if p.stem == "bad":
            raise ValueError("corrupt")
        return make_header(p)

    patch_cli["factory"] = factory
    patch_cli["data"] = lambda p: np.zeros((1, 8), np.float32)
    rc = cli.main(["--in", str(tmp_path / "in"), "--out", str(tmp_path / "out")])
    assert rc != 0


# ===========================================================================
# Synthetic legacy .e/.eeg builder (shared by PARSE-01 / DATE-01 / ID-02)
# ===========================================================================
def build_legacy(path: Path, *, date=(15, 6, 2021), hms=(8, 30, 45), rate=256, ntr=2, nvals=64) -> Path:
    buf = bytearray(26000 + nvals * ntr * 2)
    struct.pack_into("<h", buf, 336, 0)
    pos = 24914
    struct.pack_into("<i", buf, pos, 0)
    pos += 4
    data_start = 26000
    locs = [(0, 25000, 60), (1, 25100, 8 + 48 * ntr), (5, data_start, nvals * ntr * 2)]
    struct.pack_into("<h", buf, pos, len(locs))
    pos += 2
    for lid, start, length in locs:
        struct.pack_into("<hii", buf, pos, lid, start, length)
        pos += 10
    h, m, s = hms
    struct.pack_into("<9H", buf, 25000, s, m, h, *date, 0, 0, 0)
    struct.pack_into("<hhh", buf, 25100, rate, ntr, ntr)
    p = 25106
    for i in range(ntr):
        buf[p : p + 6] = f"Ch{i + 1}".encode().ljust(6, b"\x00")
        p += 6 + 2
        buf[p : p + 6] = b"Ref".ljust(6, b"\x00")
        p += 6
        struct.pack_into("<f", buf, p, 1.0)
        p += 4 + 14
        struct.pack_into("<f", buf, p, 0.5)
        p += 4 + 12
    struct.pack_into(f"<{nvals * ntr}h", buf, data_start, *range(nvals * ntr))
    path.write_bytes(bytes(buf))
    return path


# ===========================================================================
# PARSE-01  routing
# ===========================================================================
def test_parse01_legacy_e_with_zero_index_routes_to_legacy(tmp_path):
    p = build_legacy(tmp_path / "old.e")
    pub, h = hdr.read_nervus_header(p)
    assert h.format == "nervus-legacy-e"
    assert pub["Fs"] == 256.0 and pub["nChans"] == 2
    assert h.startDateTime == datetime(2021, 6, 15, 8, 30, 45, tzinfo=UTC)


@pytest.mark.parametrize("suffix", [".eeg", ".EEG"])
def test_parse01_eeg_suffix_routes_to_legacy_eeg_case_insensitive(tmp_path, suffix):
    p = build_legacy(tmp_path / f"old{suffix}")
    _, h = hdr.read_nervus_header(p)
    assert h.startDateTime == datetime(2021, 6, 15, 8, 30, 45, tzinfo=UTC)


def test_parse01_eeg_suffix_with_non_legacy_content_is_loud(tmp_path):
    """.eeg is routed purely by suffix: a modern-layout file renamed .eeg is a loud error."""
    p = tmp_path / "modern_named.eeg"
    p.write_bytes(bytes(40000))
    with pytest.raises(ValueError, match="Unsupported legacy"):
        hdr.read_nervus_header(p)


@pytest.mark.xfail(strict=True, reason="PARSE-01: zero-index .e silently falls back to the legacy parser; no log/warning of the swallowed modern error")
def test_parse01_fallback_is_logged(tmp_path, monkeypatch, caplog):
    p = build_legacy(tmp_path / "x.e")

    def boom(_h):
        raise RuntimeError("MODERN-PARSE-FAILED-MARKER")

    monkeypatch.setattr(hdr, "_read_static_packets", boom)
    with caplog.at_level(logging.DEBUG):
        _, h = hdr.read_nervus_header(p)
    assert h.format == "nervus-legacy-e"  # accepted as legacy ...
    assert "MODERN-PARSE-FAILED-MARKER" in caplog.text or any(
        r.levelno >= logging.WARNING for r in caplog.records
    )  # ... but the fallback must be recorded


@pytest.mark.xfail(strict=True, reason="PARSE-01: when both parsers fail only the legacy error survives; the modern error is dropped")
def test_parse01_modern_error_visible_when_both_fail(tmp_path, monkeypatch):
    p = tmp_path / "corrupt.e"
    p.write_bytes(bytes(4096))

    def boom(_h):
        raise RuntimeError("MODERN-PARSE-FAILED-MARKER")

    monkeypatch.setattr(hdr, "_read_static_packets", boom)
    with pytest.raises(ValueError) as info:
        hdr.read_nervus_header(p)
    chain, e = [], info.value
    while e is not None:
        chain.append(repr(e))
        e = e.__cause__ or e.__context__
    assert any("MODERN-PARSE-FAILED-MARKER" in c for c in chain)


@pytest.mark.skip(reason="needs Computerome: PARSE-01 branch counts")
def test_parse01_corpus_branch_counts():
    """Read-only: for every .e/.eeg count (a) suffix route, (b) index_idx==0 vs !=0,
    (c) zero-index files where the modern attempt raised (exception class) and legacy was
    taken, (d) legacy-accepted files whose 8-byte-offset 336/24914 structures look unlike a
    vendor legacy file (nr_sec, n_sec plausibility). Denominator: all discovered files."""


# ===========================================================================
# PARSE-02  main-index extents
# ===========================================================================
def _index_image(entries, *, file_size=200):
    img = bytearray(file_size)
    struct.pack_into("<Q", img, 8, len(entries))
    p = 16
    for sec, off, ln in entries:
        struct.pack_into("<QQQ", img, p, sec, off, (ln << 32) | ln)
        p += 24
    struct.pack_into("<Q", img, p, 0)
    return io.BytesIO(bytes(img))


def test_parse02_index_accepts_extent_beyond_eof_but_stream_read_fails_loudly():
    handle = _index_image([(1, 10**6, 152 * 3)])
    entries = hdr._read_main_index(handle, 8, 1)
    assert entries[0].offset == 10**6  # not rejected at index time
    sp = [StaticPacket(tag="SegmentStream", index=1, IDStr="SegmentStream")]
    ts = [{"date": None, "entries": [_tse("C1", 256.0)], "source": "dynamic"}]
    with pytest.raises((EOFError, OSError, ValueError)):
        hdr._read_segments(handle, sp, entries, ts)


def test_parse02_overlapping_payload_extents_not_flagged_pinned():
    handle = _index_image([(1, 100, 40), (2, 110, 40)])
    entries = hdr._read_main_index(handle, 8, 2)
    assert (entries[0].offset + entries[0].sectionL) > entries[1].offset  # overlap accepted


def test_parse02_chain_checks_exist_repeat_pointer_and_short_chain():
    img = bytearray(200)
    struct.pack_into("<Q", img, 8, 1)
    struct.pack_into("<QQQ", img, 16, 1, 50, (4 << 32) | 4)
    struct.pack_into("<Q", img, 40, 8)  # next pointer loops to itself
    with pytest.raises(ValueError, match="repeated block pointer"):
        hdr._read_main_index(io.BytesIO(bytes(img)), 8, 2)
    struct.pack_into("<Q", img, 40, 0)
    with pytest.raises(ValueError, match="chain ended"):
        hdr._read_main_index(io.BytesIO(bytes(img)), 8, 2)


@pytest.mark.skip(reason="needs Computerome: PARSE-02 extents")
def test_parse02_corpus_extent_audit():
    """Read-only: per file, for every MainIndex entry check offset+sectionL <= filesize and
    list pairwise overlaps by stream id; for every dynamic packet compare packetSize with
    collected bytes (note PR #2 already hardens this). Report counts per stream id; denominator:
    parsed .e files."""


# ===========================================================================
# TS-01 / TS-02
# ===========================================================================
def _tse(label, rate, res=1.0) -> TSEntry:
    return TSEntry(label=label, activeSensor=label, refSensor="Ref", lowcut=0.0, hiCut=0.0,
                   samplingRate=rate, resolution=res, specialMark="0", notch=False, eeg_offset=0.0)


def _utf16(text, units):
    return text.encode("utf-16le").ljust(units * 2, b"\x00")


def _ts_entry_bytes(label, rate, res=0.5, offset_bytes=None) -> bytes:
    body = _utf16(label, 64) + _utf16("S", 32) + _utf16("R", 4) + bytes(hdr.TS_ENTRY_RESERVED)
    body += struct.pack("<dddd", 0.5, 70.0, rate, res) + struct.pack("<HH", 0, 0)
    body += offset_bytes if offset_bytes is not None else struct.pack("<d", 0.0)
    return body.ljust(hdr.TS_ENTRY_STRIDE, b"\x00")


def _dyn_ts(rates) -> bytes:
    entries = b"".join(_ts_entry_bytes(f"C{i}", r) for i, r in enumerate(rates))
    body = bytearray(760)
    body[752:756] = struct.pack("<I", len(rates))
    return bytes(body) + entries


def _static_ts_image(rates):
    entries = b"".join(_ts_entry_bytes(f"S{i}", r) for i, r in enumerate(rates))
    buf = bytearray(736)
    buf[728:732] = struct.pack("<I", len(rates))
    buf += entries
    img = bytearray(64) + b"\x00" * 16 + struct.pack("<Q", len(buf)) + bytes(buf)
    sp = [StaticPacket(tag=TS_GUID, index=2, IDStr="TSGUID")]
    mi = [MainIndexEntry(1, 0, 0, 0), MainIndexEntry(2, 64, len(img) - 64, len(img) - 64)]
    return io.BytesIO(bytes(img)), sp, mi


def test_ts01_sanity_gate_accepts_table_with_half_invalid_entries_pinned():
    entries = [_tse("a", 256.0), _tse("b", 256.0), _tse("c", float("nan")), _tse("d", 1e9)]
    assert hdr._ts_entries_sane(entries) is True  # 2 of 4 valid passes (half the channels garbage)
    entries3 = [_tse("a", 256.0), _tse("b", 0.0), _tse("c", float("nan"))]
    assert hdr._ts_entries_sane(entries3) is True  # 1 of 3 valid passes (3//2 == 1)


def test_ts01_static_fallback_has_no_sanity_gate_pinned():
    handle, sp, mi = _static_ts_image([0.0, float("nan"), 256.0])
    (pkt,) = hdr._read_tsinfo_packets(handle, sp, [], mi)
    assert pkt["source"] == "static"
    rates = [e.samplingRate for e in pkt["entries"]]
    assert rates[0] == 0.0 and math.isnan(rates[1])  # garbage accepted without complaint


def test_ts01_insane_dynamic_table_silently_replaced_by_static_pinned():
    handle, sp, mi = _static_ts_image([128.0])
    dyn = [{"IDStr": "TSGUID", "data": _dyn_ts([0.0, 0.0]), "date": T0}]
    (pkt,) = hdr._read_tsinfo_packets(handle, sp, dyn, mi)
    assert pkt["source"] == "static" and pkt["entries"][0].samplingRate == 128.0


def test_ts01_float32_offset_fallback_heuristic_known_answer():
    nan_double = struct.pack("<f", 1.5) + b"\xff\xff\xff\xff"  # double is NaN -> f32 branch
    buf = bytearray(760) + _ts_entry_bytes("A", 256.0, offset_bytes=nan_double)
    buf[752:756] = struct.pack("<I", 1)
    (e,) = hdr._parse_tsinfo_entries(bytes(buf), 752, 760)
    assert e.eeg_offset == 1.5
    big = struct.pack("<d", 2.5e9)  # legitimate-looking large double -> low 4 bytes read as f32 = 0.0
    buf = bytearray(760) + _ts_entry_bytes("A", 256.0, offset_bytes=big)
    buf[752:756] = struct.pack("<I", 1)
    (e,) = hdr._parse_tsinfo_entries(bytes(buf), 752, 760)
    assert e.eeg_offset != 2.5e9 and abs(e.eeg_offset) < 1e-6  # silently replaced by low-4-bytes-as-f32 garbage, pinned


def test_ts01_truncated_table_is_shortened_silently_pinned_pr2_covers():
    buf = bytearray(_dyn_ts([256.0, 256.0, 256.0]))
    assert len(hdr._parse_tsinfo_entries(bytes(buf[: len(buf) - 552]), 752, 760)) == 2  # declared 3


@pytest.mark.skip(reason="needs Computerome: TS-01 population counts")
def test_ts01_corpus_measure():
    """Read-only: per TS packet (dynamic and static) record declared count, entries parsed,
    number failing _ts_entries_sane individually (rate<=0.1/>=2e5/non-finite, |res|>=1e9),
    number of files where static fallback was used and whether dynamic packets existed but all
    failed sanity; count entries whose double eeg_offset is non-finite or |x|>1e9 (f32 branch).
    Denominator: files with >=1 TS packet; also cross-check packet bytes vs 760+552*count."""


def _dp(date, tag):
    return {"date": date, "entries": [tag], "source": "dynamic"}


def test_ts02_selection_rules_pinned():
    seg = T0
    # sole packet always selected, even when dated after the segment
    assert hdr._select_tsinfo_for_segment(seg, [_dp(T0 + timedelta(hours=1), "A")]) == ["A"]
    # first dated packet applies to segments before its own time
    pk = [_dp(T0 + timedelta(minutes=10), "A"), _dp(T0 + timedelta(minutes=20), "B")]
    assert hdr._select_tsinfo_for_segment(seg, pk) == ["A"]
    # latest packet at or before the segment start
    assert hdr._select_tsinfo_for_segment(T0 + timedelta(minutes=15), pk) == ["A"]
    assert hdr._select_tsinfo_for_segment(T0 + timedelta(minutes=25), pk) == ["B"]
    # undated multi-packet: first wins
    assert hdr._select_tsinfo_for_segment(seg, [_dp(None, "U1"), _dp(None, "U2")]) == ["U1"]


def _segment_stream(records, extra_sections=()):
    """records: list of (date_ole, duration). Returns handle, static, main_index."""
    def rec(d, dur):
        return struct.pack("<dxxxxxxxxd", d, dur) + bytes(128)

    img = bytearray(64)
    entries = []
    for chunk in (records, *extra_sections):
        blob = b"".join(rec(d, du) for d, du in chunk)
        entries.append(MainIndexEntry(1, len(img), len(blob), len(blob)))
        img += blob + b"\xee" * 5
    sp = [StaticPacket(tag="SegmentStream", index=1, IDStr="SegmentStream")]
    return io.BytesIO(bytes(img)), sp, entries


def _ole(dt: datetime) -> float:
    return ((dt.replace(tzinfo=None) - datetime(1899, 12, 30)).total_seconds()) / 86400.0


def test_ts02_rate_change_inside_segment_geometry_reference():
    """Reference geometry helper proving the scenario is expressible: a dated TS packet lying
    strictly inside a segment interval."""
    seg_start, dur = T0, 120.0
    pk = [T0, T0 + timedelta(seconds=60)]
    inside = [p for p in pk if seg_start < p < seg_start + timedelta(seconds=dur)]
    assert len(inside) == 1


@pytest.mark.xfail(strict=True, reason="TS-02: a TSInfo change strictly inside a segment is neither modeled nor reported; first table silently wins")
def test_ts02_change_inside_segment_not_silent(caplog):
    handle, sp, mi = _segment_stream([(_ole(T0), 120.0)])
    pk = [
        {"date": T0, "entries": [_tse("C1", 256.0)], "source": "dynamic"},
        {"date": T0 + timedelta(seconds=60), "entries": [_tse("C1", 512.0)], "source": "dynamic"},
    ]
    with caplog.at_level(logging.DEBUG):
        try:
            (seg,) = hdr._read_segments(handle, sp, mi, pk)
        except ValueError:
            return  # refusing is acceptable
    assert any(r.levelno >= logging.WARNING for r in caplog.records)


@pytest.mark.skip(reason="needs Computerome: TS-02 classification")
def test_ts02_corpus_measure():
    """Read-only: per file, list dynamic TSGUID packet dates and segment [start, start+dur]
    intervals; count (a) segments starting before the first dated packet, (b) packets dated
    strictly inside a segment interval (and whether samplingRate/resolution/label set differ
    between them), (c) files with a sole undated or later-dated packet. Denominator: files with
    >=1 dynamic TS packet / segments."""


# ===========================================================================
# SEG-01
# ===========================================================================
def _one_ts():
    return [{"date": None, "entries": [_tse("C1", 256.0)], "source": "dynamic"}]


def test_seg01_single_section_known_answer():
    handle, sp, mi = _segment_stream([(_ole(T0), 10.0), (_ole(T0 + timedelta(seconds=60)), 20.0)])
    segs = hdr._read_segments(handle, sp, mi, _one_ts())
    assert [s.duration for s in segs] == [10.0, 20.0]
    assert list(segs[0].sampleCount) == [2560] and list(segs[1].sampleCount) == [5120]
    assert segs[1].date == T0 + timedelta(seconds=60)


def _assert_all_sections_read(read_segments):
    a = [(_ole(T0), 10.0)]
    b = [(_ole(T0 + timedelta(seconds=100)), 10.0)]
    handle, sp, mi = _segment_stream(a, extra_sections=[b])
    assert len(read_segments(handle, sp, mi, _one_ts())) == 2


@pytest.mark.xfail(strict=True, reason="SEG-01: only the first SegmentStream section is read; later sections' segments are dropped")
def test_seg01_multi_section_segment_stream():
    _assert_all_sections_read(hdr._read_segments)


def test_seg01_mutation_reference_concatenating_reader_passes():
    def ref(handle, sp, mi, ts):
        out = []
        for e in [m for m in mi if m.sectionIdx == sp[0].index]:
            handle.seek(e.offset)
            for _ in range(e.sectionL // 152):
                d, dur = struct.unpack("<dxxxxxxxxd", handle.read(24))
                handle.read(128)
                out.append((d, dur))
        return out

    _assert_all_sections_read(ref)


def test_seg01_partial_trailing_record_ignored_silently_pinned():
    handle, sp, mi = _segment_stream([(_ole(T0), 1.0), (_ole(T0), 2.0)])
    mi[0] = MainIndexEntry(1, mi[0].offset, mi[0].blockL + 50, mi[0].sectionL + 50)
    assert len(hdr._read_segments(handle, sp, mi, _one_ts())) == 2


def test_seg01_samplecount_is_rint_of_rate_times_duration_banker_rounding_pinned():
    # 2560.5 samples -> numpy rint rounds half to even -> 2560 (round-half-up would give 2561)
    handle, sp, mi = _segment_stream([(_ole(T0), 2560.5 / 256.0)])
    (seg,) = hdr._read_segments(handle, sp, mi, _one_ts())
    assert list(seg.sampleCount) == [2560]


@pytest.mark.xfail(strict=True, reason="SEG-N1: NaN/negative segment duration accepted; sampleCount becomes INT_MIN / negative")
@pytest.mark.parametrize("dur", [float("nan"), -5.0])
def test_segn1_invalid_duration_rejected(dur):
    handle, sp, mi = _segment_stream([(_ole(T0), dur)])
    with pytest.raises(ValueError):
        hdr._read_segments(handle, sp, mi, _one_ts())


def test_seg01_segment_order_not_validated_pinned():
    handle, sp, mi = _segment_stream([(_ole(T0 + timedelta(seconds=100)), 10.0), (_ole(T0), 10.0)])
    segs = hdr._read_segments(handle, sp, mi, _one_ts())
    assert segs[0].date > segs[1].date  # out-of-order accepted; event seg-index scan assumes sorted


def test_segn2_segments_with_different_channel_counts_crash_not_silent():
    """TS tables with different channel counts across segments: _build_public_header raises
    IndexError (not the ValueError it catches). Loud, but an unhelpful crash."""
    def seg(n):
        return SegmentInfo(0.0, T0, 10.0, [f"C{i}" for i in range(n)], ["R"] * n,
                           np.full(n, 256.0), np.ones(n), np.full(n, 2560), np.zeros(n))
    h = NervusHeader(filename=Path("x.e"))
    h.Segments = [seg(3), seg(2)]
    with pytest.raises(IndexError):
        hdr._build_public_header(h)


@pytest.mark.skip(reason="needs Computerome: SEG-01 population + rounding")
def test_seg01_corpus_measure():
    """Read-only: (a) count of files with >1 main-index entry for the SegmentStream id and
    sum(sectionL)//152 vs first-section count; (b) per channel: sum over segments of
    rint(rate*duration) versus DataStream raw bytes/(2*nchannels) (denominator: segments and
    files); (c) segment order/overlap/gap statistics from date and date+duration."""


# ===========================================================================
# DATE-01
# ===========================================================================
def _assert_invalid_ole_not_epoch(fn):
    for bad in (float("nan"), 1e300, float("inf")):
        try:
            got = fn(bad)
        except (ValueError, OverflowError):
            continue
        assert got is None or got != hdr.POSIX_EPOCH, f"{bad!r} silently became the Unix epoch"


@pytest.mark.xfail(strict=True, reason="DATE-01: invalid OLE timestamp silently becomes 1970-01-01 (Unix epoch)")
def test_date01_invalid_ole_must_not_become_epoch():
    _assert_invalid_ole_not_epoch(hdr._ole_to_datetime)


def test_date01_mutation_strict_converter_passes():
    def strict(v):
        got = hdr._ole_to_datetime(v)
        if got == hdr.POSIX_EPOCH:
            raise ValueError("bad OLE")
        return got

    _assert_invalid_ole_not_epoch(strict)


def test_date01_whole_second_ole_round_trips_exactly():
    """NOT-A-DEFECT: float OLE days do not push whole seconds to x.999999 (checked over a day)."""
    base = 44000.0
    for s in range(0, 86400, 7):
        got = hdr._ole_to_datetime(base + s / 86400.0).replace(tzinfo=None)
        assert got == datetime(1899, 12, 30) + timedelta(days=base, seconds=s)


def test_date01_ole_zero_is_1899_not_epoch():
    assert hdr._ole_to_datetime(0.0).year == 1899


def _edf_for_start(tmp_path, start, events=None, name="s.edf"):
    p = tmp_path / name
    edf_writer.write_edf(p, np.zeros((8, 1), np.float32), 4.0, ["C3"], {}, recording_start=start,
                         annotations=events if events is not None else [])
    return Edf(p)


@pytest.mark.xfail(strict=True, reason="DATE-01: epoch fallback 1970 is written as header yy=70 which EDF readers decode as 2070")
def test_date01_epoch_start_header_year_matches_recording_field(tmp_path):
    e = _edf_for_start(tmp_path, hdr.POSIX_EPOCH)
    assert e.recording_year() == 1970
    assert e.header_start().year == e.recording_year()


@pytest.mark.xfail(strict=True, reason="DATE-01: 1899-12-30 (OLE 0) written as yy=99 and decoded as 1999")
def test_date01_ole_zero_header_year_roundtrip(tmp_path):
    e = _edf_for_start(tmp_path, hdr._ole_to_datetime(0.0))
    assert e.header_start().year == e.recording_year() == 1899


def test_date01_in_range_year_round_trips(tmp_path):
    e = _edf_for_start(tmp_path, datetime(2084, 12, 31, 23, 59, 59))
    assert e.header_start() == datetime(2084, 12, 31, 23, 59, 59, tzinfo=UTC)


def test_date01_missing_start_uses_wall_clock_now_pinned(tmp_path):
    """CONDITIONAL: only reachable by direct API (every real header carries a segment date)."""
    p = tmp_path / "n.edf"
    before = datetime.utcnow().replace(microsecond=0)
    edf_writer.write_edf(p, np.zeros((8, 1), np.float32), 4.0, ["C3"], {}, recording_start=None)
    after = datetime.utcnow()
    e = Edf(p)
    assert before.date() <= e.header_start().date() <= after.date()
    assert e.recording_year() == before.year


def _frac_case(tmp_path, *, patch=False, monkeypatch=None):
    start = datetime(2021, 5, 5, 8, 30, 0, 750000, tzinfo=UTC)
    truth = start + timedelta(seconds=1.0)
    events = [ev(truth, "EVT")]
    return start, truth, events


def _reader_times(e: Edf):
    hs = e.header_start()
    sample0 = hs + timedelta(seconds=e.timekeeper0())
    (rec, onset, _t), = e.event_tals()
    return sample0, hs + timedelta(seconds=onset)


def _assert_fractional_start_preserved(e: Edf, start, truth):
    sample0, event_t = _reader_times(e)
    assert abs((sample0 - start).total_seconds()) < 1e-3
    assert abs((event_t - truth).total_seconds()) < 1e-3


@pytest.mark.xfail(strict=True, reason="DATE-01: EDF start truncated to whole seconds; fractional start (0.75 s) lost for sample 0 and event onsets")
def test_date01_fractional_second_start_preserved(tmp_path):
    start, truth, events = _frac_case(tmp_path)
    e = _edf_for_start(tmp_path, start, events)
    _assert_fractional_start_preserved(e, start, truth)


def test_date01_mutation_time_keeper_carries_fraction_passes(tmp_path, monkeypatch):
    start, truth, events = _frac_case(tmp_path)
    orig = edf_writer._format_time_keeper_tal
    monkeypatch.setattr(edf_writer, "_format_time_keeper_tal", lambda t: orig(t + 0.75))
    e = _edf_for_start(tmp_path, start.replace(microsecond=0), events)  # onsets vs truncated start
    _assert_fractional_start_preserved(e, start, truth)


def test_date01_truncation_never_rolls_over_midnight(tmp_path):
    e = _edf_for_start(tmp_path, datetime(2021, 12, 31, 23, 59, 59, 999000, tzinfo=UTC))
    assert (e.startdate, e.starttime) == ("31.12.21", "23.59.59")
    assert e.recording.startswith("Startdate 31-DEC-2021")


def test_date01_legacy_year_normalisation_differs_between_readers():
    assert legacy._build_datetime([5, 5, 103], [1, 2, 3]).year == 103  # unnormalised, valid datetime!
    assert legacy_eeg._build_datetime([5, 5, 103], [1, 2, 3]).year == 2003
    assert legacy._build_datetime([5, 5, 21], [1, 2, 3]).year == legacy_eeg._build_datetime([5, 5, 21], [1, 2, 3]).year == 2021


@pytest.mark.xfail(strict=True, reason="DATE-01: legacy.py leaves 100..1899 years unnormalised (103 -> year 103) unlike legacy_eeg.py (2003)")
def test_date01_legacy_e_year_103_is_2003():
    assert legacy._build_datetime([5, 5, 103], [1, 2, 3]).year == 2003


@pytest.mark.parametrize("mod", [legacy, legacy_eeg])
def test_date01_legacy_clamping_and_epoch_fallbacks_pinned(mod):
    ep = datetime(1970, 1, 1, tzinfo=UTC)
    assert mod._build_datetime([5, 13, 2021], [1, 2, 3]) == datetime(2021, 12, 5, 1, 2, 3, tzinfo=UTC)  # month clamped
    assert mod._build_datetime([5, 0, 2021], [1, 2, 3]) == datetime(2021, 1, 5, 1, 2, 3, tzinfo=UTC)  # month 0 -> 1
    assert mod._build_datetime([0, 5, 2021], [1, 2, 3]) == datetime(2021, 5, 1, 1, 2, 3, tzinfo=UTC)  # day 0 -> 1
    assert mod._build_datetime([31, 2, 2005], [1, 2, 3]) == ep  # impossible date -> epoch
    assert mod._build_datetime([5, 5, 2021], [25, 2, 3]) == ep  # hour 25 -> epoch
    assert mod._build_datetime([5, 5, 2021], [1, 2, 60]) == ep  # second 60 -> epoch
    assert mod._build_datetime([15, 6, 2021], [8, 30, 45]) == datetime(2021, 6, 15, 8, 30, 45, tzinfo=UTC)


@pytest.mark.xfail(strict=True, reason="DATE-01: impossible legacy date components are silently altered/replaced (month 13 -> December)")
@pytest.mark.parametrize("mod", [legacy, legacy_eeg])
def test_date01_legacy_impossible_date_not_silently_altered(mod):
    got = mod._build_datetime([5, 13, 2021], [1, 2, 3])
    assert got is None or got.month != 12


@pytest.mark.skip(reason="needs Computerome: DATE-01 population")
def test_date01_corpus_measure():
    """Read-only: per file (a) Segments[0].dateOLE non-finite/out-of-range or equal to 0 (count
    of 1970/1899 fallbacks), (b) legacy start components that triggered clamp/epoch/<1900 year,
    (c) fraction with nonzero microseconds in Segments[0].date, (d) cross-check EDF header yy=70
    against source dates to attribute (or not) the existing 2070 dates, (e) event/segment
    offsets > 0.5 s after truncation. Denominator: all files; report per reader (modern/legacy
    .e/.eeg)."""


# ===========================================================================
# ID / ID-02
# ===========================================================================
SYNTH = {"firstName": "Synth", "lastName": "Person", "altID": "SYNTH_ALT_0001",
         "patientID": "{00000000-0000-0000-0000-000000000000}",
         "sexID": "{0ADD99E3-ACCA-11CF-9B9A-0800099E03CD}",
         "DOB": datetime(1980, 3, 4, tzinfo=UTC)}


def _meta_edf(tmp_path, info, rules=(), fname="rec.e"):
    h = NervusHeader(filename=Path(fname))
    h.PatientInfo = info
    meta = cli._select_patient_metadata(Path(fname), list(rules), h)
    p = tmp_path / "id.edf"
    edf_writer.write_edf(p, np.zeros((8, 1), np.float32), 4.0, ["C3"], meta, recording_start=T0, annotations=[])
    return Edf(p)


def _assert_no_identifiers(e: Edf):
    for needle in ("SYNTH_ALT_0001", "Synth", "Person", "04-MAR-1980"):
        assert needle not in e.patient


@pytest.mark.xfail(strict=True, reason="ID: default export writes raw altID, name and DOB into the EDF patient field (upstream defaults to pseudonym)")
def test_id_default_output_must_not_carry_raw_identifiers(tmp_path):
    _assert_no_identifiers(_meta_edf(tmp_path, dict(SYNTH)))


def test_id_pinned_default_content_and_mutation_pseudonym_rule_passes(tmp_path):
    e = _meta_edf(tmp_path, dict(SYNTH))
    assert e.patient == "SYNTH_ALT_0001 M 04-MAR-1980 Synth_Person"
    rule = {"glob": "*.e", "PatientID": "P001", "PatientName": "X", "PatientBirthDate": "", "PatientSex": "X"}
    _assert_no_identifiers(_meta_edf(tmp_path, dict(SYNTH), [rule]))


def test_id_partial_override_leaks_name_and_dob_pinned(tmp_path):
    """CONDITIONAL: a rule that only pseudonymises PatientID leaves name/DOB/sex untouched."""
    e = _meta_edf(tmp_path, dict(SYNTH), [{"glob": "*.e", "PatientID": "P001"}])
    assert e.patient == "P001 M 04-MAR-1980 Synth_Person"


def test_id02_first_matching_glob_wins_and_unmatched_ignored(tmp_path):
    h = NervusHeader(filename=Path("/d/rec.e"))
    h.PatientInfo = dict(SYNTH)
    rules = [{"glob": "other*", "PatientID": "NOPE"}, {"glob": "rec*", "PatientID": "FIRST"},
             {"glob": "*.e", "PatientID": "SECOND"}]
    assert cli._select_patient_metadata(Path("/d/rec.e"), rules, h)["PatientID"] == "FIRST"


def test_id02_altid_preferred_over_guid_and_guid_leaks_when_altid_missing():
    info = dict(SYNTH)
    assert cli._patient_meta_from_header(NervusHeader(filename=Path("a"), PatientInfo=info))["PatientID"] == "SYNTH_ALT_0001"
    info["altID"] = ""
    assert cli._patient_meta_from_header(NervusHeader(filename=Path("a"), PatientInfo=info))["PatientID"] == info["patientID"]
    info["altID"] = "not a cpr at all"  # no validation of any kind
    assert cli._patient_meta_from_header(NervusHeader(filename=Path("a"), PatientInfo=info))["PatientID"] == "not a cpr at all"


def test_id02_sex_mapping_and_unknown_guid():
    def sx(g):
        return cli._patient_meta_from_header(NervusHeader(filename=Path("a"), PatientInfo={**SYNTH, "sexID": g}))["PatientSex"]
    assert sx("{0ADD99E3-ACCA-11CF-9B9A-0800099E03CD}") == "M"
    assert sx("{0add99e4-acca-11cf-9b9a-0800099e03cd}") == "F"
    assert edf_writer._format_edfplus_patient({"PatientSex": sx("{FFFFFFFF-0000-0000-0000-000000000000}")}).split()[1] == "X"
    assert sx("") == "X"


@pytest.mark.xfail(strict=True, reason="ID-02: unset DOB (OLE 0 -> 1899-12-30) is written as a real birthdate 30-DEC-1899")
def test_id02_unset_dob_must_be_unknown(tmp_path):
    e = _meta_edf(tmp_path, {**SYNTH, "DOB": hdr._ole_to_datetime(0.0)})
    assert e.patient.split()[2] == "X"


@pytest.mark.xfail(strict=True, reason="ID-02: invalid DOB timestamp (NaN -> epoch) is written as a real birthdate 01-JAN-1970")
def test_id02_invalid_dob_must_be_unknown(tmp_path):
    e = _meta_edf(tmp_path, {**SYNTH, "DOB": hdr._ole_to_datetime(float("nan"))})
    assert e.patient.split()[2] == "X"


def _distinct_names_stay_distinct(sanitize_patient):
    return sanitize_patient("Søren") != sanitize_patient("Sren")


@pytest.mark.xfail(strict=True, reason="ID-N1: non-ASCII characters in patient name are silently dropped (Soren->'Sren'); distinct patients can collide")
def test_idn1_non_ascii_name_not_silently_dropped():
    assert _distinct_names_stay_distinct(edf_writer._sanitize_subfield)


def test_idn1_mutation_transliterating_sanitizer_passes():
    table = str.maketrans({"ø": "o", "å": "a", "æ": "ae"})
    assert _distinct_names_stay_distinct(lambda t: edf_writer._sanitize_subfield(t.translate(table)))


def test_id_patient_field_truncated_at_80_bytes_silently_pinned(tmp_path):
    e = _meta_edf(tmp_path, {**SYNTH, "firstName": "A" * 60, "lastName": "B" * 60})
    assert len(e.patient) <= 80 and not e.patient.endswith("B" * 60)


def test_id02_legacy_has_no_patient_info_all_unknown(tmp_path):
    p = build_legacy(tmp_path / "old.e")
    _, h = hdr.read_nervus_header(p)
    m = cli._patient_meta_from_header(h)
    assert (m["PatientName"], m["PatientID"], m["PatientSex"]) == ("X", "X", "X")


@pytest.mark.skip(reason="needs Computerome: ID-02 independent identity audit")
def test_id02_corpus_measure():
    """Read-only, no identifiers leave the enclave: per file hash(altID) and classify altID
    shape (DDMMYY-XXXX valid CPR checksum/date, other, empty -> GUID fallback); count files whose
    DOB is 1899-12-30 / 1970-01-01 / after recording date; count same-altID-different-DOB and
    same-DOB-different-altID pairs; compare with an independent identity source."""


# ===========================================================================
# DUR  (sidecar/EDF duration = max samples / first rate)
# ===========================================================================
def _multirate_run(tmp_path, patch_cli, monkeypatch, rates, lens):
    ch = [np.linspace(-1, 1, n).astype(np.float32) for n in lens]
    patch_cli["factory"] = lambda p: make_header(p, rates=rates, segs=((T0, 10.0),))
    patch_cli["data"] = lambda p: None
    monkeypatch.setattr(cli, "_read_channels_native_multirate", lambda *a, **k: (ch, [float(r) for r in rates]))
    rec = _touch(tmp_path / "m.e")
    out = cli.convert_file(rec, tmp_path / "out", [], json_sidecar=True)
    return Edf(out), json.loads(out.with_suffix(".json").read_text())


def test_dur_edf_duration_is_correct_in_multirate_pinned(tmp_path, patch_cli, monkeypatch):
    e, _ = _multirate_run(tmp_path, patch_cli, monkeypatch, (256, 512), (2560, 5120))
    assert e.n_records == 10 and e.record_duration == 1.0


@pytest.mark.xfail(strict=True, reason="DUR: sidecar duration = max(samples)/FIRST channel rate (20 s reported for a 10 s recording)")
def test_dur_sidecar_matches_edf_duration_multirate(tmp_path, patch_cli, monkeypatch):
    e, js = _multirate_run(tmp_path, patch_cli, monkeypatch, (256, 512), (2560, 5120))
    assert js["duration_seconds"] == pytest.approx(e.n_records * e.record_duration)


def test_dur_conditional_on_channel_order_fast_channel_first_is_correct(tmp_path, patch_cli, monkeypatch):
    e, js = _multirate_run(tmp_path, patch_cli, monkeypatch, (512, 256), (5120, 2560))
    assert js["duration_seconds"] == pytest.approx(10.0)


def test_dur_mutation_reference_formula_gives_edf_duration():
    lens, rates = (2560, 5120), (256.0, 512.0)
    assert max(n / r for n, r in zip(lens, rates)) == 10.0  # correct oracle
    assert max(lens) / rates[0] == 20.0  # what cli.py:1422/1776-1824 computes


# ===========================================================================
# TIME  (concatenated segments, gap removal)
# ===========================================================================
GAP_SEGS = ((T0, 4.0), (T0 + timedelta(seconds=3604), 4.0))  # 3600 s wall-clock gap


def test_time_events_map_to_concatenated_data_timeline_pinned():
    h = make_header(Path("x.e"), segs=GAP_SEGS)
    e = ev(T0 + timedelta(seconds=3605), "SEG2", seg=1)
    (out,) = cli._adjust_events_for_gaps([e], h.Segments, h.startDateTime)
    assert (out.date - T0).total_seconds() == pytest.approx(5.0)  # 4 s of seg 1 + 1 s into seg 2


def _gap_edf(tmp_path, patch_cli, events, segs=GAP_SEGS, **hk):
    patch_cli["factory"] = lambda p: make_header(p, segs=segs, events=events, **hk)
    patch_cli["data"] = lambda p: np.arange(32, dtype=np.float32).reshape(1, 32)
    rec = _touch(tmp_path / "g.e")
    return Edf(cli.convert_file(rec, tmp_path / "out", []))


@pytest.mark.xfail(strict=True, reason="TIME: a 3600 s gap is removed from a continuous 'EDF+C' file; no gap annotation, no EDF+D, no initial/inter-segment offset")
def test_time_gap_must_be_represented_or_marked_discontinuous(tmp_path, patch_cli):
    e = _gap_edf(tmp_path, patch_cli, [ev(T0 + timedelta(seconds=3605), "SEG2", seg=1)])
    texts = " ".join(t for _, _, ts in e.event_tals() for t in ts).lower()
    assert e.reserved.startswith("EDF+D") or "gap" in texts or "discontin" in texts


@pytest.mark.xfail(strict=True, reason="TIME-N1: event in the wall-clock gap keeps its wall offset (onset 1800 s) beyond the 8 s of data")
def test_timen1_event_inside_gap_onset_within_data(tmp_path, patch_cli):
    e = _gap_edf(tmp_path, patch_cli, [ev(T0 + timedelta(seconds=1800), "INGAP", seg=0)])
    total = e.n_records * e.record_duration
    onsets = [o for _, o, ts in e.event_tals() if "INGAP" in " ".join(ts)]
    assert onsets and all(0 <= o <= total for o in onsets)


def test_time_event_before_first_segment_clamped_to_zero_pinned():
    h = make_header(Path("x.e"), segs=GAP_SEGS)
    e = ev(T0 - timedelta(seconds=30), "PRE", seg=0)
    (out,) = cli._adjust_events_for_gaps([e], h.Segments, h.startDateTime)
    assert out.date == T0  # a 30 s-early event is silently moved to t=0


def test_time_event_without_segment_index_keeps_wall_clock_pinned():
    h = make_header(Path("x.e"), segs=GAP_SEGS)
    e = ev(T0 + timedelta(seconds=3605), "NOSEG", seg=None)
    (out,) = cli._adjust_events_for_gaps([e], h.Segments, h.startDateTime)
    assert (out.date - T0).total_seconds() == 3605.0  # 3605 s on an 8 s file (data timeline: 5 s)


def _starts_by_samples(segs):
    acc, out = 0.0, []
    for s in segs:
        out.append(acc)
        acc += float(s.sampleCount[0]) / float(s.samplingRate[0])
    return out


@pytest.mark.xfail(strict=True, reason="TIME-N2: event onsets accumulate stored segment duration, not the sample count actually written")
def test_timen2_offsets_follow_actual_sample_counts():
    # seg 1 header duration 10 s but only 2048 samples @256 Hz (= 8 s) are present
    h = make_header(Path("x.e"), rates=(256.0,),
                    segs=((T0, 10.0), (T0 + timedelta(seconds=20), 10.0)),
                    sample_counts=([2048], [2560]))
    e = ev(T0 + timedelta(seconds=21), "S2", seg=1)
    (out,) = cli._adjust_events_for_gaps([e], h.Segments, h.startDateTime)
    assert (out.date - T0).total_seconds() == pytest.approx(_starts_by_samples(h.Segments)[1] + 1.0)  # 9.0 expected


def test_timen2_mutation_sample_based_starts_reference_gives_9s():
    h = make_header(Path("x.e"), rates=(256.0,), segs=((T0, 10.0), (T0 + timedelta(seconds=20), 10.0)),
                    sample_counts=([2048], [2560]))
    assert _starts_by_samples(h.Segments)[1] + 1.0 == 9.0
    (out,) = cli._adjust_events_for_gaps([ev(T0 + timedelta(seconds=21), "S2", seg=1)], h.Segments, h.startDateTime)
    assert (out.date - T0).total_seconds() == 11.0  # current behaviour: 2 s too late


@pytest.mark.skip(reason="needs Computerome: TIME population")
def test_time_corpus_measure():
    """Read-only: per multi-segment file: gap_i = seg[i+1].date - (seg[i].date + seg[i].duration),
    stored duration vs sum(rint(rate*duration))/rate vs DataStream bytes; count files with gap>1 s,
    overlap<0, events whose date lies in a gap/before first/after last segment, and events with
    segmentIndex==0 whose date precedes Segments[0].date. Denominator: multi-segment files,
    events."""
