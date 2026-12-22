"""QA: channel enumeration / labels / montage recovery / availability changes.

Pinned release 8f2869f.  Fixtures are fully synthetic: a hand-built NervusHeader
plus a raw int16 data file whose every (segment, slot) block carries a unique,
known ramp (see ``val``), so channel IDENTITY (not count) can be asserted on the
decoded EDF.  The real ``read_nervus_data`` / ``cli.convert_file`` /
``write_edf`` are exercised; only ``read_nervus_header`` is monkeypatched.

Outcome classes: plain tests pin behaviour that is correct (or pin a documented
limitation); ``xfail(strict=True)`` tests assert the CORRECT behaviour of a
confirmed defect and flip when it is fixed; ``skip`` tests describe a
read-only Computerome measurement.  ``test_mutation_*`` run the same property
against a tiny in-memory reference fix so a bad test is not mistaken for a bug.

The EDF decoder below is private and independent of edf_writer / mne.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from nicolet_e2edf.nicolet import cli
from nicolet_e2edf.nicolet import edf_writer
from nicolet_e2edf.nicolet import header as hdr
from nicolet_e2edf.nicolet.types import (
    MainIndexEntry,
    NervusHeader,
    SegmentInfo,
    StaticPacket,
    TSEntry,
)

T0 = datetime(2021, 5, 5, 8, 30, 0)
L4 = ["Fp1", "Fz", "Cz", "Pz"]


# --------------------------------------------------------------------------
# Fixtures / helpers
# --------------------------------------------------------------------------
def val(seg: int, slot: int, n: int) -> np.ndarray:
    """Known-answer samples: unique per (segment, slot); ramp of length n."""
    return (1000.0 * (slot + 1) + 100.0 * seg + np.arange(n)).astype(np.float32)


def build(tmp, segs, channel_info=None, fs=10.0, dur=4.0, name="rec.e"):
    """segs: list of dict(labels, refs=None, rates=None, counts=None).

    Slot i of every segment's list is global data stream i (the reader's own
    assumption: StaticPacket tag == str(zero-based slot)).
    """
    nslots = max(len(s["labels"]) for s in segs)
    streams: list[list[np.ndarray]] = [[] for _ in range(nslots)]
    seginfos = []
    t = T0
    for k, s in enumerate(segs):
        n = len(s["labels"])
        rates = np.array(s.get("rates") or [fs] * n, dtype=float)
        counts = np.array(
            s["counts"] if s.get("counts") is not None else np.rint(rates * dur).astype(int)
        )
        for i in range(n):
            streams[i].append(val(k, i, int(counts[i])))
        seginfos.append(
            SegmentInfo(
                dateOLE=0.0, date=t, duration=dur, chName=list(s["labels"]),
                refName=list(s.get("refs") or ["REF"] * n), samplingRate=rates,
                scale=np.ones(n), sampleCount=counts, eegOffset=np.zeros(n),
            )
        )
        t = t + timedelta(seconds=dur)
    base = Path(tmp)
    path = base / name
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
        ChannelInfo=channel_info or [], format="nicolet-e", startDateTime=T0,
    )
    h.TSInfo = [
        TSEntry(label=l, activeSensor=l, refSensor="REF", lowcut=0, hiCut=0, samplingRate=fs,
                resolution=1.0, specialMark="", notch=False, eeg_offset=0.0)
        for l in segs[0]["labels"]
    ]
    return path, h


def finish_header(h: NervusHeader) -> None:
    """Populate matchingChannels etc. as the real reader does, when it can."""
    try:
        hdr._build_public_header(h)
    except Exception:  # shape the real reader itself rejects; bypass to probe cli
        h.matchingChannels = []
        h.excludedChannels = []


def chinfo(on):
    return [dict(sensor=f"s{i}", samplingRate=10.0, bOn=bool(b), indexID=i) for i, b in enumerate(on)]


def decode_edf(path):
    """Private minimal EDF decoder -> list of (label, physical array, spr, n_records)."""
    b = Path(path).read_bytes()
    ns = int(b[252:256])
    hl = int(b[184:192])
    nrec = int(b[236:244])
    o = 256

    def fld(w):
        nonlocal o
        r = [b[o + i * w:o + (i + 1) * w].decode("latin1").strip() for i in range(ns)]
        o += ns * w
        return r

    labels = fld(16); fld(80); fld(8)
    pmin = [float(x) for x in fld(8)]; pmax = [float(x) for x in fld(8)]
    dmin = [int(x) for x in fld(8)]; dmax = [int(x) for x in fld(8)]
    fld(80); spr = [int(x) for x in fld(8)]; fld(32)
    assert o == hl
    data = np.frombuffer(b[hl:], dtype="<i2")
    pos = 0
    sig = [[] for _ in range(ns)]
    for _ in range(nrec):
        for s in range(ns):
            sig[s].append(data[pos:pos + spr[s]]); pos += spr[s]
    out = []
    for s in range(ns):
        d = np.concatenate(sig[s]).astype(float)
        g = (pmax[s] - pmin[s]) / (dmax[s] - dmin[s])
        out.append((labels[s], (d - dmin[s]) * g + pmin[s], spr[s], nrec))
    # drop the EDF Annotations signal
    return [x for x in out if x[0] != "EDF Annotations"]


def convert(tmp, h, path, monkeypatch, **kw):
    monkeypatch.setattr(cli, "read_nervus_header", lambda p, **k: ({"Fs": 10.0}, h))
    out = Path(tmp) / "out"
    cli.convert_file(path, out, [], json_sidecar=True, **kw)
    return out


def edf_labels(path):
    return [x[0] for x in decode_edf(path)]


def jload(path):
    return json.loads(Path(path).read_text())


def close(a, b, atol=0.5):
    return len(a) == len(b) and np.allclose(a, b, atol=atol)


# --------------------------------------------------------------------------
# CH-02: availability / identity changes between segments
# --------------------------------------------------------------------------
def test_CH02_pin_samples_follow_slot_index_not_label(tmp_path, monkeypatch):
    """NOT-A-DEFECT (pin): the data reader maps samples by slot index per segment, so
    samples are never mis-aligned to a different slot; the only loss is LABEL identity."""
    segs = [dict(labels=L4), dict(labels=["Fp1", "T3", "Cz", "Pz"])]
    path, h = build(tmp_path, segs)
    finish_header(h)
    out = convert(tmp_path, h, path, monkeypatch)
    dec = decode_edf(out / "rec.edf")
    for slot in range(4):
        expect = np.concatenate([val(0, slot, 40), val(1, slot, 40)])
        assert close(dec[slot][1], expect), slot


def _prop_remontage_whole_file_not_silent(tmp_path, monkeypatch, caplog, seg2):
    path, h = build(tmp_path, [dict(labels=L4), dict(labels=seg2)])
    finish_header(h)
    caplog.set_level(logging.WARNING)
    try:
        out = convert(tmp_path, h, path, monkeypatch)
    except Exception:
        return  # refusing is acceptable
    warned = any(
        "segment" in r.getMessage().lower() and r.levelno >= logging.WARNING for r in caplog.records
    )
    j = jload(out / "rec.json")
    per_segment = any(k for k in j if "segment" in k.lower() and "channel" in k.lower())
    assert warned or per_segment, (
        "slot 2 is Fz in segment 1 but T3 in segment 2; whole-file EDF labels it "
        f"{edf_labels(out / 'rec.edf')[1]!r} for all samples with no warning/record"
    )


@pytest.mark.xfail(strict=True, reason="CH-02: segment-2 label change at a slot is silently exported under segment-1 label (whole file)")
def test_CH02_label_change_between_segments_whole_file(tmp_path, monkeypatch, caplog):
    _prop_remontage_whole_file_not_silent(tmp_path, monkeypatch, caplog, ["Fp1", "T3", "Cz", "Pz"])


def _prop_split_per_segment_labels(tmp_path, monkeypatch):
    path, h = build(tmp_path, [dict(labels=L4), dict(labels=["Fp1", "T3", "Cz", "Pz"])])
    finish_header(h)
    out = convert(tmp_path, h, path, monkeypatch, split_by_segment=True)
    assert edf_labels(out / "rec_seg1.edf")[1] == "Fz"
    assert edf_labels(out / "rec_seg2.edf")[1] == "T3"
    assert [c["name"] for c in jload(out / "rec_seg2.json")["channels"]][1] == "T3"


@pytest.mark.xfail(strict=True, reason="CH-02: split-by-segment reuses first-segment labels for every segment (segment 2 slot 2 is T3, exported as Fz)")
def test_CH02_label_change_split_by_segment(tmp_path, monkeypatch):
    _prop_split_per_segment_labels(tmp_path, monkeypatch)


def test_mutation_CH02_split_passes_with_per_segment_labels(tmp_path, monkeypatch):
    """Reference fix in memory: relabel each per-segment write from that segment's chName."""
    real = cli.write_edf
    calls = {"i": 0}
    holder = {}

    def fixed(out, data, fs, names, meta=None, **kw):
        names = list(holder["h"].Segments[calls["i"]].chName)
        calls["i"] += 1
        return real(out, data, fs, names, meta, **kw)

    monkeypatch.setattr(cli, "write_edf", fixed)
    path, h = build(tmp_path, [dict(labels=L4), dict(labels=["Fp1", "T3", "Cz", "Pz"])])
    holder["h"] = h
    finish_header(h)
    out = convert(tmp_path, h, path, monkeypatch, split_by_segment=True)
    assert edf_labels(out / "rec_seg2.edf")[1] == "T3"
    assert edf_labels(out / "rec_seg1.edf")[1] == "Fz"


def test_mutation_CH02_whole_file_passes_with_refusal(tmp_path, monkeypatch, caplog):
    real = cli._select_channels

    def fixed(header, **kw):
        first = header.Segments[0].chName
        if any(list(s.chName) != list(first) for s in header.Segments[1:]):
            raise ValueError("channel identity changes between segments")
        return real(header, **kw)

    monkeypatch.setattr(cli, "_select_channels", fixed)
    _prop_remontage_whole_file_not_silent(tmp_path, monkeypatch, caplog, ["Fp1", "T3", "Cz", "Pz"])


@pytest.mark.xfail(strict=True, reason="CH-02: reference change between segments is invisible (JSON reference taken from segment 1 only)")
def test_CH02_reference_change_between_segments(tmp_path, monkeypatch, caplog):
    segs = [dict(labels=L4, refs=["REF"] * 4), dict(labels=L4, refs=["AV"] * 4)]
    path, h = build(tmp_path, segs)
    finish_header(h)
    caplog.set_level(logging.WARNING)
    try:
        out = convert(tmp_path, h, path, monkeypatch)
    except Exception:
        return
    j = jload(out / "rec.json")
    assert j["reference"] != "common" or any(r.levelno >= logging.WARNING for r in caplog.records)


def test_CH02_pin_public_header_rejects_slot_count_change_with_opaque_IndexError(tmp_path):
    """Characterises the 'channel availability changes within a recording' shape
    (12 slots in segment 1, only 2 in a later segment; and the reverse).

    Real path: read_nervus_header -> _build_public_header (header.py:2047-2048) indexes
    the later segment's sampleCount with the FIRST segment's 12-wide mask.  numpy raises
    IndexError, which is not the ``except ValueError`` handled there, so header read
    FAILS (no EDF produced; in the index_idx==0 branch the surrounding ``except Exception``
    swallows it and the user sees 'Unsupported legacy Nicolet file format').  It is a
    loud failure, not silent corruption -- but accidental (boolean-mask size mismatch)."""
    for first, later in (([f"C{i}" for i in range(12)], ["C0", "C1"]), (["C0", "C1"], [f"C{i}" for i in range(12)])):
        _, h = build(tmp_path, [dict(labels=first), dict(labels=later)])
        with pytest.raises(IndexError, match="boolean index did not match"):
            hdr._build_public_header(h)


_TMP: list = []


def _tmp():
    import tempfile
    d = tempfile.mkdtemp(prefix="qa_ch_")
    _TMP.append(d)
    return d


@pytest.mark.xfail(strict=True, reason="CH-02/CH-N1: later segment with fewer slots fails with an opaque IndexError instead of a named ValueError / identity-preserving conversion")
def test_CH02_slot_count_change_error_is_explicit():
    _, h = build(_tmp(), [dict(labels=[f"C{i}" for i in range(12)]), dict(labels=["C0", "C1"])])
    try:
        hdr._build_public_header(h)
    except ValueError as exc:
        assert "segment" in str(exc).lower()
    # (returning normally would also be acceptable if identity were preserved)


def test_mutation_CH02_slot_count_error_passes_with_explicit_check():
    real = hdr._build_public_header

    def fixed(h):
        n0 = len(h.Segments[0].chName)
        for i, s in enumerate(h.Segments):
            if len(s.chName) != n0:
                raise ValueError(f"segment {i + 1} has {len(s.chName)} channel slots, segment 1 has {n0}")
        return real(h)

    _, h = build(_tmp(), [dict(labels=[f"C{i}" for i in range(12)]), dict(labels=["C0", "C1"])])
    with pytest.raises(ValueError, match="segment 2"):
        fixed(h)


@pytest.mark.parametrize("opts", [dict(), dict(split_by_segment=True), dict(resample_to=20.0)])
def test_CH02_pin_bypassed_header_shorter_later_segment_crashes_all_paths(tmp_path, monkeypatch, opts):
    """If the header guard were bypassed, native/split/resample all die with IndexError in
    data._accumulate_segment_lengths (unguarded sampleCount[slot]); none zero-fills or drops."""
    segs = [dict(labels=[f"C{i}" for i in range(12)]), dict(labels=["C0", "C1"])]
    path, h = build(tmp_path, segs)
    finish_header(h)
    with pytest.raises(IndexError):
        convert(tmp_path, h, path, monkeypatch, **opts)
    assert not list((tmp_path / "out").glob("*.edf"))


def test_CH02_pin_bypassed_header_later_segment_gains_slots_silently_drops_them(tmp_path, monkeypatch):
    """Reverse shape, with the accidental header guard bypassed: channels first appearing in
    a later segment are silently never exported (channels come from segment-1 / first packet).
    Unreachable through read_nervus_header today (see IndexError test) but documents that the
    only protection is the accidental mask mismatch."""
    segs = [dict(labels=["C0", "C1"]), dict(labels=["C0", "C1", "C2", "C3"])]
    path, h = build(tmp_path, segs)
    finish_header(h)
    out = convert(tmp_path, h, path, monkeypatch)
    assert edf_labels(out / "rec.edf") == ["C0", "C1"]
    assert jload(out / "rec.json")["channel_count"] == 2


def _prop_zero_count_not_zero_trace(tmp_path, monkeypatch):
    segs = [dict(labels=L4), dict(labels=L4, counts=[40, 40, 40, 0])]
    path, h = build(tmp_path, segs)
    finish_header(h)
    out = convert(tmp_path, h, path, monkeypatch, split_by_segment=True)
    dec = decode_edf(out / "rec_seg2.edf")
    by = {l: v for l, v, *_ in dec}
    # channel with 0 samples in segment 2 must be absent or flagged, never an all-zero 'Pz'
    assert "Pz" not in by or np.any(by["Pz"] != 0)


@pytest.mark.xfail(strict=True, reason="CH-N1: split-by-segment zero-fills a channel with no samples in that segment and keeps its label (EDF+JSON)")
def test_CHN1_absent_channel_zero_filled_in_split(tmp_path, monkeypatch):
    _prop_zero_count_not_zero_trace(tmp_path, monkeypatch)


def test_mutation_CHN1_passes_when_absent_channel_dropped(tmp_path, monkeypatch):
    real = cli.write_edf
    holder = {}

    def fixed(out, data, fs, names, meta=None, **kw):
        keep = [i for i in range(len(names)) if np.any(np.asarray(data)[:, i] != 0)]
        return real(out, np.asarray(data)[:, keep], fs, [names[i] for i in keep], meta, **kw)

    monkeypatch.setattr(cli, "write_edf", fixed)
    _prop_zero_count_not_zero_trace(tmp_path, monkeypatch)


def test_CHN1_pin_whole_file_zero_count_slot_raises(tmp_path, monkeypatch):
    """Whole-file (non-split) read of the same shape is loud: NotImplementedError."""
    path, h = build(tmp_path, [dict(labels=L4), dict(labels=L4, counts=[40, 40, 40, 0])])
    finish_header(h)
    with pytest.raises(NotImplementedError):
        convert(tmp_path, h, path, monkeypatch)


# ---- bOn handling ------------------------------------------------------------
def test_CH02_pin_bOn_false_is_dropped_and_reported_when_counts_match(tmp_path, monkeypatch):
    path, h = build(tmp_path, [dict(labels=L4), dict(labels=L4)], chinfo([1, 1, 0, 1]))
    finish_header(h)
    out = convert(tmp_path, h, path, monkeypatch)
    assert edf_labels(out / "rec.edf") == ["Fp1", "Fz", "Pz"]
    dec = decode_edf(out / "rec.edf")
    assert close(dec[2][1], np.concatenate([val(0, 3, 40), val(1, 3, 40)]))  # Pz is slot 4, not slot 3
    assert jload(out / "rec.json")["excluded_channels"] == [3]


@pytest.mark.xfail(strict=True, reason="CH-02: ChannelInfo bOn ignored without any warning when len(ChannelInfo) != len(segment-1 labels); disabled slot exported as real data")
def test_CH02_bOn_ignored_on_count_mismatch_must_warn(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    path, h = build(tmp_path, [dict(labels=L4), dict(labels=L4)], chinfo([1, 1, 0, 1, 1]))
    finish_header(h)
    out = convert(tmp_path, h, path, monkeypatch)
    exported = edf_labels(out / "rec.edf")
    assert len(exported) == 3 or any(r.levelno >= logging.WARNING for r in caplog.records), exported


def test_CH02_pin_all_channels_off_falls_back_to_exporting_all(tmp_path, monkeypatch):
    """CONDITIONAL: with no enabled channel the converter exports every slot (bOn ignored),
    excluded_channels == [] and no flag in the JSON."""
    path, h = build(tmp_path, [dict(labels=L4), dict(labels=L4)], chinfo([0, 0, 0, 0]))
    finish_header(h)
    out = convert(tmp_path, h, path, monkeypatch)
    assert edf_labels(out / "rec.edf") == L4
    assert jload(out / "rec.json")["excluded_channels"] == []


@pytest.mark.xfail(strict=True, reason="CH-N2: _select_channels(include_all) enumerates len(header.TSInfo) (first packet in file order), not segment-1 slots that labels/data/rates use")
def test_CHN2_select_channels_consistent_with_segment1(tmp_path):
    _, h = build(tmp_path, [dict(labels=L4)])
    h.TSInfo = h.TSInfo[:3]  # first-in-file TS packet narrower than the one chosen for segment 1
    assert cli._select_channels(h, include_all=True) == [1, 2, 3, 4]


# --------------------------------------------------------------------------
# CHAN: exported list vs JSON exclusion/mapping
# --------------------------------------------------------------------------
MIX = [dict(labels=L4, rates=[10, 10, 10, 20]), dict(labels=L4, rates=[10, 10, 10, 20])]


def test_CHAN_pin_native_multirate_samples_correct(tmp_path, monkeypatch):
    path, h = build(tmp_path, MIX)
    finish_header(h)
    out = convert(tmp_path, h, path, monkeypatch)
    dec = decode_edf(out / "rec.edf")
    assert [d[2] for d in dec] == [10, 10, 10, 20]
    assert close(dec[3][1], np.concatenate([val(0, 3, 80), val(1, 3, 80)]))


@pytest.mark.xfail(strict=True, reason="CHAN: JSON excluded_channels lists the rate-mismatched slot although cli exports it (native multirate)")
def test_CHAN_json_excluded_channels_matches_export(tmp_path, monkeypatch):
    path, h = build(tmp_path, MIX)
    finish_header(h)
    assert h.excludedChannels == [4]
    out = convert(tmp_path, h, path, monkeypatch)
    j = jload(out / "rec.json")
    assert j["channel_count"] == 4  # Pz (slot 4) really is exported ...
    assert 4 not in j["excluded_channels"]  # ... so it must not be reported as excluded


@pytest.mark.xfail(strict=True, reason="CHAN: JSON channels[] carry no source slot index/segment mapping (only output index+name)")
def test_CHAN_json_has_source_slot_mapping(tmp_path, monkeypatch):
    path, h = build(tmp_path, [dict(labels=L4)], chinfo([1, 1, 0, 1]))
    finish_header(h)
    out = convert(tmp_path, h, path, monkeypatch)
    chans = jload(out / "rec.json")["channels"]
    assert [c.get("source_index") for c in chans] == [1, 2, 4]


@pytest.mark.xfail(strict=True, reason="CH-N3: native multirate JSON duration/sampling_rate_hz use channel-1 rate with the longest channel's length (16 s vs true 8 s)")
def test_CHN3_json_duration_native_multirate(tmp_path, monkeypatch):
    path, h = build(tmp_path, MIX)
    finish_header(h)
    out = convert(tmp_path, h, path, monkeypatch)
    assert jload(out / "rec.json")["duration_seconds"] == pytest.approx(8.0)


def _prop_mixed_split_durations(tmp_path, monkeypatch, **kw):
    path, h = build(tmp_path, MIX)
    finish_header(h)
    out = convert(tmp_path, h, path, monkeypatch, split_by_segment=True, **kw)
    for seg in (1, 2):
        for label, v, spr, _ in decode_edf(out / f"rec_seg{seg}.edf"):
            assert len(v) / spr == pytest.approx(4.0), (seg, label, len(v) / spr)


@pytest.mark.xfail(strict=True, reason="CH-N4 (cross-ref RATE): split_by_segment + mixed per-channel rates pads fast channel into a segment-1-rate EDF: 8 s long, slow channels zero-tailed, fast channel time-stretched 2x")
def test_CHN4_mixed_rate_split_corrupts(tmp_path, monkeypatch):
    _prop_mixed_split_durations(tmp_path, monkeypatch)


@pytest.mark.xfail(strict=True, reason="CH-N4: resample_to equal to channel-1 rate is a silent no-op for the 20 Hz channel in split mode")
def test_CHN4_mixed_rate_split_with_resample_is_noop(tmp_path, monkeypatch):
    _prop_mixed_split_durations(tmp_path, monkeypatch, resample_to=10.0)


def test_CHAN_pin_mixed_rate_whole_file_resample_is_correct(tmp_path, monkeypatch):
    path, h = build(tmp_path, MIX)
    finish_header(h)
    out = convert(tmp_path, h, path, monkeypatch, resample_to=10.0)
    for label, v, spr, _ in decode_edf(out / "rec.edf"):
        assert len(v) / spr == pytest.approx(8.0)


# --------------------------------------------------------------------------
# LABEL: truncation / non-ASCII / duplicates
# --------------------------------------------------------------------------
def _convert_labels(tmp_path, monkeypatch, labels, **kw):
    path, h = build(tmp_path, [dict(labels=labels)], **kw)
    finish_header(h)
    out = convert(tmp_path, h, path, monkeypatch)
    return edf_labels(out / "rec.edf"), [c["name"] for c in jload(out / "rec.json")["channels"]]


def _prop_edf_labels_unique(tmp_path, monkeypatch, labels):
    edf, js = _convert_labels(tmp_path, monkeypatch, labels)
    assert len(set(js)) == len(js), "precondition: JSON names are distinct"
    assert len(set(edf)) == len(edf), f"EDF labels collide: {edf} (JSON {js})"


LONG = ["LongPrefixChannel01", "LongPrefixChannel02"]
UNI = ["Ø1", "Å1"]
SIXTEEN_DUP = ["ABCDEFGHIJKLMNOP", "ABCDEFGHIJKLMNOP"]


@pytest.mark.xfail(strict=True, reason="LABEL: EDF 16-char truncation after uniqueness yields duplicate EDF labels (common long prefix); JSON keeps distinct pre-truncation names")
def test_LABEL_long_common_prefix_unique_in_edf(tmp_path, monkeypatch):
    _prop_edf_labels_unique(tmp_path, monkeypatch, LONG)


@pytest.mark.xfail(strict=True, reason="LABEL: non-ASCII stripping after uniqueness maps distinct labels to the same EDF label")
def test_LABEL_non_ascii_unique_in_edf(tmp_path, monkeypatch):
    _prop_edf_labels_unique(tmp_path, monkeypatch, UNI)


@pytest.mark.xfail(strict=True, reason="LABEL: duplicate 16-char label gets '_2' suffix that truncation then removes -> two identical EDF labels")
def test_LABEL_sixteen_char_duplicate_suffix_lost(tmp_path, monkeypatch):
    _prop_edf_labels_unique(tmp_path, monkeypatch, SIXTEEN_DUP)


def test_LABEL_pin_json_carries_pre_truncation_names(tmp_path, monkeypatch):
    edf, js = _convert_labels(tmp_path, monkeypatch, LONG)
    assert js == LONG
    assert edf == ["LongPrefixChanne"] * 2


def _unique_after_truncation(names):
    out, used = [], set()
    for n in names:
        base = edf_writer._channel_label(n, len(out) + 1)
        cand, i = base, 2
        while cand in used:
            suf = f"_{i}"
            cand = base[:16 - len(suf)] + suf
            i += 1
        used.add(cand); out.append(cand)
    return out


@pytest.mark.parametrize("labels", [LONG, UNI, SIXTEEN_DUP])
def test_mutation_LABEL_passes_with_post_truncation_uniquifier(tmp_path, monkeypatch, labels):
    real = cli.write_edf

    def fixed(out, data, fs, names, meta=None, **kw):
        return real(out, data, fs, _unique_after_truncation(names), meta, **kw)

    monkeypatch.setattr(cli, "write_edf", fixed)
    edf, js = _convert_labels(tmp_path, monkeypatch, labels)
    assert len(set(edf)) == len(edf)


def _hdr_with_refs(labels, refs):
    h = NervusHeader(filename=Path("/x/a.eeg"))
    h.Segments = [SegmentInfo(
        dateOLE=0.0, date=T0, duration=1.0, chName=labels, refName=refs,
        samplingRate=np.full(len(labels), 10.0), scale=np.ones(len(labels)),
        sampleCount=np.full(len(labels), 10))]
    return h


def test_LABEL_pin_duplicate_labels_with_different_refs_get_reference_suffix():
    h = _hdr_with_refs(["Fp1", "Fp1", "Cz"], ["Ref", "AV", "Ref"])
    assert cli._channel_labels(h, [1, 2, 3]) == ["Fp1-Ref", "Fp1-AV", "Cz"]


def test_LABEL_pin_duplicate_labels_same_or_missing_ref_get_numeric_suffix():
    """Same reference -> Fp1, Fp1_2 ; empty-vs-AV reference -> also numeric suffix, so the
    reference difference is NOT recorded in the label (pin; reference only in segment-1 refName)."""
    assert cli._channel_labels(_hdr_with_refs(["Fp1", "Fp1"], ["Ref", "Ref"]), [1, 2]) == ["Fp1", "Fp1_2"]
    assert cli._channel_labels(_hdr_with_refs(["Fp1", "Fp1"], ["", "AV"]), [1, 2]) == ["Fp1", "Fp1_2"]


def test_LABEL_pin_preexisting_suffix_label_is_renamed_to_stay_unique():
    h = _hdr_with_refs(["A", "A", "A_2"], ["R", "R", "R"])
    labels = cli._channel_labels(h, [1, 2, 3])
    assert len(set(labels)) == 3 and labels[:2] == ["A", "A_2"]  # real 'A_2' becomes 'A_2_2'


# --------------------------------------------------------------------------
# CH-01 / CH-03: placeholders and montage recovery
# --------------------------------------------------------------------------
def _m(src, s1, d, s2=""):
    return dict(source=src, signalName1=s1, signalName2=s2, derivationName=d, montageName="M")


def _recover(entries, labels, fname="/x/other/a.e"):
    h = NervusHeader(filename=Path(fname))
    h.MontageInfo = entries
    return cli._recover_channel_labels_from_montage(h, labels)


def test_CH01_pin_unrecovered_placeholders_pass_through_unchanged(tmp_path, monkeypatch):
    """No montage rows -> numeric placeholders exported verbatim as EDF labels, typed 'Other'."""
    assert _recover([], ["1", "2", "3"]) == ["1", "2", "3"]
    edf, js = _convert_labels(tmp_path, monkeypatch, ["1", "2", "3"])
    assert edf == ["1", "2", "3"]
    assert [cli._categorize_channel(x) for x in js] == ["Other"] * 3


def test_CH03_pin_conflicting_montage_rows_leave_placeholder():
    got = _recover([_m("derivation_main_table", "1", "Fp1-Ref"), _m("derivation_main_table", "1", "F3-Ref"),
                    _m("derivation_main_table", "2", "Fp2-Ref")], ["1", "2", "3"])
    assert got == ["1", "FP2", "3"]


@pytest.mark.xfail(strict=True, reason="CH-03: recovery maps several placeholder IDs to the same electrode and never re-uniquifies -> duplicate labels")
def test_CH03_recovery_must_not_create_duplicate_labels():
    got = _recover([_m("derivation_main_table", "1", "Fp1-Ref"), _m("derivation_main_table", "2", "Fp2-Ref"),
                    _m("derivation_main_table", "3", "Fp1-Ref")], ["1", "2", "3", "Fp1"])
    assert len(set(got)) == len(got), got


def test_mutation_CH03_passes_with_uniquify_or_refusal():
    got = _recover([_m("derivation_main_table", "1", "Fp1-Ref"), _m("derivation_main_table", "2", "Fp2-Ref"),
                    _m("derivation_main_table", "3", "Fp1-Ref")], ["1", "2", "3", "Fp1"])
    assert len(set(cli._ensure_unique_labels(got))) == len(got)  # existing helper would fix it


def test_CH03_pin_recovery_uppercases_native_labels_only_when_attempted():
    """Case style depends on whether recovery ran: 'Fp1' stays 'Fp1' alone, becomes 'FP1' next to placeholders."""
    assert _recover([], ["Fp1", "Fp2"]) == ["Fp1", "Fp2"]
    assert _recover([_m("derivation_main_table", "1", "Fp2-Ref"), _m("derivation_main_table", "2", "F3-Ref")],
                    ["1", "2", "Fp1"]) == ["FP2", "F3", "FP1"]


def test_CH03_pin_category_counts_do_not_prove_identity():
    """Swapped mapping gives identical EEG counts, so the 'EEG count must not drop' gate
    (cli.py:699-704) cannot detect a wrong-but-plausible assignment."""
    right = _recover([_m("derivation_main_table", "1", "Fp1-Ref"), _m("derivation_main_table", "2", "Fp2-Ref")], ["1", "2"])
    swapped = _recover([_m("derivation_main_table", "1", "Fp2-Ref"), _m("derivation_main_table", "2", "Fp1-Ref")], ["1", "2"])
    assert right == ["FP1", "FP2"] and swapped == ["FP2", "FP1"]
    assert [cli._categorize_channel(x) for x in right] == [cli._categorize_channel(x) for x in swapped]


def _sse_run(tmp_path, monkeypatch, labels):
    segs = [dict(labels=labels)]
    path, h = build(tmp_path, segs, name="SSE/Arkiv/rec.e")
    finish_header(h)
    out = convert(tmp_path, h, path, monkeypatch)
    return decode_edf(out / "rec.edf")


def test_CH03_pin_native_EKG_label_is_polarity_negated(tmp_path, monkeypatch):
    labels = [f"C{i}" for i in range(3)] + ["EKG"]
    dec = _sse_run(tmp_path, monkeypatch, labels)
    assert close(dec[3][1], -val(0, 3, 40))
    assert close(dec[0][1], val(0, 0, 40))


@pytest.mark.xfail(strict=True, reason="CH-N5: ECG polarity indices computed from PRE-recovery labels; SSE-recovered 'EKG' (placeholder 64) is not negated while a natively labelled EKG is")
def test_CHN5_recovered_EKG_gets_same_polarity_as_native(tmp_path, monkeypatch):
    dec = _sse_run(tmp_path, monkeypatch, [str(i) for i in range(1, 65)])
    assert dec[63][0] == "EKG"
    assert close(dec[63][1], -val(0, 63, 40))


@pytest.mark.xfail(strict=True, reason="CH-N6: ECG polarity matcher (exact EKG/ECG) disagrees with _categorize_channel (strips _N suffix): disambiguated 'EKG_2' typed EKG but not negated")
def test_CHN6_polarity_matcher_agrees_with_categorizer():
    labels = ["EKG", "EKG_2", "ECG", "ECG_2"]
    assert all(cli._categorize_channel(l) == "EKG" for l in labels)
    assert cli._ecg_channel_indices(labels) == [0, 1, 2, 3]


def test_CHAN_pin_channel_type_table_is_limited():
    """Limitation pin: SpO2/Temp/Resp/Position/DC/EMG/Pulse/Flow are all 'Other'; only EOG/EKG/Stimulus/
    Reference/EEG exist.  Source names are preserved, types are not informative for polysomnography."""
    for name in ["SpO2", "Temp", "Resp", "Position", "DC1", "EMG1", "Pulse", "Flow", "Thorax", "Abdomen"]:
        assert cli._categorize_channel(name) == "Other", name
    assert cli._categorize_channel("Trigger") == "Stimulus"
    assert cli._categorize_channel("Photic") == "Stimulus"
    assert cli._categorize_channel("A1") == "Reference"


# --------------------------------------------------------------------------
# NEEDS-COMPUTEROME
# --------------------------------------------------------------------------
@pytest.mark.skip(reason="needs Computerome: CH-02 channel availability changes (12 invalid slot lists / 11 recordings)")
def test_computerome_availability_changes():
    """Read-only measurement spec (per original .e; no waveform needed):
    for each segment k (SegmentStream rows): selected TSGUID packet (source static/dynamic, packet date,
    n entries); per slot i: label, activeSensor, refSensor, samplingRate, sampleCount[i]; the single global
    ChannelInfo list (n, bOn[i], indexID, sensor).  Compare with segment 1: count slots whose
    (label,ref,rate) differ, slots absent (k has fewer entries), slots new.  Cross-check data streams:
    per slot, MainIndex section length / 2 versus sum_k sampleCount[k][slot] (a mismatch means that
    slot->stream membership differs by segment).  Then compare against the exported EDF/JSON for the
    same recording: exported label list vs segment-1 labels vs each later segment's labels, and
    conversion log: 'boolean index did not match' / 'Unsupported legacy' = header rejected at 8f2869f.
    Denominators: recordings, segments, recordings with >1 distinct slot list, and of those, how many
    were converted at all (expect: slot-count changes fail loudly; equal-count label/ref changes convert
    silently with segment-1 labels)."""


@pytest.mark.skip(reason="needs Computerome: CH-02 ChannelInfo index vs TS slot index correspondence")
def test_computerome_channelinfo_index_matches_ts_slot():
    """Per recording: len(ChannelInfo) vs len(Segments[0].chName) (how often bOn is silently ignored);
    where equal, compare ChannelInfo[i].sensor / lInputID to TS[i].activeSensor; count recordings where
    bOn=False slots carry sampleCount>0 and non-zero data (disabled-but-recorded)."""


@pytest.mark.skip(reason="needs Computerome: CH-03 montage recovery identity (EEG count does not prove identity)")
def test_computerome_montage_recovery_identity():
    """For recordings where recovery replaced labels: original signal ID, TS activeSensor/refSensor,
    chosen montage row (source, montageName), final label; count (a) final labels duplicated, (b) recovered label
    disagreeing with TS activeSensor where TS holds a named sensor, (c) recordings where >1 montage catalog
    maps the same ID to different electrodes (ambiguity)."""
