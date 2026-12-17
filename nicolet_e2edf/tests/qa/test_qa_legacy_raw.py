"""QA: the legacy raw-stream checker (nicolet_e2edf/tools/qa_legacy_raw.py).

Synthetic pre-2012 files for every route that can be synthesised:

  eeg       a ``.eeg`` suffix           -> legacy_eeg.py   ("nervus-eeg")
  legacy_e  a ``.e``, u32@24 == 0, modern tables unusable -> legacy.py ("nervus-legacy-e")

NOT synthesisable here (visible skip below): a ``.e`` with a zero index whose fixed-offset
modern tables DO parse (route B of header.py:2186-2252); it needs a real sample.

The tool's decode is independent of the converter; the converter is only its second opinion.
"""

from __future__ import annotations

import json
import stat
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from nicolet_e2edf.tools import qa_legacy_raw as qa

LOC0, LOC1, LOC4, DATA0 = 26_000, 26_200, 28_000, 30_000
SECRET = "SECRETSTEM"


def ann_record(kind: int, label: str = "Evt") -> bytes:
    if kind == 3:
        body = struct.pack("<HHH3H3HHHH3H", 3, 0, 0, 30, 20, 8, 1, 2, 2003, 0, 0, 0, 0, 0, 0)
        body += label.encode().ljust(42, b"\0") + bytes(128) + b"Loc".ljust(20, b"\0") + bytes(72)
        return body
    return struct.pack("<H", kind).ljust(qa.ANN_SIZES.get(kind, 34), b"\0")


def build(tmp: Path, raw: np.ndarray, *, name="rec.eeg", conv=None, fs=4, nch=None, names=None,
          date=(1, 2, 2003), clock=(10, 20, 8), data_id=6, extra_locs=(), truncate=0, trailing=0,
          declared_extra=0, annotations=None, ann_rec=None, ann_length=None, index24=0, byteorder="<i2",
          loc_len_override=None) -> Path:
    n_traces = raw.shape[1]
    conv = conv or [1.0] * n_traces
    names = names or [f"C{i + 1}" for i in range(n_traces)]
    img = bytearray(60_000)
    secs = []
    if annotations is not None:
        secs.append((4, ann_rec if ann_rec is not None else len(annotations)))
    struct.pack_into("<h", img, 336, len(secs))
    for i, (sid, rec) in enumerate(secs):
        struct.pack_into("<10sHHHIHH", img, 338 + 24 * i, b"ann", 0, sid, 292, rec, 0, 0)
    locs = []
    # raw time words are stored seconds, minutes, hours (the readers reverse them)
    struct.pack_into("<6H", img, LOC0, clock[0], clock[1], clock[2], *date)
    locs.append((0, LOC0, 36))
    struct.pack_into("<hhh", img, LOC1, fs, n_traces, n_traces if nch is None else nch)
    pos = LOC1 + 6
    for i in range(n_traces):
        struct.pack_into("<6sH6sf7Hf3f", img, pos, names[i].encode(), 0, b"Ref", 1.0, *([0] * 7), conv[i], 0, 0, 0)
        pos += qa.TRACE_ENTRY
    locs.append((1, LOC1, pos - LOC1))
    if annotations is not None:
        block = b"".join(annotations)
        img[LOC4 : LOC4 + len(block)] = block
        locs.append((4, LOC4, len(block) if ann_length is None else ann_length))
    payload = raw.astype(byteorder).tobytes()
    img[DATA0 : DATA0 + len(payload)] = payload
    length = len(payload) + declared_extra if loc_len_override is None else loc_len_override
    locs.append((data_id, DATA0, length))
    locs.extend(extra_locs)
    struct.pack_into("<ih", img, 24_914, 0, len(locs))
    for i, (lid, start, ln) in enumerate(locs):
        struct.pack_into("<hii", img, 24_914 + 6 + 10 * i, lid, start, ln)
    struct.pack_into("<I", img, 24, index24)
    end = max(DATA0 + len(payload), LOC4 + 292 * 4) + trailing - truncate
    path = tmp / name
    path.write_bytes(bytes(img[:end]))
    return path


def ramp(frames=64, traces=3):
    t = np.arange(frames)[:, None]
    return (np.sin(t / 7.0) * 1000 * (1 + np.arange(traces))).astype("<i2")


def run(path, **kw):
    kw.setdefault("max_bytes", 1 << 20)
    kw.setdefault("window_frames", 32)
    kw.setdefault("use_reader", True)
    return qa.check_one(path, **kw)


def verdicts(rec):
    return {k: (v["verdict"], v.get("reason")) for k, v in rec["checks"].items()}


ROUTES = [("rec.eeg", "eeg"), ("rec.e", "legacy_e"), ("REC.EEG", "eeg")]


@pytest.mark.parametrize("name, route", ROUTES)
def test_clean_file_is_consistent_on_every_synthesisable_route(tmp_path, name, route):
    rec = run(build(tmp_path, ramp(), name=name))
    assert rec["route"] == route and rec["overall"] == {"verdict": "CONSISTENT"}, verdicts(rec)
    assert rec["checks"]["ROUTE"]["metrics"]["route"] == route
    assert rec["checks"]["FRAME"]["metrics"]["declared_frames"] == 64


@pytest.mark.skip(reason="needs a real sample: a .e with u32@24 == 0 whose modern fixed-offset tables parse (route B, "
                         "header.py:2186-2252); the tool reports it as UNASSESSABLE(zero_index_modern_tables_parse)")
def test_zero_index_file_with_valid_modern_tables_is_not_a_legacy_route():
    raise AssertionError("unreachable")


def test_nonzero_index_e_is_modern_and_unassessable_not_consistent(tmp_path):
    rec = run(build(tmp_path, ramp(), name="m.e", index24=77))
    # the independent layout still parses, and the tool says so: the converter will treat it as modern and reject it
    assert rec["route"] == "modern"
    assert rec["checks"]["ROUTE"]["verdict"] == "MISMATCH"
    assert rec["checks"]["ROUTE"]["reason"] == "legacy_layout_but_nonzero_index_routes_modern"
    bare = tmp_path / "bare.e"
    bare.write_bytes(bytes(40_000))
    bare.write_bytes(struct.pack("<I", 0) * 6 + struct.pack("<I", 5) + bytes(39_000))
    assert run(bare)["overall"]["verdict"] == "UNASSESSABLE"
    assert run(bare)["checks"]["ROUTE"]["reason"] == "not_legacy_route"


def test_unknown_suffix_is_unassessable(tmp_path):
    rec = run(build(tmp_path, ramp(), name="x.dat"))
    assert rec["overall"]["verdict"] == "UNASSESSABLE" and rec["checks"]["ROUTE"]["reason"] == "unknown_suffix"


@pytest.mark.parametrize("name", ["t.eeg", "t.e"])
def test_truncated_stream_is_flagged_and_the_converters_zero_fill_is_caught(tmp_path, name):
    raw = ramp(64) + 1
    rec = run(build(tmp_path, raw, name=name, truncate=18 * 2))        # last 6 frames (3 traces x 2 B) x 6
    assert rec["checks"]["SIZE"]["reason"] == "waveform_stream_truncated"
    assert rec["checks"]["SIZE"]["metrics"]["missing_bytes"] == 36
    assert rec["checks"]["FRAME"]["reason"] == "declared_frames_exceed_file"
    assert rec["checks"]["READER"]["reason"] == "converter_zero_fills_missing_frames"
    assert rec["overall"]["verdict"] == "MISMATCH"


def test_remainder_bytes_and_undeclared_tail_are_flagged(tmp_path):
    rec = run(build(tmp_path, ramp(), trailing=4, declared_extra=4))
    assert rec["checks"]["FRAME"]["reason"] == "remainder_bytes_discarded"
    # the declared stream is short of what is in the file: possible stub whose data lies beyond the declared length
    rec = run(build(tmp_path, ramp(64), name="tail.eeg", loc_len_override=ramp(10).nbytes))
    assert rec["checks"]["TAIL"]["reason"] == "undeclared_trailing_bytes"
    assert rec["checks"]["TAIL"]["metrics"]["declared_frames"] == 10
    assert rec["checks"]["TAIL"]["metrics"]["tail_frames"] == 54
    assert rec["duration_stratum"] == "lt_60s"


def test_highest_location_id_that_is_not_the_largest_stream_is_flagged(tmp_path):
    rec = run(build(tmp_path, ramp(300), extra_locs=[(9, 50_000, 600)], data_id=6, fs=1))   # 100 s declared: not a stub
    assert rec["stub"] is False
    assert rec["checks"]["LOCTAB"]["reason"] == "waveform_location_not_largest"
    # both decoders agree on the (wrong) location, so the second opinion alone would have said CONSISTENT
    assert rec["checks"]["READER"] == {"verdict": "CONSISTENT"}
    assert rec["overall"]["verdict"] == "MISMATCH"


def test_duplicate_and_overlapping_locations_are_flagged(tmp_path):
    rec = run(build(tmp_path, ramp(), extra_locs=[(6, DATA0 + 10, 40)]))
    reasons = rec["checks"]["LOCTAB"]["reason"].split(";")
    assert "duplicate_location_ids" in reasons and "locations_overlap" in reasons


def test_channel_calibration_label_and_count_checks(tmp_path):
    rec = run(build(tmp_path, ramp(), conv=[0.0, float("nan"), -1.0], names=["A", "A", ""], nch=2))
    reasons = set(rec["checks"]["CHAN"]["reason"].split(";"))
    assert {"conv_zero_silently_replaced_by_one", "conv_nonfinite_propagates_nan", "conv_negative",
            "duplicate_label", "empty_label"} <= reasons
    # the header channel count is a metric, not a finding: neither converter reader uses nrChannels
    assert "trace_count_differs_from_channel_count" not in reasons
    assert rec["checks"]["CHAN"]["metrics"]["channels_field_differs"] is True
    assert rec["checks"]["READER"]["verdict"] in ("CONSISTENT", "MISMATCH")


def test_sample_decoding_matches_the_converter_with_calibration(tmp_path):
    rec = run(build(tmp_path, ramp(), conv=[0.5, 2.0, 0.25]))
    assert rec["checks"]["READER"] == {"verdict": "CONSISTENT"}


def test_reader_disagreement_is_a_flagged_outcome(tmp_path, monkeypatch):
    from nicolet_e2edf.nicolet import data as nd
    path = build(tmp_path, ramp())
    real = nd.read_nervus_data

    def wrong(p, h, **kw):
        return real(p, h, **kw) * 2
    monkeypatch.setattr(nd, "read_nervus_data", wrong)
    rec = run(path)
    assert rec["checks"]["READER"]["reason"] == "first_window_samples_differ"


def test_byteswapped_rail_and_zero_windows_are_flagged(tmp_path):
    smooth = (np.sin(np.arange(256)[:, None] / 9.0) * 8000).astype("<i2")
    rec = run(build(tmp_path, smooth, byteorder=">i2", name="be.eeg"))
    assert rec["checks"]["WIDTH"]["reason"] == "byteswapped_decoding_much_smoother"
    clipped = np.full((256, 3), 32767, "<i2")
    clipped[::2] = -32768
    assert "int16_rail_values_over_1pct" in run(build(tmp_path, clipped, name="clip.eeg"))["checks"]["WIDTH"]["reason"]
    zeros = np.zeros((256, 3), "<i2")
    assert run(build(tmp_path, zeros, name="zero.eeg"))["checks"]["WIDTH"]["reason"] == "mostly_all_zero_frames"
    flat = np.full((256, 3), 17, "<i2")
    assert run(build(tmp_path, flat, name="flat.eeg"))["checks"]["WIDTH"] == {
        "verdict": "UNASSESSABLE", "reason": "flat_or_constant_windows",
        "metrics": {"windows": 3, "rail_fraction_max": 0.0, "zero_frame_fraction_max": 0.0}}


def test_ok_clean_clock_and_year_two_digit(tmp_path):
    assert run(build(tmp_path, ramp(), date=(1, 2, 98)))["checks"]["DATE"] == \
        {"verdict": "CONSISTENT", "metrics": {"year": 1998, "year_raw": 98, "order_ambiguous": False, "converter_year": 1998}}


@pytest.mark.parametrize("date, clock, reason", [
    ((1, 13, 2003), (0, 0, 8), "month_out_of_range_clamped"),
    ((31, 2, 2003), (0, 0, 8), "day_out_of_range_for_month"),
    ((1, 2, 2003), (0, 0, 30), "time_out_of_range_falls_back_to_1970"),
    ((1, 2, 1960), (0, 0, 8), "year_outside_1985_2012"),
    ((1, 2, 2030), (0, 0, 8), "year_outside_1985_2012"),
])
def test_date_fields_the_converter_silently_coerces_are_flagged(tmp_path, date, clock, reason):
    rec = run(build(tmp_path, ramp(), date=date, clock=clock))
    assert reason in rec["checks"]["DATE"]["reason"].split(";")
    assert rec["overall"]["verdict"] == "MISMATCH"


def test_a_year_stored_since_1900_differs_between_the_two_converter_routes(tmp_path):
    """legacy_eeg maps 103 -> 2003; legacy.py leaves year 103 (a candidate defect: see the report)."""
    eeg = run(build(tmp_path, ramp(), name="y.eeg", date=(1, 2, 103)))
    e = run(build(tmp_path, ramp(), name="y.e", date=(1, 2, 103)))
    assert eeg["checks"]["DATE"]["metrics"]["converter_year"] == 2003
    assert e["checks"]["DATE"]["metrics"]["converter_year"] == 103
    assert "converter_year_differs_from_independent_year" in e["checks"]["DATE"]["reason"]
    # the documented encoding (legacy_eeg.py:59-60) is informational: both decoders agree, so the .eeg route is clean
    assert eeg["checks"]["DATE"]["verdict"] == "CONSISTENT"
    assert eeg["checks"]["DATE"]["metrics"]["year_encoding"] == "years_since_1900"
    assert "year_stored_as_years_since_1900" not in e["checks"]["DATE"]["reason"]


def test_ambiguous_date_order_is_unassessable_not_consistent(tmp_path):
    rec = run(build(tmp_path, ramp(), date=(3, 4, 5)))
    assert rec["checks"]["DATE"]["verdict"] in ("UNASSESSABLE", "MISMATCH")
    if rec["checks"]["DATE"]["verdict"] == "UNASSESSABLE":
        assert rec["checks"]["DATE"]["reason"] == "date_field_order_ambiguous"


def test_annotation_walk_counts_records_and_finds_silent_stops(tmp_path):
    good = [ann_record(3), ann_record(2), ann_record(3), ann_record(1)]
    rec = run(build(tmp_path, ramp(), annotations=good))
    assert rec["checks"]["ANNOT"]["metrics"]["type3"] == 2 and rec["checks"]["ANNOT"]["verdict"] == "CONSISTENT"
    assert rec["checks"]["READER"]["verdict"] == "CONSISTENT"           # the converter also finds 2 events
    stopped = [ann_record(3), ann_record(7), ann_record(3)]
    rec = run(build(tmp_path, ramp(), name="s.eeg", annotations=stopped))
    assert rec["checks"]["ANNOT"]["reason"] == "unknown_record_type_stops_reading_silently"
    over = [ann_record(3)]
    rec = run(build(tmp_path, ramp(), name="o.eeg", annotations=over, ann_rec=2))
    assert rec["checks"]["ANNOT"]["verdict"] == "MISMATCH"
    assert run(build(tmp_path, ramp(), name="n.eeg"))["checks"]["ANNOT"]["metrics"]["present"] is False


def test_unparseable_layouts_are_unassessable_and_converter_acceptance_is_not_hidden(tmp_path):
    short = tmp_path / "short.eeg"
    short.write_bytes(bytes(100))
    rec = run(short)
    assert rec["overall"]["verdict"] == "UNASSESSABLE" and not rec["layout_ok"]
    assert rec["checks"]["SIZE"]["reason"] == "layout_unparseable:file_shorter_than_location_table"
    one = run(build(tmp_path, ramp(), name="big.eeg", fs=0))
    assert one["overall"]["verdict"] == "UNASSESSABLE"


def test_a_converter_unavailable_means_unassessable_not_consistent(tmp_path, monkeypatch):
    import nicolet_e2edf.nicolet as pkg
    monkeypatch.delattr(pkg, "data")
    monkeypatch.setitem(sys.modules, "nicolet_e2edf.nicolet.data", None)       # makes the import fail
    rec = run(build(tmp_path, ramp()))
    assert rec["checks"]["READER"]["verdict"] == "UNASSESSABLE"
    assert rec["overall"]["verdict"] == "UNASSESSABLE"


def test_an_error_inside_a_check_is_unassessable_and_never_consistent(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "check_size", lambda layout: 1 / 0)
    rec = run(build(tmp_path, ramp()))
    assert rec["checks"]["SIZE"] == {"verdict": "UNASSESSABLE", "reason": "check_error:ZeroDivisionError"}
    assert rec["overall"]["verdict"] == "UNASSESSABLE"


def test_byte_budget_is_enforced_and_reported(tmp_path):
    rec = run(build(tmp_path, ramp(2000)), max_bytes=100)            # not even the header fits
    assert rec["overall"]["verdict"] == "UNASSESSABLE"
    assert rec["checks"]["SIZE"]["reason"] == "layout_unparseable:byte_budget_exceeded"
    path = build(tmp_path, ramp(2000), name="b.eeg")
    for budget in (230, 300, 600):                                    # header fits, windows shrink or are refused
        rec = run(path, max_bytes=budget, use_reader=False)
        assert rec["overall"]["verdict"] in ("CONSISTENT", "UNASSESSABLE"), rec
        if rec["overall"]["verdict"] == "UNASSESSABLE":
            assert rec["checks"]["WIDTH"]["reason"] == "byte_budget_exceeded"


def test_windows_are_bounded_and_reads_stay_inside_the_budget(tmp_path):
    path = build(tmp_path, ramp(5000))
    raw = qa.Raw(path, 40_000)
    layout, fail = qa.parse_layout(raw)
    assert fail is None
    windows = qa.read_windows(raw, layout, 64)
    assert len(windows) == 3 and all(len(w) <= 64 for _s, w in windows)
    assert 40_000 - raw.left < 4_000
    raw.close()


def test_independent_path_does_not_import_the_converter_when_the_reader_is_off(tmp_path):
    path = build(tmp_path, ramp())
    code = ("import sys, json; from nicolet_e2edf.tools import qa_legacy_raw as q; "
            f"r = q.check_one(__import__('pathlib').Path({str(path)!r}), max_bytes=1<<20, window_frames=32, use_reader=False); "
            "print(r['overall']['verdict'], any(m.rsplit('.', 1)[-1] in ('header', 'data', 'legacy', 'legacy_eeg') "
            "and m.startswith('nicolet_e2edf.nicolet.') for m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=Path(__file__).resolve().parents[3]).stdout.split()
    assert out == ["CONSISTENT", "False"]


# ------------------------------------------------------------------- the CLI --

def manifest(tmp_path, paths, groups=None):
    m = tmp_path / "m.jsonl"
    m.write_text("".join(json.dumps({"id": f"l{i:03d}", "group": (groups or ["legacy_eeg_long"] * 99)[i], "path": str(p)})
                         + "\n" for i, p in enumerate(paths)))
    return m


def test_cli_masks_counts_prints_no_path_or_id_and_writes_restricted_files(tmp_path, capsys):
    paths = [build(tmp_path, ramp(), name=f"{SECRET}{i}.eeg") for i in range(2)]
    paths.append(build(tmp_path, ramp(), name=f"{SECRET}t.eeg", truncate=36))
    paths.append(tmp_path / "gone.eeg")
    out = tmp_path / "o"
    assert qa.main(["--manifest", str(manifest(tmp_path, paths)), "--out", str(out), "--window-frames", "32"]) == 0
    text = capsys.readouterr().out
    assert SECRET not in text and "l000" not in text and str(tmp_path / "rec") not in text
    assert "overall.CONSISTENT\t<5" in text and "overall.MISMATCH\t<5" in text
    assert "overall.UNASSESSABLE(file_unavailable)\t<5" in text
    assert "SIZE.MISMATCH[waveform_stream_truncated]\t<5" in text
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    assert stat.S_IMODE((out / "legacy_raw.jsonl").stat().st_mode) == 0o600
    recs = [json.loads(x) for x in (out / "legacy_raw.jsonl").read_text().splitlines()]
    assert [r["id"] for r in recs] == ["l000", "l001", "l002", "l003"]
    assert "path" not in recs[0] and SECRET not in json.dumps(recs)           # no path, no labels in the evidence


def test_cli_prints_large_counts_exactly(tmp_path, capsys):
    paths = [build(tmp_path, ramp(), name=f"p{i}.eeg") for i in range(6)]
    assert qa.main(["--manifest", str(manifest(tmp_path, paths)), "--out", str(tmp_path / "o"), "--no-reader"]) == 0
    assert "overall.CONSISTENT\t6" in capsys.readouterr().out


def test_cli_refuses_existing_output_and_bad_bounds(tmp_path, capsys):
    (tmp_path / "o").mkdir()
    m = manifest(tmp_path, [])
    assert qa.main(["--manifest", str(m), "--out", str(tmp_path / "o")]) == 1
    assert "output_dir_exists" in capsys.readouterr().out
    assert qa.main(["--manifest", str(m), "--out", str(tmp_path / "p"), "--max-bytes", "0"]) == 1


def test_cli_deadline_marks_a_stuck_recording_unassessable(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(qa, "check_one", lambda *a, **k: time.sleep(5))
    path = build(tmp_path, ramp())
    out = tmp_path / "o"
    assert qa.main(["--manifest", str(manifest(tmp_path, [path])), "--out", str(out), "--deadline", "1"]) == 0
    rec = json.loads((out / "legacy_raw.jsonl").read_text())
    assert rec["overall"] == {"verdict": "UNASSESSABLE", "reason": "timeout"}


def test_tool_never_writes_next_to_the_original(tmp_path):
    path = build(tmp_path, ramp())
    before = sorted(p.name for p in tmp_path.iterdir()), path.read_bytes()
    run(path)
    assert (sorted(p.name for p in tmp_path.iterdir()), path.read_bytes()) == before


# ---------------------------------------------------------------- NEW defect candidate --

def _convert(tmp_path, name, year_raw):
    import json as _json
    from nicolet_e2edf.nicolet import cli
    src = build(tmp_path, ramp(400, 3), name=name, fs=4, date=(1, 2, year_raw))
    out = tmp_path / ("out_" + name.replace(".", "_"))
    out.mkdir()
    edf = cli.convert_file(src, out, [], json_sidecar=True)
    return edf.read_bytes()[:256], _json.loads(edf.with_suffix(".json").read_text())


def test_legacy_eeg_route_converts_year_stored_since_1900_to_2003(tmp_path):
    head, sidecar = _convert(tmp_path, "y.eeg", 103)
    assert b"Startdate 01-FEB-2003" in head and sidecar["start_time"].startswith("2003-02-01")


@pytest.mark.xfail(strict=True, reason="NEW LEG-DATE-01: legacy.py (.e route) has no years-since-1900 branch: year 103 stays 103 AD "
                                       "-> EDF+ 'Startdate 01-FEB-103' (invalid) and sidecar start_time 0103-02-01, while legacy_eeg.py "
                                       "(.eeg route) gives 2003. Synthetic mechanism only; needs a real .e with a 3-digit year")
def test_legacy_e_route_must_convert_year_stored_since_1900_like_the_eeg_route(tmp_path):
    head, sidecar = _convert(tmp_path, "y.e", 103)
    assert b"Startdate 01-FEB-2003" in head and sidecar["start_time"].startswith("2003-02-01")


# ------------------------------------------- duplicate ids, tail, frame width, stubs, calibration --

LOC1B = 27_000


def add_duplicate_channel_table(path: Path, ntr: int = 2, fs: int = 4) -> Path:
    """Append a SECOND location entry with id 1 (a different channel table): first-wins and last-wins decodes differ."""
    img = bytearray(path.read_bytes())
    struct.pack_into("<hhh", img, LOC1B, fs, ntr, ntr)
    for i in range(ntr):
        struct.pack_into("<6sH6sf7Hf3f", img, LOC1B + 6 + i * qa.TRACE_ENTRY, f"D{i + 1}".encode(), 0, b"Ref", 1.0,
                         *([0] * 7), 1.0, 0, 0, 0)
    n = struct.unpack_from("<h", img, 24_914 + 4)[0]
    struct.pack_into("<hii", img, 24_914 + 6 + 10 * n, 1, LOC1B, 6 + ntr * qa.TRACE_ENTRY)
    struct.pack_into("<h", img, 24_914 + 4, n + 1)
    path.write_bytes(bytes(img))
    return path


def test_duplicate_channel_location_is_decoded_both_ways_and_reader_difference_is_unassessable(tmp_path):
    """The converter keeps the LAST entry of a duplicated id (legacy_eeg.py:196), this tool kept the first."""
    path = add_duplicate_channel_table(build(tmp_path, ramp(300), fs=1))
    rec = run(path)
    loctab = rec["checks"]["LOCTAB"]
    assert {"duplicate_location_ids", "duplicate_used_id_extents_conflict"} <= set(loctab["reason"].split(";"))
    assert loctab["metrics"]["dup_ids"] == [1] and loctab["metrics"]["dup_conflicting_used_ids"] == [1]
    assert {"ntr", "names"} <= set(loctab["metrics"]["first_vs_last_wins_changes"])
    # unaligned, the converter would look like it drops/relabels channels; aligned to its own resolution it agrees
    assert rec["checks"]["READER"]["verdict"] == "UNASSESSABLE"
    assert rec["checks"]["READER"]["reason"] == "duplicate_location_ids_converter_matches_last_wins_only"
    assert "trace_count_differs" in rec["checks"]["READER"]["metrics"]["first_wins_reasons"]
    first = qa.parse_layout(qa.Raw(path, 1 << 20))[0]
    last = qa.parse_layout(qa.Raw(path, 1 << 20), "last")[0]
    assert (first["ntr"], last["ntr"]) == (3, 2) and last["names"] == ["D1", "D2"]


def test_a_reader_difference_that_survives_the_converter_aligned_decode_stays_a_mismatch(tmp_path, monkeypatch):
    from nicolet_e2edf.nicolet import data as nd
    path = add_duplicate_channel_table(build(tmp_path, ramp(300), fs=1))
    real = nd.read_nervus_data
    monkeypatch.setattr(nd, "read_nervus_data", lambda p, h, **kw: real(p, h, **kw) * 2)
    reader = run(path)["checks"]["READER"]
    assert reader["verdict"] == "MISMATCH" and reader["metrics"]["resolution"] == "last_wins_converter_aligned"
    assert reader["reason"] == "first_window_samples_differ"
    assert reader["metrics"]["sample_difference"]["kind"] == "per_channel_scale_only"


def test_identical_duplicate_entries_change_nothing(tmp_path):
    rec = run(build(tmp_path, ramp(300), fs=1, extra_locs=[(1, LOC1, 6 + 3 * qa.TRACE_ENTRY)]))
    assert rec["checks"]["LOCTAB"]["metrics"]["first_vs_last_wins_changes"] == []
    assert "duplicate_used_id_extents_conflict" not in rec["checks"]["LOCTAB"]["reason"]
    assert rec["checks"]["READER"] == {"verdict": "CONSISTENT"}


def test_tail_covered_by_another_location_is_not_undeclared(tmp_path):
    payload = ramp(64).nbytes
    covered = run(build(tmp_path, ramp(64), trailing=400, extra_locs=[(5, DATA0 + payload, 400)]))
    assert covered["checks"]["TAIL"]["verdict"] == "CONSISTENT"
    assert covered["checks"]["TAIL"]["metrics"]["covered_by_other_locations_bytes"] == 400
    bare = run(build(tmp_path, ramp(64), name="bare.eeg", trailing=400))
    tail = bare["checks"]["TAIL"]
    assert tail["reason"] == "undeclared_trailing_bytes" and tail["metrics"]["tail_bytes"] == 400
    assert tail["metrics"]["tail_zero_frame_fraction"] == 1.0            # zero padding, not waveform


def test_tail_that_looks_like_waveform_is_recorded(tmp_path):
    """Declared stream shorter than the samples really present: the tail has the waveform's roughness, not zeros."""
    rec = run(build(tmp_path, ramp(400), name="w.eeg", loc_len_override=ramp(100).nbytes, fs=1))
    m = rec["checks"]["TAIL"]["metrics"]
    assert rec["checks"]["TAIL"]["reason"] == "undeclared_trailing_bytes"
    assert m["tail_zero_frame_fraction"] == 0.0 and 0.2 < m["tail_roughness_vs_waveform"] < 5


def interleaved_two_channel_file(tmp_path, name="w.eeg", frames=91):
    """Samples interleaved for TWO channels while the header says three traces / two channels: the declared stream
    length (364 B) is a whole number of 2-channel frames but not of 3-trace frames."""
    t = np.arange(frames)
    two = np.stack([np.sin(t / 15.0) * 3000, np.cos(t / 15.0) * 1000 + 5000], axis=1).astype("<i2").reshape(-1)
    padded = np.concatenate([two, np.zeros(1, "<i2")]).reshape(-1, 3)
    return build(tmp_path, padded, name=name, nch=2, loc_len_override=two.nbytes, fs=1)


def test_frame_width_candidates_separate_a_width_error_from_a_benign_partial_frame(tmp_path):
    rec = run(interleaved_two_channel_file(tmp_path), window_frames=48)
    frame = rec["checks"]["FRAME"]
    reasons = set(frame["reason"].split(";"))
    assert {"remainder_bytes_discarded", "remainder_vanishes_with_channel_count_width",
            "channel_count_width_decodes_smoother"} <= reasons
    assert frame["metrics"]["remainder_if_width_channels"] == 0 and frame["metrics"]["stream_length_odd"] is False
    assert frame["metrics"]["lag1_autocorr_channels"] > 0.9 > frame["metrics"]["lag1_autocorr_traces"] + 0.3
    # a plain partial last frame with equal trace and channel counts carries no width suggestion
    plain = run(build(tmp_path, ramp(), name="p.eeg", trailing=4, declared_extra=4))["checks"]["FRAME"]
    assert plain["reason"] == "remainder_bytes_discarded" and "remainder_if_width_channels" not in plain["metrics"]


def test_header_channel_count_difference_is_a_metric_not_a_verdict(tmp_path):
    chan = run(build(tmp_path, ramp(), nch=2))["checks"]["CHAN"]
    assert chan["verdict"] == "CONSISTENT"
    assert chan["metrics"]["channels_field_differs"] is True and chan["metrics"]["traces_multiple_of_channels"] is False
    assert run(build(tmp_path, ramp(), name="m.eeg", nch=1))["checks"]["CHAN"]["metrics"]["traces_multiple_of_channels"] is True


def test_repeated_label_with_different_references_is_the_documented_convention(tmp_path):
    path = build(tmp_path, ramp(), names=["Fp1", "Fp1", "Cz"])
    raw = qa.Raw(path, 1 << 20)
    layout, _ = qa.parse_layout(raw)
    layout["refs"] = ["Ref", "AV", "Ref"]
    chan = qa.check_chan(layout)
    assert chan["verdict"] == "CONSISTENT" and chan["metrics"]["repeated_label_entries"] == 1
    layout["refs"] = ["Ref", "Ref", "Ref"]
    assert qa.check_chan(layout)["reason"] == "duplicate_label"
    raw.close()


def test_mult_field_is_counted_because_neither_reader_applies_it(tmp_path):
    path = build(tmp_path, ramp())
    img = bytearray(path.read_bytes())
    struct.pack_into("<f", img, LOC1 + 6 + 6 + 2 + 6, 4.0)          # trace 0: mult = 4
    path.write_bytes(bytes(img))
    chan = run(path)["checks"]["CHAN"]
    assert chan["metrics"]["mult_not_one"] == 1


def test_sample_difference_kinds_separate_calibration_from_decoding():
    layout = {"ntr": 2, "mult": [4.0, 4.0]}
    ind = np.array([[1, 2], [3, 5], [7, 11]], np.float32)
    assert qa.sample_difference(ind.T.copy(), ind, layout)["kind"] == "equal"
    assert qa.sample_difference((ind * np.array([2.0, 3.0], np.float32)).T.copy(), ind, layout)["kind"] == "per_channel_scale_only"
    assert qa.sample_difference((ind * 4).T.copy(), ind, layout)["kind"] == "equals_raw_x_conv_x_mult"
    assert qa.sample_difference(ind[::-1].T.copy(), ind, layout)["kind"] == "different"
    assert qa.sample_difference(ind.T[:1].copy(), ind, layout)["kind"] == "shape_differs"


def test_stub_with_all_zero_frames_is_unassessable_but_a_long_one_is_a_width_mismatch(tmp_path):
    zeros = np.zeros((40, 3), "<i2")                                # 40 frames at 4 Hz = 10 s: stub
    stub = run(build(tmp_path, zeros, name="s.eeg"))
    assert stub["stub"] is True and stub["duration_stratum"] == "lt_60s"
    assert stub["checks"]["WIDTH"]["verdict"] == "UNASSESSABLE"
    assert stub["checks"]["WIDTH"]["reason"] == "stub_mostly_all_zero_frames"
    assert "WIDTH" not in stub["overall"].get("reasons", [])
    long_ = run(build(tmp_path, np.zeros((400, 3), "<i2"), name="l.eeg"))
    assert long_["stub"] is False and long_["checks"]["WIDTH"]["reason"] == "mostly_all_zero_frames"
    # a manifest group ending in 'stub' marks a stub whatever its declared duration
    assert run(build(tmp_path, np.zeros((400, 3), "<i2"), name="g.eeg"), group="legacy_eeg_stub")["stub"] is True


def test_stub_waveform_location_not_largest_is_uninformative_not_a_finding(tmp_path):
    stub = run(build(tmp_path, ramp(64), extra_locs=[(9, 50_000, 60)]))      # data = id 9, 10 frames: a stub; id 6 is larger
    assert stub["stub"] is True
    loctab = stub["checks"]["LOCTAB"]
    assert loctab["verdict"] == "UNASSESSABLE" and loctab["reason"] == "stub_waveform_location_not_largest_uninformative"
    assert loctab["metrics"]["not_largest_ignored_for_stub"] is True


def test_cli_prints_a_check_by_stratum_table_with_masked_counts(tmp_path, capsys):
    paths = [build(tmp_path, ramp(), name=f"s{i}.eeg") for i in range(2)]
    paths += [build(tmp_path, ramp(400), name=f"l{i}.eeg", fs=1) for i in range(6)]
    assert qa.main(["--manifest", str(manifest(tmp_path, paths)), "--out", str(tmp_path / "o"), "--no-reader"]) == 0
    text = capsys.readouterr().out
    assert "by stratum" in text and "SIZE.CONSISTENT\tstub\t<5" in text and "SIZE.CONSISTENT\tlong\t6" in text
