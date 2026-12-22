"""QA: proves the read-only waveform diagnostic tool (tools/qa_waveform.py).

Every known defect (AMP-1, AMP-2, CAL-01, RAW-02/IO, PAD, ECG, UNIT, clipping, quantization)
is reproduced on a synthetic original run through the pinned converter (or, where the
converter cannot make the corruption, by a byte-level edit of a clean EDF), and the tool must
report it, while a clean conversion must report no MISMATCH.  Missing inputs must be
UNASSESSABLE, stdout must be masked, and the outputs must be 0700/0600.
"""

from __future__ import annotations

import json
import re
import stat
from pathlib import Path

import numpy as np
import pytest

from nicolet_e2edf.nicolet.types import MainIndexEntry, SegmentInfo
from nicolet_e2edf.tests.qa import edf_oracle
from nicolet_e2edf.tests.qa.test_qa_raw_amp import ModernBuilder, convert_with
from nicolet_e2edf.tools import qa_waveform as qw

BAD, OK, NA = "MISMATCH", "CONSISTENT", "UNASSESSABLE"
FS = 8.0
ARGS = ["--window-seconds", "2", "--min-run-seconds", "0.5"]


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
class Runner:
    def __init__(self, tmp_path, monkeypatch, capsys):
        self.tmp, self.mp, self.cap, self.n = tmp_path, monkeypatch, capsys, 0
        self.headers: dict[str, object] = {}
        monkeypatch.setattr(qw, "load_header", lambda p: self.headers[str(p)])

    def build(self, raws, convert=True, **kw):
        d = self.tmp / f"src{self.n}"
        d.mkdir()
        h = ModernBuilder(d).build(raws, **kw)
        self.n += 1
        self.headers[str(h.filename)] = h
        edf = None
        if convert:
            edf = convert_with(self.mp, self.tmp / f"cv{self.n}", h)
        return h, edf

    def run(self, rows, extra=(), edf_map=None):
        self.n += 1
        man = self.tmp / f"m{self.n}.jsonl"
        man.write_text("".join(json.dumps(r) + "\n" for r in rows))
        out = self.tmp / f"out{self.n}"
        argv = ["--manifest", str(man), "--out", str(out), *ARGS, *extra]
        if edf_map:
            em = self.tmp / f"em{self.n}.jsonl"
            em.write_text("".join(json.dumps(r) + "\n" for r in edf_map))
            argv += ["--edf-map", str(em)]
        rc = qw.main(argv)
        stdout = self.cap.readouterr().out
        assert rc == (5 if "INCOMPLETE:" in stdout else 0)
        recs = [json.loads(x) for x in (out / "waveform.jsonl").read_text().splitlines()]
        return recs, stdout, out

    def one(self, h, edf, **extra_row):
        row = {"id": "rec-1", "group": "g", "path": str(h.filename)}
        if edf is not None:
            row["edf"] = str(edf)
        row.update(extra_row)
        recs, out, _ = self.run([row])
        return recs[0], out


@pytest.fixture
def R(tmp_path, monkeypatch, capsys):
    return Runner(tmp_path, monkeypatch, capsys)


def chan(rec, slot=0):
    return next(c for c in rec["channels"] if c["slot"] == slot)


def wmetrics(rec, metric, slot=0):
    return {w["window"]: w["metrics"][metric] for w in chan(rec, slot)["windows"] if metric in w["metrics"]}


def verdicts(rec, metric, slot=0):
    return {w: m["verdict"] for w, m in wmetrics(rec, metric, slot).items()}


def all_results(rec):
    for k, v in qw.iter_metric_results(rec):
        if "verdict" in v:
            yield k, v


def rng_raw(n=80, lo=-3000, hi=3000, seed=1):
    return np.random.default_rng(seed).integers(lo, hi, n).astype("<i2")


def patch_edf(path: Path, sig_pos: int, fn):
    """Byte-level edit of one data signal's digital samples (all records)."""
    doc = edf_oracle.decode(path)
    raw = bytearray(path.read_bytes())
    ns = len(doc.signals)
    hb = 256 + 256 * ns
    rb = doc.record_bytes
    off = sum(s.spr for s in doc.signals[:sig_pos]) * 2
    spr = doc.signals[sig_pos].spr
    for r in range(doc.n_records_actual):
        a = hb + r * rb + off
        arr = np.frombuffer(bytes(raw[a : a + 2 * spr]), "<i2").copy()
        new = fn(r, arr)
        raw[a : a + 2 * spr] = np.asarray(new, "<i2").tobytes()
    out = path.with_name(path.stem + "_patched.edf")
    out.write_bytes(bytes(raw))
    return out


def inject_amp1(path):
    signal = edf_oracle.decode(path).data_signals()[0]
    span = signal.physmax - signal.physmin
    return patch_edf(path, 0, lambda _, codes: np.rint((codes.astype(float) + 32768) * span) - 32768)


def inject_amp2(path, minimum, maximum):
    raw = bytearray(path.read_bytes())
    n = int(raw[252:256])
    for offset, text in ((104, minimum), (112, maximum)):
        start = 256 + offset * n
        raw[start:start + 8] = text.encode("ascii").ljust(8)
    path.write_bytes(raw)


# ---------------------------------------------------------------------------------------------
# (1) clean conversion
# ---------------------------------------------------------------------------------------------
def test_clean_conversion_is_consistent(R):
    h, edf = R.build([rng_raw(80, seed=1), rng_raw(80, seed=2)], scales=[0.5, 0.25], offsets=[10.0, -3.0], labels=["Fp1", "Cz"], fs=FS)
    rec, _ = R.one(h, edf)
    assert rec["status"] == "assessed" and rec["edf_status"] == "ok"
    bad = [(k, v) for k, v in all_results(rec) if v["verdict"] == BAD]
    assert not bad, bad
    for slot in (0, 1):
        for m in ("physical_error", "amplitude_ratio", "digital_match", "zero_fill", "repeat_padding", "clipping", "quantization", "reader_second_opinion", "edf_bound_exceedance"):
            assert set(verdicts(rec, m, slot).values()) == {OK}, (slot, m, verdicts(rec, m, slot))
        cm = chan(rec, slot)["metrics"]
        for m in ("edf_header_span", "edf_bounds_integrity", "cal01_calibration", "raw_stream_extent", "edf_length", "float32_precision", "label_map"):
            assert cm[m]["verdict"] == OK, (m, cm[m])
        assert cm["edf_length"]["pad_samples"] == 0
        assert chan(rec, slot)["map_mode"] == "converter_selection_order"
    assert list(wmetrics(rec, "physical_error")) == ["start", "middle", "end"]
    # absolute calibration is never claimed: always UNASSESSABLE needing the vendor reference
    for k, v in all_results(rec):
        if k in ("absolute_amplitude", "unit_check"):
            assert v["verdict"] == NA and v["kind"] == qw.ABS
        else:
            assert v["kind"] in (qw.INT, qw.ABS)
    assert rec["metrics"]["index_overlap"]["verdict"] == OK
    # ratio is reported
    r = wmetrics(rec, "amplitude_ratio")["start"]
    assert r["ratio_ols"] == pytest.approx(1.0, abs=1e-3) and r["ratio_mad"] == pytest.approx(1.0, abs=1e-2)


def test_partial_last_record_is_pad_to_record_not_a_mismatch(R):
    h, edf = R.build([rng_raw(84)], scales=[0.5], labels=["Fp1"], fs=FS)  # 10.5 s -> 11 records
    rec, _ = R.one(h, edf)
    el = chan(rec)["metrics"]["edf_length"]
    assert el["verdict"] == OK and el["cls"] == "record_rounding_tail_pad" and el["pad_samples"] == 4
    assert el["pad_constant"] is True and el["pad_code"] == 0  # digital 0 = range midpoint (PAD)
    assert el["pad_phys"] is not None


# ---------------------------------------------------------------------------------------------
# (2) defect reproductions
# ---------------------------------------------------------------------------------------------
def test_amp1_span_below_one_and_squashed_amplitude(R):
    h, edf = R.build([rng_raw(80, -3000, 3000)], scales=[1e-4], labels=["Fp1"], fs=FS)
    rec, _ = R.one(h, inject_amp1(edf))
    hs = chan(rec)["metrics"]["edf_header_span"]
    assert hs["verdict"] == BAD and hs["cls"] == "span_lt_1" and 0 < hs["span"] < 1
    ar = wmetrics(rec, "amplitude_ratio")["start"]
    assert ar["verdict"] == BAD and ar["cls"] == "scaled_down"
    assert ar["ratio_ols"] == pytest.approx(hs["span"], rel=0.02)  # ratio equals the header span
    assert set(verdicts(rec, "physical_error").values()) == {BAD}
    assert verdicts(rec, "digital_match")["start"] == BAD
    assert wmetrics(rec, "digital_match")["start"]["cls"] == "linear_but_inconsistent_with_header"


def test_amp2_bound_text_truncation(R):
    raw = rng_raw(80, -3000, 3000)
    raw[0], raw[1] = -10000, 4000
    h, edf = R.build([raw], scales=[0.12345432], labels=["Fp1"], fs=FS)
    inject_amp2(edf, "-1234.5", "493.817")
    rec, _ = R.one(h, edf)
    st = wmetrics(rec, "physical_error")["start"]
    assert st["verdict"] == BAD and st["max_abs_err_lsb"] > 0.5
    assert wmetrics(rec, "edf_bound_exceedance")["start"]["verdict"] == BAD  # inward-rounded minimum
    # a 9+ character bound loses digits: gross, not explained by rounding
    h2, edf2 = R.build([np.array([-32768, 32767] * 40, "<i2")], scales=[5000.0], labels=["Fp1"], fs=FS)
    inject_amp2(edf2, "-1638400", "16383500")
    rec2, _ = R.one(h2, edf2)
    pe = wmetrics(rec2, "physical_error")["start"]
    assert pe["verdict"] == BAD and pe["cls"] == "gross"
    assert wmetrics(rec2, "amplitude_ratio")["start"]["verdict"] == BAD
    assert verdicts(rec2, "edf_bound_exceedance")["start"] == BAD


def test_cal01_tiny_scale_is_flagged_and_reader_disagrees(R):
    h, edf = R.build([rng_raw(80)], scales=[5e-9], labels=["Fp1"], fs=FS)
    rec, _ = R.one(h, edf)
    c = chan(rec)["metrics"]["cal01_calibration"]
    assert c["verdict"] == BAD and "scale_le_1e-8_replaced_by_1" in c["cls"]
    ar = wmetrics(rec, "amplitude_ratio")["start"]
    assert ar["verdict"] == BAD and ar["cls"] == "scaled_up" and ar["ratio_ols"] > 1e8
    so = wmetrics(rec, "reader_second_opinion")["start"]
    assert so["verdict"] == BAD and so["cls"] == "explained_by_cal01_substitution"


def test_cal01_zero_scale_and_bad_offset(R):
    h, edf = R.build([rng_raw(80)], scales=[0.0], labels=["Fp1"], fs=FS)
    rec, _ = R.one(h, edf)
    assert "scale_zero_replaced_by_1" in chan(rec)["metrics"]["cal01_calibration"]["cls"]
    assert set(verdicts(rec, "amplitude_ratio").values()) == {NA}  # gain 0 has no physical value: not zero
    h2, edf2 = R.build([rng_raw(80)], scales=[0.5], offsets=[2e9], labels=["Fp1"], fs=FS)
    rec2, _ = R.one(h2, edf2)
    assert "offset_invalid_dropped" in chan(rec2)["metrics"]["cal01_calibration"]["cls"]
    assert chan(rec2)["metrics"]["float32_precision"]["verdict"] == BAD


def test_cal01_float32_precision_loss_at_large_offset(R):
    h, edf = R.build([np.arange(80, dtype="<i2")], scales=[0.0715], offsets=[1.0e7], labels=["Fp1"], fs=FS)
    rec, _ = R.one(h, edf)
    f = chan(rec)["metrics"]["float32_precision"]
    assert f["verdict"] == BAD and f["float32_spacing"] > 0.5 * f["src_scale_abs"]


def test_raw02_short_stream_zero_fill(R):
    raw = rng_raw(80, 1000, 2000)  # strictly positive: physical 0 is outside the data
    h, edf = R.build([raw], scales=[1.0], labels=["Fp1"], fs=FS, truncate_bytes=6 + 2 * 16)
    rec, _ = R.one(h, edf)
    ext = chan(rec)["metrics"]["raw_stream_extent"]
    assert ext["verdict"] == BAD and "stream_shorter_than_declared" in ext["cls"] and ext["missing_samples"] == 16
    zf = wmetrics(rec, "zero_fill")["end"]
    assert zf["verdict"] == BAD and zf["cls"] == "src_unavailable" and zf["n_samples"] >= 16
    so = wmetrics(rec, "reader_second_opinion")["end"]
    assert so["verdict"] == BAD and so["cls"] == "zero_filled_where_source_unavailable"
    assert verdicts(rec, "zero_fill")["start"] == OK  # the intact window stays clean
    # nothing of the end window exists in the original: amplitude is UNASSESSABLE there, never "equal to zero"
    assert wmetrics(rec, "physical_error")["end"]["verdict"] == NA


def test_raw02_missing_static_stream_is_unassessable_not_zero(R):
    h, edf = R.build([rng_raw(80)], scales=[0.5], labels=["Fp1"], fs=FS)
    h.StaticPackets = []  # stream geometry lost
    rec, _ = R.one(h, edf)
    assert chan(rec)["metrics"]["raw_stream_extent"]["cls"] == "no_static_stream"
    for m in ("physical_error", "amplitude_ratio", "digital_match"):
        assert set(verdicts(rec, m).values()) == {NA}


def test_pad_ragged_channel_and_midpoint_constant_run(R):
    h, edf = R.build([rng_raw(80), rng_raw(80, seed=5)], scales=[0.5, 0.5], labels=["Fp1", "Cz"], fs=FS)
    h.Segments[0].sampleCount = np.array([80, 40])  # the original declares a shorter second channel than the EDF holds
    rec, _ = R.one(h, edf)
    el = chan(rec, 1)["metrics"]["edf_length"]
    assert el["verdict"] == BAD and el["cls"] == "padding_ge_one_record" and el["pad_samples"] == 40
    assert chan(rec, 0)["metrics"]["edf_length"]["verdict"] == OK
    # repeated digital-0 (midpoint) run written over varying source samples, in the start window
    h2, edf2 = R.build([rng_raw(80, seed=7)], scales=[0.5], labels=["Fp1"], fs=FS)
    bad = patch_edf(edf2, 0, lambda r, a: np.zeros_like(a) if r in (0, 1) else a)
    rec2, _ = R.one(h2, bad)
    rp = wmetrics(rec2, "repeat_padding")["start"]
    assert rp["verdict"] == BAD and rp["cls"] == "src_varies" and rp["n_samples"] >= 16
    assert wmetrics(rec2, "zero_fill")["start"]["verdict"] == OK  # code 0 is the midpoint, not physical 0
    assert wmetrics(rec2, "repeat_padding")["end"]["verdict"] == OK


def test_zero_fill_at_physical_zero_inside_recording(R):
    h, edf = R.build([rng_raw(80, -1500, 1500, seed=3)], scales=[1.0], labels=["Fp1"], fs=FS)
    doc = edf_oracle.decode(edf)
    sig = doc.data_signals()[0]
    z0 = int(round((0 - sig.physmin) * (sig.digmax - sig.digmin) / (sig.physmax - sig.physmin) + sig.digmin))
    bad = patch_edf(edf, 0, lambda r, a: np.full_like(a, z0) if r in (0, 1) else a)
    rec, _ = R.one(h, bad)
    zf = wmetrics(rec, "zero_fill")["start"]
    assert zf["verdict"] == BAD and zf["cls"] == "src_varies"


def test_flat_source_flat_edf_is_not_padding(R):
    h, edf = R.build([np.concatenate([np.full(40, 100, "<i2"), rng_raw(40)])], scales=[0.5], labels=["Fp1"], fs=FS)
    rec, _ = R.one(h, edf)
    rp = wmetrics(rec, "repeat_padding")["start"]
    assert rp["verdict"] == OK and verdicts(rec, "zero_fill")["start"] == OK


def ecg_signal(n=80):
    x = np.random.default_rng(4).integers(-40, 40, n).astype("<i2")
    x[::16] = 2000  # positive R peaks
    return x


def test_ecg_policy_inverted_is_consistent_and_skew_signs_reported(R):
    h, edf = R.build([ecg_signal(), rng_raw(80)], scales=[1.0, 0.5], labels=["EKG", "Fp1"], fs=FS)
    rec, _ = R.one(h, edf)
    e = wmetrics(rec, "ecg_polarity")["start"]
    assert e["verdict"] == OK and e["relation"] == "inverted" and e["expected_by_converter_policy"] == "inverted"
    assert e["skew_sign_src"] == 1 and e["skew_sign_edf"] == -1 and e["note"] == "internal consistency only"
    assert set(verdicts(rec, "amplitude_ratio").values()) == {OK}
    assert ["ecg_polarity" in w["metrics"] and w["metrics"]["ecg_polarity"]["verdict"] for w in chan(rec, 1)["windows"]] == [NA] * 3
    assert chan(rec, 1)["windows"][0]["metrics"]["ecg_polarity"]["reason"] == "not_ecg_labelled"


def test_ecg_sign_flipped_edf_is_mismatch(R):
    h, edf = R.build([ecg_signal()], scales=[1.0], labels=["EKG"], fs=FS)
    flipped = patch_edf(edf, 0, lambda r, a: ~a)  # exact negation of the digital samples
    rec, _ = R.one(h, flipped)
    e = wmetrics(rec, "ecg_polarity")["start"]
    assert e["verdict"] == BAD and e["relation"] == "same" and e["cls"] == "relation_differs_from_policy"
    assert wmetrics(rec, "amplitude_ratio")["start"]["cls"] == "sign_opposite_to_expectation"


def test_ecg_like_label_not_exact_is_not_inverted_by_policy(R):
    h, edf = R.build([ecg_signal()], scales=[1.0], labels=["EKG2"], fs=FS)
    rec, _ = R.one(h, edf)
    e = wmetrics(rec, "ecg_polarity")["start"]
    assert e["relation"] == "same" and e["expected_by_converter_policy"] == "same" and e["label_exact_ecg"] is False
    assert e["verdict"] == OK  # consistent with the coded policy; whether the policy is right needs the vendor viewer


def test_unit_uv_on_non_voltage_family_and_vendor_units(R):
    raws = [np.array([95, 96, 97, 98] * 20, "<i2"), rng_raw(80)]
    h, edf = R.build(raws, scales=[1.0, 0.5], labels=["SpO2", "Fp1"], fs=FS)
    rec, _ = R.one(h, edf)
    u0 = chan(rec, 0)["metrics"]["unit_check"]
    assert u0["verdict"] == BAD and u0["cls"] == "uV_on_non_voltage_family" and u0["edf_dimension"] == "uV"
    u1 = chan(rec, 1)["metrics"]["unit_check"]
    assert u1["verdict"] == NA and u1["kind"] == qw.ABS
    rec2, _ = R.one(h, edf, units={"SpO2": "%", "Fp1": "uV"})
    assert chan(rec2, 0)["metrics"]["unit_check"]["verdict"] == BAD and chan(rec2, 0)["metrics"]["unit_check"]["kind"] == qw.ABS
    assert chan(rec2, 1)["metrics"]["unit_check"]["verdict"] == OK


def test_clipping_faithful_vs_introduced(R):
    sat = rng_raw(80, -3000, 3000, seed=9)
    sat[:12] = 32767
    sat[12:16] = -32768
    h, edf = R.build([sat], scales=[0.01], labels=["Fp1"], fs=FS)
    rec, _ = R.one(h, edf)
    c = wmetrics(rec, "clipping")["start"]
    assert c["verdict"] == OK and c["src_frac_at_int16_limits"] == pytest.approx(1.0)
    # clean source, EDF saturated on a third of the end window
    h2, edf2 = R.build([rng_raw(80, seed=2)], scales=[0.5], labels=["Fp1"], fs=FS)
    doc = edf_oracle.decode(edf2)
    top = doc.data_signals()[0].digmax
    bad = patch_edf(edf2, 0, lambda r, a: np.where(np.arange(a.size) % 2 == 0, top, a) if r >= 8 else a)
    rec2, _ = R.one(h2, bad)
    c2 = wmetrics(rec2, "clipping")["end"]
    assert c2["verdict"] == BAD and c2["cls"] == "edf_clipping_exceeds_source"


def test_quantization_levels_lost_under_amp1_floor(R):
    raw = rng_raw(80, -3000, 3000, seed=3)
    raw[:16] = np.arange(16)  # consecutive counts in the start window
    h, edf = R.build([raw], scales=[1e-5], labels=["Fp1"], fs=FS)
    rec, _ = R.one(h, inject_amp1(edf))
    q = wmetrics(rec, "quantization")["start"]
    assert q["verdict"] == BAD and q["cls"] == "distinct_levels_lost" and q["edf_levels"] < q["src_levels"]


def test_quantization_clean_reports_steps(R):
    h, edf = R.build([rng_raw(80)], scales=[0.5], labels=["Fp1"], fs=FS)
    rec, _ = R.one(h, edf)
    q = wmetrics(rec, "quantization")["start"]
    assert q["verdict"] == OK and q["src_min_step_counts"] >= 1 and q["edf_levels"] == q["src_levels"]


def test_boundary_window_when_multiple_segments(R):
    r = np.concatenate([rng_raw(16, seed=1), rng_raw(16, seed=2)])
    h, _ = R.build([r], scales=[0.5], labels=["Fp1"], fs=4.0, convert=False)
    s0 = h.Segments[0]
    s0.sampleCount = np.array([16])
    s0.duration = 4.0
    h.Segments = [s0, SegmentInfo(dateOLE=0.0, date=s0.date, duration=4.0, chName=["Fp1"], refName=["Ref"], samplingRate=np.array([4.0]),
                                  scale=np.array([0.5]), sampleCount=np.array([16]), eegOffset=np.array([0.0]))]
    edf = convert_with(R.mp, R.tmp / "cvseg", h)
    rec, _ = R.one(h, edf)
    assert [w["window"] for w in chan(rec)["windows"]] == ["start", "middle", "end", "boundary"]
    b = next(w for w in chan(rec)["windows"] if w["window"] == "boundary")
    assert b["g0"] < 16 < b["g0"] + b["n"]
    assert set(verdicts(rec, "physical_error").values()) == {OK}
    assert set(verdicts(rec, "reader_second_opinion").values()) == {OK}


def test_reader_disagreement_is_a_flagged_outcome(R):
    from nicolet_e2edf.nicolet import data as nd

    h, edf = R.build([rng_raw(80)], scales=[0.5], labels=["Fp1"], fs=FS)
    real = nd.read_nervus_data
    R.mp.setattr(nd, "read_nervus_data", lambda *a, **k: real(*a, **k) + 1.0)
    rec, _ = R.one(h, edf)
    so = wmetrics(rec, "reader_second_opinion")["start"]
    assert so["verdict"] == BAD and so["cls"] == "unexplained_reader_disagreement"
    # the independent decode still matches the EDF: the reader, not the EDF, disagrees
    assert verdicts(rec, "physical_error")["start"] == OK


def test_independent_geometry_overlap_flag(R):
    h, edf = R.build([rng_raw(80), rng_raw(80, seed=8)], scales=[0.5, 0.5], labels=["Fp1", "Cz"], fs=FS)
    e = h.MainIndex[1]
    h.MainIndex[1] = MainIndexEntry(e.sectionIdx, h.MainIndex[0].offset + 10, e.blockL, e.sectionL)
    rec, _ = R.one(h, edf)
    assert rec["metrics"]["index_overlap"]["verdict"] == BAD


# ---------------------------------------------------------------------------------------------
# (3) UNASSESSABLE
# ---------------------------------------------------------------------------------------------
def test_no_edf_is_unassessable_not_zero(R):
    h, _ = R.build([rng_raw(80)], scales=[0.5], labels=["Fp1"], fs=FS, convert=False)
    rec, out = R.one(h, None)
    assert rec["status"] == "assessed" and rec["edf_status"] == "no_edf"
    cm = chan(rec)["metrics"]
    for m in ("edf_header_span", "edf_bounds_integrity", "edf_length", "unit_check"):
        assert cm[m] == {"verdict": NA, "kind": qw.INT, "reason": "no_edf"} or cm[m]["verdict"] == NA
    assert chan(rec)["windows"] == []
    assert not any(v["verdict"] == OK for k, v in all_results(rec) if k in ("physical_error", "amplitude_ratio"))
    assert "edf:no_edf" in out


def test_edf_path_missing_or_garbage(R, tmp_path):
    h, _ = R.build([rng_raw(80)], scales=[0.5], labels=["Fp1"], fs=FS, convert=False)
    rec, _ = R.one(h, tmp_path / "does_not_exist.edf")
    assert rec["edf_status"] == "edf_unavailable"
    junk = tmp_path / "junk.edf"
    junk.write_bytes(b"not an edf" * 100)
    rec2, _ = R.one(h, junk)
    assert rec2["edf_status"].startswith("edf_unparseable:")
    assert chan(rec2)["metrics"]["edf_length"]["verdict"] == NA


def test_source_missing_and_unparseable_and_legacy(R, tmp_path):
    recs, out, _ = R.run([{"id": "a", "group": "g", "path": str(tmp_path / "nope.e")}])
    assert recs[0]["status"] == "source_unavailable"
    h, edf = R.build([rng_raw(80)], scales=[0.5], labels=["Fp1"], fs=FS)
    h.format = "nervus-eeg"
    rec, _ = R.one(h, edf)
    assert rec["status"] == "unsupported_format"
    p = tmp_path / "x.e"
    p.write_bytes(b"\0" * 64)
    R.mp.setattr(qw, "load_header", lambda _p: (_ for _ in ()).throw(ValueError("boom")))
    recs, _, _ = R.run([{"id": "b", "group": "g", "path": str(p)}])
    assert recs[0]["status"] == "header_parse_fail:ValueError"


def test_edf_map_and_conflict(R):
    h, edf = R.build([rng_raw(80)], scales=[0.5], labels=["Fp1"], fs=FS)
    row = {"id": "x1", "group": "g", "path": str(h.filename)}
    recs, _, _ = R.run([row], edf_map=[{"id": "x1", "edf": str(edf)}])
    assert recs[0]["edf_status"] == "ok"
    recs, _, _ = R.run([{**row, "edf": str(edf)}], edf_map=[{"id": "x1", "edf": str(edf) + ".other"}])
    assert recs[0]["status"] == "edf_path_conflict"


def test_channel_map_ambiguous_when_counts_and_labels_disagree(R):
    h, edf = R.build([rng_raw(80), rng_raw(80, seed=2)], scales=[0.5, 0.5], labels=["Fp1", "Cz"], fs=FS)
    # the EDF has a channel the original does not: counts differ -> map by unique label, else UNASSESSABLE
    other = R.build([rng_raw(80), rng_raw(80, seed=2), rng_raw(80, seed=3)], scales=[0.5] * 3, labels=["Fp1", "Cz", "Pz"], fs=FS)[1]
    rec, _ = R.one(h, other)
    assert chan(rec)["map_mode"] == "unique_label"
    h3, _ = R.build([rng_raw(80), rng_raw(80, seed=2)], scales=[0.5, 0.5], labels=["A1", "A2"], fs=FS, convert=False)
    rec3, _ = R.one(h3, other)
    assert chan(rec3)["metrics"]["edf_length"] == {"verdict": NA, "kind": qw.INT, "reason": "channel_map_ambiguous"}


def test_resampled_edf_is_unassessable_for_sample_metrics(R):
    h, _ = R.build([rng_raw(80)], scales=[0.5], labels=["Fp1"], fs=FS, convert=False)
    h2, edf2 = R.build([rng_raw(160)], scales=[0.5], labels=["Fp1"], fs=16.0)  # EDF at 16 Hz, original at 8 Hz
    rec, _ = R.one(h, edf2)
    assert set(verdicts(rec, "physical_error").values()) == {NA}
    assert wmetrics(rec, "physical_error")["start"]["reason"] == "rate_differs_resample_or_dsp_suspected"
    assert chan(rec)["metrics"]["edf_header_span"]["verdict"] == OK  # header-level checks still run


def test_byte_budget_is_enforced(R):
    h, edf = R.build([rng_raw(80)], scales=[0.5], labels=["Fp1"], fs=FS)
    row = {"id": "b", "group": "g", "path": str(h.filename), "edf": str(edf)}
    recs, _, _ = R.run([row], extra=["--max-bytes", "1100"])
    ws = chan(recs[0])["windows"]
    assert ws and all(w["metrics"].get("window_read", {}).get("reason") == "byte_budget_exhausted" or "physical_error" in w["metrics"] for w in ws)
    assert any(w["metrics"].get("window_read", {}).get("reason") == "byte_budget_exhausted" for w in ws)
    assert recs[0]["bytes_read"] <= 1100


def test_channel_cap_puts_ecg_first(R):
    raws = [rng_raw(80, seed=i) for i in range(4)]
    h, edf = R.build(raws, scales=[0.5] * 4, labels=["Fp1", "Cz", "EKG", "Pz"], fs=FS)
    recs, _, _ = R.run([{"id": "c", "group": "g", "path": str(h.filename), "edf": str(edf)}], extra=["--max-channels", "2"])
    assert [c["slot"] for c in recs[0]["channels"]] == [2, 0]
    assert recs[0]["channels_skipped_by_cap"] == 2


# ---------------------------------------------------------------------------------------------
# bounded EDF decode equals the full independent oracle decode
# ---------------------------------------------------------------------------------------------
def test_bounded_edf_window_equals_full_oracle(R):
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("_unregistered_oracle", edf_oracle.__file__)
    unregistered = importlib.util.module_from_spec(spec)
    with pytest.raises(AttributeError, match="__dict__"):
        spec.loader.exec_module(unregistered)
    sys.modules.pop("_qa_edf_oracle", None)
    h, edf = R.build([rng_raw(80), rng_raw(80, seed=2)], scales=[0.5, 0.25], labels=["Fp1", "Cz"], fs=FS)
    full = edf_oracle.decode(edf)
    ef = qw.EdfFile(edf, qw._load_oracle(), qw.Budget(10**6))
    assert ef.n_records_header == ef.n_records == full.n_records_actual > 0
    doc = ef.window(3, 6, 10**6)
    for k, s in enumerate(doc.data_signals()):
        np.testing.assert_array_equal(s.digital, full.data_signals()[k].digital[3 * 8 : 6 * 8])
        np.testing.assert_allclose(s.physical, full.data_signals()[k].physical[3 * 8 : 6 * 8])


def test_independent_source_decode_matches_known_answer(R):
    raw = rng_raw(80)
    h, _ = R.build([raw], scales=[0.5], offsets=[10.0], labels=["Fp1"], fs=FS, convert=False)
    ch = qw.build_source_channel(h, 0, h.filename.stat().st_size)
    with h.filename.open("rb") as fh:
        r, av = qw.read_stream(fh, h.filename.stat().st_size, ch, 5, 20, qw.Budget(10**6))
    np.testing.assert_array_equal(r, raw[5:25])
    assert av.all()
    np.testing.assert_allclose(qw.physical_truth(ch, 5, r), raw[5:25] * 0.5 + 10.0)
    assert ch.cal_source == "ts_header"


# ---------------------------------------------------------------------------------------------
# (4) masking and permissions
# ---------------------------------------------------------------------------------------------
def test_stdout_masked_and_free_of_identifiers(R):
    h, edf = R.build([rng_raw(80)], scales=[1e-4], labels=["SECRETLABEL"], fs=FS)
    _, out = R.one(h, edf)
    for needle in ("rec-1", "SECRETLABEL", str(h.filename.name), str(edf.name), str(R.tmp / "src")):
        assert needle not in out, needle
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[-1].strip().isdigit() and line.startswith("  "):
            assert int(parts[-1]) not in (1, 2, 3, 4), line
    assert "<5" in out
    assert "MISMATCH" in out and "AMP-1" in out


def test_large_cells_are_shown_exactly(R):
    h, edf = R.build([rng_raw(80)], scales=[0.5], labels=["Fp1"], fs=FS)
    rows = [{"id": f"r{i}", "group": "g", "path": str(h.filename), "edf": str(edf)} for i in range(6)]
    _, out, _ = R.run(rows)
    assert re.search(r"assessed\t6\b", out)
    assert re.search(r"physical_error\tCONSISTENT\t18\b", out)  # 6 recordings x 3 windows


def test_output_permissions_and_no_waveform_arrays(R, tmp_path):
    h, edf = R.build([rng_raw(80)], scales=[0.5], labels=["Fp1"], fs=FS)
    row = {"id": "p", "group": "g", "path": str(h.filename), "edf": str(edf)}
    _, _, out = R.run([row])
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    f = out / "waveform.jsonl"
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
    text = f.read_text()
    # sample statistics only: no list longer than a handful of numbers anywhere in the record
    def longest_list(o):
        if isinstance(o, list):
            return max([len(o)] + [longest_list(v) for v in o if isinstance(v, (list, dict))])
        if isinstance(o, dict):
            return max([longest_list(v) for v in o.values()] + [0])
        return 0
    rec = json.loads(text.splitlines()[0])
    for ch in rec["channels"]:
        for w in ch["windows"]:
            assert longest_list(w) == 0
    assert "label_ascii16" in text and json.loads(text)["channels"][0]["label_ascii16"] is None  # labels off by default
    # refuses to overwrite an existing output directory
    with pytest.raises(FileExistsError):
        qw.main(["--manifest", str(tmp_path / "m.jsonl"), "--out", str(out)])


def test_tool_never_writes_next_to_inputs(R):
    h, edf = R.build([rng_raw(80)], scales=[0.5], labels=["Fp1"], fs=FS)
    before = sorted(p.name for p in h.filename.parent.iterdir()) + sorted(p.name for p in edf.parent.iterdir())
    R.one(h, edf)
    after = sorted(p.name for p in h.filename.parent.iterdir()) + sorted(p.name for p in edf.parent.iterdir())
    assert before == after


def test_repeated_faithful_extrema_trigger_rail_heuristic(R):
    raw = np.tile(np.array([-1000, 1000], dtype="<i2"), 40)
    h, edf = R.build([raw], scales=[0.5], labels=["Fp1"], fs=FS)
    recs, _, _ = R.run([{"id": "test", "path": str(h.filename), "edf": str(edf),
                        "probe_slot": 0, "probe_window": "start"}], extra=("--target-windows",))
    rec = recs[0]
    assert verdicts(rec, "clipping") == {"start": BAD}
    assert verdicts(rec, "digital_match") == {"start": OK}
    probe = wmetrics(rec, "paired_extrema_probe")["start"]
    assert probe["source_int16_rail_samples"] == 0
    assert probe["predicted_outside_codes"] == 0
    assert probe["edf_rail_samples"] == probe["compared"]
