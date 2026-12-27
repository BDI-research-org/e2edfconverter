from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from nicolet_e2edf.tools import validate_parser_patch as v


def edf(path: Path, signals, records: int, duration: float = 1.0, events=()) -> Path:
    """signals: [(label, samples_per_record, [int16 per record...], phys_max)]."""
    ann = ("EDF Annotations", 30)
    all_signals = [*signals, (ann[0], ann[1], None, 1.0)]
    ns = len(all_signals)
    head = (
        b"0".ljust(8) + b"patient".ljust(80) + b"recording".ljust(80)
        + b"01.01.20" + b"00.00.00" + str(256 + 256 * ns).encode().ljust(8)
        + b"EDF+C".ljust(44) + str(records).encode().ljust(8)
        + str(duration).encode().ljust(8) + str(ns).encode().ljust(4)
    )  # fmt: skip

    def col(values, width):
        return b"".join(str(x).encode().ljust(width) for x in values)

    head += col([s[0] for s in all_signals], 16) + col([""] * ns, 80) + col(["uV"] * ns, 8)
    head += col([-s[3] for s in all_signals], 8) + col([s[3] for s in all_signals], 8)
    head += col([-32768] * ns, 8) + col([32767] * ns, 8) + col([""] * ns, 80)
    head += col([s[1] for s in all_signals], 8) + col([""] * ns, 32)
    body = bytearray()
    for r in range(records):
        for _label, n, data, _ in signals:
            body += struct.pack(f"<{n}h", *data[r * n : (r + 1) * n])
        tal = f"+{r * duration:g}\x14\x14\x00".encode()
        for onset, dur, text in events:
            if int(onset // duration) == r:
                tal += f"+{onset:g}\x15{dur:g}\x14{text}\x14\x00".encode()
        body += tal.ljust(ann[1] * 2, b"\x00")
    path.write_bytes(head + bytes(body))
    return path


def digest_for(tmp: Path, name: str, signals, records, events=()) -> dict:
    folder = tmp / name
    folder.mkdir(parents=True, exist_ok=True)
    path = edf(folder / "x.edf", signals, records, events=events)
    return {"status": "ok", "files": {"x.edf": v.digest_edf(path)}}


def entry(root: Path, rid: str, group: str, d: dict) -> None:
    (root / f"{rid}.digest.json").write_text(json.dumps({"id": rid, "group": group, **d}))


def tree(root: Path, package_hash: str, entries: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "identity.json").write_text(
        json.dumps(
            {"package_file_sha256": package_hash, "reads_48_byte_entries": package_hash == "new"}
        )
    )
    for rid, (group, d) in entries.items():
        entry(root, rid, group, d)


A = list(range(40))


def test_digest_reads_signals_events_and_record_axis(tmp_path):
    d = digest_for(tmp_path, "a", [("Fp1", 4, A, 100.0)], 10, events=[(2.5, 1.0, "Arousal")])
    assert [s["label"] for s in d["files"]["x.edf"]["signals"]] == ["Fp1", "EDF Annotations"]
    assert d["files"]["x.edf"]["signals"][0]["samples"] == 40
    assert d["files"]["x.edf"]["record_axis"] == [float(i) for i in range(10)]
    assert len(d["files"]["x.edf"]["events"]) == 1 and d["files"]["x.edf"]["events"][0][:2] == [
        2.5,
        1.0,
    ]


def test_streams_classify_prefix_and_divergence():
    chunks = lambda *b: iter(b)  # noqa: E731
    assert v.compare_streams(chunks(b"abcd"), chunks(b"ab", b"cd")) == "identical"
    assert v.compare_streams(chunks(b"abcd"), chunks(b"abcdef")) == "a_prefix_of_b"
    assert v.compare_streams(chunks(b"abcdef"), chunks(b"abcd")) == "b_prefix_of_a"
    assert v.compare_streams(chunks(b"abcX"), chunks(b"abcdef")) == "diverges"
    big = b"\x01\x02" * (v.CHUNK // 2 + 7)
    assert v.compare_streams(chunks(big), chunks(big[:-4], big[-4:])) == "identical"
    assert v.compare_streams(chunks(big[:-2]), chunks(big)) == "a_prefix_of_b"


def test_event_alignment_reports_shifts_and_missing():
    base = [[1.0, 1.0, "t"], [5.0, 0.0, "u"], [9.0, 0.0, "w"]]
    patched = [[1.0, 1.0, "t"], [6.0, 0.0, "u"]]
    assert v.compare_events(base, patched) == {"same_onset": 1, "shifted": 1, "only_base": 1}


def test_compare_flags_what_changed_and_controls_stay_identical(tmp_path):
    a_short = digest_for(
        tmp_path / "w",
        "b1",
        [("Fp1", 4, A[:16] + [0] * 24, 100.0), ("Fp2", 4, A, 100.0)],
        10,
        [(3.0, 1.0, "e")],
    )
    # affected: the patched converter keeps a channel and its full waveform
    b_long = digest_for(
        tmp_path / "w",
        "p1",
        [("Fp1", 4, A, 100.0), ("Fp2", 4, A, 100.0), ("C3", 4, A, 100.0)],
        10,
        [(3.0, 1.0, "e")],
    )
    ctl = digest_for(tmp_path / "w", "c1", [("Fp1", 4, A, 100.0)], 10)
    base, patched = tmp_path / "base", tmp_path / "patched"
    base.mkdir()
    patched.mkdir()
    tree(
        base,
        "old",
        {"aff": ("affected", {**a_short, "id": "aff"}), "ctl": ("control", {**ctl, "id": "ctl"})},
    )
    tree(
        patched,
        "new",
        {"aff": ("affected", {**b_long, "id": "aff"}), "ctl": ("control", {**ctl, "id": "ctl"})},
    )
    for rid, src in (("aff", "b1"), ("ctl", "c1")):
        (base / rid).mkdir()
        (patched / rid).mkdir()
        (base / rid / "x.edf").write_bytes((tmp_path / "w" / src / "x.edf").read_bytes())
    (patched / "aff" / "x.edf").write_bytes((tmp_path / "w" / "p1" / "x.edf").read_bytes())
    (patched / "ctl" / "x.edf").write_bytes((tmp_path / "w" / "c1" / "x.edf").read_bytes())
    results = {
        k: v.compare_recording(
            base,
            patched,
            json.loads((base / f"{k}.digest.json").read_text()),
            json.loads((patched / f"{k}.digest.json").read_text()),
        )
        for k in ("aff", "ctl")
    }
    assert results["ctl"]["bytes_identical"] and results["ctl"]["events_same"]
    aff = results["aff"]
    assert not aff["bytes_identical"] and not aff["labels_same_set"] and aff["channels"] == [2, 3]
    assert (
        aff["calibration_same"]
        and aff["rates_same"]
        and aff["duration_same"]
        and aff["record_axis_same"]
    )
    assert aff["waveform"] == {
        "identical": 1,
        "diverges": 1,
        "unmatched_patched": 1,
    }
    assert aff["events_same"]
    summary = v.aggregate(results)
    assert summary["control"]["changed"] == 0 and summary["affected"]["changed"] == 1


def test_cli_prints_counts_only_and_masks_small_cells(tmp_path, capsys):
    d = digest_for(tmp_path / "w", "s", [("SECRETLABEL", 4, A, 100.0)], 10)
    base, patched = tmp_path / "base", tmp_path / "patched"
    for root, h in ((base, "old"), (patched, "new")):
        tree(root, h, {"r1": ("control", {**d, "id": "r1"})})
        (root / "r1").mkdir()
        (root / "r1" / "x.edf").write_bytes((tmp_path / "w" / "s" / "x.edf").read_bytes())
    report = tmp_path / "report.json"
    assert (
        v.main(["compare", "--base", str(base), "--patched", str(patched), "--report", str(report)])
        == 0
    )
    out = capsys.readouterr().out
    assert "control.n=<5" in out and "controls_unchanged=true" in out
    assert "SECRETLABEL" not in out and str(tmp_path) not in out
    assert report.stat().st_mode & 0o777 == 0o600


def test_compare_refuses_two_runs_of_the_same_converter(tmp_path, capsys):
    d = digest_for(tmp_path / "w", "s", [("Fp1", 4, A, 100.0)], 10)
    for name in ("base", "patched"):
        tree(tmp_path / name, "same", {"r1": ("control", {**d, "id": "r1"})})
    assert (
        v.main(
            ["compare", "--base", str(tmp_path / "base"), "--patched", str(tmp_path / "patched")]
        )
        == 1
    )
    assert (
        capsys.readouterr().out.strip()
        == "validation_failed reason=both_trees_ran_the_same_converter"
    )


def test_convert_runs_the_converter_and_records_failures_as_codes(tmp_path, monkeypatch, capsys):
    from nicolet_e2edf.nicolet import cli

    calls = []

    def fake(path, out, rules, **kw):
        calls.append(kw)
        if path.name == "bad.e":
            raise RuntimeError("/secret/path/leak")
        edf(out / "x.edf", [("Fp1", 4, A, 100.0)], 10)

    monkeypatch.setattr(cli, "convert_file", fake)
    manifest = tmp_path / "m.jsonl"
    manifest.write_text(
        json.dumps({"id": "r1", "group": "control", "path": str(tmp_path / "ok.e")})
        + "\n"
        + json.dumps({"id": "r2", "group": "affected", "path": str(tmp_path / "bad.e")})
        + "\n"
    )
    out = tmp_path / "out"
    assert v.main(["convert", "--manifest", str(manifest), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "secret" not in text and "error=RuntimeError" in text
    assert json.loads((out / "r2.digest.json").read_text())["error_type"] == "RuntimeError"
    assert json.loads((out / "r1.digest.json").read_text())["status"] == "ok"
    assert (
        out.stat().st_mode & 0o777 == 0o700
        and (out / "r1.digest.json").stat().st_mode & 0o777 == 0o600
    )
    assert calls[0]["json_sidecar"] is True and calls[0]["split_by_segment"] is False


def test_manifest_rejects_bad_rows(tmp_path):
    bad = tmp_path / "m.jsonl"
    bad.write_text(json.dumps({"id": "a b", "group": "control", "path": "/x"}) + "\n")
    with pytest.raises(v.Failure):
        v.read_manifest(bad)


def test_split_mode_and_group_filter_reach_the_converter_and_each_edf_is_digested(
    tmp_path, monkeypatch
):
    from nicolet_e2edf.nicolet import cli

    seen = []

    def fake(path, out, rules, **kw):
        seen.append((path.name, kw))
        names = ["a_seg1.edf", "a_seg2.edf"] if kw["split_by_segment"] else ["a.edf"]
        for name in names:
            edf(out / name, [("Fp1", 4, A, 100.0)], 10)

    monkeypatch.setattr(cli, "convert_file", fake)
    manifest = tmp_path / "m.jsonl"
    manifest.write_text(
        json.dumps({"id": "r1", "group": "control", "path": str(tmp_path / "x.e")})
        + "\n"
        + json.dumps({"id": "r2", "group": "sensitive", "path": str(tmp_path / "y.e")})
        + "\n"
    )
    out = tmp_path / "out"
    args = ["convert", "--manifest", str(manifest), "--out", str(out), "--split-by-segment"]
    assert v.main([*args, "--groups", "sensitive", "--no-sidecar"]) == 0
    assert [name for name, _ in seen] == ["y.e"]
    assert seen[0][1] == {"json_sidecar": False, "split_by_segment": True}
    digest = json.loads((out / "r2.digest.json").read_text())
    assert sorted(digest["files"]) == ["a_seg1.edf", "a_seg2.edf"]
    assert not (out / "r1.digest.json").exists()
    identity = json.loads((out / "identity.json").read_text())
    assert identity["options"] == {"split_by_segment": True, "json_sidecar": False}
