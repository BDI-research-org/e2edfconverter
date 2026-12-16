#!/usr/bin/env python3
"""Validate the InfoChangeStream/TSInfo parser patch against the pinned converter.

Three subcommands. ``convert`` and ``compare`` import nothing from the converter at
import time except in ``convert``: ``convert`` runs the real ``convert_file`` of
whichever ``nicolet_e2edf`` is first on ``PYTHONPATH`` (run it once per checkout),
``digest`` is part of ``convert``, and ``compare`` reads the two output trees.

* ``convert --manifest M --out DIR``: converts every manifest recording to EDF with
  ``convert_file(..., json_sidecar=False)`` and writes ``DIR/<id>/`` plus
  ``DIR/<id>.digest.json``. The manifest is JSON lines ``{"id", "group", "path"}``
  with ``group`` in ``affected`` (known deficits), ``control`` (predicted unchanged by the
  patch: every segment's labels, sensors, references, rates, calibration, sample counts,
  durations and dates are identical under both readings; a control may still differ in
  which TSInfo packets were read) or
  ``sensitive`` (no deficit, but the patch is predicted to change something).
  ``--groups``, ``--split-by-segment`` and ``--no-sidecar`` choose what is converted and
  how; a recording may write several EDFs (split mode) and each is compared by name.
* ``compare --base DIR --patched DIR [--report FILE]``: compares the two trees
  recording by recording: byte identity, channel mapping, calibration, sampling
  rates, duration and record axis, waveform samples, event alignment.

Output restrictions: ``DIR`` is created 0700 and files 0600. Stdout carries counts
only, with cells of 1-4 shown as ``<5``; no path, label, event text or identifier is
printed. Failures print fixed reason codes. ``--report`` writes exact per-recording
results to a new 0600 file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
from collections import Counter
from pathlib import Path

GROUPS = ("affected", "control", "sensitive")
ANNOTATIONS = "EDF Annotations"
CHUNK = 1 << 20


class Failure(Exception):
    """A fixed reason code; never carries a path or source text."""


def masked(count: int):
    return "<5" if 0 < count < 5 else count


# --------------------------------------------------------------------------- EDF


def read_edf_header(handle) -> dict:
    fixed = handle.read(256)
    if len(fixed) != 256:
        raise Failure("edf_header_truncated")
    ns = int(fixed[252:256])
    block = handle.read(256 * ns)
    if len(block) != 256 * ns:
        raise Failure("edf_signal_header_truncated")
    fields = (
        ("label", 16), ("transducer", 80), ("dimension", 8), ("phys_min", 8),
        ("phys_max", 8), ("dig_min", 8), ("dig_max", 8), ("prefilter", 80),
        ("nsamp", 8), ("reserved", 32),
    )  # fmt: skip
    signals = [dict() for _ in range(ns)]
    position = 0
    for name, width in fields:
        for sig in signals:
            sig[name] = block[position : position + width].decode("latin-1").strip()
            position += width
    for sig in signals:
        sig["nsamp"] = int(sig["nsamp"])
    return {
        "patient_recording_sha256": hashlib.sha256(fixed[8:168]).hexdigest(),
        "start": fixed[168:184].decode("latin-1"),
        "header_bytes": int(fixed[184:192]),
        "declared_records": int(fixed[236:244]),
        "record_duration": float(fixed[244:252]),
        "signals": signals,
    }


def record_geometry(header: dict, size: int) -> tuple[int, int]:
    per_record = 2 * sum(s["nsamp"] for s in header["signals"])
    if per_record <= 0:
        raise Failure("edf_empty_record")
    records = (size - header["header_bytes"]) // per_record
    if (size - header["header_bytes"]) % per_record:
        raise Failure("edf_partial_record")
    return records, per_record


def signal_chunks(path: Path, header: dict, index: int):
    """Yield the raw bytes of one signal, record by record."""
    size = path.stat().st_size
    records, per_record = record_geometry(header, size)
    before = 2 * sum(s["nsamp"] for s in header["signals"][:index])
    width = 2 * header["signals"][index]["nsamp"]
    with path.open("rb") as handle:
        for record in range(records):
            handle.seek(header["header_bytes"] + record * per_record + before)
            yield handle.read(width)


def parse_tals(raw: bytes):
    """EDF+ TALs: ``+onset[\\x15duration]\\x14text\\x14...\\x14\\x00``."""
    for item in raw.split(b"\x00"):
        if not item.strip(b"\x00"):
            continue
        head, _, rest = item.partition(b"\x14")
        onset, _, duration = head.partition(b"\x15")
        try:
            onset_s = float(onset)
            duration_s = float(duration) if duration else 0.0
        except ValueError:
            continue
        yield onset_s, duration_s, [t for t in rest.split(b"\x14") if t]


def digest_edf(path: Path) -> dict:
    with path.open("rb") as handle:
        header = read_edf_header(handle)
    records, _ = record_geometry(header, path.stat().st_size)
    signals, axis, events = [], [], []
    for index, sig in enumerate(header["signals"]):
        entry = {k: v for k, v in sig.items() if k != "reserved"}
        if sig["label"] == ANNOTATIONS:
            for chunk in signal_chunks(path, header, index):
                tals = list(parse_tals(chunk))
                if tals:
                    axis.append(tals[0][0])
                for onset, duration, texts in tals:
                    for text in texts:
                        events.append([onset, duration, hashlib.sha256(text).hexdigest()])
        else:
            h, samples = hashlib.sha256(), 0
            for chunk in signal_chunks(path, header, index):
                h.update(chunk)
                samples += len(chunk) // 2
            entry["samples"], entry["sha256"] = samples, h.hexdigest()
        signals.append(entry)
    file_hash = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            file_hash.update(block)
    return {
        "file_sha256": file_hash.hexdigest(),
        "file_bytes": path.stat().st_size,
        "start": header["start"],
        "records": records,
        "record_duration": header["record_duration"],
        "patient_recording_sha256": header["patient_recording_sha256"],
        "signals": signals,
        "record_axis": axis,
        "events": sorted(events),
    }


# ------------------------------------------------------------------------ convert


def private_dir(path: Path) -> None:
    path.mkdir(mode=0o700)
    path.chmod(0o700)


def read_manifest(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if (
                row.get("group") not in GROUPS
                or not isinstance(row.get("id"), str)
                or not row["id"].isalnum()
                or not isinstance(row.get("path"), str)
            ):
                raise Failure("invalid_manifest_row")
            rows.append(row)
    if len({r["id"] for r in rows}) != len(rows):
        raise Failure("duplicate_manifest_id")
    return rows


def convert_all(args) -> int:
    import nicolet_e2edf  # noqa: PLC0415 - the checkout on PYTHONPATH under test
    from nicolet_e2edf.nicolet import cli, header  # noqa: PLC0415

    rows = read_manifest(args.manifest)
    if args.groups:
        rows = [r for r in rows if r["group"] in args.groups.split(",")]
    private_dir(args.out)
    identity = {
        "package_file_sha256": hashlib.sha256(Path(header.__file__).read_bytes()).hexdigest(),
        "reads_48_byte_entries": hasattr(header, "_INFO_CHANGE_ENTRY"),
        "version": getattr(nicolet_e2edf, "__version__", None),
        "options": {
            "split_by_segment": args.split_by_segment,
            "json_sidecar": not args.no_sidecar,
        },
    }
    (args.out / "identity.json").write_text(json.dumps(identity), encoding="utf-8")
    outcomes = Counter()

    def timed_out(*_):
        raise TimeoutError

    signal.signal(signal.SIGALRM, timed_out)
    for row in rows:
        target = args.out / row["id"]
        private_dir(target)
        result = {"id": row["id"], "group": row["group"]}
        signal.alarm(args.timeout)
        try:
            cli.convert_file(
                Path(row["path"]),
                target,
                [],
                json_sidecar=not args.no_sidecar,
                split_by_segment=args.split_by_segment,
            )
            edfs = sorted(target.glob("*.edf"))
            if not edfs:
                raise Failure("no_edf_written")
            result.update(status="ok", files={e.name: digest_edf(e) for e in edfs})
        except Exception as exc:  # noqa: BLE001 - reason code only, never the message
            result.update(
                status="failed",
                error_type=exc.args[0] if isinstance(exc, Failure) else type(exc).__name__,
            )
        finally:
            signal.alarm(0)
        outcomes[(row["group"], result["status"], result.get("error_type", ""))] += 1
        out = args.out / f"{row['id']}.digest.json"
        with out.open("x", encoding="utf-8") as handle:
            json.dump(result, handle)
    for (group, status, error), count in sorted(outcomes.items()):
        print(f"convert group={group} status={status} error={error or '-'} n={masked(count)}")
    return 0


# ------------------------------------------------------------------------ compare

CAL = ("transducer", "dimension", "phys_min", "phys_max", "dig_min", "dig_max", "prefilter")


def compare_streams(a, b) -> str:
    """identical | a_prefix_of_b | b_prefix_of_a | diverges, over raw sample bytes."""
    abuf = bbuf = b""
    ia, ib = iter(a), iter(b)
    while True:
        while len(abuf) < CHUNK:
            nxt = next(ia, None)
            if nxt is None:
                break
            abuf += nxt
        while len(bbuf) < CHUNK:
            nxt = next(ib, None)
            if nxt is None:
                break
            bbuf += nxt
        n = min(len(abuf), len(bbuf))
        if abuf[:n] != bbuf[:n]:
            return "diverges"
        abuf, bbuf = abuf[n:], bbuf[n:]
        if not abuf and not bbuf:
            return "identical"
        if n == 0:
            return "a_prefix_of_b" if bbuf else "b_prefix_of_a"


def compare_events(base: list, patched: list) -> dict:
    """Multiset match on (text, duration); pair by order; report onset shifts."""

    def keyed(events):
        out = {}
        for onset, duration, text in events:
            out.setdefault((text, duration), []).append(onset)
        return {k: sorted(v) for k, v in out.items()}

    a, b = keyed(base), keyed(patched)
    result = Counter()
    for key in a.keys() | b.keys():
        left, right = a.get(key, []), b.get(key, [])
        for x, y in zip(left, right, strict=False):
            result["same_onset" if x == y else "shifted"] += 1
        result["only_base"] += max(0, len(left) - len(right))
        result["only_patched"] += max(0, len(right) - len(left))
    return {name: n for name, n in result.items() if n}


def compare_file(base_edf: Path, patched_edf: Path, a: dict, b: dict) -> dict:
    result = {"bytes_identical": a["file_sha256"] == b["file_sha256"]}
    sa = [s for s in a["signals"] if s["label"] != ANNOTATIONS]
    sb = [s for s in b["signals"] if s["label"] != ANNOTATIONS]
    la, lb = [s["label"] for s in sa], [s["label"] for s in sb]
    result["channels"] = [len(la), len(lb)]
    result["labels_same_order"] = la == lb
    result["labels_same_set"] = sorted(la) == sorted(lb)
    ca, cb = {s["label"]: s for s in sa}, {s["label"]: s for s in sb}
    common = [x for x in la if x in cb and la.count(x) == 1 and lb.count(x) == 1]
    result["calibration_same"] = all(all(ca[x][k] == cb[x][k] for k in CAL) for x in common)
    result["rates_same"] = all(
        ca[x]["nsamp"] / a["record_duration"] == cb[x]["nsamp"] / b["record_duration"]
        for x in common
    )
    result["duration_same"] = (
        a["records"] * a["record_duration"] == b["records"] * b["record_duration"]
    )
    result["start_same"] = a["start"] == b["start"]
    result["record_axis_same"] = a["record_axis"] == b["record_axis"]
    waveform = Counter()
    ha, hb = read_header(base_edf), read_header(patched_edf)
    for x in common:
        if ca[x]["sha256"] == cb[x]["sha256"]:
            waveform["identical"] += 1
            continue
        ia = next(i for i, s in enumerate(ha["signals"]) if s["label"] == x)
        ib = next(i for i, s in enumerate(hb["signals"]) if s["label"] == x)
        waveform[
            compare_streams(signal_chunks(base_edf, ha, ia), signal_chunks(patched_edf, hb, ib))
        ] += 1
    waveform["unmatched_base"] = len(la) - len(common)
    waveform["unmatched_patched"] = len(lb) - len(common)
    result["waveform"] = {k: n for k, n in waveform.items() if n}
    result["events"] = compare_events(a["events"], b["events"])
    result["events_same"] = not result["events"].keys() - {"same_onset"}
    return result


def compare_recording(base_dir: Path, patched_dir: Path, base: dict, patched: dict) -> dict:
    result = {"group": base["group"], "base": base["status"], "patched": patched["status"]}
    if base["status"] != "ok" or patched["status"] != "ok":
        result["error"] = [base.get("error_type"), patched.get("error_type")]
        return result
    names_a, names_b = set(base["files"]), set(patched["files"])
    result["files"] = [len(names_a), len(names_b)]
    result["file_set_same"] = names_a == names_b
    parts = [
        compare_file(
            base_dir / base["id"] / name,
            patched_dir / patched["id"] / name,
            base["files"][name],
            patched["files"][name],
        )
        for name in sorted(names_a & names_b)
    ]
    for flag in FLAGS:
        result[flag] = bool(parts) and all(p[flag] for p in parts)
    result["bytes_identical"] = result["bytes_identical"] and result["file_set_same"]
    result["channels"] = [sum(p["channels"][i] for p in parts) for i in (0, 1)]
    for key in ("waveform", "events"):
        total = Counter()
        for part in parts:
            total.update(part[key])
        result[key] = dict(total)
    return result


def read_header(path: Path) -> dict:
    with path.open("rb") as handle:
        return read_edf_header(handle)


def load_tree(root: Path) -> dict:
    return {
        p.name.removesuffix(".digest.json"): json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(root.glob("*.digest.json"))
    }


FLAGS = (
    "bytes_identical", "labels_same_order", "labels_same_set", "calibration_same",
    "rates_same", "duration_same", "start_same", "record_axis_same", "events_same",
)  # fmt: skip


def aggregate(results: dict) -> dict:
    out = {}
    for group in GROUPS:
        rows = [r for r in results.values() if r["group"] == group]
        c = Counter(n=len(rows))
        for r in rows:
            c[f"base_{r['base']}"] += 1
            c[f"patched_{r['patched']}"] += 1
            if "error" in r:
                c["both_failed"] += r["base"] == "failed" and r["patched"] == "failed"
                c["patched_failed_only"] += r["base"] == "ok" and r["patched"] == "failed"
                c["base_failed_only"] += r["base"] == "failed" and r["patched"] == "ok"
                continue
            c["both_ok"] += 1
            for flag in FLAGS:
                c[flag] += bool(r[flag])
            c["file_set_same"] += bool(r["file_set_same"])
            c["changed"] += not r["bytes_identical"]
            for category, n in r["waveform"].items():
                c[f"signals_{category}"] += n
            for category, n in r["events"].items():
                c[f"events_{category}"] += n
        out[group] = dict(c)
    return out


def compare_all(args) -> int:
    base, patched = load_tree(args.base), load_tree(args.patched)
    if base.keys() != patched.keys() or not base:
        raise Failure("trees_do_not_cover_the_same_recordings")
    for key in base:
        if base[key]["group"] != patched[key]["group"]:
            raise Failure("group_mismatch")
    identity = [
        json.loads((root / "identity.json").read_text(encoding="utf-8"))
        for root in (args.base, args.patched)
    ]
    if identity[0]["package_file_sha256"] == identity[1]["package_file_sha256"]:
        raise Failure("both_trees_ran_the_same_converter")
    results = {
        key: compare_recording(args.base, args.patched, base[key], patched[key])
        for key in sorted(base)
    }
    summary = aggregate(results)
    if args.report:
        with args.report.open("x", encoding="utf-8") as handle:
            json.dump({"identity": identity, "recordings": results, "summary": summary}, handle)
    print(
        "baseline_reads_48_byte_entries="
        f"{str(identity[0]['reads_48_byte_entries']).lower()} "
        "patched_reads_48_byte_entries="
        f"{str(identity[1]['reads_48_byte_entries']).lower()}"
    )
    for group, counts in summary.items():
        for name, value in sorted(counts.items()):
            print(f"{group}.{name}={masked(value)}")
    controls = summary["control"]
    if not controls["n"]:
        print("controls_unchanged=no_controls")
    else:
        clean = not controls.get("changed") and controls.get("patched_ok") == controls["n"]
        print(f"controls_unchanged={str(bool(clean)).lower()}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    conv = sub.add_parser("convert")
    conv.add_argument("--manifest", type=Path, required=True)
    conv.add_argument("--out", type=Path, required=True)
    conv.add_argument("--timeout", type=int, default=3600, help="seconds per recording")
    conv.add_argument("--groups", help="comma-separated groups to convert (default all)")
    conv.add_argument("--split-by-segment", action="store_true")
    conv.add_argument("--no-sidecar", action="store_true", help="skip the JSON sidecar")
    comp = sub.add_parser("compare")
    comp.add_argument("--base", type=Path, required=True)
    comp.add_argument("--patched", type=Path, required=True)
    comp.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    previous = os.umask(0o077)
    try:
        return convert_all(args) if args.mode == "convert" else compare_all(args)
    except Failure as exc:
        print(f"validation_failed reason={exc.args[0]}")
        return 1
    except Exception as exc:  # noqa: BLE001 - never emit source-bearing exceptions
        print(f"validation_failed error_type={type(exc).__name__}")
        return 1
    finally:
        os.umask(previous)


if __name__ == "__main__":
    sys.exit(main())
