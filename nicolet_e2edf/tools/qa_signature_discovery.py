#!/usr/bin/env python3
"""Byte-signature format discovery for Nicolet/Nervus recordings (replaces discovery by recording date).

Why: a catalogue sampled "by date" as potential legacy turned out to be modern files. The converter never looks at a date to
choose a reader (``header.py::read_nervus_header``, pinned release 8f2869f); it looks at the suffix and a few byte fields. This
tool applies exactly those predicates to a bounded prefix of each file, so a candidate list can be drawn from what the
converter will actually do. It derives NOTHING from vendor documentation: where the repo does not check a byte, this tool does
not either (there is no magic number or GUID test at byte 0: header.py:2183 discards the first five u32).

The converter's route selection, with line references:

  suffix ``.eeg`` (case-insensitive)      -> legacy_eeg.py, no byte check            header.py:2171
  u32 @ 24 != 0                           -> modern reader; the value is the main-index offset, no fallback  header.py:2182-2186
  u32 @ 24 == 0 ("zero header index")     -> modern attempt at FIXED offsets: static table @172, QI index @172_208
                                             (nrEntries u32 @172_208, indexIdx u32 @172_216); guard
                                             ``indexIdx > 0 and nrEntries > 0 and indexIdx < file_size`` (header.py:2196-2201);
                                             any exception in the modern parse is swallowed (header.py:2254-2255) and the file
                                             falls to legacy.py, so a guard pass is only "modern probable"
  legacy tables (legacy.py / legacy_eeg.py): i16 section count @336, location table @24914 (i32, i16 count, then
                                             10-byte entries i16 id / i32 start / i32 length); ids 0 and 1 must exist, the
                                             waveform is the HIGHEST id; the channel block gives i16 rate, traces, channels
                                             (frame width = 2 * traces)

Classes: modern, legacy_e, eeg_long, eeg_stub, unknown, unreadable. ``stub`` is this tool's convention (declared duration under
STUB_SECONDS, the same threshold as qa_legacy_raw.py), not a converter concept. unknown and unreadable are UNASSESSABLE and make
the exit code 3.

Prefix: the QI index ends at byte 172_232, so the default prefix is 192 KiB; a shorter prefix that cannot evaluate the guard gives
``unknown`` with the flag ``prefix_too_short_for_qi_index`` (never a guess).

Reads a bounded prefix and the size only, no recursion, no writes next to the originals. stdout carries masked counts (1-4 shown
as ``<5``): no path, id, or exception text. Per-file results go to a new 0600 JSONL in a new 0700 directory.

    python qa_signature_discovery.py --paths-jsonl FILE --out-dir NEWDIR [--prefix-bytes 196608]
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import stat
import struct
import sys
from collections import Counter
from pathlib import Path

STUB_SECONDS = 60                     # tool convention, shared with qa_legacy_raw.py
SEC_TABLE, LOC_TABLE, LOC_ENTRY = 336, 24914, 10
QI_INDEX, QI_FIXED = 172_208, 24      # nrEntries @172_208, indexIdx @172_216; fixed part is 24 bytes (header.py:224-233)
STATIC_TABLE, STATIC_ENTRY = 172, 84  # count u32 @172, entries of 80 + 4 bytes from 176 (header.py:213-221)
DEFAULT_PREFIX = 192 * 1024
CLASSES = ("modern", "legacy_e", "eeg_long", "eeg_stub", "unknown", "unreadable")
UNASSESSABLE = ("unknown", "unreadable")


def masked(n: int):
    return "<5" if 0 < n < 5 else n


class _Short(Exception):
    """The bytes needed lie beyond the prefix we hold."""


def _u(data: bytes, fmt: str, off: int):
    size = struct.calcsize(fmt)
    if off < 0 or off + size > len(data):
        raise _Short()
    return struct.unpack_from(fmt, data, off)[0]


def _legacy_tables(data: bytes, size: int, read_at=None):
    """`(info, None)` or `(None, reason)`: do the legacy tables parse the way legacy.py / legacy_eeg.py read them."""
    if size < LOC_TABLE + 6:
        return None, "file_shorter_than_location_table"
    count = _u(data, "<h", LOC_TABLE + 4)
    if count <= 0:
        return None, "no_locations"
    if LOC_TABLE + 6 + count * LOC_ENTRY > size:
        return None, "location_table_beyond_eof"
    locs = []
    for i in range(count):
        off = LOC_TABLE + 6 + i * LOC_ENTRY
        if off + LOC_ENTRY > len(data):
            raise _Short()
        locs.append(dict(zip(("id", "start", "length"), struct.unpack_from("<hii", data, off))))
    by_id = {loc["id"]: loc for loc in locs}                 # converter semantics: the last duplicate wins
    for needed, reason in ((0, "no_start_time_location"), (1, "no_channel_location")):
        if needed not in by_id:
            return None, reason
    loc1 = by_id[1]
    if loc1["start"] < 0 or loc1["start"] + 6 > size:
        return None, "channel_location_beyond_eof"
    try:
        fs, ntr, nch = (_u(data, "<h", loc1["start"] + 2 * i) for i in range(3))
    except _Short:
        block = read_at(loc1["start"], 6) if read_at is not None else b""
        if len(block) != 6:
            return {"locs": locs, "channel_block_in_prefix": False}, None
        fs, ntr, nch = struct.unpack("<hhh", block)
    if fs <= 0 or ntr <= 0:
        return None, "invalid_rate_or_trace_count"
    if loc1["start"] + 6 + ntr * 48 > size:
        return None, "channel_table_beyond_eof"
    data_loc = max(locs, key=lambda loc: loc["id"])
    if data_loc["length"] // (2 * ntr) <= 0:
        return None, "no_waveform_frames"
    return {"locs": locs, "channel_block_in_prefix": True, "fs": fs, "ntr": ntr, "nch": nch, "data": data_loc}, None


def _legacy_flags(info: dict, size: int) -> set:
    flags, locs = set(), info["locs"]
    ids = [loc["id"] for loc in locs]
    if len(set(ids)) != len(ids):
        flags.add("duplicate_location_ids")
    data = max(locs, key=lambda loc: loc["id"])
    if max(loc["length"] for loc in locs) > data["length"]:
        flags.add("waveform_location_not_largest")
    if data["start"] >= size:
        flags.add("waveform_start_beyond_eof")
    elif data["start"] + data["length"] > size:
        flags.add("waveform_stream_truncated")
    if "ntr" in info:
        fb = 2 * info["ntr"]
        if info["nch"] != info["ntr"]:
            flags.add("trace_count_differs_channel_count")
        if data["length"] % fb:
            flags.add("remainder_bytes")
        furthest = max([data["start"] + data["length"]] + [l["start"] + l["length"] for l in locs if l["length"] > 0])
        if size - furthest > fb:
            flags.add("undeclared_trailing_bytes")
    return flags


def _modern_attempt(data: bytes, size: int):
    """`(guard_passes, flags)` for the zero-index fixed-offset attempt; raises _Short if the prefix cannot tell."""
    flags: set = set()
    if size < QI_INDEX + QI_FIXED:
        return False, {"qi_index_beyond_eof"}
    count = _u(data, "<I", STATIC_TABLE)
    nr_entries, _misc1, index_idx = (_u(data, "<I", QI_INDEX + 4 * i) for i in range(3))
    if STATIC_TABLE + 4 + count * STATIC_ENTRY > size or QI_INDEX + QI_FIXED + 8 * count > size:
        return False, {"static_table_beyond_eof"}
    if not index_idx > 0:
        flags.add("qi_index_idx_zero")
    if not nr_entries > 0:
        flags.add("qi_nr_entries_zero")
    if index_idx >= size:
        flags.add("qi_index_idx_beyond_eof")
    return not flags, flags


def classify_prefix(data: bytes, size: int, suffix: str, *, read_at=None) -> dict:
    """Classify one file from a prefix ``data`` (the first ``len(data)`` bytes), its total ``size`` and its ``suffix``.

    Returns ``{"class": one of CLASSES, "flags": sorted list, "prefix_bytes": int}``. Pure: no I/O."""
    suffix = (suffix or "").lower()
    flags: set = set()
    if suffix not in (".e", ".eeg"):
        flags.add("suffix_outside_discovery")        # the converter only tests for .eeg; everything else takes the .e path
    result = {"prefix_bytes": len(data), "size": size}

    def done(cls: str, extra=()):
        flags.update(extra)
        return {"class": cls, "flags": sorted(flags), **result}

    try:
        if suffix == ".eeg":
            u24 = _u(data, "<I", 24) if size >= 28 else 0
            if u24:
                flags.add("nonzero_u32_at_24_under_eeg_suffix")
            return _legacy_class(data, size, flags, done, eeg=True, read_at=read_at)
        if size < 28:
            return done("unknown", {"shorter_than_28_bytes"})
        index24 = _u(data, "<I", 24)
        if index24:
            flags.add("nonzero_header_index")
            if index24 > size - 8:
                flags.add("header_index_beyond_eof")
            try:
                if _legacy_tables(data, size)[0] is not None:
                    flags.add("legacy_tables_present_under_nonzero_index")
            except _Short:
                pass
            return done("modern")
        flags.add("zero_header_index")
        try:
            passes, why = _modern_attempt(data, size)
        except _Short:
            return done("unknown", {"prefix_too_short_for_qi_index"})
        flags.update(why)
        if passes:
            flags.add("qi_guard_pass")                # modern probable: a later reader exception still falls to legacy
            return done("modern")
        flags.add("qi_guard_fail")
        return _legacy_class(data, size, flags, done, eeg=False, read_at=read_at)
    except _Short:
        return done("unknown", {"prefix_too_short"})


def _legacy_class(data, size, flags, done, *, eeg: bool, read_at):
    try:
        info, why = _legacy_tables(data, size, read_at)
    except _Short:
        return done("unknown", {"prefix_too_short_for_location_table"})
    if info is None:
        return done("unknown", {"legacy_tables_absent:" + why})
    flags.update(_legacy_flags(info, size))
    if not info["channel_block_in_prefix"]:
        return done("unknown", {"prefix_too_short_for_channel_block"})
    duration = info["data"]["length"] // (2 * info["ntr"]) / info["fs"]
    stub = duration < STUB_SECONDS
    flags.add("stub" if stub else "long")
    if eeg:
        return done("eeg_stub" if stub else "eeg_long")
    return done("legacy_e")


def classify_file(path: Path, prefix_bytes: int) -> dict:
    """Open one file (no recursion, regular files only), read the size and a bounded prefix, classify. Never raises."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return {"class": "unreadable", "flags": ["not_a_regular_file"]}
            data = os.pread(fd, prefix_bytes, 0)
            return classify_prefix(data, st.st_size, path.suffix,
                                   read_at=lambda offset, length: os.pread(fd, length, offset))
        finally:
            os.close(fd)
    except OSError as exc:
        return {"class": "unreadable", "flags": ["os_error_" + errno.errorcode.get(exc.errno or 0, "unspecified")]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--paths-jsonl", required=True, type=Path, help='JSON lines with a "path" key and an optional "id"')
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--prefix-bytes", type=int, default=DEFAULT_PREFIX)
    a = ap.parse_args(argv)
    if a.prefix_bytes <= 0:
        print("signature_discovery_refused reason=non_positive_prefix")
        return 1
    if a.out_dir.exists():
        print("signature_discovery_refused reason=output_dir_exists")
        return 1
    os.umask(0o077)
    a.out_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    agg: Counter = Counter()
    with (a.out_dir / "signatures.jsonl").open("x", encoding="utf-8") as out:
        for index, line in enumerate(x for x in a.paths_jsonl.read_text().splitlines() if x.strip()):
            try:
                row = json.loads(line)
                path = Path(row["path"])
            except (ValueError, KeyError, TypeError):
                row, path = {}, None
            res = classify_file(path, a.prefix_bytes) if path is not None else {"class": "unreadable", "flags": ["bad_row"]}
            ident = row.get("id") if isinstance(row, dict) and row.get("id") is not None else f"row{index}"
            out.write(json.dumps({"id": ident, **res}) + "\n")
            agg["inputs"] += 1
            agg["class." + res["class"]] += 1
            for flag in res["flags"]:
                agg[f"flag.{res['class']}.{flag}"] += 1
    unassessable = sum(agg["class." + c] for c in UNASSESSABLE)
    print(f"inputs={agg['inputs']} prefix_bytes={a.prefix_bytes} (signature classes from the converter's own predicates; "
          "counts are of this sample, not prevalence)")
    for key in sorted(agg):
        if key != "inputs":
            print(f"{key}\t{masked(agg[key])}")
    if unassessable:
        print(f"UNASSESSABLE\t{masked(unassessable)}")
    print("restricted per-file results written to signatures.jsonl in --out-dir")
    return 3 if unassessable else 0


if __name__ == "__main__":
    sys.exit(main())
