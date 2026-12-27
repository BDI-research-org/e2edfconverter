"""Independent raw-binary EDF / EDF+ decoder for QA.

Depends only on the standard library and numpy.  It never imports the
converter's edf_writer, mne, or pyedflib.  Physical values are decoded from
the SERIALIZED header text (what a reader would see), not from the values the
writer held in memory.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_FIXED = [
    ("version", 8), ("patient", 80), ("recording", 80), ("startdate", 8),
    ("starttime", 8), ("header_bytes", 8), ("reserved", 44),
    ("n_records", 8), ("record_duration", 8), ("n_signals", 4),
]
_SIG = [
    ("label", 16), ("transducer", 80), ("dimension", 8), ("physmin", 8),
    ("physmax", 8), ("digmin", 8), ("digmax", 8), ("prefilter", 80),
    ("spr", 8), ("sig_reserved", 32),
]
_NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


@dataclass
class Signal:
    label: str
    physmin_text: str
    physmax_text: str
    physmin: float
    physmax: float
    digmin: int
    digmax: int
    spr: int
    dimension: str = ""
    digital: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int16))
    physical: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def is_annotation(self) -> bool:
        return self.label == "EDF Annotations"


@dataclass
class EdfDoc:
    header: dict
    signals: list[Signal]
    annotations: list[tuple[float, float | None, list[str]]]  # (onset, dur, texts)
    problems: list[str]  # format violations found while parsing
    record_bytes: int
    n_records_actual: int
    timekeeper_ok: bool  # every record starts with a '+t\x14\x14\x00' TAL
    edfplus_kind: str  # 'EDF+C', 'EDF+D' or ''

    def data_signals(self) -> list[Signal]:
        return [s for s in self.signals if not s.is_annotation]


def _ascii(raw: bytes, what: str, problems: list[str]) -> str:
    if any(b < 32 or b > 126 for b in raw):
        problems.append(f"{what}: non printable-ASCII byte")
    return raw.decode("ascii", "replace")


def _parse_tals(buf: bytes):
    """Parse one annotation record into [(onset, duration|None, [texts])]."""
    out = []
    for tal in buf.split(b"\x00"):
        if not tal:
            continue
        parts = tal.split(b"\x14")
        head = parts[0]
        dur = None
        if b"\x15" in head:
            head, d = head.split(b"\x15", 1)
            dur = float(d.decode("ascii"))
        onset = float(head.decode("ascii"))
        texts = [p.decode("utf-8", "replace") for p in parts[1:] if p != b""]
        out.append((onset, dur, texts, len(parts) >= 3))
    return out


def decode(path) -> EdfDoc:
    raw = Path(path).read_bytes()
    problems: list[str] = []
    hdr: dict = {}
    pos = 0
    for name, width in _FIXED:
        hdr[name] = _ascii(raw[pos:pos + width], name, problems)
        pos += width
    ns = int(hdr["n_signals"].strip())
    hb = int(hdr["header_bytes"].strip())
    if hb != 256 + 256 * ns:
        problems.append(f"header_bytes {hb} != 256+256*ns {256 + 256 * ns}")
    cols: dict[str, list[str]] = {}
    for name, width in _SIG:
        cols[name] = []
        for _ in range(ns):
            cols[name].append(_ascii(raw[pos:pos + width], name, problems))
            pos += width
    if pos != 256 + 256 * ns:
        problems.append("signal header length mismatch")
    sigs: list[Signal] = []
    for i in range(ns):
        for k in ("physmin", "physmax", "digmin", "digmax", "spr"):
            if not _NUM.match(cols[k][i].strip()):
                problems.append(f"signal {i} {k} not numeric: {cols[k][i]!r}")
        sigs.append(Signal(
            label=cols["label"][i].strip(),
            physmin_text=cols["physmin"][i], physmax_text=cols["physmax"][i],
            physmin=float(cols["physmin"][i]), physmax=float(cols["physmax"][i]),
            digmin=int(cols["digmin"][i]), digmax=int(cols["digmax"][i]),
            spr=int(cols["spr"][i]), dimension=cols["dimension"][i].strip(),
        ))
    n_rec_hdr = int(hdr["n_records"].strip())
    rec_samples = sum(s.spr for s in sigs)
    record_bytes = rec_samples * 2
    body = raw[hb:]
    n_actual = len(body) // record_bytes if record_bytes else 0
    if len(body) % record_bytes if record_bytes else False:
        problems.append("body is not a whole number of records")
    if n_rec_hdr != -1 and n_rec_hdr != n_actual:
        problems.append(f"n_records header {n_rec_hdr} != actual {n_actual}")
    arr = np.frombuffer(body[: n_actual * record_bytes], dtype="<i2")
    arr = arr.reshape(n_actual, rec_samples) if n_actual else arr.reshape(0, rec_samples)
    off = 0
    ann_blobs: list[bytes] = []
    for s in sigs:
        chunk = arr[:, off:off + s.spr]
        off += s.spr
        if s.is_annotation:
            for r in range(n_actual):
                ann_blobs.append(chunk[r].astype("<i2").tobytes())
            continue
        s.digital = chunk.reshape(-1).astype(np.int16)
        den = s.digmax - s.digmin
        s.physical = (s.digital.astype(np.float64) - s.digmin) * (s.physmax - s.physmin) / den + s.physmin
    annotations = []
    tk_ok = bool(ann_blobs)
    for blob in ann_blobs:
        try:
            tals = _parse_tals(blob)
        except Exception as exc:  # malformed TAL
            problems.append(f"TAL parse error: {exc}")
            tk_ok = False
            continue
        if not tals or tals[0][3] is False or tals[0][2] != [] or not blob.startswith(b"+") and not blob.startswith(b"-"):
            tk_ok = False
        for onset, dur, texts, _ in tals:
            annotations.append((onset, dur, texts))
    kind = ""
    res = hdr["reserved"].strip()
    if res.startswith("EDF+C"):
        kind = "EDF+C"
    elif res.startswith("EDF+D"):
        kind = "EDF+D"
    hdr["n_records_int"] = n_rec_hdr
    return EdfDoc(hdr, sigs, annotations, problems, record_bytes, n_actual, tk_ok, kind)
