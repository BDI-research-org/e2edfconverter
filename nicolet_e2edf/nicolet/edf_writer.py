from __future__ import annotations

import hashlib
import logging
import os
import re
import unicodedata
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path

import numpy as np

from .header import canonical_event_text
from .types import EventItem


# EDF+ specification month abbreviations (must be uppercase, exactly 3 chars)
_MONTH_ABBR = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", 
               "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]

logger = logging.getLogger(__name__)

_TRANSLITERATION = str.maketrans({
    "Æ": "AE", "æ": "ae", "Ø": "OE", "ø": "oe", "Å": "AA", "å": "aa", "ß": "ss", "Đ": "D", "đ": "d",
    "Ł": "L", "ł": "l",
})

_TAL_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
# Annotation bytes one record may need before later records take the overflow.
_MAX_TAL_BYTES = 2048

_SFREQ_INT_TOL = 1e-6
_MAX_RECORD_SECONDS = 60


def _require_integer_sampling_rate(sfreq: float) -> int:
    """Validate that EDF output sampling rate is an integer Hz value."""
    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError("Sampling frequency must be a positive finite number")
    rounded = int(round(float(sfreq)))
    if rounded <= 0 or not np.isclose(float(sfreq), float(rounded), rtol=0.0, atol=_SFREQ_INT_TOL):
        raise ValueError(
            f"EDF output requires an integer sampling rate in Hz, got {sfreq}. "
            "Use resampling to an integer Hz rate before writing."
        )
    return rounded


def _record_layout(sfreqs: Sequence[float]) -> tuple[int, list[int]]:
    """Return the shortest whole-second record holding whole samples of every channel.

    Integer rates give 1 s records. A 2.5 Hz channel beside a 256 Hz one gives 2 s
    records with 5 and 512 samples, so neither time axis is rounded.
    """
    for seconds in range(1, _MAX_RECORD_SECONDS + 1):
        counts = [int(round(f * seconds)) for f in sfreqs]
        if all(n > 0 and abs(f * seconds - n) <= _SFREQ_INT_TOL * seconds
               for f, n in zip(sfreqs, counts)):
            return seconds, counts
    raise ValueError(
        "EDF output requires an integer sampling rate in Hz or a rate with whole samples in "
        f"a record of at most {_MAX_RECORD_SECONDS} s, got {sorted(set(sfreqs))}"
    )


def _sanitize_subfield(text: str) -> str:
    """Sanitize a subfield for EDF+ structured fields.
    
    EDF+ uses spaces as delimiters in patient/recording fields.
    Subfields containing spaces must use underscores instead.
    Only printable ASCII 32-126 allowed, but spaces become underscores.
    """
    # Replace spaces with underscores per EDF+ spec
    text = text.replace(" ", "_").translate(_TRANSLITERATION)
    # Other accented letters keep their base letter; what has none becomes "_", never nothing,
    # so that two different names do not become one.
    text = "".join(
        ch if ch.isascii() else "_"
        for ch in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(ch)
    )
    cleaned = "".join(ch for ch in text if 32 <= ord(ch) <= 126)
    return cleaned or "X"


def _format_edfplus_patient(patient_meta: dict[str, str]) -> str:
    """Format patient identification per EDF+ spec.
    
    EDF+ requires: <patient_code> <sex> <birthdate> <patient_name>
    - Spaces are used as delimiters between subfields
    - Subfields use underscores for internal spaces
    - Unknown fields should use 'X'
    - Sex: M, F, or X (unknown)
    - Birthdate: DD-MMM-YYYY (e.g., 02-MAY-1951) or X
    """
    # Patient code (ID)
    patient_code = _sanitize_subfield(patient_meta.get("PatientID", "X"))
    
    # Sex: M, F, or X
    sex_raw = patient_meta.get("PatientSex", "X").upper().strip()
    if sex_raw in ("M", "MALE"):
        sex = "M"
    elif sex_raw in ("F", "FEMALE"):
        sex = "F"
    else:
        sex = "X"
    
    # Birthdate: DD-MMM-YYYY or X
    birthdate = "X"
    birthdate_raw = patient_meta.get("PatientBirthDate", "")
    if birthdate_raw:
        # Try to parse common date formats
        for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%m/%d/%Y", "%Y%m%d"):
            try:
                dt = datetime.strptime(birthdate_raw, fmt)
                birthdate = f"{dt.day:02d}-{_MONTH_ABBR[dt.month - 1]}-{dt.year:04d}"
                break
            except ValueError:
                continue
    
    # Patient name (use underscores for spaces)
    patient_name = _sanitize_subfield(patient_meta.get("PatientName", "X"))
    
    # Shorten the free-text subfields, never the structure, to fit the 80-byte field
    room = 80 - len(f" {sex} {birthdate} ")
    if len(patient_code) + len(patient_name) > room:
        logger.warning("Patient code and name shortened to fit the EDF header field")
        patient_code = patient_code[: max(room - min(len(patient_name), 20), 1)]
        patient_name = patient_name[: room - len(patient_code)]

    # Combine with single spaces as delimiters
    return f"{patient_code} {sex} {birthdate} {patient_name}"


def _format_edfplus_recording(recording_start: datetime, patient_meta: dict[str, str]) -> str:
    """Format recording identification per EDF+ spec.
    
    EDF+ requires: Startdate <DD-MMM-YYYY> <admin_code> <technician> <equipment>
    - Must start with literal "Startdate " followed by the date
    - Date format: DD-MMM-YYYY (e.g., 02-MAR-2002)
    - Unknown subfields use 'X'
    """
    # Format date as DD-MMM-YYYY
    date_str = f"{recording_start.day:02d}-{_MONTH_ABBR[recording_start.month - 1]}-{recording_start.year:04d}"
    
    # Admin code (use study description or X)
    admin_code = _sanitize_subfield(
        patient_meta.get("StudyDescription") or 
        patient_meta.get("SeriesDescription") or 
        "X"
    )
    
    # Technician (unknown)
    technician = "X"
    
    # Equipment identifier
    equipment = "nicolet-e2edf"
    
    admin_code = admin_code[: 80 - len(f"Startdate {date_str}  {technician} {equipment}")]
    return f"Startdate {date_str} {admin_code} {technician} {equipment}"


def _pad(text: str, length: int) -> bytes:
    data = text.encode("ascii", "ignore")[:length]
    return data.ljust(length, b" ")


def _format_float(value: float, length: int, decimals: int = 3) -> bytes:
    """Format a float for EDF header fields.
    
    EDF spec requires ASCII representation within fixed width.
    We prefer simpler integer representation when the value is a whole number.
    """
    # If the value is effectively an integer, write it as such
    if value == int(value):
        text = str(int(value))
        if len(text) <= length:
            return _pad(text, length)
    
    # Otherwise, try with decreasing precision
    text = f"{value:.{decimals}f}"
    if len(text) > length:
        text = f"{value:.1f}"
    if len(text) > length:
        text = f"{int(value)}"
    return _pad(text, length)


def _physical_bound(value: float, *, lower: bool) -> bytes:
    """Choose the closest outward EDF bound that fits in eight ASCII bytes."""
    if not np.isfinite(value):
        raise ValueError("Physical bound cannot be represented in EDF")
    exact = Decimal.from_float(float(value))
    rounding = ROUND_FLOOR if lower else ROUND_CEILING
    fields = []
    for digits in range(8, 0, -1):
        rounded = exact.quantize(Decimal(f"1e{exact.adjusted() - digits + 1}"), rounding=rounding)
        compact = rounded.normalize()
        fields.extend((field for field in (format(compact, "f"), str(compact))
                       if len(field) <= 8 and np.isfinite(float(field))))
    if not fields:
        raise ValueError("Physical bound cannot be represented in EDF")
    return _pad(min(fields, key=lambda field: abs(Decimal(field) - exact)), 8)


def _channel_label(name: str, index: int) -> str:
    cleaned = name.split("\x00", 1)[0].strip()
    cleaned = "".join(ch for ch in cleaned if 32 <= ord(ch) <= 126)
    if not cleaned:
        cleaned = f"Ch{index}"
    return cleaned[:16]


def edf_labels(names: Sequence[str]) -> list[str]:
    """Labels exactly as stored (printable ASCII, 16 characters), made unique after shortening."""
    labels: list[str] = []
    wanted = [_channel_label(name, idx + 1) for idx, name in enumerate(names)]
    for idx, label in enumerate(wanted):
        candidate, suffix = label, 2
        while candidate in labels or (candidate != label and candidate in wanted):
            tail = f"_{suffix}"
            candidate = label[: 16 - len(tail)] + tail
            suffix += 1
        labels.append(candidate)
    return labels


def _format_time_keeper_tal(record_start_time: float) -> bytes:
    """Format the time-keeping TAL for a data record.
    
    EDF+ requires each data record to start with a time-keeping TAL.
    Format: +<onset>\x14\x14\x00 (onset with empty annotation)
    """
    # Format onset with sign (+ or -) as required by EDF+
    # Use minimal precision to save space
    if record_start_time == int(record_start_time):
        onset = f"+{int(record_start_time)}"
    else:
        onset = f"+{record_start_time:.6f}".rstrip('0').rstrip('.')
    return f"{onset}\x14\x14\x00".encode("ascii")


def _format_event_tal(event: EventItem, recording_start: datetime) -> bytes:
    """Format a single event as a TAL."""
    onset_seconds = (event.date - recording_start).total_seconds()
    # Format onset with sign (+ or -) as required by EDF+
    onset = f"{onset_seconds:+.6f}"
    
    # Duration is optional, format: \x15<duration>
    duration = ""
    if event.duration is not None and np.isfinite(event.duration) and event.duration > 0:
        duration = f"\x15{event.duration:.6f}"
    
    event_id, label, annotation = canonical_event_text(event)
    description_parts = []
    if label:
        description_parts.append(label)
    if annotation:
        description_parts.append(annotation)
    elif event_id and not description_parts:
        description_parts.append(event_id)
    text = ": ".join(part for part in description_parts if part) or "Event"
    # NUL, 0x14 and 0x15 delimit TALs. EDF+ allows only tab, LF and CR below 0x20.
    text = _TAL_CONTROL.sub(" ", text)
    
    # TAL format: <onset><duration>\x14<annotation>\x14\x00
    return f"{onset}{duration}\x14{text}\x14\x00".encode("utf-8", "ignore")


def _build_annotation_signal(tal_bytes: bytes, annotation_samples: int) -> np.ndarray:
    """Build the annotation signal array from TAL bytes.
    
    The TAL bytes are stored directly as raw bytes within int16 samples.
    Each int16 sample holds 2 bytes of TAL data (or zero-padding).
    """
    # Pad to even length for int16 alignment
    if len(tal_bytes) % 2 != 0:
        tal_bytes = tal_bytes + b'\x00'
    
    # Create signal array with specified size (may be larger than needed for padding)
    signal = np.zeros(annotation_samples, dtype=np.int16)
    
    # Copy TAL bytes into signal
    n_samples_needed = len(tal_bytes) // 2
    if n_samples_needed > 0:
        signal[:n_samples_needed] = np.frombuffer(tal_bytes, dtype='<i2')
    
    return signal


def _distribute_events_to_records(
    events: Sequence[EventItem] | None,
    recording_start: datetime,
    n_records: int,
    record_duration: float,
) -> list[list[EventItem]]:
    """Distribute events to their appropriate data records based on onset time.
    
    Returns a list of event lists, one per data record.
    """
    events_per_record: list[list[EventItem]] = [[] for _ in range(n_records)]
    
    if not events:
        return events_per_record
    
    for event in events:
        if event.date is None:
            continue
        onset_seconds = (event.date - recording_start).total_seconds()
        # Determine which record this event belongs to
        record_idx = int(onset_seconds / record_duration)
        # Clamp to valid range (events at or after end go to last record)
        record_idx = max(0, min(record_idx, n_records - 1))
        events_per_record[record_idx].append(event)
    
    return events_per_record


def _pack_annotations(
    events: Sequence[EventItem] | None,
    recording_start: datetime,
    n_records: int,
    record_duration: float,
) -> list[bytes]:
    """Return each record's TAL bytes, time-keeper first.

    Every record reserves the size of the fullest one. Events stay in the record that
    spans their onset while it holds at most ``_MAX_TAL_BYTES``; the excess moves to
    records with room. A TAL carries its own onset, so its record does not change its time.
    """
    records = [
        [_format_time_keeper_tal(i * record_duration)] for i in range(n_records)
    ]
    used = [len(record[0]) for record in records]
    tals = [
        [_format_event_tal(event, recording_start) for event in group]
        for group in _distribute_events_to_records(events, recording_start, n_records, record_duration)
    ]
    sizes = [used[i] + sum(map(len, group)) for i, group in enumerate(tals)]
    limit = _MAX_TAL_BYTES
    if max(sizes) > limit:
        longest = max(used) + max(len(tal) for group in tals for tal in group)
        mean = -(-sum(sizes) // n_records)
        limit = max(limit, longest, mean + longest)
    overflow: list[bytes] = []
    for i, group in enumerate(tals):
        for tal in group:
            if used[i] + len(tal) <= limit:
                records[i].append(tal)
                used[i] += len(tal)
            else:
                overflow.append(tal)
    i = 0
    for tal in overflow:
        while used[i] + len(tal) > limit:
            i = i + 1  # the mean + longest limit guarantees room before the end
        records[i].append(tal)
        used[i] += len(tal)
    return [b"".join(record) for record in records]


def partial_name(path: Path) -> Path:
    """A temporary sibling. Its length does not depend on the target's, which may be at the limit."""
    digest = hashlib.sha256(path.name.encode()).hexdigest()[:12]
    return path.with_name(f".{digest}.{os.getpid()}.partial")


@contextmanager
def _replace_when_complete(path: Path):
    """Write beside the target and rename at the end, so an interruption leaves no partial EDF."""
    partial = partial_name(path)
    try:
        with partial.open("wb") as handle:
            yield handle
        os.replace(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def write_edf(
    output_path: str | Path,
    data_uV: np.ndarray | Sequence[np.ndarray],
    sfreq: float | Sequence[float],
    ch_names: Sequence[str],
    patient_meta: dict[str, str] | None = None,
    recording_start: datetime | None = None,
    annotations: Sequence[EventItem] | None = None,
    prefilter: Sequence[str] | None = None,
) -> Path:
    """Write an EDF+ compatible file from microvolt data.

    Supports both uniform and mixed sampling rates:
    - Uniform: pass a 2D array [samples, channels] and a single float sfreq.
    - Mixed:   pass a list of 1D arrays (one per channel) and a list of floats
               (one sampling rate per channel). Each signal is stored at its
               native rate; no upsampling is performed.

    Outputs files compliant with the EDF+ specification:
    https://www.edfplus.info/specs/edfplus.html

    Key EDF+ compliance features:
    - Uses 1-second data records (longer only when a fractional rate needs it)
    - Reserved field starts with 'EDF+C' (continuous recording)
    - Patient identification uses structured format: code sex birthdate name
    - Recording identification starts with 'Startdate DD-MMM-YYYY'
    - EDF Annotations signal for events with time-keeping TAL per record
    """
    if len(ch_names) + (annotations is not None) > 9999:
        raise ValueError("EDF stores at most 9999 signals")
    # --- Normalise inputs to per-channel representation ---
    if isinstance(sfreq, (int, float)):
        # Scalar sfreq: data_uV must be 2D [samples, channels]
        if not isinstance(data_uV, np.ndarray) or data_uV.ndim != 2:
            raise ValueError("EDF writer expects data shaped as [samples, channels]")
        n_samples, n_channels = data_uV.shape
        ch_arrays: list[np.ndarray] = [data_uV[:, i] for i in range(n_channels)]
        ch_sfreqs: list[float] = [float(_require_integer_sampling_rate(sfreq))] * n_channels
    else:
        # Per-channel sfreqs
        ch_sfreqs = [float(f) for f in sfreq]
        n_channels = len(ch_sfreqs)
        if isinstance(data_uV, np.ndarray) and data_uV.ndim == 2:
            ch_arrays = [data_uV[:, i] for i in range(n_channels)]
        else:
            ch_arrays = [np.asarray(d).ravel() for d in data_uV]
            ch_arrays = [d if d.dtype == np.float64 else d.astype(np.float32, copy=False) for d in ch_arrays]

    if n_channels != len(ch_names):
        raise ValueError("Channel-name list must match waveform column count")
    if n_channels == 0:
        raise ValueError("No channels to write")
    if not all(np.isfinite(f) and f > 0 for f in ch_sfreqs):
        raise ValueError("Sampling frequency must be a positive finite number for all channels")
    record_duration, samples_per_record = _record_layout(ch_sfreqs)

    patient_meta = patient_meta or {}
    start = recording_start or datetime.now(timezone.utc).replace(tzinfo=None)

    # EDF+ compliant patient identification field
    # Format: <code> <sex> <birthdate> <name> with underscores for spaces in subfields
    patient_field = _format_edfplus_patient(patient_meta)

    # EDF+ compliant recording identification field
    # Format: Startdate DD-MMM-YYYY <admin_code> <technician> <equipment>
    recording_field = _format_edfplus_recording(start, patient_meta)

    # Total recording duration driven by the longest channel.
    total_duration = max(
        (len(ch_arrays[i]) / ch_sfreqs[i] if ch_sfreqs[i] > 0 else 0.0)
        for i in range(n_channels)
    )
    if total_duration <= 0:
        raise ValueError("Sampling frequency and data must be non-zero")
    n_records = int(np.ceil(total_duration / record_duration))
    
    # Include annotations signal if annotations are provided
    include_annotations = annotations is not None
    
    # Calculate annotation signal size (must be same for all records)
    annotation_samples = 0
    if include_annotations:
        record_tals = _pack_annotations(annotations, start, n_records, record_duration)
        annotation_samples = (max(map(len, record_tals)) + 1) // 2
        # Ensure minimum size for time-keeper TAL
        annotation_samples = max(annotation_samples, 8)

    total_channels = n_channels + (1 if include_annotations else 0)
    header_bytes = 256 + total_channels * 256
    
    # Date format: DD.MM.YY per EDF spec
    # Note: 2-digit year uses 1985 clipping (85-99 = 1985-1999, 00-84 = 2000-2084)
    start_date = start.strftime("%d.%m.%y")
    start_time = start.strftime("%H.%M.%S")

    # Build the 256-byte fixed header
    header = bytearray()
    
    # Version: 8 bytes, must be "0" followed by spaces
    header.extend(_pad("0", 8))
    
    # Patient identification: 80 bytes, EDF+ structured format
    header.extend(_pad(patient_field, 80))
    
    # Recording identification: 80 bytes, EDF+ structured format
    header.extend(_pad(recording_field, 80))
    
    # Start date: 8 bytes, DD.MM.YY
    header.extend(_pad(start_date, 8))
    
    # Start time: 8 bytes, HH.MM.SS
    header.extend(_pad(start_time, 8))
    
    # Number of bytes in header: 8 bytes
    header.extend(_pad(str(header_bytes), 8))
    
    # Reserved: 44 bytes
    # EDF+ REQUIRES this field to start with "EDF+C" (continuous) or "EDF+D" (discontinuous)
    # Only mark as EDF+ if we're including the EDF Annotations signal
    # Without annotations, we write plain EDF (empty reserved field)
    if include_annotations:
        header.extend(_pad("EDF+C", 44))
    else:
        header.extend(_pad("", 44))
    
    # Number of data records: 8 bytes
    header.extend(_pad(str(n_records), 8))
    
    # Duration of data record in seconds: 8 bytes
    header.extend(_format_float(record_duration, 8, decimals=5))
    
    # Number of signals: 4 bytes
    header.extend(_pad(str(total_channels), 4))

    # Build signal labels
    labels = edf_labels(ch_names)
    
    # Encode against the exact bounds the EDF reader will parse.
    limits = []
    for i, data in enumerate(ch_arrays):
        finite = np.isfinite(data)
        if not finite.all():
            # EDF has no missing-sample code. Keep absent samples out of the bounds and
            # store the representable value closest to zero.
            logger.warning("Channel %d has %d non-finite samples", i + 1, int(data.size - finite.sum()))
            valid = data[finite]
            fill = np.clip(0.0, valid.min(), valid.max()) if valid.size else 0.0
            data = ch_arrays[i] = np.where(finite, data, data.dtype.type(fill))
        lo, hi = (float(np.min(data)), float(np.max(data))) if data.size else (0.0, 1.0)
        if lo == hi:
            hi = max(lo + 1.0, float(np.nextafter(lo, np.inf)))
        limits.append((_physical_bound(lo, lower=True), _physical_bound(hi, lower=False)))
    min_fields, max_fields = map(list, zip(*limits, strict=True))
    physical_min = np.asarray(min_fields, dtype=np.float64)
    physical_diff = np.asarray(max_fields, dtype=np.float64) - physical_min
    if np.any(physical_diff < 65535.0 / np.finfo(np.float64).max) or not np.all(np.isfinite(physical_diff)):
        raise ValueError("Physical span cannot be represented in EDF")

    # Digital range: full 16-bit signed range
    digital_min = np.full(n_channels, -32768, dtype=np.int32)
    digital_max = np.full(n_channels, 32767, dtype=np.int32)
    samples_per_record_array = np.array(samples_per_record, dtype=np.int32)

    if include_annotations:
        # EDF Annotations signal per EDF+ spec section 2.2.1
        labels.append("EDF Annotations")
        
        # EDF+ spec: annotation signal uses physical range -1 to 1
        # and digital range -32768 to 32767
        # This allows TAL bytes (0-127 ASCII) to be stored correctly
        physical_min = np.concatenate([physical_min, np.array([-1.0])])
        min_fields.append(_pad("-1", 8))
        max_fields.append(_pad("1", 8))
        physical_diff = np.concatenate([physical_diff, np.array([2.0])])  # 1 - (-1) = 2
        digital_min = np.concatenate([digital_min, np.array([-32768], dtype=np.int32)])
        digital_max = np.concatenate([digital_max, np.array([32767], dtype=np.int32)])
        samples_per_record_array = np.concatenate([
            samples_per_record_array, 
            np.array([annotation_samples], dtype=np.int32)
        ])

    # Build signal header sections per EDF spec
    # Each section contains one field for each signal, stored sequentially
    sections = [
        # Signal labels (16 bytes each)
        (labels, lambda text: _pad(text, 16)),
        # Transducer type (80 bytes each) - empty for now
        (["" for _ in range(total_channels)], lambda text: _pad(text, 80)),
        # Physical dimension (8 bytes each)
        (["uV" for _ in range(n_channels)] + ["" for _ in range(total_channels - n_channels)], lambda text: _pad(text, 8)),
        # Physical minimum (8 bytes each)
        (min_fields, bytes),
        # Physical maximum (8 bytes each)
        (max_fields, bytes),
        # Digital minimum (8 bytes each)
        (digital_min, lambda value: _pad(str(int(value)), 8)),
        # Digital maximum (8 bytes each)
        (digital_max, lambda value: _pad(str(int(value)), 8)),
        # Prefiltering info (80 bytes each) - empty per EDF spec (can be filled if known)
        ([*(prefilter or [""] * n_channels), ""][:total_channels], lambda text: _pad(text, 80)),
        # Number of samples per data record (8 bytes each)
        (samples_per_record_array, lambda value: _pad(str(int(value)), 8)),
        # Reserved (32 bytes each) - must be empty
        (["" for _ in range(total_channels)], lambda text: _pad(text, 32)),
    ]

    for values, formatter in sections:
        for value in values:
            header.extend(formatter(value))

    # Pre-compute scaling factors for digital conversion
    digital_range = (digital_max - digital_min).astype(np.float64)
    scales = digital_range / physical_diff.astype(np.float64)
    # A partial last record is filled with the code closest to 0 uV, not with digital 0,
    # which decodes to the middle of the channel's range.
    pad_codes = np.clip(
        np.rint(-physical_min[:n_channels] * scales[:n_channels] + digital_min[:n_channels]),
        -32768, 32767,
    ).astype("<i2")
    
    # Decide up front whether the fast uniform path applies: every channel must
    # share one samples-per-record AND one array length (a ragged tail would
    # break the stacked record slice).
    uniform_spr = False
    uniform_samples_per_record = 0
    uniform_n_samples = 0
    if n_channels > 0 and len(set(samples_per_record[:n_channels])) == 1:
        lengths = {len(ch_arrays[i]) for i in range(n_channels)}
        if len(lengths) == 1:
            uniform_spr = True
            uniform_samples_per_record = samples_per_record[0]
            uniform_n_samples = lengths.pop()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with _replace_when_complete(output_path) as handle:
        # Write header
        handle.write(header)
        
        # Write data records
        # EDF format: for each record, write all channels sequentially.
        # Each channel uses its own samples-per-record (native rate support).
        for record_idx in range(n_records):
            # Two write paths, same bytes out:
            #  * uniform path — every channel shares one samples-per-record, so
            #    the whole record quantises in a single NumPy op (upstream v0.4
            #    speedup). This is the routine-EEG case.
            #  * native-rate path — channels run at different rates (PSG), so
            #    each is quantised and written with its own samples-per-record.
            if uniform_spr:
                start_sample = record_idx * uniform_samples_per_record
                end_sample = min(start_sample + uniform_samples_per_record, uniform_n_samples)
                actual_samples = max(0, end_sample - start_sample)

                # Stack from ch_arrays, never from data_uV: ch_arrays is the
                # sanitised view (non-finite samples already replaced)
                # and is what the physical bounds were derived from.
                record_data = np.stack(
                    [ch_arrays[i][start_sample:end_sample] for i in range(n_channels)],
                    axis=1,
                )
                scaled = (
                    (record_data - physical_min[:n_channels]) * scales[:n_channels]
                    + digital_min[:n_channels]
                )
                signals = np.clip(np.rint(scaled), -32768, 32767).astype("<i2")
                if actual_samples < uniform_samples_per_record:
                    channel_major = np.repeat(
                        pad_codes[:, None], uniform_samples_per_record, axis=1
                    )
                    if actual_samples:
                        channel_major[:, :actual_samples] = signals.T
                else:
                    channel_major = signals.T
                handle.write(channel_major.tobytes())
            else:
                # Write each signal's data for this record at its own rate
                for ch_idx in range(n_channels):
                    spr = samples_per_record[ch_idx]
                    ch_start = record_idx * spr
                    ch_end = min(ch_start + spr, len(ch_arrays[ch_idx]))
                    channel_data = ch_arrays[ch_idx][ch_start:ch_end]
                    actual_samples = len(channel_data)

                    # Scale to digital values
                    scaled = (
                        (channel_data.astype(np.float64) - physical_min[ch_idx]) * scales[ch_idx] + digital_min[ch_idx]
                    )
                    signal = np.clip(np.rint(scaled), -32768, 32767).astype("<i2")

                    # Fill a partial record as above
                    if actual_samples < spr:
                        padded = np.full(spr, pad_codes[ch_idx], dtype="<i2")
                        padded[:actual_samples] = signal
                        signal = padded

                    handle.write(signal.tobytes())

            # Write annotation signal for this record if included
            if include_annotations:
                tal_bytes = record_tals[record_idx]
                annotation_signal = _build_annotation_signal(tal_bytes, annotation_samples)
                handle.write(annotation_signal.tobytes())
    
    return output_path
