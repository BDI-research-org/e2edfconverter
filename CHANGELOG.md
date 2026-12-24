# Changelog

## Unreleased

- Fix: the InfoChangeStream reader decodes the real 48-byte entry (packet GUID, two date doubles, logical start,
  size). It read 56 bytes per entry while counting `sectionL // 48` entries, so every entry after the first was
  misaligned: GUIDs did not resolve to a packet stream and starts and sizes were wrong. A section length that is
  not a multiple of 48 is now rejected. Entry timestamps use the same formula as before. `datefrac` is `None`
  (there is no third date double).
- Fix: a dynamic packet is read from the fixed logical range `[start, start + size)` of its section stream, each
  section contributing its overlap. The old reader shrank the window per fragment from the unchanged start, so a
  packet spanning index sections came back short. Packets carry `dataComplete`.
- Fix: a dynamic TSInfo packet that cannot be reassembled to its declared size raises
  `IncompleteDynamicPacketError`, and a TSInfo table (dynamic or static) that declares more entries than the
  bytes hold raises `ValueError`. Both used to be accepted with fewer channels, which lowered the expected sample
  totals instead of failing. Truncated non-TSInfo packets keep their partial bytes with `dataComplete = False`.
- Behaviour change: a conversion that used to succeed with a silently shortened or misread channel table now
  fails, and a recording whose dynamic TSInfo moves from the static fallback to the dynamic tables converts with
  different channels, rates or calibration. Recordings whose tables were read correctly are expected to be
  unchanged; that is to be validated, not assumed (`tools/validate_parser_patch.py`). The 48-byte layout and the
  reassembly are established on 28 recordings (706 entry GUIDs, 132 dynamic TSInfo packets); the rejection of an
  incomplete *static* table is not covered by that evidence and is applied for consistency. DERIVATIONGUID
  (montage) packets are also read through the two corrections, which changes `MontageInfo2` and
  `DynamicPackets` on the header object. Nothing in the package reads either outside `header.py` (checked
  on `4b6c36f`, `8f2869f` and this branch; label recovery in `cli.py` uses the static `MontageInfo`), so the
  EDF output does not depend on them. An earlier version of this entry said label recovery could change;
  that was wrong.
- On the zero-header-index path the modern parser's errors, including the new ones, are swallowed by the existing
  `except Exception` and the legacy reader is tried; a rejected file there surfaces as a legacy-format error.
- Not changed: `_ts_entries_sane` (a table is accepted when at least half its entries are valid),
  `_safe_posix_datetime` (out-of-range dates clamp to 1970), TSInfo selection by date, and the zero-header-index
  fallback that swallows modern-parser errors. These are separate from this fix.

## 0.4.3rc3+bdi.1 (candidate, not approved for production)

Built directly on `0.4.2+bdi.1`. Defect numbers refer to the converter QMS register in bdi-pipeline. A synthetic set of
120 recordings that no defect touches (integer rates, contiguous segments, exactly representable ranges, in-range
events) gives byte-identical EDF files.

Changes to signal values, timing or channel identity:

- Samples are encoded with the physical bounds stored in the header (AMP-1, AMP-2).
- Fractional and changing sampling rates keep an exact time axis. Files whose channels cannot share a whole-second
  record of at most 60 s are refused, as is a rate change between segments unless splitting or resampling (RATE).
- Every non-zero calibration scale is applied; scales below 1e-8 were replaced by 1 (CAL-01).
- Samples missing from the source no longer read as 0 uV. They and the end of a partial last record use the code closest
  to 0 uV, and missing signal is annotated and counted (IO, PAD). A channel whose range excludes 0 uV has no such code.
- ECG polarity follows the final label, so a recovered or numbered EKG is inverted like a native one (ECG-N1).
- A channel whose label or reference changes between segments, or that is absent from one segment of a joined file, is
  refused (CH-02, CH-N1).

Changes to annotations:

- Hypnogram stages use the nominal epoch grid (HYPNO-1). Multi-section and non-30 s hypnograms are read (HYPNO-03).
- Events follow recorded samples across removed gaps, keep their distance before the first sample, and are not merged
  when their text or duration differs. Each removed gap is annotated (EVENT, TIME).
- Control characters, invalid durations and invalid dates no longer corrupt or misplace annotations (ANN, DATE-01).

Changes to operation and metadata:

- Any failed file gives a non-zero exit code.
- Existing output is replaced only with `--overwrite`; otherwise that recording is a failure and the rest of the batch
  continues (DISC-01, OPS). EDF and JSON are complete before either is replaced, so a failed run keeps the earlier pair.
- Labels are unique as stored. The sidecar has per-channel rate, counts, source slot, polarity and processing.
- Filters and resampling, when requested, are stable, segment-aware and recorded (DSP).

Known limitations, as in `0.4.2+bdi.1`:

- **Only one channel table is used.** A recording whose labels, references, rates or calibration change can carry one
  table's values throughout, without a warning (CH-02, PARSE-C2). It is not always the first table: the misread
  InfoChangeStream can select the second. Hold such recordings out.
- **Hypnogram stages after a removed gap are placed as before**, at epoch number times epoch length, while signal and
  events are joined (HYPNO-2). Which time the epoch number counts is not established for every recording, so no epoch is
  moved, shortened or left out; a warning is given. `0.4.3rc2` moved them to the joined signal; that is withdrawn.
- Partial hypnogram scores are reported, not exported. The first complete score is exported whatever its scorer number.
- Records above 61,440 bytes; two-digit header years for 1899/1970 placeholder starts; the start's fractional second is
  only in the sidecar.
- Patient identity in the EDF header and source paths in the sidecar are written as before: BDI linkage reads them.

## 0.4.2+bdi.1 (2026-12-01)

First release of the BDI-maintained converter: the one converter BDI Pipeline and Computerome pin. It is
`upstream 0.4.2` (haukurtg/e2edfconverter) merged with the PSG work (urh92/e2edfconverter: native PSG sampling
rates, ECG polarity, patient metadata read from the header, sleep-stage hypnograms as EDF+ annotations).

- No converter code changed in this release: the code is `5d0546e` (the merge `5c45cea` of upstream 0.4.2 into the
  PSG/hypnogram fork, and the merge of that PR). Only the version and the project metadata differ.
- Output compatibility: the event path (`_adjust_events_for_gaps`, `_filter_vendor_events`, `_segment_events`,
  `_sleep_stage_events`, `_read_events`, `_read_segments`, `_normalize_event`, `_try_parse_hypno`, `_read_hypnogram`,
  `_format_event_tal`, `_distribute_events_to_records`) is byte-for-byte the pinned PSG revision `4b6c36f`'s source,
  so recordings converted with `4b6c36f` keep their event timing and annotations. Header index readers differ only in
  bounds checks and bulk decoding (`_read_main_index`, `_read_qi_index2`); opt-in coalesced reads stay off by default.
- Not verified by this release: the 0.4.0 vectorised EDF record writing and bulk waveform decoding are stated by their
  authors to leave output bytes unchanged and are covered by `tools/validate_regression_equivalence.py`. Run that
  validator on real recordings before converting NEW data with this release; nothing already converted needs
  reconversion.
- Known, unchanged since `4b6c36f`: `test_write_edf_rejects_fractional_sampling_rate` fails, because the PSG revision
  deliberately writes native fractional rates.

## 0.4.2 (2026-08-29)

- Fix README image URLs so the logo and terminal screenshot render on PyPI.

## 0.4.1 (2026-08-17)

- Improve GitHub and PyPI discoverability for Natus/Nicolet/Nervus, EEG and EDF+ searches.
- Refresh the README introduction and acknowledgements without changing converter behaviour.

## 0.4.0 (2026-08-03)

- Faster conversion: bulk index decoding, vectorised EDF record writing, and skipping the unused QIIndex2 table during conversion. Output bytes are unchanged.
- Optional coalesced waveform reads, off by default: merges adjacent disk reads into bigger ones (capped at 8 MiB). Enable with `NICOLET_E2EDF_COALESCE_READS=1` or `read_nervus_data(..., coalesce_reads=True)`.
- Fix index parsing to check declared record counts against the actual file size instead of trusting them blindly. Truncated or corrupt files now fail early with a clear error instead of hanging.
- Add tests for the new reader and the parser/writer edge cases.

## 0.3.0 (2026-03-27)

- Speed up hidden `UNKNOWN` montage-catalog parsing by normalizing and classifying UTF-16 tokens once per blob
- Add local profiling and regression-equivalence helper scripts under `tools/` for stage timing and exact baseline-vs-current comparisons.

## 0.2.9 (2026-03-03)

- Fix duplicate channel-label collisions in legacy `.eeg` recordings by disambiguating repeated labels with references when available (e.g. `Fp1-Ref`, `Fp1-AV`).
- Add deterministic fallback suffixing (e.g. `_2`) when duplicates remain after reference disambiguation.
- Improve channel-type categorization for suffixed/disambiguated labels (e.g. `Fp1-AV`, `Photic_2`).
- Note: some legacy `.eeg` files legitimately contain repeated electrode names because multiple reference sets are stored in one recording (for example both `Ref` and `AV` channels).

## 0.2.8 (2026-03-03)

- Fix critical header-parse bug resulting in hangup on some multichannel files by hardening UNKNOWN montage-catalog parsing.
- Add guardrails for oversized UNKNOWN blobs/token streams and lightweight caching in catalog title/channel checks.

## 0.2.7 (2026-02-26)

- SSE 64-channel numeric-ID recovery and README updates.
- Fix case-sensitive REF reference inference.

## 0.2.6 (2026-02-23)

- Faster conversion: improved channel-window reads and montage/header parsing.

## 0.2.5 (2026-02-22)

- Added new channel-label recovery for numeric-ID recordings by adding hidden montage catalog and fixed-table heuristics.
- Fix auxiliary montage conflict handling when catalog rows are interleaved during scoring-based ordering.
- Prevent derived/bipolar labels (e.g. `Fp2-av`) from being used as direct channel names during hidden-catalog recovery.
- Parse `InputInfo` / `InputSettingsInfo` from source headers for internal diagnostics. Perhaps this is useful later ...
- Remove dead code and stale no-op variables in conversion and legacy parsing paths.
- Add regression tests for interleaved auxiliary catalog conflicts and bipolar-label rejection in unknown catalogs.

## 0.2.4 (2026-02-20)

- Enforce integer-Hz EDF output sampling rates to prevent silent timing/sample drift.
- Reject fractional `--resample-to` values at CLI parsing time.
- Fail early with a clear error when source rate is fractional and no resampling is requested.
- Add regression tests for fractional-rate rejection paths.

## 0.2.3 (2026-02-18)

- Improve robustness of event parsing when metadata is split across multiple sections.
- Improve event type resolution from metadata, reducing unknown event labels.
- Improve label text handling for non-ASCII Latin characters.
- Improve annotation parity with proprietary exports.
- Thanks to Sampsa for providing test files used in this iteration!!!

## 0.2.2 (2026-01-10)

- Resampling: `--resample-to` uses `scipy.signal.resample_poly` (polyphase FIR) and requires scipy.

## 0.2.1 (2026-01-08)

- Add `--split-by-segment` and `--vendor-style`.
- Improve UTF-16 label scanning and event label handling.
- Docs updates (including `.eeg` support status).

## 0.2.0 (2026-01-07)

- Legacy `.eeg` support (experimental).
- Mixed-rate handling via `--resample-to` (including segment-aware resampling).
- Better parsing for segments, channel on/off handling, and EEG offset support.
- EDF+ writer improvements + stricter validation (PyEDFlib).
- JSON sidecar improvements.

## 0.1.1 (2026-01-05)

- Packaging and CLI polish (quick start, CLI options).

## 0.1.0 (2025-12)

- Initial `.e` → EDF converter with EDF+ annotations.
- Optional TUI, filtering, and JSON sidecar support.
