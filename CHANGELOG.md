## Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions are tagged `X.Y.Z` without a `v` prefix.

## [Unreleased]

## [0.7.0] - 2026-12-15

RsWaveform 0.7 adds a typed API for loading and saving waveform files, with new
`Waveform`, `MultiSegmentWaveform` and `MultiChannelWaveform` types. The classes
of 0.6 move to `RsWaveform.legacy` and keep working as before. See `MIGRATION.md`
for the move to the typed API, including the deprecation timeline: 0.7 warns,
1.0 removes the old root and module names, the legacy package stays frozen
through 1.x and is removed in 2.0, and no 0.8 is planned.

### Added

- Add `RsWaveform.load(source)` and `RsWaveform.save(waveform, target)`, with
  `Waveform`, `MultiSegmentWaveform`, `MultiChannelWaveform` and `WaveformLike`
  exported from the package root. The `load` classmethods and `save` methods
  of the three types do the same; `load` returns the type that the file holds,
  and a classmethod `load` returns the class it is called on. `Waveform.load`
  of a multi-part file raises `RsWaveformError` naming the collection to use.
- Add the typed containers: a `Waveform` holds `iq` (a 1-D complex array, kept
  without a copy; masked arrays are rejected), `clock` (finite and above zero)
  and `meta` (a dict). Collections hold their parts in the read-only tuple
  `parts` (the constructor keyword `parts=` takes a list or a tuple;
  `Waveform.parts` is `(self,)`) and support `len()`, iteration and
  integer indexing; a slice or a `bool` index raises `TypeError`. Segments may
  differ in length and clock; channels must share one length and one clock
  (compared as float64), or the constructor and `join()` raise `ValueError`.
  `split()` merges the file metadata into each part; a part's own key wins.
  Equality compares samples, clock and metadata by value; NaN equals NaN, and
  in nested containers a list and a tuple are not equal.
- Each format holds fixed types: wv `Waveform` and `MultiSegmentWaveform`,
  iqw `Waveform`, iq.tar `Waveform` and `MultiChannelWaveform`, npz all three.
  Loading or saving a type that a format cannot hold raises `TypeError` naming
  the accepted types, before anything is written.
- `load(source, ...)` and `save(waveform, target, ...)` take their first
  arguments positionally only. They take a `str`, a path or a binary stream.
  The format comes from the suffix or `format=` (case-insensitive; a stream
  needs it) and format options (`dtype`, `strict`, `offset`, `count`, `gain`,
  ...) are passed on; an
  unknown option raises `TypeError` naming the format and its options.
  `offset`, `count` and `dtype` are checked before the file is opened.
- A path is written atomically through a staged file (a symbolic link is
  resolved first, so the link stays; a directory raises `IsADirectoryError`).
  wv and iqw read streams that cannot seek; iq.tar and npz need a seekable
  stream. A stream save writes the same bytes as a path save, except that
  iq.tar member names come from the file name. A wv round trip is not
  sample-exact (int16), and iqw stores no clock.
- Add `WaveformFileError` (a `RsWaveformError` and `ValueError`) for a damaged
  file or stream, or a file of another format. The message names the format
  and path and chains the original error; `WvParseError` and `IqTarParseError`
  still pass through, an empty wv file raises `WvParseError`, and an empty iqw
  file loads as a waveform with 0 samples.
- Add typed metadata types in `RsWaveform.model.meta_types` (not exported from
  the root) and the dependency `typing_extensions>=4.13`. At run time `meta`
  is a plain dict; unknown keys stay in it (npz writes them back, wv and iq.tar
  drop keys they cannot store). See `MIGRATION.md` for which keys a collection
  load puts on the collection and which on each part. For wv, the typed names
  include `filename` (written as `MWV_SEGMENT_FILES` in a multi-segment file),
  `rms`, `peak` and a `marker_mode` dict (keys 1 to 4); mapping from legacy
  `Meta` still accepts `level_offs` (also spelled `level offs`, with
  `level_offs` taking precedence) and `marker_mode_1` to `marker_mode_4`.
- The sample rate is the `clock` field in every format: a typed load puts no
  `clock` key in `meta`, a save writes the field and ignores a `clock` key in
  `meta`, and `dataclasses.replace(w, clock=...)` changes the saved clock. A
  typed load rejects a clock that is not finite and above zero (wv:
  `WvParseError`); the legacy loaders still accept such files. The adapters'
  `read_meta` still returns a `clock` key.
- Add iq.tar `full_scale_volts` for the typed API: a save without `scale`
  writes it as the `ScalingFactor` and stores the samples divided by it, so
  the file loads back with the same samples within the stored precision.
  `scale=` writes the factor and the samples unchanged, as in 0.6; do not pass
  a loaded `full_scale_volts` as `scale`, or the factor applies twice on the
  next load. A factor that is not positive and finite, or that overflows the
  stored type, raises `ValueError` before writing; a `bool` or complex number
  raises `TypeError` and a non-numeric text `ValueError`, while numeric text
  such as `"2"` is accepted. The legacy savers always pass `scale`. A public
  save also invents no default `UserData` (such as a 1 GHz `CenterFrequency`,
  which the legacy saver adds); it writes only the keys the waveform holds.
- Add npz `layout` and `file_meta`: `save` of a collection writes `layout`
  (`segments` or `channels`) and the file metadata, and `load` returns the
  same collection type, also for one entry. Files without `layout` load as
  before; an unknown `layout` warns (`UserWarning`) and loads as one without.
  0.6.x readers ignore the new members (same samples and clocks, only the
  per-entry metadata); this version's legacy readers merge `file_meta` back
  into every entry of a file with a known `layout`. Legacy writers do not
  write the members, so their files are unchanged. A `file_meta` member that
  is not text, or holds more than 64 Mi characters, raises `WaveformFileError`.
  An explicit `as_type` still wins and is checked, and `Waveform.load` of a
  one-entry collection file merges `file_meta` into the waveform, without a
  `clock` key of the file.
- Add `read_many(..., as_type=...)` (a model type, or `"auto"`/`None` for what
  each file holds, as `load` does) and model items for `write_many`, also mixed
  with legacy items in one call. Without `as_type`, `read_many` is unchanged.
  A type or option a format cannot take raises before the first file is read
  or written. `target_format` stays case-sensitive.
- Add `ClippingWarning` (a `UserWarning`, from the root and `RsWaveform.errors`):
  a wv save clipped samples beyond full scale. The message names the count of
  clipped values, the largest magnitude in times full scale and the remedy
  (`gain` below 1, or scaling down); a value mapping to 32767 or -32768 does
  not warn, and the file bytes are unchanged. It comes from the typed and
  legacy `save`/`tobytes`, `wv.Save`, the wv adapter `encode`,
  `formats.encode_int16_iq`, and `WvWriter` (once, when it closes).
- Add `ClockNotStoredWarning` (a `UserWarning`, from the root and
  `RsWaveform.errors`): a save to iqw got a clock other than 1 GHz, which iqw
  does not store and a load therefore replaces with 1 GHz. The message names
  the clock and suggests iq.tar or npz; a lossless round trip stays silent.
  It also stays silent for a missing or default clock and for non-finite,
  `bool`, string, complex or array clocks. Silence a warning class with
  `warnings.filterwarnings("ignore", category=ClockNotStoredWarning)`.
- Add `ZeroedSamplesWarning` (a `UserWarning`, from the root and
  `RsWaveform.errors`): a typed iq.tar save without `scale` divided finite
  nonzero samples by `full_scale_volts` and stored them as 0. The message
  names the factor, their count and the type; it comes once per save, and for
  `write_many` before any target moves.
- `wf.data` and `wf.meta` support `len()`, iteration, negative indices and
  read-only slices; slice assignment and item deletion raise `TypeError`.
  `RsWaveform.legacy.meta.defaults.DEFAULT_CLOCK_HZ` names the 1 GHz default
  clock that was a private constant before.

### Changed

- The legacy classes (`RsWaveform`, `Iqw`, `IqTar`, `ParentStorage`, `Storage`,
  `Meta`, `LoadInterface`, `SaveInterface`, `IndexedAccessor`,
  `IntegerIndexedProperty`) now live in `RsWaveform.legacy`, with the old
  import paths as aliases and `RsWaveform.Storage` at the root. Pickles from
  0.6.0 still load without a warning; pickles from 0.7 name `RsWaveform.legacy`
  and do not load in 0.6.0 or earlier.
- Importing the package root no longer imports the typed model, `load`/`save`
  or the bulk functions; reading a typed root name imports it on first use.
  Names, identities, `__all__`, `dir()`, star imports, pickling and warnings
  are as before, except that a lazy name is absent from `vars()` until first
  read and `del RsWaveform.Waveform` followed by a read restores the name.
  Import time is unchanged: `import RsWaveform` takes about as long as in
  0.6.0. The first load of a file in a process (wv, iq.tar, iqw or npz) takes
  about 5 ms longer than in 0.6.0, because the typed modules are imported on
  first use instead of at import (the first `Waveform` construction no longer
  imports `numpy.ma`). Second and later loads and all saves are as fast as in
  0.6.0 within noise; a wv save of 1M samples takes the same time and the
  same peak memory (64 MB).
- A wv save whose samples clip only in a few values needs the same memory as
  one without clipping; a save in which most values clip needs more memory.
- Loading many small files is a little slower than in 0.6.0: `read_many` of
  20 small files takes about 10% longer (+0.3 ms in total), and loading 200
  small wv files one by one about 13% longer (+3.4 ms in total).
- `from RsWaveform import *` now binds `load` and `save`, replacing
  `numpy.load`/`numpy.save` after `from numpy import *`. `RsWaveform.io` stays
  the standard library module, as in 0.6.0.
- The `indexedproperty` dependency is dropped (`wf.data`/`wf.meta` use
  `RsWaveform.legacy.IndexedAccessor`; out-of-range keys raise `IndexError`
  naming the index and the number of items). The getter functions behind
  `wf.data` and `wf.meta` no longer default `index` to `0`. Type checkers see
  the item types of `wf.data` (`np.ndarray`) and `wf.meta` (`Meta`).
- The legacy format classes now decode and encode through the internal format
  adapters: samples, saved bytes, metadata and key order, warning categories
  and messages are unchanged, and the protected hooks still control loading
  and saving (`wv.Load._extract_iq`, `wv.Save._prepare_data`/`_prepare`,
  `iqw.Save._prepare_data`, the iq.tar XML/archive helpers). A wv adapter
  `extract_iq` hook must return a 1-D complex numpy array (the legacy `Load`
  accepted any value). Some private helpers are removed (`npz.Load._samples`,
  `_read_objects`, `_read_entries`, `_read_legacy_entries`; the private iq.tar
  `Load._read`/`_read_in_chunks`/`_decode` and `Save._write`; a few module
  helpers), so overrides of them are no longer called.
- `iqw.Load.load()` does not call an overridden `_extract_iq` or `_extract_data`;
  it has not since 0.6.0, and 0.5.0 did. Only `load_in_chunks()` still does.
- Saving iq.tar samples that are neither 1-D nor a column (shape `(n, 1)`) now
  raises `ValueError` ("samples must be one-dimensional") before writing,
  while a `(n, 1)` column mixed with 1-D channels now saves. A float window
  for `load_in_chunks` raises `TypeError` before the file is opened, and a
  window too large for a file position raises `ValueError` (it overflowed).
- `iqw.Load.load_in_chunks` checks the window before opening the file: a
  negative `offset` raises `ValueError`, a negative `samples` reads to the end
  for a path and every stream. A failing encode of `iqw.Save`/`npz.Save`
  (without an overridden `iqw.Save._write`/`_write_data`) leaves no file;
  `npz.Save` accepts a plain `dict` as `meta`, and `iqw.Save` no longer reads
  the storage `meta`. With an overridden `_write`/`_write_data`, a failing
  iqw encode instead leaves the opened file (empty or partial) behind.
- `npz.Load` of a non-npz file now raises `ValueError` ("is not an npz
  archive"), an entry with non-numeric `i`/`q` values raises `TypeError`
  naming the entry, and a pickled file with several entries or one empty
  entry now loads (empty entry: the 1024-zero placeholder, with a warning).
  Some warnings and log records now come from the adapter modules, so their
  file and line differ; category and text are unchanged.
- `write_many` and `convert` stage each file first and move it after the save
  warnings, so a warning filter of `error` raises with no target created or
  replaced. A batch needs room for a second copy only when it stages: a wv or
  iqw target, or a typed iq.tar item without `scale` and `full_scale_volts`
  above 1. On interruption the staging directories are removed; a file already
  moved stays written.

### Deprecated

- Reading a legacy name from the package root or an old module
  (`RsWaveform.storage`, `parent_storage`, `meta` and submodules,
  `load_interface`, `save_interface`, `utility.integer_indexedproperty`)
  emits a `DeprecationWarning` once per name and process, naming
  `RsWaveform.legacy.<name>` or the typed API. This covers the legacy classes
  and `IndexedAccessor`, the root constants `META_WV_DEFAULTS`,
  `META_IQTAR_DEFAULTS` and the private `_KNOWN_META_KEYS`; they are removed
  in 1.0 (the unpickling aliases stay, silently). Importing `RsWaveform` or
  `RsWaveform.legacy`, and `getattr`/`hasattr`/`dir`/`vars`, star imports and
  unpickling, stay silent. With `-W error`, code fails until it imports from
  `RsWaveform.legacy`.
- `IntegerIndexedProperty` is replaced by `RsWaveform.legacy.IndexedAccessor`:
  reading the name from the root warns once per name and process, creating one
  warns on each creation. It is not in `__all__` and is removed in 1.0.
- `bool` keys on `wf.data` and `wf.meta` still select storage 1 or 0, as in
  0.5.x, and now emit a `DeprecationWarning`; use an `int` key (they raise in
  1.0).

### Fixed

- `from RsWaveform import IntegerIndexedProperty` warned twice; it now warns
  once per name and process, like the other moved root names.
- `typing.get_type_hints` works for the legacy class methods (it raised
  `NameError` for `Path` before, also in 0.6.0).
- Loading an encrypted `.wv` file through a `wv.Load` subclass that overrides
  `_extract_iq` no longer logs a false "not decrypted" warning; it is a debug
  record now.

## [0.6.0] - 2026-12-02

### Added

- Tested on Python 3.10 to 3.15.
- Typed errors: `WvParseError`, `IqTarParseError` (both `ValueError`), warnings
  `WvSpecWarning` and `IqTarSpecWarning`; `strict=True` turns warnings into errors.
- `meta["unknown_tags"]` keeps unknown wv tags as `(name, raw bytes)`.
- `RsWaveform.formats` (sample formats) and `RsWaveform.codecs` (payload codec
  registry, entry-point group `rswaveform.codecs`).
- `WvWriter` for streaming writes (#35), `write_many` (#37) and `convert` plus
  `iqw2iqtar`, `iqtar2wv`, ... (#16).
- `write_many` is a global function: it writes wv, iqw, iq.tar and npz files, mixed in
  one call. The saver of each file comes from the `convert` registry, by suffix or by
  `target_format=`. `gain` and `rounding` apply to wv; iqw, iq.tar and npz ignore `gain`, and
  iqw and npz ignore `scale`, each with a warning. `RsWaveform.wv.write_many` still
  writes wv only, whatever the suffix.
- `WaveformItem` (a `TypedDict` with the samples under `data` and optional `meta`) is
  exported from the package root. `write_many` items may also be waveform instances
  (`RsWaveform`, `Iqw`, `IqTar`, `ParentStorage`), mixed with items in one call. An
  instance is saved with all of its segments, channels and meta data; a multi-segment
  instance stays multi-segment in wv (MWV), npz and iq.tar. Items are validated before the
  first write: a malformed item raises `ValueError` and nothing is written.
- npz meta data keeps the type of Python `complex`, numpy `complex64` and `complex128`,
  and numpy `datetime64` and `timedelta64` scalars. Numpy bool, integer and float scalars
  (`bool_`, `int8` to `int64`, `uint8` to `uint64`, `float16` to `float64`) keep their
  dtype too. All of them round-trip exactly, with their dtype and value, without pickle.
  Python `bool`, `int` and `float` stay Python types.
- `read_many(paths, *, workers=1, target_format=None, **load_options)` loads files of any
  format and returns one `ParentStorage` per file in input order. Failed files are
  collected into `ReadManyError`, whose `.results` holds the other loaded files.
- `BulkError`, the base of `WriteManyError` and `ReadManyError`. All three are exported
  from the package root.
- `RsWaveform(clock=1e9)` keyword arguments populate the metadata (#7).
- `gain` for wv `save()`, `WvWriter`, `write_many` and as a `convert` save option. It must
  be in (0, 1]; samples in [-1, 1] are multiplied by it before they map to codes at the
  fixed full scale of 32767. The default is `None`, which means 1.0. Passing `gain` and
  `scale` together raises `ValueError`, also when `gain=1`.
- iq.tar `scale` (positive and finite, else `ValueError`) is the full-scale voltage written
  as `ScalingFactor` in volts. The samples stay unchanged, and loading multiplies them by
  the factor. The default writes 1.
- `dtype=np.complex128` read option; `complex64` stays the default.
- Benchmarks (`benchmarks/`), golden files, fuzz tests and an optional corpus test
  (`RSWAVEFORM_TESTDATA`).

### Changed

- **Breaking change:** Saving without a clock still writes the 1 GHz default, as
  0.5.x did, but now emits a `UserWarning` once per save call (`no clock set;
  writing the default 1 GHz clock`). Set `meta["clock"]` to write the clock you
  mean. Invalid clock values raise `ValueError` and write no file: a value that
  is not a finite number above zero (strings included), and a `clock` key that
  was deleted or set to `None`.
- **Breaking change:** The default full scale of `save()` is 32767 instead of
  32768, so every default wv save writes different sample codes. For the 0.5.x
  sample codes, use `save(..., scale=32768, rounding="half_even")`; `scale` is
  deprecated (see Deprecated). This recipe reproduces the 0.5.x sample codes
  from the original float input (`codes / 32768`). The whole file can differ,
  because LEVEL OFFS, padding and DATE are not reproduced. Re-saving data loaded
  from a 0.5.x file shifts the codes by 1 LSB, because the loader already
  applies the 32767 full scale. `Iqw` and `IqTar` write the samples unchanged.
- **Breaking change:** npz files are written as plain arrays and JSON meta data.
  0.5.x and older versions cannot read them, and 0.6.0 refuses old pickled npz
  files unless you pass `allow_pickle=True` (also through `RsWaveform(...,
  load_options={"allow_pickle": True})`, `load_in_chunks(...,
  allow_pickle=True)`, `load_meta` and `frombytes`).
- **Breaking change:** npz stores the samples losslessly as complex arrays
  (`iq_<n>`, format `rswaveform-npz-3`). The default `dtype` used to be float16,
  which rounded every sample, so npz files are larger than before. Files in the
  earlier split layout (`i_<n>`/`q_<n>`, `rswaveform-npz-2`) and 0.5.x files
  still load, with their stored precision. To write the float16 layout again,
  set `dtype=np.float16` on the saver; it writes `rswaveform-npz-2`.
- **Breaking change:** Bulk: `write_many` and `read_many` select the format with
  `target_format=`, as `convert` does. `write_many` takes `(path, item)` pairs
  or a mapping from path to item, where an item is a `WaveformItem` (`{"data":
  samples, "meta": {...}}`) or a waveform instance. The tuples `(path, samples[,
  meta])` and the common meta keywords, such as `clock=`, `date=` and `format=`,
  are removed: put the meta data in each item. Unknown keywords raise
  `TypeError`. The wv `write_many` alias raises `TypeError` for `target_format`.
- **Breaking change:** `Storage(serialized)` and `Storage.deserialize` need
  `msgpack` or `allow_pickle=True`.
- **Breaking change:** iq.tar: multichannel data are read and written
  interleaved by time, as specified. 0.5.x files with channels stored one after
  another need `legacy_block_layout=True` when loading. The writer interleaves
  by default, so 0.5.x readers see scrambled channels in files written by 0.6.0
  unless you pass `legacy_block_layout=True` to `save()`.
- **Breaking change:** iq.tar: the loader applies `ScalingFactor` to the
  samples. The saver writes `ScalingFactor` 1 by default, because the samples
  already contain the factor. Before, a load and save round trip applied the
  factor again. Pass `scale` to write a factor without changing the samples.
- **Breaking change:** wv samples are decoded at float32 precision in `load`,
  `load_in_chunks` and `frombytes`. 0.5.x decoded them through float16, which
  quantized them (0.19995117 where 0.6.0 reads 0.20001832). Expect differences
  in the last digits of loaded samples.
- **Breaking change:** Samples outside [-1, 1] are clipped to the int16 codes
  when saved: values above +1.0 store 32767 and values below -1.0 store -32768.
  Loading does not clip to +-1.0, so code -32768 loads as -1.0000305 (32768 /
  32767).
- **Breaking change:** Multi-segment wv payloads are written in the order of
  `MWV_SEGMENT_START`; 0.5.x wrote them reversed. Files differ byte for byte.
- **Breaking change:** `load_in_chunks` clamps `samples` and `offset` to the
  file instead of raising; negative values raise `ValueError`. It also raises
  `EncryptionNotSupportedError` (a `ValueError`) for encrypted files, where
  0.5.x returned undecoded samples.
- **Breaking change:** Saving with `encryption_flag` set (or `encryption` meta)
  writes a `WWAVEFORM` payload and now requires an installed `WWAVEFORM` codec
  from the `rswaveform.codecs` entry point group. Without one, save raises
  `CodecNotFoundError` and writes no file. On load, the decoded bytes must hold
  whole int16 I/Q pairs, a multiple of four bytes. No codec is shipped; the
  `rswaveform.codecs` entry point group provides them.
- **Breaking change:** Files with spec deviations now emit `WvSpecWarning` /
  `IqTarSpecWarning`, where 0.5.x was silent. Setups that turn warnings into
  errors (`-W error`) may fail on such files. Filter them with
  `warnings.filterwarnings("ignore", category=RsWaveform.WvSpecWarning)`, or
  pass `strict=True` to raise instead.
- **Breaking change:** `save()` of the base class with an `Iqw` or `IqTar` saver
  no longer divides the samples by the int16 full scale (32768 in 0.5.x). iqw
  stores neither `gain` nor `scale`, so values other than 1 are ignored with a
  `UserWarning`. iq.tar ignores `gain` the same way and writes `scale` as its
  full-scale voltage.
- **Breaking change:** iqw holds one segment. Saving a waveform with more than
  one segment to `.iqw` (`Iqw.save`, `save()` of the iqw saver, or `write_many`
  with an `.iqw` target) raises `ValueError` and writes no file. Before, the
  segments were written one after another and loaded back as one longer segment.
  `write_many` checks this before it writes any file. Save each segment to its
  own `.iqw` file.
- **Breaking change:** Saving refuses text that would corrupt the file: `}` or
  control characters in wv text tags raise `ValueError`, and iq.tar text with
  characters that XML 1.0 cannot store does too. Before, such values were
  written into the file.
- **Breaking change:** Header-announced counts are validated: a
  `MWV_SEGMENT_COUNT` larger than the file can hold, a numeric wv tag that does
  not parse, and an npz entry count that does not match the arrays raise
  `WvParseError` or `ValueError`.
- **Breaking change:** iq.tar archives are limited to 4096 members and 1 MiB of
  XML. Sparse and non-regular members, members that extend beyond the archive
  and XML with a `DOCTYPE` or `ENTITY` (in any encoding) raise
  `IqTarParseError`.
- **Breaking change:** `WvWriter` raises `EncryptionNotSupportedError` (a
  `NotImplementedError`) for `encryption`, `encryption_flag` and `control_list`
  meta; use `RsWaveform.save` for those. A path target is written to
  `<path>.part` and moved into place on success.

Best of 7 runs (`benchmarks/run.py --repeat 7`), 1M complex samples, 0.5.0 compared with this release:

| Operation | 0.5.0 | 0.6.0 |
|---|---|---|
| wv load | 2330 ms | 6 ms |
| wv save | 29 ms | 31 ms |
| iqw load | 218 ms | 2 ms |
| iqw save | 312 ms | 5 ms |
| iq.tar load, 1 channel | 244 ms | 12 ms |
| iq.tar save, 1 channel | 421 ms | 24 ms |
| iq.tar load, 2 channels | 650 ms | 26 ms |
| iq.tar save, 2 channels | 910 ms | 54 ms |

The suite is in `benchmarks/`; numbers are in `benchmarks/results/`.
- Linting moved from black, isort, flake8, pydocstyle, pylint and mypy to ruff
  (format, style, imports, docstrings, complexity, security, pylint errors) and ty (types).
- The development tools in `tox.ini` have upper bounds: ruff `<1`, ty `<0.1`, bandit
  `<2`, pip-audit `<3` and cyclonedx-bom `<10`.
- Encrypted payloads (`WWAVEFORM`) need a codec from the `rswaveform.codecs` entry
  point group; without one, loading raises `CodecNotFoundError`.
- Bulk writes stage each file in a temporary `.rswaveform-*` directory beside the target
  and remove it on success and on failure. The file is then moved into place.
- Unknown or deviating tags warn instead of being silently dropped or truncated;
  comments are no longer cut at punctuation.
- `calculate_par` and `convert_to_db` return float64 values.
- `RsWaveform(...)` warns with a `UserWarning` for unknown metadata keywords. They are
  still stored as given, so check the spelling. 0.5.x raised `TypeError` for them.
- `register_codec` needs `replace=True` to override a built-in or plugin codec, and two
  plugins that claim the same tag warn. A codec that fails while decoding raises
  `WvParseError` that names the cause.
- npz: meta dictionaries need string keys. Meta arrays of numeric, bool, string
  (`U`, `S`), datetime64 and timedelta64 and complex dtypes round-trip without pickle;
  object and void arrays raise `TypeError` when saving. Malformed meta on load, including
  a text array that would be too large, raises `ValueError`.

### Deprecated

- The `scale` argument of wv `save()`, `WvWriter`, `write_many` and `convert` emits a
  `DeprecationWarning`. Use `gain`, or omit both for full scale. `scale=32768` with
  `rounding="half_even"` still reproduces the 0.5.x sample codes. It will be removed in 1.0.
- `RsWaveform.utility.fake_jit` (numba is no longer used) and the private
  `wv.Load._extract_pairs`, `_fix_to_double`, `_extract_iq_chunks`, `_read_chunks`,
  `_create_regex_pattern`, `_get_regex_mwv_comment_tokens`,
  `_create_regex_mwv_comment_pattern` and `_extract_mwv_comments`. They emit a
  `DeprecationWarning` and are removed in 1.0. `load_in_chunks` calls an overridden
  `_extract_iq_chunks` or `_extract_iq` again.
- `tox -e flake` and `tox -e pylint` are deprecated; they run `tox -e check`, like
  `codestyle`, `docstyle` and `errors`.

### Removed

- Python 3.9 (end of life since October 2025). RsWaveform now requires Python 3.10 or newer.

### Fixed

- iq.tar files written by RsWaveform 0.5.x load without an element order warning,
  also with `strict=True` (their XML puts `DateTime` before `Comment`).
- Loading a wv file is up to several hundred times faster (vectorized decoding, tag
  tokenizer instead of whole-file regular expressions).
- wv samples use the specified full scale: +-1.0 maps to +-32767. 0.5.x loaded with
  32767 but saved with 32768, so loading and saving a file changed up to 53,247 of
  the 65,536 sample codes by up to 8 LSB. `save(..., scale=32768)` together with
  `rounding="half_even"` reproduces the 0.5.x sample codes; `scale` is deprecated, see
  Deprecated.
- Level calculations (`calculate_peak`, `calculate_rms`, `LEVEL OFFS`) no longer round
  through float16.
- npz no longer rounds samples through float16 by default. complex64 and complex128
  samples round-trip bit-exactly (see Breaking changes for the file layout). Files saved
  from complex128 load as complex128.
- npz meta data restores numpy bool, integer and float scalars with their saved dtype,
  as 0.5.x pickles did.
- Multi-segment waveforms keep their segment order on save (0.5.x reversed the data).
- The writer honors `meta["date"]`, `meta["rms"]`/`meta["peak"]` and a
  `level_offs`/`level offs` entry (#15, #22, #48), never writes `inf`, and pads with a
  deterministic EMPTYTAG instead of random bytes.
- iq.tar files are read and written in memory. No temporary files, no extraction to
  the current directory or `~/.RsWaveform`, no path traversal (#44).
- iq.tar reading supports DataType int8/int16/int32/float32/float64 and Format
  real/complex/polar; multichannel data are interleaved by time as specified.
  Pass `legacy_block_layout=True` for multichannel files written by 0.5.x.
- Default `Meta` instances no longer share their mutable defaults.
- A marker key written as `marker list 1` is accepted (#47).
- Samples are rounded half away from zero exactly: 0.49999997 no longer becomes 1 for
  complex64 data with `half_away` or `half_up`.
- `load_in_chunks` returns the right samples from streams that cannot seek when the
  window starts inside the header block, and from streams that do not start at
  position 0.
- Multi-segment wv files written by RsWaveform load without a missing `LEVEL OFFS`
  warning, also with `strict=True`. A missing `MWV_SEGMENT_LENGTH` raises
  `WvParseError`; a segment count that differs from the listed lengths is reported.
- iq.tar `DateTime` values are parsed tolerantly, and the clock and level modes of
  multi-segment files survive a save and load round trip.
- CI: the numba (`-jit`) test job is gone and linting runs on supported Python
  versions only (#28).
- Wv and iq.tar meta data follow the manual more closely (#6); the README describes
  the new behavior (#12).
- `write_many` validates `workers` and the items, and raises `ValueError` before any file
  is written. Write errors do not stop the batch: every item is processed, the successful
  files stay written, and one `WriteManyError` (a `BulkError`, so a `ValueError`, with
  `.errors` as `(index, target, exception)` tuples) reports the failed items. A failed
  target gets no partial file. The files of one call share one `DATE` tag.
- iq.tar: `Samples` is checked against the binary size; duplicate member names and several
  XML members raise `IqTarParseError`; a `ScalingFactor` of 0 is kept and reported instead
  of being replaced by 1; polar samples take the factor in the magnitude only; chunked
  reads normalize `DataType` and `Format`.
- A subclass of `Iqw` that overrides `_prepare_data`, as in 0.5.x, controls the written
  samples again.
- Saving encrypted payloads accepts codec output of any byte count.
- Empty waveforms (no samples) save with `LEVEL OFFS: 0.000000,0.000000` unless levels are
  given, and load back with no samples. Before, the file could not be loaded, because
  the loader refused the empty payload and the header lacked `LEVEL OFFS`.
- `convert` to npz keeps the requested file name.

### Security

- The npz saver writes plain arrays and the metadata as JSON, so new npz files load
  without pickle. Files written by 0.5.x and older store pickled objects: loading them
  needs `allow_pickle=True` (or `load_options={"allow_pickle": True}` for `convert`);
  without it `npz.Load` raises `ValueError`. Files written by 0.6.0 cannot be read by
  older versions.
- `Storage.deserialize` and `Storage(serialized)` no longer fall back silently to
  `pickle` when `msgpack` is not installed; they raise `ValueError` unless
  `allow_pickle=True` is passed.
- New optional extra `iqtar-secure`: with `defusedxml` installed, the iq.tar XML is
  parsed with it. Without it, DOCTYPE and ENTITY declarations are still rejected.

## [0.5.0] - 2025-10-13

### Fixed

- Absolute ISO timestamps in iq.tar files are parsed (#36).
- Dependency updates for the GitHub Actions workflows (`actions/checkout` 5,
  `actions/setup-python` 6, `actions/download-artifact` 5).

## [0.4.0] - 2025-08-13

### Added

- iq.tar meta data contains the number of samples (#32).
- Python 3.13 is supported.

### Changed

- Releases are published to PyPI with trusted publishing (#28).

### Removed

- Python 3.8.

### Fixed

- The iq.tar test files match the specification (#27).
- Whitespace in front of a timestamp is accepted.
- `meta.date` has a getter and setter (#22).

## [0.3.0] - 2024-04-23

### Added

- npz loader and saver (#18).
- Samples and reference level are part of the wv meta data (#14).

### Fixed

- `no_defaults` is forwarded to `Meta`, so iqw files are no longer read with default
  meta data (#17).

## [0.2.0] - 2024-03-05

### Added

- Samples and reference level are loaded from and stored in wv files (#11).
- README describes how to install the requirements (#12).

## [0.1.0] - 2024-02-01

### Added

- Initial version with support for ".wv", ".iqtar" and ".iqw" waveform files

[Unreleased]: https://github.com/Rohde-Schwarz/RsWaveform/compare/0.7.0...HEAD
[0.7.0]: https://github.com/Rohde-Schwarz/RsWaveform/compare/0.6.0...0.7.0
[0.6.0]: https://github.com/Rohde-Schwarz/RsWaveform/compare/0.5.0...0.6.0
[0.5.0]: https://github.com/Rohde-Schwarz/RsWaveform/compare/0.4.0...0.5.0
[0.4.0]: https://github.com/Rohde-Schwarz/RsWaveform/compare/0.3.0...0.4.0
[0.3.0]: https://github.com/Rohde-Schwarz/RsWaveform/compare/0.2.0...0.3.0
[0.2.0]: https://github.com/Rohde-Schwarz/RsWaveform/compare/0.1.0...0.2.0
[0.1.0]: https://github.com/Rohde-Schwarz/RsWaveform/releases/tag/0.1.0
