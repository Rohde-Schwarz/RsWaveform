## Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions are tagged `X.Y.Z` without a `v` prefix.

## [Unreleased]

### Breaking changes

The names that 0.7 deprecated are removed, and so are the items below. Each line names
the replacement. The steps and examples are in the "0.7 to 1.0" section of
[MIGRATION.md][migration].

- The 0.6 root names (`RsWaveform.Storage`, `ParentStorage`, `Meta`, `LoadInterface`,
  `SaveInterface`, `IndexedAccessor`, `RsWaveform.RsWaveform`, `Iqw`, `IqTar`, and the
  constants `META_WV_DEFAULTS`, `META_IQTAR_DEFAULTS` and `_KNOWN_META_KEYS`) raise an
  error when read. Use the same name from `RsWaveform.legacy`, or `Waveform`, `load` and
  `save` in new code ([MIGRATION.md][migration]).
- The old module paths (`RsWaveform.storage`, `parent_storage`, `load_interface`,
  `save_interface`, `meta` and `utility.integer_indexedproperty`) no longer give the
  removed names. Use the same name from `RsWaveform.legacy` ([MIGRATION.md][migration]).
- Assigning a root name, such as `RsWaveform.ParentStorage = ...`, no longer changes the
  legacy classes. Use `RsWaveform.legacy.rswaveform` for that assignment instead
  ([MIGRATION.md][migration]).
- The `scale` keyword of wv saves (`save`, `WvWriter`, `write_many` and `convert`) raises
  `TypeError`. Use `gain` in (0, 1], or omit it for full scale ([MIGRATION.md][migration]).
- A `bool` index such as `wf.data[True]` raises `ValueError`. Use an `int` index, such as
  `1` for `True` ([MIGRATION.md][migration]).
- `RsWaveform.utility.fake_jit` and the 0.5 helpers of `wv.Load`, such as
  `_extract_pairs`, are removed. Use `_extract_iq` for a payload hook. `fake_jit` has no
  replacement, because numba is no longer used ([MIGRATION.md][migration]).
- The alias `IntegerIndexedProperty` is removed from the root, from `RsWaveform.legacy`
  and from `RsWaveform.utility.integer_indexedproperty`. Use
  `RsWaveform.legacy.IndexedAccessor` ([MIGRATION.md][migration]).
- The `write_many` of the `wv` package is removed. Use `RsWaveform.write_many` with
  `target_format="wv"` ([MIGRATION.md][migration]).
- Type checkers reject the removed names at the package root and in the old modules.
  Use the name from `RsWaveform.legacy` ([MIGRATION.md][migration]).

### Added

- Document the public names (`docs/api.md`) and the versioning and deprecation policy
  (`docs/policy.md`). A test keeps `RsWaveform.__all__`, `dir(RsWaveform)` and the list
  in `docs/api.md` in step.
- Add `RsWaveform.registry.register_format` to register your own file format, so
  that `load`, `save` and `convert` can read and write it by name. `read_many` and
  `write_many` reject registered formats.

### Removed

- **Breaking change:** The names that 0.7 deprecated at the package root are removed:
  `RsWaveform.RsWaveform`, `Iqw`, `IqTar`, `ParentStorage`, `Storage`, `Meta`,
  `LoadInterface`, `SaveInterface`, `IndexedAccessor`, `IntegerIndexedProperty`, and the
  constants `META_WV_DEFAULTS`, `META_IQTAR_DEFAULTS` and `_KNOWN_META_KEYS`. Reading one
  as an attribute raises `AttributeError`, and `from RsWaveform import ...` raises
  `ImportError`. Both name the replacement in `RsWaveform.legacy`. Except for
  `RsWaveform`, `Iqw` and `IqTar`, which pickles of 0.6.0 name at the package root, the
  names are not bound any more: `hasattr` is false and `getattr` with a default returns
  the default. `RsWaveform.IntegerIndexedProperty` is not kept at the root; its hint
  points to `RsWaveform.legacy.IndexedAccessor`.
- **Breaking change:** The old module paths `RsWaveform.storage`, `parent_storage`,
  `load_interface`, `save_interface`, `meta` and `utility.integer_indexedproperty` no
  longer give the removed names. Reading a name from these modules raises
  `AttributeError`; importing them stays silent, and `from ... import *` binds nothing.
  Use the same name from `RsWaveform.legacy`. Old (0.6.0) pickles still load silently.
- **Breaking change:** Writes to the package root no longer reach the legacy classes.
  In 0.6.0 and 0.7, assigning `RsWaveform.ParentStorage` (and `LoadInterface`,
  `SaveInterface`, `_KNOWN_META_KEYS`, `io` or `warnings`) changed what the legacy classes
  used. Assign the name in `RsWaveform.legacy.rswaveform` instead.
- **Breaking change:** Type checkers reject the removed names at the package root and in
  the old modules.
- **Breaking change:** The `scale` keyword of wv saves (`save`, `WvWriter`,
  `write_many` and `convert`) is removed and raises `TypeError`. Use `gain` in
  (0, 1], or omit it for full scale. A `write_many` call with a wv target and an iq.tar
  target can no longer pass an iq.tar `scale`; split it into one call per format. The
  0.5.x byte reproduction (`scale=32768` with `rounding="half_even"`) has no public path.
- **Breaking change:** A `bool` index of `wf.data` and `wf.meta` (for example
  `wf.data[True]`) is removed and raises `ValueError`, like any other key that is not
  an `int`. Use an `int` index, such as `1` for `True`.
- **Breaking change:** `RsWaveform.utility.fake_jit` is removed (numba is no longer
  used). The 0.5.x helpers `wv.Load._extract_pairs`, `_fix_to_double`,
  `_extract_iq_chunks`, `_read_chunks`, `_create_regex_pattern`,
  `_get_regex_mwv_comment_tokens`, `_create_regex_mwv_comment_pattern` and
  `_extract_mwv_comments` are removed. Override `_extract_iq` for a payload hook. A
  subclass of `wv.Load` that still defines `_extract_iq_chunks` raises `TypeError`
  when the class is created.
- **Breaking change:** The alias `IntegerIndexedProperty` is removed, from the package
  root, from `RsWaveform.legacy` and from `RsWaveform.utility.integer_indexedproperty`.
  This is an exception to the frozen `RsWaveform.legacy` package: 0.7 announced the
  removal for 1.0. Use `RsWaveform.legacy.IndexedAccessor` instead.
- **Breaking change:** The `write_many` of the `wv` package is removed. Use
  `RsWaveform.write_many` with `target_format="wv"` for files of any suffix.
- The `jit` extra is removed, because numba is no longer used. `pip install
  RsWaveform[jit]` now only prints a pip warning about the unknown extra.

## [0.7.0] - 2026-12-15

RsWaveform 0.7 adds a typed API for loading and saving waveform files, with new
`Waveform`, `MultiSegmentWaveform` and `MultiChannelWaveform` types. The classes
of 0.6 move to `RsWaveform.legacy` and keep working as before. See `MIGRATION.md`
for the move to the typed API and the deprecation timeline: 0.7 warns, 1.0
removes the old root and module names, the legacy package stays frozen through
1.x and is removed in 2.0, and no 0.8 is planned.

### Added

- Add `RsWaveform.load`/`save` and `Waveform`, `MultiSegmentWaveform`,
  `MultiChannelWaveform`, `WaveformLike` at the package root, with matching
  `load` classmethods and `save` methods. A classmethod `load` returns the
  class it is called on; `Waveform.load` of a multi-part file raises
  `RsWaveformError` naming the collection to use.
- Add `Waveform` (`iq`: 1-D complex, kept without a copy, masked arrays
  rejected; `clock`: finite and above zero; `meta`: a dict) and the collections
  `MultiSegmentWaveform`/`MultiChannelWaveform`. Their parts are the read-only
  tuple `parts` (constructor `parts=` also takes a list; `Waveform.parts` is
  `(self,)`), with `len()`, iteration and integer indexing (a slice or `bool`
  index raises `TypeError`). Segments may differ in length and clock; channels
  must share one, or the constructor and `join()` raise `ValueError`. `split()`
  merges file metadata into each part; a part's own key wins. Equality is by
  value (NaN equals NaN; a nested list and tuple are not equal).
- Each format holds fixed types (wv: `Waveform`/`MultiSegmentWaveform`; iqw:
  `Waveform`; iq.tar: `Waveform`/`MultiChannelWaveform`; npz: all three).
  Loading or saving an unsupported type raises `TypeError` naming the accepted
  types, before anything is written.
- `load`/`save` take their first arguments positionally only, as a `str`, path
  or binary stream. The format comes from the suffix or `format=`
  (case-insensitive; a stream needs it); format options are passed on, an
  unknown option raises `TypeError` naming the format and its options, and
  `offset`/`count`/`dtype` are checked before the file is opened.
- A path save is atomic (a symbolic link is resolved first and stays; a
  directory raises `IsADirectoryError`). wv and iqw read non-seekable streams;
  iq.tar and npz need a seekable one. A stream save writes the same bytes as a
  path save, except iq.tar member names. wv is not sample-exact, iqw stores no
  clock.
- Add `WaveformFileError` (`RsWaveformError` and `ValueError`) for a damaged
  file or stream or a file of another format; it names the format and path and
  chains the original error (`WvParseError`/`IqTarParseError` still pass
  through; an empty wv file raises `WvParseError`, an empty iqw file loads as
  0 samples).
- `Waveform.meta` is a plain dict (typed hints live in
  `RsWaveform.model.meta_types`, not at the root); unknown keys stay in it
  (npz writes them back; wv and iq.tar drop keys they cannot store). See
  `MIGRATION.md` for the collection/part split and the wv field names.
- The sample rate is the `clock` field in every format: typed loads put no
  `clock` key in `meta`, saves write the field and ignore a `clock` key in
  `meta`, and `dataclasses.replace(w, clock=...)` changes the saved clock. A
  typed load rejects a clock that is not finite and above zero (wv:
  `WvParseError`); legacy loaders still accept such files.
- Add iq.tar `full_scale_volts`: a save without `scale` writes it as the
  `ScalingFactor` and stores the samples divided by it, so the file loads back
  with the same samples (within stored precision). `scale=` writes factor and
  samples unchanged, as in 0.6 — do not pass a loaded `full_scale_volts` as
  `scale`. A public save invents no default `UserData` (such as a 1 GHz
  `CenterFrequency`, which the legacy saver adds). See `MIGRATION.md` for the
  factor validation rules.
- Add npz `layout`/`file_meta` for collections: `load` then returns the saved
  collection type, also for one entry; files without `layout` load as before
  and an unknown `layout` warns and loads as one without. 0.6.x readers ignore
  the new members (same samples and clocks, per-entry metadata only); 0.7
  legacy readers merge `file_meta` back into every entry; legacy writers do
  not write the members. `Waveform.load` of a one-entry collection file merges
  `file_meta` without a file `clock` key. See `MIGRATION.md` for malformed
  members.
- Add `read_many(..., as_type=...)` (a model type, or `"auto"`/`None` for what
  each file holds) and model items for `write_many`, mixed with legacy items.
  Without `as_type`, `read_many` is unchanged. An unsupported type or option
  raises before the first file is read or written; `target_format` stays
  case-sensitive.
- Add `ClippingWarning`: a wv save that clips beyond full scale warns once per
  save, naming the count, the peak in times full scale and the remedy; values
  mapping to 32767/-32768 do not warn and the bytes are unchanged. It also
  comes from the legacy `save`/`tobytes`, `wv.Save` and `WvWriter`.
- Add `ClockNotStoredWarning`: saving to iqw with a clock other than 1 GHz
  warns that iqw stores no clock (a load gives 1 GHz back); save to iq.tar or
  npz to keep it.
- Add `ZeroedSamplesWarning`: a typed iq.tar save without `scale` that stores
  finite nonzero samples as 0 warns once per save, naming the factor, count
  and type; for `write_many` it comes before any target moves.
- `wf.data`/`wf.meta` support `len()`, iteration, negative indices and
  read-only slices; slice assignment and item deletion raise `TypeError`.

### Changed

- **Breaking change:** the legacy classes now live in `RsWaveform.legacy`
  (old import paths are aliases; `Storage` is also at the root). Pickles from
  0.6.0 still load silently; pickles written by 0.7 do not load in 0.6.0 or
  earlier.
- `from RsWaveform import *` now binds `load`/`save`, replacing `numpy.load`/
  `numpy.save` after `from numpy import *`. `RsWaveform.io` stays the standard
  library module, as in 0.6.0.
- The `indexedproperty` dependency is dropped; `wf.data`/`wf.meta` use
  `RsWaveform.legacy.IndexedAccessor` (out-of-range keys raise `IndexError`
  naming index and count). The getter functions behind them no longer default
  `index` to `0`.
- The legacy format classes share one load/save path per format: results,
  saved bytes, metadata and warnings are unchanged, and the protected hooks
  still work (see `MIGRATION.md`). Some private helpers are removed, so
  overrides of them are no longer called.
- `iqw.Load.load()` does not call an overridden `_extract_iq`/`_extract_data`
  (it has not since 0.6.0; 0.5.0 did); only `load_in_chunks()` still does.
- Saving iq.tar samples that are neither 1-D nor a column `(n, 1)` now raises
  `ValueError` before writing, while a `(n, 1)` column mixed with 1-D channels
  now saves. A float `load_in_chunks` window raises `TypeError` before the
  file is opened; an oversized window raises `ValueError`.
- `iqw.Load.load_in_chunks` checks its window before opening the file
  (negative `offset` raises `ValueError`; negative `samples` reads to the
  end). A failing `iqw.Save`/`npz.Save` encode leaves no file, unless
  `iqw.Save._write`/`_write_data` is overridden (then the opened file stays).
  `npz.Save` accepts a plain `dict` as `meta`; `iqw.Save` no longer reads the
  storage `meta`.
- `npz.Load` of a non-npz file raises `ValueError` ("is not an npz archive");
  an entry with non-numeric `i`/`q` values raises `TypeError` naming the
  entry; a pickled file with several entries or one empty entry now loads
  (empty entry: the 1024-zero placeholder, with a warning).
- `write_many`/`convert` stage files first and move them only after the save
  warnings, so a warning filter of `error` creates or replaces no target. A
  batch needs room for a second copy only when it stages (wv or iqw target,
  or a qualifying typed iq.tar item); interrupted staging is removed.

### Deprecated

- Reading a legacy name from the package root or an old module warns once per
  name and process (`DeprecationWarning`), naming `RsWaveform.legacy.<name>`
  or the typed API; see the table in `MIGRATION.md`. Importing `RsWaveform`/
  `RsWaveform.legacy`, `getattr`/`hasattr`/`dir`/`vars`, star imports and
  unpickling stay silent. Removed in 1.0 (unpickling aliases stay, silently);
  with `-W error`, such code fails until it imports from `RsWaveform.legacy`.
- `IntegerIndexedProperty` is replaced by `RsWaveform.legacy.IndexedAccessor`:
  reading it at the root warns once per name and process, creating one warns
  each time. Not in `__all__`; removed in 1.0.
- `bool` keys on `wf.data`/`wf.meta` still select storage 1 or 0 and now warn;
  use an `int` key (they raise in 1.0).

### Fixed

- `from RsWaveform import IntegerIndexedProperty` warned twice; now once per
  name and process, like the other moved root names.
- `typing.get_type_hints` works for the legacy class methods (it raised
  `NameError` for `Path` before, also in 0.6.0).
- Loading an encrypted `.wv` file through a `wv.Load` subclass overriding
  `_extract_iq` no longer logs a false "not decrypted" warning (now debug).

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

[migration]: https://github.com/Rohde-Schwarz/RsWaveform/blob/main/MIGRATION.md
