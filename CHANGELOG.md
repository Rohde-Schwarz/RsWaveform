## Changelog

### 0.7.0 (unreleased)

`MIGRATION.md` explains how to move from the 0.6 classes to the typed API.

#### Breaking changes and behavior changes

- npz files saved by the typed `save` from a `MultiSegmentWaveform` or
  `MultiChannelWaveform` keep the file metadata in the new member `file_meta` (see
  "npz files record what a collection is" under Added), not in every entry. The legacy
  readers of this version (`npz.Load`, `convert`, `read_many` and the `RsWaveform`
  class) merge it back into every entry when the file has a known `layout`, the keys of
  the entry on top and without a `clock` key of the file, so they see the metadata that
  a legacy file holds. Readers of 0.6.x ignore the new members: they read the same
  samples and clocks, but see only the metadata of each part, for example not the
  `comment` or the `center_frequency` of a collection that came from an iq.tar file.
  Files without `layout` and the files of the legacy writers are unchanged.
- The old import paths and root names of the legacy classes emit a `DeprecationWarning`
  from this release on, see "Deprecated". Code that runs with `-W error` or a warning
  filter `error::DeprecationWarning` fails until it imports the classes from
  `RsWaveform.legacy`.

#### Added

- Typed metadata model in `RsWaveform.model`; the metadata types are not exported from
  the package root. Adds
  `typing_extensions>=4.13` as a runtime dependency. Its multi-segment wv type names
  `filename`, which the saver writes as `MWV_SEGMENT_FILES`. The wv type names `rms`
  and `peak` and a `marker_mode` dict (keys 1 to 4, or int-like strings such as `"1"`);
  the legacy `level_offs` and `marker_mode_1` to `marker_mode_4` keys are still accepted
  when mapping from `Meta`. `level_offs` may also be spelled `level offs`; as in the
  saver, `level_offs` takes precedence when its key is present.
- `Waveform` dataclass in `RsWaveform.model` (also exported from the package root, see
  the public typed load and save below): one
  segment with `iq` (a 1-D complex array, kept without a copy; masked arrays are
  rejected), `clock` (finite and above zero, stored as given) and `meta` (a dict).
  Equality compares values and does not raise on arrays, including arrays nested in
  containers; NaN equals NaN in float, complex and numpy inexact values and arrays, and
  lists and tuples are equal only with the same concrete type. Clocks compare as float64
  values, `float(a) == float(b)`, the same rule as the channel check.
- `MultiSegmentWaveform` and `MultiChannelWaveform` in `RsWaveform.model` (also exported
  from the package root, see the public typed load and save below). Both hold the
  `Waveform` parts in the read-only attribute `parts`, a dataclass field (a tuple; the
  constructor takes a list or a tuple), and the file
  metadata, and they support `len()`, iteration and integer indexing; a slice or a
  `bool` index raises `TypeError`. Segments may differ in length and clock. Channels
  must share one length and one clock, compared as float64 values; `join()` and the
  constructor raise `ValueError` on a mismatch. `split()` merges the file metadata into
  each part, and a key the part already holds wins.
- Private format adapter registry in `RsWaveform._registry`, not exported; the public
  `load` and `save` look the formats up in it. A `FormatAdapter` holds the `decode`, `encode` and `read_meta`
  functions of one format and the model types it accepts; an unknown format name raises
  the same `ValueError` as the format lookup in `convert()`.
- `WaveformLike` protocol in `RsWaveform.model` (also exported from the package root): a
  structural type with a read-only `parts` member that `Waveform`,
  `MultiSegmentWaveform` and `MultiChannelWaveform` satisfy (a property on `Waveform`,
  a dataclass field on the collections). `Waveform.parts` is a tuple that holds only the
  waveform itself. Typing tests check the protocol and that `join()` returns the class
  it is called on.
- `wf.data` and `wf.meta` support `len()`, iteration, negative indices and read-only
  slices, with or without a step (`wf.data[0:2]` returns a list). Slice assignment and
  item deletion raise `TypeError`.
- Internal `RsWaveform._legacy_view.legacy_view`, used by the legacy classes and adapters: builds the
  legacy `ParentStorage` and `Storage` objects from a `Waveform`, `MultiSegmentWaveform`
  or `MultiChannelWaveform`. The samples are the same arrays, not copies, and the `Meta`
  objects are built through the typed-meta mapping.
- Internal iq.tar adapter `RsWaveform.iqtar._model`, used by `iqtar.Load`,
  `iqtar.Save` and the public `load` and `save`: `decode` reads a `Waveform` or a
  `MultiChannelWaveform` (with an `offset`/`count` window for one channel), `encode`
  writes either, and `read_meta` reads the metadata only. With a `scale` argument, or
  with a `full_scale_volts` of 1 or none, the bytes equal those of the legacy saver for
  the same content. Otherwise `encode` writes `full_scale_volts` as the `ScalingFactor`
  and stores the samples divided by it, so a decoded file encodes to a file that decodes
  to the same samples within the precision of the stored samples (float32 for float32
  and integer payloads), not with the factor applied twice. A `full_scale_volts` that
  is not a positive, finite number, that is 0 or infinite at the precision of the
  samples (such as one above the float32 maximum for `complex64`), or that makes a
  finite sample overflow the type of the samples or the stored type, raises `ValueError`
  before anything is written; one that is neither a real number nor a numeric text
  raises `TypeError`. The stored type is checked per value, not per factor, because a
  float32 payload can hold `complex128` samples divided by a factor beyond the float32
  range. A file whose factor and values need `complex128` loads correctly only at
  `complex128`: a load at `complex64` multiplies at float32 precision and can give
  infinite or NaN samples for it. Finite nonzero samples that the division makes too
  small for the stored type are stored as 0 with a `ZeroedSamplesWarning` (a
  `UserWarning`, new in `RsWaveform.errors`, and in `RsWaveform.__all__`) that names
  `full_scale_volts`, their count and the type; it comes once per save, and for
  `write_many` before any target moves. Such a save also makes `write_many` stage the
  whole batch before it moves the first file, even for a batch of iq.tar and npz
  targets, when an iq.tar model object with a `full_scale_volts` above 1 and no
  `scale` is in it (only such a save can store values as 0); the batch then needs
  room for a second copy of all files until the call ends (see the `write_many`
  staging entry below). The legacy savers always pass `scale`, so their files are
  unchanged. The
  window uses the shared `offset` and `count` rule: a `bool` is rejected with
  `TypeError`, whereas the unchanged
  `load_in_chunks` reads `True` as 1. A value too large for a file position raises
  `ValueError` that names it, and a window past the end of the data is shorter. A file
  whose `Clock` is zero or negative does not load through the adapter, because a
  `Waveform` needs a clock above zero; the existing loader still accepts it. `encode`
  reads only the keys that the file holds and ignores all others, as the existing saver
  does, so keys of other formats cannot fail a save; the legacy name `scalingfactor` is
  not read, only `full_scale_volts`. A `bool` for `full_scale_volts` or `scale` raises
  `TypeError` (the existing saver writes `True` as 1 V); a numeric text such as `"2"` is
  still accepted, as in the existing saver.
- Internal iqw and npz format adapters (`RsWaveform.iqw._model`, `RsWaveform.npz._model`),
  used by the existing classes and the public `load` and `save`. They read and write the typed model: iqw takes a
  `Waveform`; npz takes a `Waveform`, `MultiSegmentWaveform` or `MultiChannelWaveform`.
  They produce the same bytes and values as the existing `iqw` and `npz` loaders and
  savers, and reject a wrong type with a `TypeError` that names the accepted types. The
  npz adapter raises `ValueError` for an entry that it cannot read and names its index;
  `decode_entries` reports every entry by its index instead. Files whose stored clock
  is 0 or null do not load through the adapter, because a `Waveform` needs a finite
  clock above zero; the existing loader still accepts them. For such an entry (also
  one with two-dimensional samples), `decode_entries` keeps the samples and metadata
  as stored in the `stored` field of its result, and for an entry that the existing
  loader skips it gives the `warning` text that the loader logs, and every entry
  without samples has a `SkipReason` code in `reason`. A split entry whose `i` or `q`
  array holds no numbers (object, text or datetime) is a different case: the existing
  loader raises `TypeError` there, while the adapter skips the entry with the code
  `NOT_NUMBERS`, logs nothing, and raises `ValueError` from `decode` and `read_meta`.
  A caller that wants the existing behavior raises `TypeError` for that code.
  The npz adapter stores metadata keys as they are and renames none. The shared
  `offset` and `count` rule accepts None for either value and rejects a `bool` or a
  negative number. The iqw adapter raises `ValueError` that names the argument for an
  `offset` or `count` that is too large for a file position.
- Internal wv format adapter (`RsWaveform.wv._model`), used by `wv.Load`, `wv.Save` and the public `load` and
  `save`. It
  reads a wv file into a `Waveform` (one segment) or a `MultiSegmentWaveform`, and
  writes either. It runs the existing `wv.Load` and `wv.Save`, so samples and bytes are
  the same as with the existing classes for every option (`gain`, `scale`, `rounding`,
  `dtype`, `strict`, `offset` and `count`), and the payload codec of an encrypted file
  is looked up through `get_codec` on every call. The `extract_iq` and `prepare_data`
  hooks replace the payload decode and encode like an override of
  `Load._extract_iq` and `Save._prepare_data`. Differences from the existing classes:
  a file whose CLOCK is not a finite number above zero raises `WvParseError`, because a
  `Waveform` needs a valid clock (the existing loader accepts it); the clock is
  `Waveform.clock` and not in `meta`; in a multi-segment file the keys of the whole file
  are the metadata of the collection. `offset` and `count` follow the shared window
  rule: None means 0 and "to the end", and a `bool` or a float is rejected with
  `TypeError`, which the existing `load_in_chunks` accepted (`True` as 1, a float
  offset such as `1.0`). An `offset` without a `count` is allowed: the adapter decodes
  the whole file with `Load.load` and cuts the first `offset` samples, so the metadata
  (`control_list`, `encryption_flag`) is that of the full decode and a `complex128` or
  an encrypted file works. A window with a `count` is decoded as `complex64` only, for
  a file with one segment that is not encrypted, as in `load_in_chunks`. An
  `extract_iq` hook must return a one-dimensional complex numpy array; the existing
  `Load` accepted any return value.
- Public typed load and save. `RsWaveform.load(source)` reads a wv, iqw, iq.tar or npz
  file and returns what it holds: a `Waveform`, a `MultiSegmentWaveform` or a
  `MultiChannelWaveform` (the return type is that union, so `save` accepts it and
  `isinstance` or `match` narrows it). `RsWaveform.save(waveform, target)` writes any of
  them. `source`, `waveform` and `target` are positional-only. The source or target is
  a `str`, a path or a binary stream; the format comes from the suffix or from
  `format=` (a stream needs it; the name is case-insensitive), and the options of the
  format (`dtype`, `strict`, `offset`, `count`, `gain` and so on) are passed on. An
  option that the format does not know raises `TypeError` naming the format and
  listing its options. Only the documented options of each format are public: the
  hooks and handles that the legacy classes pass to the adapters (`extract_iq`,
  `extract_iq_chunks`, `prepare_data` and the names that start with an underscore) are
  neither accepted nor listed. The values of `offset`, `count` and `dtype` are checked
  before the file is opened, so a bad value raises `ValueError` or `TypeError` and is
  not reported as an unreadable file. A path is written atomically through a staged file; a symbolic
  link is resolved first, so the file behind it is replaced and the link stays, and a
  directory as the target raises `IsADirectoryError`. Binary file-like objects (`io.BytesIO`, files opened
  with `"rb"` or `"wb"`) work for every format; a stream has no file name, so `format=`
  is required. wv and iqw can read a stream that cannot seek, iq.tar and npz cannot
  (`io.UnsupportedOperation`; read the data into an `io.BytesIO` first). A save to a
  stream writes the bytes of a save to a path, except that iq.tar member names come
  from the file name. A wv round trip is not sample-exact (int16), and iqw stores no
  clock. The classmethods `Waveform.load`, `MultiSegmentWaveform.load` and
  `MultiChannelWaveform.load` return the class they are called on, and the methods
  `save` write the object. `Waveform.load` of a file with several segments or channels
  raises `RsWaveformError` with a hint to the collection to use, and a format that
  cannot hold the requested type raises `TypeError`. `load`, `save`, `Waveform`,
  `MultiSegmentWaveform`, `MultiChannelWaveform` and `WaveformLike` are in
  `RsWaveform.__all__`; the metadata types stay internal. `WaveformLike` has a `save`
  method. A damaged file or stream that the decoder of the format cannot read (or one of
  another format) raises the new `WaveformFileError`, a `RsWaveformError` and
  `ValueError` that names the format and the path and chains the original error;
  `WvParseError` and `IqTarParseError` still pass through, and an empty wv file raises
  `WvParseError`. An iqw file has no header: an empty file loads as a waveform with 0
  samples, other bytes load as samples when their size fits, and a size that does not
  fit raises `WaveformFileError`. The root
  name `RsWaveform.io` stays the standard library module, as in 0.6.0, and the
  implementation module is private (`RsWaveform._io`); `load` and `save` report
  `RsWaveform` as their module. `from RsWaveform import *` now binds `load` and `save`,
  which replace `numpy.load` and `numpy.save` after `from numpy import *`. The legacy
  classes are unchanged. Migration note: an iq.tar written by the public `save` holds
  only the metadata keys the waveform has, while the legacy `Save` adds default
  `UserData` such as `CenterFrequency` (1 GHz); a file saved through the public API
  after a load is therefore smaller and invents no values.
- Typed loads of collections and the `clock` key. The parts of a collection are the
  read-only attribute `parts` (a tuple); it is a dataclass field, and only
  `Waveform.parts` is a property. The constructor keyword is `parts=`.
  The format decides how a file with one part is split when it is loaded as a
  collection (`MultiSegmentWaveform.load` or `MultiChannelWaveform.load`), so that it
  looks like a file with several parts of the same format: a wv segment keeps `comment`,
  `rms` and `peak` on the part and the other keys on the collection, an npz entry keeps
  all its metadata on the part, and iq.tar keeps all metadata on the collection. The
  sample rate is the field `clock` of a waveform in every format: a typed load of an
  iq.tar or npz file no longer puts a `clock` key in `meta`, as for wv. `read_meta` still
  returns the key `clock`. A save writes the field, so `dataclasses.replace(w, clock=...)`
  changes the saved clock and leaves no stale copy in `meta`; a `clock` key that a
  caller puts in `meta` is ignored on save. The legacy classes are unchanged: the legacy
  `Meta` of an iq.tar or npz load keeps its `clock` key at its place, and the saved
  bytes are the same. A file that the public `save` wrote after an npz load writes the
  `clock` key after the other keys of the entry.
- Bulk calls with model objects. `read_many(..., as_type=...)` (keyword-only) returns
  model objects instead of `ParentStorage`: a model type loads every file as that type,
  and `"auto"` or `None` gives what each file holds, as `load` does. Files are read by
  the public `load`, and a type or option that a format cannot take raises `TypeError`
  or `ValueError` before the first file is read. Without `as_type` the legacy loaders
  and the result are unchanged. `write_many` accepts `Waveform`, `MultiSegmentWaveform`
  and `MultiChannelWaveform` items next to the legacy items, also in one mixed list; a
  model object has the bytes of a single `save` and is staged with the other files, so
  the save warnings are emitted before any target is touched (clipping and values
  stored as 0 merge into one warning each for the call; a dropped clock warns once
  per distinct clock)
  (with the filter `error` no file is created or replaced), and a format that cannot
  hold its type raises `TypeError` before the first file is written. Files written
  from legacy items keep their bytes, and so do the error and warning behavior of both
  functions; the only change is that the `ValueError` for an invalid item now names the
  model types too. A model object goes through the typed `save`, so a
  `MultiSegmentWaveform` or `MultiChannelWaveform` written to npz by `write_many` has
  the `layout` and `file_meta` members, and `read_many(..., as_type="auto")` returns
  the same collection type for it; a `Waveform` and every legacy item are written as
  plain entries, so one mixed call can write npz files with and without the members.
  `target_format` stays case-sensitive, unlike `format` of `load` and `save`.
- npz files record what a collection is. `save` writes two optional members for a
  `MultiSegmentWaveform` or `MultiChannelWaveform`: `layout` (`segments` or `channels`)
  and `file_meta` (the file metadata, as JSON text like the entry metadata). `load`
  without `as_type` then returns the same collection type, also for a file with one
  entry, with its file metadata on the collection and only the metadata of its own
  part on each entry. An explicit `as_type` still wins and is checked (channels need
  equal lengths and clocks); `Waveform.load` of a collection with one entry merges the
  file metadata into the waveform, without a `clock` key of the file (the clock is the
  field of the waveform). A `clock` key of the file metadata is never the clock of a
  part, also not for a part with the default clock, so the typed and the legacy readers
  give each part the same clock. A file without `layout` loads as before, and an
  unknown `layout` value gives a `UserWarning` and loads like a file without one. A
  member `layout` or `file_meta` that is not an array, and a `file_meta` that is not one
  text value of at most 64 Mi characters, makes `load` raise `WaveformFileError`.
  A `Waveform` is saved as before. The legacy writers (`npz.Save`, `convert`, and
  `write_many` for legacy items such as `WaveformItem`, `RsWaveform` and
  `ParentStorage`) do not write the members, so their files are byte for byte what
  they were. Only the typed `save` writes them, and `write_many` uses it for model
  objects.
- `MIGRATION.md` is a guide from the 0.6 classes to the typed API: load and save,
  collections, metadata, bulk calls, warnings, `scale` versus `gain` and
  `full_scale_volts`, pickles, the deprecation timeline with every old name and its
  replacement, and the subclass hooks and codec contract that stay. The README has a
  quick start with the typed API, and the legacy examples show their results as
  comments. A test runs the code examples of both and checks every deprecated name of
  the migration table.

#### Changed

- Importing the package root no longer imports the typed model, `load` and `save`, or
  the bulk functions; reading `Waveform`, `MultiSegmentWaveform`,
  `MultiChannelWaveform`, `WaveformLike`, `load`, `save`, `read_many`, `write_many` or
  `WaveformItem` at the root imports them on first use, as does reading
  `RsWaveform.wv.write_many` or the `model`, `bulk`, `_io`, `_registry`, `_types` or
  `_window` submodule attributes. The names, their identities, `__all__`, `dir()`
  output, star imports, pickling and the deprecation warnings are as before,
  including submodule attributes read before any typed name. Two differences stay:
  a lazy name is absent from `vars()` until first read (`hasattr` counts as a read
  and imports it), and `del RsWaveform.Waveform` followed by a read imports and
  restores the name instead of raising `AttributeError`.
- The `indexedproperty` dependency is dropped. `wf.data` and `wf.meta` use the new
  `RsWaveform.legacy.IndexedAccessor`. Out-of-range keys still raise
  `IndexError`, with a message that includes the index and the number of items.
- The getter functions behind `wf.data` and `wf.meta` no longer default `index` to `0`.
  Call them with an explicit index.
- `iqtar.Load` and `iqtar.Save` now decode and encode through the internal iq.tar adapter
  and wrap the result as `ParentStorage` and `Storage` objects; the old read and write
  code is removed. Samples, saved bytes, metadata values and their key order, metadata
  defaults, the pickle and npz bytes of loaded metadata, and the legacy options stay the
  same (a `bool` for `scale`, `samples` or `offset` is still read as 0 or 1, and `None`
  there still raises `TypeError`). A subclass that overrides a helper of the XML or
  archive reading (`_split_data_via_tags`, `_extract_meta`, `_open_member`) or of the XML
  writing (`_build_xml`, `_write_comment`, `_write_overhead` and the other `_write_*`
  helpers) still controls `load`, `load_in_chunks` and `save`. The private `Load._read`,
  `_read_in_chunks`, `_decode` and `Save._write` are gone, so an override of them is no
  longer called. These cases differ:
  - Saving samples that are not a vector (shape `(n,)`) or a column (shape `(n, 1)`) now
    raises `ValueError("samples must be one-dimensional")` before anything is written.
    This includes a row vector of shape `(1, n)` and a `(2, 4)` array. The old saver
    wrote `Samples` as the first dimension and all values flattened in C order. Such a
    file loads in non-strict mode with an `IqTarSpecWarning` and returns every sample
    flattened; `strict=True` raises `IqTarParseError`.
  - A `(n, 1)` column mixed with one-dimensional channels in a multichannel save now
    saves. It raised `ValueError` before.
  - A float window value for `load_in_chunks` raises
    `TypeError("offset must be an int, got float")` before the file is opened, so a
    damaged or non-tar file with a float window gives `TypeError` instead of
    `IqTarParseError` or `tarfile.ReadError`. A numpy integer window value too large for
    a file position raises `ValueError`; it overflowed before, with a `RuntimeWarning`
    and then wrong or empty data or a `MemoryError`. A Python `int` that is too large
    raises `ValueError` instead of `OverflowError`.
  - The warning for a save without a clock (the default clock) and the numpy
    `RuntimeWarning` for samples that are NaN in a file with a `ScalingFactor` other than
    1 now report `iqtar/_model.py` instead of `iqtar/save.py` or `iqtar/load.py`. Text
    and category are the same.
  - If a save has more than one defect, the error that is raised can differ: the shape
    of the samples and the clock are checked before the text of the XML. The type stays
    `ValueError`.
- Type checkers see the item types of `wf.data` (`np.ndarray`) and `wf.meta` (`Meta`)
  when reading. Item assignment is not checked against the type.
- The legacy classes (`RsWaveform`, `Iqw`, `IqTar`, `ParentStorage`, `Storage`, `Meta`
  with its submodules, `LoadInterface`, `SaveInterface`, `IndexedAccessor` and
  `IntegerIndexedProperty`) now live in the new package `RsWaveform.legacy`. The old
  import paths (`RsWaveform.storage`, `RsWaveform.parent_storage`, `RsWaveform.meta` and
  its submodules, `RsWaveform.load_interface`, `RsWaveform.save_interface` and
  `RsWaveform.utility.integer_indexedproperty`) are aliases of the same objects; reading
  a name through them is deprecated, see "Deprecated". `RsWaveform.utility.indexed_access`
  is not in 0.6.0; it also resolves to `RsWaveform.legacy.IndexedAccessor`, it emits no
  warning, and it is no part of the compatibility promise.
  `RsWaveform.Storage` is now available at the package root, as the other legacy names
  already were. Pickles written
  by 0.6.0 still load. Pickles written from now on name the `RsWaveform.legacy` module
  paths and do not load in 0.6.0 or earlier. Every name of the 0.6.0 package root
  stays available, including `META_WV_DEFAULTS`, `META_IQTAR_DEFAULTS` and
  `_KNOWN_META_KEYS`. Assigning to an old module or to `RsWaveform.ParentStorage`,
  `LoadInterface`, `SaveInterface`, `_KNOWN_META_KEYS`, `io` or `warnings` still changes
  what the legacy classes do, as before the move. `vars()` of an old module lists the
  names of the classes, and `unittest.mock.patch` and pytest's `monkeypatch` undo
  exactly as before, in any order. Writes into `vars()` of an old module, such as
  `mock.patch.dict(vars(module), ...)` and `monkeypatch.setitem(vars(module), ...)`,
  take effect and are restored. Four small differences remain: `vars()` of an old
  module returns a `dict` subclass, not a plain `dict` (`copy.copy` of it gives a
  plain `dict`); it is refreshed on each call, so a dictionary kept from an earlier
  call does not follow later writes; `type(module).__name__` of an old module is
  `_AliasModule`, which error messages show; and the old paths are slower than a plain
  module: an attribute read takes about 0.3 microseconds instead of 0.02 (roughly 12
  to 15 times) and `vars()` about 3 to 4 microseconds (roughly 70 to 130 times).
- The deprecation message of `IntegerIndexedProperty` now names
  `RsWaveform.legacy.IndexedAccessor`.
- `wv.Load` and `wv.Save` now decode and encode through the wv format adapter, so
  there is one load and one save path. Results, written bytes, the key order of `Meta`,
  messages and the source file that each warning points at are unchanged. The protected
  helpers still take effect when a subclass overrides them, and a `super()` call works,
  including `_decode_waveform`, `_decode_chunk` and `Save._prepare`. The adapter's
  `decode` gained an `extract_iq_chunks` keyword.
- `iqw.Load`, `iqw.Save`, `npz.Load` and `npz.Save` now read and write through the iqw
  and npz adapters, and the duplicate decode and encode code is removed. Files and
  results are the same, `iqw.Save._prepare_data` still controls encoding, and every
  warning keeps its category, text and caller. `iqw.Load.load()` does not call an
  overridden `_extract_iq` or `_extract_data`; it has not since 0.6.0, and 0.5.0 did.
  Only `iqw.Load.load_in_chunks()` still calls the overrides. These differences remain:
  - `iqw.Load.load_in_chunks` checks the window before it opens the file, so an
    argument error now comes before `FileNotFoundError`. A negative `offset` raises
    `ValueError` (it raised `OSError` for a path, and a stream ignored it). A negative
    `samples` reads to the end of the file for a path and for every stream; before,
    only an in-memory stream did, and a path or a buffered stream raised
    `ValueError`. A float, a string or `None` raises `TypeError` with a new message. A
    `bool` counts as an integer, as before. A `samples` that is larger than the file
    reads the samples that exist, where a huge value raised `MemoryError` or
    `OverflowError` before. `offset=0.0` on a stream that cannot seek raises
    `TypeError`; it skipped nothing before.
  - Any failing encode of `iqw.Save` and `npz.Save` (a failing or not callable
    `_prepare_data`, data that cannot be stored) leaves no file behind. A file
    that was created before the failure used to stay, empty or partial.
  - `npz.Save` accepts a storage whose `meta` is a plain `dict` (it raised
    `AttributeError`), and `iqw.Save` no longer reads the `meta` of the storage.
  - `npz.Load` of a file that is not an npz archive (a `.npy` file, a pickled list
    or dict) raises `ValueError` with the message "is not an npz archive". It raised
    `AttributeError`, `TypeError` or "not compliant to data schema", and a pickled
    dict with a `storages` key loaded.
  - `npz.Load` of an entry whose `i` or `q` values are not numbers raises
    `TypeError("File ... entry N cannot be read: ...")`, where numpy raised its own
    `TypeError` or `DTypePromotionError`. The warnings for later entries are logged
    before the error, and the error of a later entry can be raised first.
  - `npz.Load` of a pickled file with several entries, or with one empty entry,
    now loads: the empty entry is the placeholder of 1024 zeros, with a warning. It
    raised "not compliant to data schema" or an error about an ambiguous truth value.
    A pickled file with no entry raises "not compliant to data schema" (it raised the
    error about an ambiguous truth value).
  - The warnings of `npz.Load` are logged by the same logger
    (`RsWaveform.npz.load`, also available as `RsWaveform.npz.load.LOGGER`) from
    another place, so the `pathname`, `funcName` and `lineno` of the records differ.
  - These protected names are removed: `npz.Load._samples`, `_read_objects`,
    `_read_entries` and `_read_legacy_entries`. A subclass that overrides one of
    them is no longer called; `load`, `load_in_chunks` and `load_meta` of `npz.Load`
    still call each other as before.
  - `iqw.Save._write` and `_write_data` still exist. `save` calls them when a subclass
    overrides one of them, as before, and then the file is opened before the first
    storage is encoded: a failing `_prepare_data` leaves an empty or partial file, as
    it did. Without an override, `save` writes through the adapter and leaves no
    file behind.
    The module helpers `iqw.load._skip`, `npz.load._as_dtype`, `_combine` and
    `_complex_entry`, and `npz.save._complex_samples`, are removed as well.
- A wv save that clips samples now emits a `ClippingWarning` (a `UserWarning`, new in
  `RsWaveform.errors`, and in `RsWaveform.__all__`). Before, `np.clip` hid it. The
  warning names the number of clipped values (I and Q counted separately), the largest
  magnitude in times full scale (up to six significant digits, never with an
  exponent), and the remedy: a gain below 1, or scaling the waveform down by at
  least a factor that is rounded up to two decimals, so that factor is always enough.
  It is emitted once per call of the public `RsWaveform.save` and
  `Waveform.save` / `MultiSegmentWaveform.save`, `wv.Save.save`, the `save` and
  `tobytes` methods of the legacy classes, the wv adapter `encode`,
  `formats.encode_int16_iq`, `write_many` and `convert`, and once per `WvWriter` when
  it closes. It points at the line that calls the public function or method, not at a
  line inside the package; a `WvWriter` in a `with` block points at the `with` line.
  A value is clipped when its code, after the gain and the rounding, lies beyond the
  int16 range, so a value that maps to 32767 or -32768 does not warn. The bytes of
  the file are unchanged. The check keeps only the values beyond the range, so a save
  in which only a few values clip takes about the memory and the time of one that
  does not; a save in which most values clip takes more memory. To silence it:
  `warnings.filterwarnings("ignore", category=ClippingWarning)`.
- A save to iqw whose clock is not 1 GHz, the clock that a loaded iqw file has, now
  emits a `ClockNotStoredWarning` (a `UserWarning`, new in `RsWaveform.errors`, and in
  `RsWaveform.__all__`), because iqw stores no clock. The message names the clock and
  suggests iq.tar or npz. It is emitted by the same entry points as above that write
  iqw, once per call and clock, and a lossless round trip stays silent. Any clock that
  `float()` converts to a finite number counts (numpy scalars, `Fraction`, `Decimal`,
  ints). A NaN or infinite clock, a `bool` or numpy bool (also as a 0-d array), a
  string, a complex number, an array, and any value whose `float()` fails with any
  exception stay silent, and a complex clock raises no `ComplexWarning`. The bytes are
  unchanged. To silence it:
  `warnings.filterwarnings("ignore", category=ClockNotStoredWarning)`.
- A typed iq.tar save without `scale` whose division by `full_scale_volts` stores
  finite nonzero samples as 0 now emits a `ZeroedSamplesWarning` instead of a plain
  `UserWarning` (a `UserWarning`, new in `RsWaveform.errors`, and in
  `RsWaveform.__all__`); see the iq.tar adapter entry above. To silence it:
  `warnings.filterwarnings("ignore", category=ZeroedSamplesWarning)`. All three
  warning classes import from the root: `from RsWaveform import ClippingWarning,
  ClockNotStoredWarning, ZeroedSamplesWarning`.
- The root `__all__` now ends with `ClippingWarning`, `ClockNotStoredWarning` and
  `ZeroedSamplesWarning`. The contract test of the root names
  (`tests/test_legacy_root_compat.py`) pinned the list of 0.6.0 plus the public model
  names; it now expects these three names after them, and the order of the earlier
  names is unchanged. The classes are also in the API documentation.
- `write_many` and `convert` now write each file to a staging directory first and move
  the files to their targets after the save warnings are emitted. With a warning
  filter set to `error`, the call raises and no target is created or replaced, as for
  a single save. Before, the files were moved one by one as they were written. A file
  that cannot be written or moved is still reported in `WriteManyError`, and the
  others are written.
  - `write_many` stages the files only when a target is a wv or an iqw file, or an
    iq.tar file of a model object without `scale` whose `full_scale_volts` is above 1
    (only such a save can store values as 0 and warn). A batch of iq.tar and npz
    targets without such an item moves each file as soon as it is written, as before.
    A batch with a wv or iqw target, or with such an iq.tar item, needs room for a
    second copy of all files until the call ends, on the file system of each target,
    and an overwritten target is kept until its replacement is moved.
  - When the call is stopped by `KeyboardInterrupt` or any other exception, all
    staging directories are removed before the exception leaves the call, and no
    `ResourceWarning` is emitted. A file that was already moved stays written; a file
    that was not yet moved is not written. Before, an interrupt could leave
    `.rswaveform-*` staging directories next to the targets.
- `RsWaveform.legacy.meta.defaults.DEFAULT_CLOCK_HZ` names the default clock of 1 GHz
  that was a private constant and a literal before. The npz adapter uses it too.

#### Deprecated

- The old import paths of the legacy classes are deprecated and will be removed in 1.0.
  Reading `RsWaveform`, `Iqw`, `IqTar`, `ParentStorage`, `Storage`, `Meta`,
  `LoadInterface`, `SaveInterface` or `IndexedAccessor` from the package root
  (`RsWaveform.Iqw`, `from RsWaveform import Iqw`), or any name from the old modules
  `RsWaveform.storage`, `RsWaveform.parent_storage`, `RsWaveform.meta` and its
  submodules, `RsWaveform.load_interface`, `RsWaveform.save_interface` and
  `RsWaveform.utility.integer_indexedproperty`, emits a `DeprecationWarning` once per
  name and process. The warning points at the line that
  reads the name and names the replacement: `RsWaveform.legacy.<name>`, or
  `RsWaveform.load` and `RsWaveform.save` with `Waveform`, `MultiSegmentWaveform` and
  `MultiChannelWaveform` for new code. Importing `RsWaveform` and `RsWaveform.legacy` is
  silent. Loading a pickle written by 0.6.0, `getattr`, `hasattr`, `dir`, `vars` and
  `from X import *` do not warn, and the 1.0 release keeps the aliases for unpickling.
  The root constants `META_WV_DEFAULTS` and `META_IQTAR_DEFAULTS` warn the same way and
  name `RsWaveform.legacy.meta.defaults` as their new home. `_KNOWN_META_KEYS` is
  private and now lives in `RsWaveform.legacy.rswaveform`; reading it from the root
  warns, and assigning it on the root still changes the spelling check. These three
  root names are removed in 1.0 without an alias.
- `RsWaveform.utility.integer_indexedproperty.IntegerIndexedProperty` is replaced by
  `IndexedAccessor`. Reading the name from the package root emits a
  `DeprecationWarning` once per name and process; creating an
  `IntegerIndexedProperty` warns on each creation. The name is not in `__all__`. It is
  removed in 1.0.
- `bool` keys on `wf.data` and `wf.meta` still select storage 1 or 0 as in 0.5.x, and now
  emit a `DeprecationWarning`. In 1.0 they raise `ValueError`; use an int.

#### Fixed

- `from RsWaveform import IntegerIndexedProperty` emitted its `DeprecationWarning`
  twice. The name now warns once per name and process, like the other moved root
  names, and reads through `getattr` or `hasattr` stay silent.
- `typing.get_type_hints` works for the methods of the legacy classes. It raised
  `NameError` for `Path` before (also in 0.6.0), because the name was imported only for
  type checkers.
- Loading an encrypted `.wv` through a `wv.Load` subclass that overrides `_extract_iq` no
  longer logs a warning that the payload is not decrypted. The core cannot tell whether the
  override decrypts, so the message is now a debug record.

#### Performance

One cost against 0.6.0, measured in a release acceptance run with 1M complex samples:

- `import RsWaveform` takes about 15 to 25 ms longer than in 0.6.0.

### 0.6.0 (2026-12-02)

#### Breaking changes and behavior changes

Read this list before upgrading from 0.5.x. Each item names the workaround.

- Python 3.9 is no longer supported.
- Saving without a clock still writes the 1 GHz default, as 0.5.x did, but now emits a
  `UserWarning` once per save call (`no clock set; writing the default 1 GHz clock`). Set
  `meta["clock"]` to write the clock you mean. Invalid clock values raise `ValueError` and
  write no file: a value that is not a finite number above zero (strings included), and a
  `clock` key that was deleted or set to `None`.
- The default full scale of `save()` is 32767 instead of 32768, so every default wv save
  writes different sample codes. For the 0.5.x sample codes, use `save(..., scale=32768,
  rounding="half_even")`; `scale` is deprecated (see Deprecated). This recipe reproduces
  the 0.5.x sample codes from the original float input (`codes / 32768`). The whole file
  can differ, because LEVEL OFFS, padding and DATE are not reproduced. Re-saving data loaded
  from a 0.5.x file shifts the codes by 1 LSB, because the loader already applies the
  32767 full scale. `Iqw` and `IqTar` write the samples unchanged.
- npz files are written as plain arrays and JSON meta data. 0.5.x and older versions
  cannot read them, and 0.6.0 refuses old pickled npz files unless you pass
  `allow_pickle=True` (also through `RsWaveform(..., load_options={"allow_pickle":
  True})`, `load_in_chunks(..., allow_pickle=True)`, `load_meta` and `frombytes`).
- npz stores the samples losslessly as complex arrays (`iq_<n>`, format
  `rswaveform-npz-3`). The default `dtype` used to be float16, which rounded every sample,
  so npz files are larger than before. Files in the earlier split layout (`i_<n>`/`q_<n>`,
  `rswaveform-npz-2`) and 0.5.x files still load, with their stored precision. To write the
  float16 layout again, set `dtype=np.float16` on the saver; it writes `rswaveform-npz-2`.
- Bulk: `write_many` and `read_many` select the format with `target_format=`, as
  `convert` does. `write_many` takes `(path, item)` pairs or a mapping from path to item,
  where an item is a `WaveformItem` (`{"data": samples, "meta": {...}}`) or a waveform
  instance. The tuples `(path, samples[, meta])` and the common meta keywords, such as
  `clock=`, `date=` and `format=`, are removed: put the meta data in each item. Unknown
  keywords raise `TypeError`. The wv `write_many` alias raises `TypeError` for
  `target_format`.
- `Storage(serialized)` and `Storage.deserialize` need `msgpack` or `allow_pickle=True`.
- iq.tar: multichannel data are read and written interleaved by time, as specified.
  0.5.x files with channels stored one after another need `legacy_block_layout=True`
  when loading. The writer interleaves by default, so 0.5.x readers see scrambled
  channels in files written by 0.6.0 unless you pass `legacy_block_layout=True` to
  `save()`.
- iq.tar: the loader applies `ScalingFactor` to the samples. The saver writes
  `ScalingFactor` 1 by default, because the samples already contain the factor. Before,
  a load and save round trip applied the factor again. Pass `scale` to write a factor
  without changing the samples.
- wv samples are decoded at float32 precision in `load`, `load_in_chunks` and `frombytes`.
  0.5.x decoded them through float16, which quantized them (0.19995117 where 0.6.0 reads
  0.20001832). Expect differences in the last digits of loaded samples.
- Samples outside [-1, 1] are clipped to the int16 codes when saved: values above +1.0
  store 32767 and values below -1.0 store -32768. Loading does not clip to +-1.0, so code
  -32768 loads as -1.0000305 (32768 / 32767).
- Multi-segment wv payloads are written in the order of `MWV_SEGMENT_START`; 0.5.x
  wrote them reversed. Files differ byte for byte.
- `load_in_chunks` clamps `samples` and `offset` to the file instead of raising; negative
  values raise `ValueError`. It also raises `EncryptionNotSupportedError` (a
  `ValueError`) for encrypted files, where 0.5.x returned undecoded samples.
- Saving with `encryption_flag` set (or `encryption` meta) writes a `WWAVEFORM` payload and
  now requires an installed `WWAVEFORM` codec from the `rswaveform.codecs` entry point
  group. Without one, save raises `CodecNotFoundError` and writes no file. On load, the
  decoded bytes must hold whole int16 I/Q pairs, a multiple of four bytes.
  No codec is shipped; the `rswaveform.codecs` entry point group provides them.
- Files with spec deviations now emit `WvSpecWarning` / `IqTarSpecWarning`, where 0.5.x
  was silent. Setups that turn warnings into errors (`-W error`) may fail on such files.
  Filter them with `warnings.filterwarnings("ignore", category=RsWaveform.WvSpecWarning)`,
  or pass `strict=True` to raise instead.
- `save()` of the base class with an `Iqw` or `IqTar` saver no longer divides the samples
  by the int16 full scale (32768 in 0.5.x). iqw stores neither `gain` nor `scale`, so values other
  than 1 are ignored with a `UserWarning`. iq.tar ignores `gain` the same way and writes
  `scale` as its full-scale voltage.
- iqw holds one segment. Saving a waveform with more than one segment to `.iqw` (`Iqw.save`,
  `save()` of the iqw saver, or `write_many` with an `.iqw` target) raises `ValueError` and
  writes no file. Before, the segments were written one after another and loaded back as
  one longer segment. `write_many` checks this before it writes any file. Save each
  segment to its own `.iqw` file.
- Saving refuses text that would corrupt the file: `}` or control characters in wv text
  tags raise `ValueError`, and iq.tar text with characters that XML 1.0 cannot store does
  too. Before, such values were written into the file.
- Header-announced counts are validated: a `MWV_SEGMENT_COUNT` larger than the file can
  hold, a numeric wv tag that does not parse, and an npz entry count that does not
  match the arrays raise `WvParseError` or `ValueError`.
- iq.tar archives are limited to 4096 members and 1 MiB of XML. Sparse and non-regular
  members, members that extend beyond the archive and XML with a `DOCTYPE` or `ENTITY`
  (in any encoding) raise `IqTarParseError`.
- `WvWriter` raises `EncryptionNotSupportedError` (a `NotImplementedError`) for
  `encryption`, `encryption_flag` and `control_list` meta; use `RsWaveform.save` for
  those. A path target is written to `<path>.part` and moved into place on success.

#### Performance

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

#### Security

- The npz saver writes plain arrays and the metadata as JSON, so new npz files load
  without pickle. Files written by 0.5.x and older store pickled objects: loading them
  needs `allow_pickle=True` (or `load_options={"allow_pickle": True}` for `convert`);
  without it `npz.Load` raises `ValueError`. Files written by 0.6.0 cannot be read by
  older versions.
- `Storage.deserialize` and `Storage(serialized)` no longer fall back silently to
  `pickle` when `msgpack` is not installed; they raise `ValueError` unless
  `allow_pickle=True` is passed.
- CI runs a security check (`bandit`, `pip-audit`) and creates an SBOM (CycloneDX).
- New optional extra `iqtar-secure`: with `defusedxml` installed, the iq.tar XML is
  parsed with it. Without it, DOCTYPE and ENTITY declarations are still rejected.
- Every GitHub Action in CI is pinned to a commit SHA. The `security` tox env also audits
  the `msgpack`, `iqtar-secure` and `jit` extras.

#### Removed

- Python 3.9 (end of life since October 2025). RsWaveform now requires Python 3.10 or newer.

#### Fixed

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

#### Added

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

#### Deprecated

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

#### Changed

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

### 0.5.0 (2025-10-13)

#### Fixed

- Absolute ISO timestamps in iq.tar files are parsed (#36).
- Dependency updates for the GitHub Actions workflows (`actions/checkout` 5,
  `actions/setup-python` 6, `actions/download-artifact` 5).

### 0.4.0 (2025-08-13)

#### Added

- iq.tar meta data contains the number of samples (#32).
- Python 3.13 is supported.

#### Fixed

- The iq.tar test files match the specification (#27).
- Whitespace in front of a timestamp is accepted.
- `meta.date` has a getter and setter (#22).

#### Removed

- Python 3.8.

#### Changed

- Releases are published to PyPI with trusted publishing (#28).

### 0.3.0 (2024-04-23)

#### Added

- npz loader and saver (#18).
- Samples and reference level are part of the wv meta data (#14).

#### Fixed

- `no_defaults` is forwarded to `Meta`, so iqw files are no longer read with default
  meta data (#17).

### 0.2.0 (2024-03-05)

#### Added

- Samples and reference level are loaded from and stored in wv files (#11).
- README describes how to install the requirements (#12).

### 0.1.0 (2024-02-01)

- Initial version with support for ".wv", ".iqtar" and ".iqw" waveform files
