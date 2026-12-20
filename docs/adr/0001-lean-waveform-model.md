---
orphan: true
---

# 0001: Lean waveform model

- Status: Proposed
- Date: 2026-12-02
- Scope: RsWaveform 0.7.0 and 1.0.0

## Context and problem

RsWaveform 0.6.0 has one in-memory model. A `ParentStorage` holds one `Storage` per
segment or channel. Each `Storage` has `data` (complex samples) and `meta` (a `Meta`
object over the format's tags). Load and save logic lives in the format packages `wv`,
`iqw`, `iqtar` and `npz`, reached through `Load` and `Save` classes.

The model has these problems:

1. It has no type for a single waveform, a multi-segment file or a multi-channel file.
   Callers must know by convention whether the parts are sequential segments or
   parallel channels.
2. `Meta` is one loosely typed view over all format tags. Type checkers cannot tell
   which keys belong to which format.
3. `load` returns the same type for every file and every calling class.
4. Amplitude scaling differs by format (`scale` and `gain` for wv, `ScalingFactor` for
   iq.tar). The `scale` argument of `save()` has a different meaning per format.
5. The extension points are the legacy subclass hooks `wv.Load._extract_iq` and
   `wv.Save._prepare_data`, plus private helpers. Third-party subclasses depend on them.
6. Payload codecs (for example for encrypted `WWAVEFORM` tags) plug in through the
   `rswaveform.codecs` entry-point group. They work on bytes and tag mappings.

A typed model beside the legacy classes would add a second decode and encode path per
format, and both paths would have to stay byte-identical. This ADR fixes the model and
its migration path, so the typed API can arrive without changing existing behavior.

## Decision drivers

- **Byte identity.** New code writes the same bytes as 0.5.x and 0.6.0 for every
  reference file and golden. `tests/test_compat_050.py` and the goldens are not changed
  to make a test pass.
- **Compatibility.** Existing code, subclasses, codecs and 0.6.0 pickles keep working
  through 1.x. Breaking changes are announced one release ahead.
- **One decode and encode path per format**, and a typed API that `ty` can check.
- **Supported Python versions 3.10 to 3.15.** `requires-python` is `>=3.10`, the
  classifiers list 3.10 to 3.15, and CI runs the test matrix on 3.10 to 3.15.
  `typing.Self` is not available on 3.10.
- **Small, revertible changes.** Each change merges on its own and leaves `main`
  releasable.
- **Untrusted input and public history.** Parsers keep their size limits, pickle is not
  used by default, and no internal hosts or downstream package names appear in code,
  docs, commits or pull requests.

## Decision

### The lean model

Three mutable dataclasses in a new `RsWaveform.model` package:

```python
@dataclass
class Waveform:              # one segment, the common case
    iq: np.ndarray           # 1-D complex
    clock: float | np.floating | np.integer  # sample rate, finite and > 0 (runtime check is authoritative)
    meta: WaveformMeta = field(default_factory=dict)

class MultiSegmentWaveform(_WaveformCollection): ...  # sequential segments
class MultiChannelWaveform(_WaveformCollection): ...   # parallel channels
```

- `Waveform.clock` is validated (a real number, finite and above zero) but stored as
  given, so its type is kept. For example, the `DefaultClock` of the legacy meta
  defaults stays a `DefaultClock`, which the savers use to warn that no clock was set.
- There is one clock rule. A clock is a sample rate, and legacy writers store it as a
  float, so clocks are equal when `float(a) == float(b)`. `Waveform` equality and the
  channel check of `MultiChannelWaveform` both use this rule through one helper. A
  float32 clock compares with the float64 value it stores, so `np.float32(1e6 + 0.1)`
  is not equal to `1e6 + 0.1`. Integers above 2**53 that round to the same float64,
  such as `10**17 + 1` and `1e17`, are equal.
- `_WaveformCollection` holds the shared logic: the `parts` field, `split()`, sequence access,
  the metadata merge and the `join()` classmethod.
- Segments and channels are separate types because their rules differ. Segment lengths
  and clocks may differ. Channels must share length and clock. `join()` validates these
  rules per type and raises `ValueError` on a mismatch.
- `split()` moves container metadata into each part. A key already set on a part wins.
- The field is named `iq`. The legacy adapters keep `data`.

| Format  | `Waveform` | `MultiSegmentWaveform` | `MultiChannelWaveform` |
|---------|------------|------------------------|------------------------|
| wv      | yes        | yes                    | no                     |
| iqw     | yes        | no                     | no                     |
| iq.tar  | yes        | no                     | yes                    |
| npz     | yes        | yes                    | yes                    |

Saving a type that a format does not accept raises `TypeError`, naming the accepted types.

### Collection checks, exceptions and split

The constructor of each collection checks the parts and the metadata once, when the
collection is built. `join()` builds through the same constructor. Later changes to
a part are not checked. The exceptions are:

- `TypeError`: `parts` is not a list or a tuple; a part is not a `Waveform`; `meta` is not a
  dict; the argument of `join()` is not iterable; an index is a `bool`, a slice or another
  non-integer. NumPy integers are accepted as indices.
- `ValueError`: `parts` is empty; a channel differs from the first channel in length
  or in clock. The message names the channel index.

`split()` returns plain `Waveform` objects, also for a subclass part. The subclass is
kept only by `parts`. The merge in `split()` is shallow: nested values are shared
with the collection and with the parts. `join(c.parts, c.meta)` rebuilds a collection
equal to `c`; `join(c.split(), c.meta)` does not, because the merged file keys stay on
the parts.

`join()` with `meta=None` means "no file metadata": the result gets an empty dict. The
constructor does not accept `None`; it raises `TypeError`. A `MultiSegmentWaveform`
passed as the parts of `MultiChannelWaveform.join()` is read as an iterable of its
parts, and the channel checks still run.

### Equality

- `Waveform` equality compares the clock (the float64 rule above), the metadata and the
  samples. A subclass instance equals a `Waveform` with the same values, in either order;
  the subclass type is not compared.
- Collection equality compares the metadata and the parts in order. The types must match
  exactly: a subclass of `MultiSegmentWaveform` never equals `MultiSegmentWaveform`, and
  collections of different types are never equal. The two rules differ. Both are kept
  for now; unifying them is a later decision.
- Checks run at construction only. If a part's clock is later set to a value that
  `float()` cannot convert, such as `None`, `c == c` is still `True`, because both sides
  hold the same objects and the identity shortcut skips the values. Comparing `c` with a
  collection that holds a different part object raises, and comparing the part with
  itself raises too. A value that `float()` accepts, such as `0` or `nan`, compares by
  value.

### The `WaveformLike` protocol

```python
class WaveformLike(Protocol):
    @property
    def parts(self) -> Sequence[Waveform]: ...   # Waveform returns (self,)
    def save(self, target, /, **options) -> None: ...
```

`parts` is read-only on all three types. The dataclass field of a collection is named
`parts`. The constructor accepts a list or a tuple and stores a tuple of the same part
objects, and assigning to `parts` (or deleting it) raises `AttributeError`, so the
collection cannot grow or shrink after the checks. There is no `parts_` keyword and no
`parts()` method. To get another collection, call `join()` or
`dataclasses.replace(collection, parts=...)`, which runs the checks again. `Waveform.parts`
is a property that returns `(self,)`. A static checker reports an assignment to
`parts` because the field is declared `Final`.

`load` is not a protocol member. Each class declares its own classmethod, so the return
type is the receiving class.

### Typed loading

- `Waveform.load`, `MultiSegmentWaveform.load` and `MultiChannelWaveform.load` are
  concrete classmethods typed with `typing_extensions.Self`. The called class decides
  the return type.
- `Waveform.load` on a multi-part file raises `RsWaveformError` with a hint to use
  `MultiSegmentWaveform.load`. `MultiSegmentWaveform.load` wraps a single-segment file.
- `RsWaveform.load(path)` returns what the file contains, typed as the closed union
  `Waveform | MultiSegmentWaveform | MultiChannelWaveform`. The union can be passed to
  `save`, narrows with `isinstance` or `match`, and each member satisfies
  `WaveformLike`. `RsWaveform.load(path, as_type=cls)` is the function behind the
  classmethods and returns `cls`. The implementation module is private (`_io`); the
  functions report `RsWaveform` as their module.
- A file with one part loads as a collection with that part as its only segment or
  channel. The format decides how its metadata is split, so that the file looks like a
  file with several parts of the same format: wv keeps `comment`, `rms` and `peak` on
  the part and the other keys on the collection; npz keeps all metadata on the part
  unless the file was saved from a collection, which records its file metadata in the
  member `file_meta` and loads with it on the collection; iq.tar keeps all metadata on
  the collection
  (its channels have none of their own). An adapter does this in `decode(as_type=...)`;
  an adapter without an `as_type` parameter gets the generic wrap, which puts all
  metadata on the collection. A format that cannot hold the requested type raises
  `TypeError` before the file is read.
- The sample rate is the field `clock` of a waveform and never a `clock` key of `meta`
  in a typed load (wv, iq.tar and npz alike); `read_meta` returns the key. A save writes
  the field. The legacy view adds the clock back as the last key of a part when it maps
  a model object to legacy storages, and the legacy iq.tar and npz loaders keep the
  `clock` key of their `Meta` where the file has it, so legacy loads and saves are
  unchanged.
- The format comes from the suffix of a path, or from `format=`. A stream needs
  `format=`, which is case-insensitive. A path is written atomically; a symbolic link
  is resolved first.
- A decoder that fails on the content raises `WaveformFileError` (a `RsWaveformError`
  and a `ValueError`) naming the format and the path, with the original error chained.
- `load` accepts `offset` and `count`. Metadata-only loading stays in the legacy API
  in 0.7.
- The options of `load` and `save` are the documented options of each format. The
  adapter functions also take internal parameters (hooks such as `extract_iq` and
  `prepare_data`, and handles such as `_loader` and `_saver`) that only the legacy
  classes pass. An adapter declares its hooks in `internal_options`; names that start
  with an underscore are internal as well. The public functions reject them with the
  same message as any unknown option and list only the public options. The values of
  `offset`, `count` and `dtype` are checked before the file is opened (`check_load` of
  the adapter), so a bad value keeps its `ValueError` or `TypeError` and is not wrapped
  into `WaveformFileError`.
- `.wv` keeps `gain` in (0, 1]. The file-level `full_scale_volts` maps to the iq.tar
  `ScalingFactor` only. `.wv` gets no volts mapping in 0.7.

### Metadata split

- `CommonMeta` names `comment` and `date`. Each format type inherits it and names the
  keys its own file or loader produces:
  - `WvMeta` names one wv segment. `WvsMeta(WvMeta)` (multi-segment) adds
    `mwv_segment_clock_mode` and `mwv_segment_level_mode`. Per-segment comments load
    as `comment`, so `WvsMeta` does not name `mwv_segment<n>_comment`.
    `WvsMeta` also names `filename`: the saver writes it as `MWV_SEGMENT_FILES`, and
    the loader drops it.
  - `WvMeta` also names `rms` and `peak` (the `LEVEL OFFS` tag; the legacy
    `level_offs` tuple is an alias) and `marker_mode`, a dict from the `MARKER MODE`
    number to its mode (the legacy `marker_mode_1` to `marker_mode_4` keys are aliases).
  - `IqTarMeta` names the iq.tar keys. `ScalingFactor` is `full_scale_volts`.
  - `IqwMeta` names only the common keys, because an iqw file has no metadata.
  - `NpzMeta` names `clock`, `samples`, `scalingfactor`, `rms` and `peak`. npz keeps
    these legacy keys as they are. `scalingfactor` holds the same value as
    `IqTarMeta.full_scale_volts`. The key `clock` of the three typed meta classes is
    what `read_meta` returns; a typed load returns it as the field `clock` instead.
- Legacy default keys leak across formats, because the loaders merge
  `META_WV_DEFAULTS` and `META_IQTAR_DEFAULTS` into every `Meta`. Typed keys stay
  limited to what each format produces. A leaked key is not named and passes through
  `extra_items`. Fixing the leak is later behavior work.
- Each type allows unknown keys through `extra_items=Any`. Verified on Python 3.10.11
  with `typing_extensions` 4.13.0 and 4.16.0: the class is created, `__extra_items__`
  is `Any`, and a dict literal with an unknown key is accepted at runtime. `ty` 1.0.0
  and the `ty` range pinned in `tox.ini` accept the unknown key and still reject a
  wrong type for a declared key. Without
  `extra_items`, `ty` rejects the unknown key. Not verified: other type checkers and
  Python versions other than 3.10.
- `WaveformMeta` stays the union of the four formats. `WvsMeta` is a `WvMeta`, so it
  adds nothing to the union.
- File-level keys (`comment`, `copyright`, `date`, `type`) live on the container. For a
  single segment they live on `Waveform.meta`.
- `meta_to_legacy` and `meta_from_legacy` map between these types and the legacy `Meta`
  classes. The round trip is lossless for every reference file, including
  `unknown_tags`. The mode keys round-trip through `WvsMeta`. At runtime the metadata is
  a plain `dict`; the types are hints only.
- Aliases: `level_offs` and `marker_mode_<n>` are accepted on read. Each value is taken
  from the first source that is not None: the typed key or dict entry, then the alias.
  Two different values raise `ValueError` that names both and the key the input used.
  The legacy dict that `meta_to_legacy` writes does not change.
  - Level entry: as in the saver, `level_offs` is read when its key is present, even if
    its value is None. `level offs` is read only when the `level_offs` key is absent,
    and it is ignored next to one. `rms` and `peak` are kept as given; only the alias
    entry is converted to float. The entry must hold exactly two values: a tuple, list
    or one-dimensional ndarray of two, or a string or bytes with two comma-separated
    numbers. Any other form raises `ValueError`.
  - Marker modes: the `marker_mode` dict keys are the ints 1 to 4, or int-like strings
    such as `"1"`. Other keys, including bools, raise `ValueError`. A `marker_mode_<n>`
    key fills the dict entry for n only when that entry is None. Modes compare with
    `==`; only level values compare as floats.
- Evidence for the shapes (checked against the loaders and savers in this repository):
  - `samples` is `int | None`. The wv and iq.tar loaders store an int, and the savers
    write the length of the data and ignore `samples`. npz stores the value it is given,
    so `NpzMeta.samples` also accepts a float.
  - `unknown_tags` stays a list of pairs. A tag name can repeat in a file: two
    `{FOO:...}` tags load as two entries, so a dict keyed by name would lose data.
  - `marker_mode` is a dict. The loader keeps one value per `MARKER MODE` number (a
    repeated tag overwrites the earlier one), and the saver does not write the tag.

#### Open decisions

These are not decided. They change key names or shapes, so each needs its own review:

- `type`: the loaders store a `str`; the default `Meta` holds a `(str, int)` tuple.
- `marker`: a dict keyed by the `marker_list_<n>` name; the entry shape is open.
- `control_list`: `np.ndarray | list[list[int]] | None`; one array type is open.
- `reflevel`: the legacy name is kept; a typed name is open.
- Grouped segment keys: `mwv_segment_clock_mode`, `mwv_segment_level_mode` and
  `filename` sit flat in `WvsMeta`; a nested group is open.

### Format adapters and one path

- A private `_registry.py` holds one `FormatAdapter` per format, next to `_FORMATS` in
  `conversion.py`. An adapter exposes `decode`, `encode`, `read_meta` and the accepted
  types. An unknown format raises the same error as the `_FORMATS` lookup.
- Decode and encode exist only in the adapters (`wv/_model.py`, `iqw/_model.py`,
  `iqtar/_model.py`, `npz/_model.py`).
- The legacy `Load` and `Save` classes call their adapter. Load wraps the decoded model
  in a zero-copy `ParentStorage` and `Storage` view. Save maps the storages to the model
  and encodes them. Legacy options pass through, and the old code is removed format by
  format.
- Payload codecs stay a wv concern. The dataclasses hold decoded `iq` only, and the
  codec protocol does not change.

Codec lookup today, which stays unchanged: explicit registrations and the built-in codec
are checked first. If discovery has not run yet, the entry point whose name equals the
tag is loaded alone. Otherwise all entry points in the group are loaded and keyed by
their `tags`. An entry point whose name differs from the tag is found by full discovery.
If the named entry point fails to load, that step returns nothing and prints no message;
full discovery runs next. Full discovery emits a `RuntimeWarning` for each entry point
that fails to load, and `get_codec` raises `CodecNotFoundError` naming the failed entry
points when no other entry point serves the tag.

### Legacy hook contract

These hooks stay supported through 1.x. Their current behavior is the contract.

- `wv.Load._extract_iq(tags, dtype)` is a staticmethod. The core passes `dtype` only
  when it is not `complex64` (`wv/load.py`, `_decode_waveform`). An override with the
  signature `(tags)` therefore keeps working for the default dtype. When a subclass
  overrides it, the core skips the codec on a `WWAVEFORM` payload, so the override must
  decrypt. The core logs this at debug level only.
- `wv.Save._prepare_data(data: Storage, scale, rounding="half_away")` is a staticmethod.
  The first argument is the `Storage` to quantize. The core passes `rounding` only when
  it is not `"half_away"`. For any other value, the core checks the override's signature
  for a `rounding` parameter or `**kwargs`, and raises `TypeError` if neither exists.
  When a subclass overrides it, the core does not encrypt, so the override must encrypt.
- `iqw.Save._prepare_data(iq_samples)` is honored when a subclass overrides it.
  `iqw.Load._extract_iq(content)` is an instance method. `iqw.Load.load()` does not call
  an overridden `_extract_iq` or `_extract_data` (it has not since 0.6.0; 0.5.0 did),
  and only `iqw.Load.load_in_chunks()` calls the overrides. The decision on `load()` is
  open.
- The legacy classes bind the hooks and pass them into the adapter (`decode(...,
  extract_iq=...)`, `encode(..., prepare_data=...)`). An overriding wv subclass, or an
  iqw subclass that overrides `_prepare_data`, controls the
  payload as before, and the hooks add no second path.

Not part of the contract: the private `wv.Load` helpers in the 0.6.0 changelog. The base
`_extract_iq_chunks` emitted a `DeprecationWarning` when it ran. The helpers are removed
in 1.0, and a subclass that still defines `_extract_iq_chunks` raises `TypeError` when
the class is created (`wv/load.py`). `load_in_chunks` decodes its window through
`_extract_iq` (or the stock decoder), so no hook of 0.5 is still called.

No warning for the hooks in 0.7. A deprecation warning may ship in a later 1.x
minor release, after downstream plugins have moved to the codec-only path, as a
separate change.

### Shim scope and warning policy

Moved to `RsWaveform.legacy`: `RsWaveform`, `Iqw`, `IqTar`, `ParentStorage`, `Storage`,
`Meta` (with `meta_base`, `meta_wv` and `meta_iqtar`), `LoadInterface`, `SaveInterface`,
`IndexedAccessor` and `IntegerIndexedProperty` (1.0 removes the latter). Three module
constants of the 0.6 package root moved with them: `META_WV_DEFAULTS` and `META_IQTAR_DEFAULTS` now live in
`RsWaveform.legacy.meta.defaults`, and `_KNOWN_META_KEYS`, a private name, lives in
`RsWaveform.legacy.rswaveform`.

Alias modules keep the old import paths working: `RsWaveform.storage`,
`parent_storage`, `meta` (with submodules), `load_interface`, `save_interface` and
`utility.integer_indexedproperty` (the last one keeps `IndexedAccessor` only). Each
resolves names through a module `__getattr__`
to the same class object. The `wv`, `iqw`, `iqtar` and `npz` packages, `bulk`,
`conversion`, `codecs`, `errors` and `utility.dsp` do not move.

Warnings by release:

- **0.7:** `DeprecationWarning`, once per name per process, with `stacklevel`
  pointing at the caller. The message names the new path (`RsWaveform.legacy.<name>`, or
  the module that holds a constant) and, where the model has one, the new API.
  Importing `RsWaveform` and `RsWaveform.legacy` stays silent. Library code imports
  only from `RsWaveform.legacy`, so warnings-as-errors in the tests catch self-made
  warnings. Only a read by an attribute instruction of the caller warns
  (`RsWaveform.Storage`, `from RsWaveform import Storage`). Unpickling, `getattr`,
  `dir`, `vars` and `from X import *` stay silent. The warning window before 1.0 is
  the 0.7.x line.
- **1.0:** public alias imports are removed: the root names (`RsWaveform.Storage`, which
  raises `AttributeError` with a hint to `RsWaveform.legacy`), the three root constants
  and the old module paths (`RsWaveform.storage`, and so on). The root names and the
  constants have no unpickling alias; the module aliases that 0.6.0 pickles need stay
  and stay silent (see the pickle policy).
- **1.x:** `RsWaveform.legacy` is frozen and removed in 2.0.

### Pickle policy

- Moved classes get `__module__ = "RsWaveform.legacy.<module>"`. Pickles written by
  0.6.0 resolve through the alias modules, which stay in 1.0 for unpickling only.
  Committed 0.6.0 pickle fixtures must load and compare equal.
- A pickle written by 0.7 does not load on 0.6. `MIGRATION.md` states this.
- The new model adds no pickle path.

### Provisional status

Until the public load and save change, the new modules were internal: not in the root
`__all__`, not documented for users, and changeable without a deprecation cycle. That
change exports `load`, `save`, `Waveform`, `MultiSegmentWaveform`,
`MultiChannelWaveform` and `WaveformLike` from the root package, and from then on the
names exported in 0.7.0 are public. The metadata types, the format adapters, the
registry and the legacy view builder stay internal.

## Considered alternatives

1. **Typed properties on `Storage`.** Rejected. One class would still mix segments with
   channels and keep the untyped `Meta`. Legacy `scale` semantics would leak into the
   model.
2. **One multi-part type for segments and channels.** Rejected. Time semantics, `join()`
   rules and format support differ.
3. **A second decode and encode path for the model.** Rejected. Two byte-identical
   paths double the test and review load. Adapters replace the duplicate code.
4. **Codecs inside the model**, for example as a field on `Waveform`. Rejected. Codecs
   work on bytes and tag mappings, and their protocol is frozen for downstream plugins.
5. **`load` in `WaveformLike`.** Rejected. The return type depends on the receiving
   class, so concrete classmethods keep it exact.
6. **Frozen dataclasses.** Rejected. Migrating code modifies legacy `Storage` objects in
   place.
7. **Remove the subclass hooks in 0.7.** Rejected. Third-party subclasses depend on
   them. Any deprecation comes after the codec-only path is proven.
8. **One metadata `TypedDict` for all formats.** Rejected. Format-specific keys would
   mix, and type checkers could not tell which keys a format accepts.

## Consequences

Positive:

- Typed return values for the common cases, checked by `ty`. A file whose structure does
  not match the called class raises a clear error.
- One decode and encode path per format, pinned by byte-identity tests.
- Each format reroutes in its own pull request, so one revert undoes one format.

Negative:

- Adapters exist beside the legacy code until each reroute lands. The legacy classes and
  alias modules are maintained until 2.0, and the hook contract limits refactoring of
  the `wv` and `iqw` classes until then.
- Pickles written by 0.7 do not load on 0.6.
- `typing_extensions` (`>=4.13`) becomes a runtime dependency.

## Rollout order

1. **Housekeeping on `main`.** The `indexedproperty` dependency and the false decryption
   warning are already handled, as the unreleased changelog records. Pin the legacy
   subclass contract with tests.
2. **Model on the side, not exported.** Add the metadata types, `Waveform`, the
   collections, the protocol, the registry, the adapters and the legacy view builder.
   Reroute each format in its own pull request. Move the legacy classes to
   `RsWaveform.legacy` silently.
3. **0.7.0.** Add public `load` and `save`, root exports, bulk support for model types,
   `DeprecationWarning` shims, equivalence tests, a benchmark check against 0.6.0
   (within 5 percent) and the docs.
4. **1.0.0.** Remove the root names and constants and the public alias imports (keep the
   silent unpickling aliases), remove the items the 0.6.0 changelog marks for 1.0, add
   the public format registry, and freeze the API with a written deprecation policy.
5. **A later 1.x minor release.** Warn on subclass hooks once downstream plugins run on
   the codec-only path.
6. **2.0.** Remove `RsWaveform.legacy`.

Each pull request runs `tox -e format-check,check,types` and the test matrix
(`tox -e test-py310` to `test-py315`).
