# Migrating RsWaveform

This guide covers the upgrades from 0.6 to 1.0. The first part covers 0.7 to 1.0, the
second 0.6 to 0.7.

## 0.7 to 1.0

1.0 removes the names that 0.7 deprecated, and the `scale` keyword of wv saves. On 0.7
these ran with a `DeprecationWarning`; on 1.0 they fail. Everything else in 0.7 stays:
the typed API, the classes of `RsWaveform.legacy` with their behavior, the payload codec
contract and the legacy subclass hooks.

Code that imports the legacy classes from `RsWaveform.legacy` needs no change.

### What to change, most likely first

| Your 0.7 code | What 1.0 does | Change it to |
|---|---|---|
| `RsWaveform.Storage`, `RsWaveform.ParentStorage`, `RsWaveform.Meta` and the other 0.6 root names | `AttributeError` | the same name from `RsWaveform.legacy`, or `Waveform`, `load` and `save` |
| `from RsWaveform import Storage` | `ImportError` | `from RsWaveform.legacy import Storage` |
| `save(path, scale=...)` for a `.wv` file, and `scale=` of `WvWriter`, `write_many` and `convert` | `TypeError` | `gain=` in (0, 1], or nothing for full scale |
| `from RsWaveform.storage import Storage` and the other old module paths | `ImportError` | the same name from `RsWaveform.legacy` |
| `wf.data[True]` and `wf.meta[False]` | `ValueError` | an `int` key: `wf.data[1]`, `wf.meta[0]` |
| `RsWaveform.IntegerIndexedProperty` | `AttributeError` | `RsWaveform.legacy.IndexedAccessor` |
| `write_many` of the `wv` package | `AttributeError` | `RsWaveform.write_many` with `target_format="wv"` |
| a subclass of `wv.Load` that defines `_extract_iq_chunks` | `TypeError` when the class is created | override `_extract_iq` |
| `RsWaveform.ParentStorage = ...` and the other root names | no effect on the legacy classes | assign the name in `RsWaveform.legacy.rswaveform` |
| the module `utility.fake_jit` and the 0.5 helpers of `wv.Load` | `AttributeError` or `ImportError` | nothing for `fake_jit`; `_extract_iq` for a payload hook |

The full lists of removed names are the tables "Names removed in 1.0" and "Other names
that are removed in 1.0" in the 0.6 to 0.7 part below.

Before you upgrade, run your tests on 0.7.x with `-W error::DeprecationWarning`. Each
warning names the replacement, and the table above lists the same replacements. The flag
catches only the warnings that 0.7 emits, so it has no effect on 1.0.

On 1.0 the 0.6 root names are not bound. `hasattr(RsWaveform, name)` is `False` for them,
with one exception: `RsWaveform`, `Iqw` and `IqTar` stay bound, so that 0.6.0 pickles
still load. Reading one of those three returns the legacy class without a warning.

### Examples

#### Root names

```python
import RsWaveform

try:
    RsWaveform.Storage  # 0.7: works with a DeprecationWarning. 1.0: AttributeError.
except AttributeError as error:
    print(error)

storage_class = RsWaveform.legacy.Storage  # the same class, from the legacy package
print(storage_class.__name__)
```

```text
RsWaveform.Storage was removed in 1.0; use RsWaveform.legacy.Storage instead, or the model type Waveform in new code
Storage
```

#### The scale keyword of wv saves

```python
import numpy as np
from RsWaveform import Waveform

w = Waveform(np.full(4, 0.5 + 0j, dtype=np.complex64), 1e6)

try:
    w.save("half.wv", scale=32768)  # 0.7: DeprecationWarning. 1.0: TypeError.
except TypeError as error:
    print(error)

w.save("half.wv", gain=0.5)  # gain in (0, 1]: half of full scale
```

```text
wv save does not take 'scale'; options: gain, rounding
```

The `scale` keyword of `.iq.tar` saves is unchanged. It still sets the full-scale
voltage that the file stores as `ScalingFactor`.

#### Old module paths

```python
try:
    from RsWaveform.storage import Storage  # 0.7: works with a DeprecationWarning
except ImportError as error:
    print(error)

from RsWaveform.legacy import Storage  # the same class
print(Storage.__name__)
```

```text
RsWaveform.storage.Storage was removed in 1.0; use RsWaveform.legacy.Storage instead, or the model type Waveform in new code
Storage
```

#### A bool index

```python
import RsWaveform

wf = RsWaveform.legacy.RsWaveform(file="tests/data/dummy_mwv.wv")

try:
    wf.data[True]  # 0.7: selects storage 1, with a DeprecationWarning. 1.0: ValueError.
except ValueError as error:
    print(error)

print(type(wf.data[1]).__name__)  # use an int key: 1 is the storage that True selected
```

```text
bool keys are removed in 1.0; use an int key
ndarray
```

#### write_many of the wv package

```python
import numpy as np
import RsWaveform
from RsWaveform import Waveform

w = Waveform(np.full(4, 0.5 + 0j, dtype=np.complex64), 1e6)

try:
    RsWaveform.wv.write_many([("old.wv", w)])  # removed in 1.0
except AttributeError as error:
    print(error)

RsWaveform.write_many([("new.wv", w)], target_format="wv")
```

```text
module 'RsWaveform.wv' has no attribute 'write_many'
```

#### A subclass that defines a removed helper

```python
from RsWaveform import wv

try:

    class OldLoad(wv.Load):
        @staticmethod
        def _extract_iq_chunks(*args):
            return None

except TypeError as error:
    print(error)
```

```text
OldLoad overrides _extract_iq_chunks, which was removed in 1.0; override _extract_iq for a payload hook, or use a codec
```

## 0.6 to 0.7

RsWaveform 0.7 adds a typed API for loading and saving waveform files. The classes of
0.6 move to `RsWaveform.legacy`. Your 0.6 code keeps working. In 0.7 the old names
emitted a `DeprecationWarning` that told you the new name. 1.0 removed them; see the
0.7 to 1.0 section above.

This guide is for readers who know 0.6. Every Python example runs as it is. Examples
write their files into the current directory. Examples that read `tests/data/...` use
the sample files of the RsWaveform repository; use your own files instead.

### What changes

- New: `RsWaveform.load` and `RsWaveform.save`, and the dataclasses `Waveform`,
  `MultiSegmentWaveform` and `MultiChannelWaveform`.
- The classes `RsWaveform`, `Iqw`, `IqTar`, `ParentStorage`, `Storage`, `Meta`,
  `LoadInterface`, `SaveInterface` and `IndexedAccessor` now live in `RsWaveform.legacy`.
  They behave as in 0.6, and files that they write are byte for byte the same.
- Reading one of these names from the package root (`RsWaveform.Storage`) or from an old
  module (`RsWaveform.storage`) emitted a `DeprecationWarning` in 0.7. 1.0 removes the
  names. See [Deprecation timeline](#deprecation-timeline).
- RsWaveform needs `typing_extensions>=4.13` now. It installs with the package.

### Fastest fix: change the import

Reading the classes from `RsWaveform.legacy` is the fastest fix on 0.7. It silences the
warnings, and the code that uses the classes stays as it is. On 1.0 this change is
required, because the root names are removed.

```python
import RsWaveform

# 0.6: wf = RsWaveform.RsWaveform(file=...)
wf = RsWaveform.legacy.RsWaveform(file="tests/data/dummy.wv")
print(len(wf.data))
print(wf.meta[0]["clock"])
```

```text
1
100000000.0
```

`import RsWaveform` and `import RsWaveform.legacy` are silent. `Iqw`, `IqTar` and the
other legacy names work the same way: `RsWaveform.legacy.Iqw`, `RsWaveform.legacy.IqTar`.

### Old code, new code

| Task | 0.6 (legacy classes) | 0.7 (typed API) |
|---|---|---|
| Load a file | `wf = RsWaveform.RsWaveform(file=path)` | `w = RsWaveform.load(path)` |
| Samples | `wf.data[0]` | `w.iq` |
| Sample rate | `wf.meta[0]["clock"]` | `w.clock` |
| Comment | `wf.meta[0].comment` | `w.meta["comment"]` |
| Several segments or channels | `wf.data[i]`, `wf.meta[i]` | `m.parts[i].iq`, `m.parts[i].clock` |
| Save | `wf.data[0] = iq`, `wf.meta[0]["clock"] = 1e6`, `wf.save(path)` | `Waveform(iq, 1e6).save(path)` |
| Many files | `read_many(paths)` gives `ParentStorage` objects | `read_many(paths, as_type="auto")` gives model objects |
| wv level | `save(path, gain=0.5)` | `w.save(path, gain=0.5)` |
| iq.tar volts | `save(path, scale=2.0)` | `save(path, scale=2.0)` for samples stored as they are; `meta["full_scale_volts"] = 2.0` for samples in volts, stored divided by it |

You can move one call at a time. The legacy classes and the typed API read and write
the same files.

### Load

`RsWaveform.load(path)` returns what the file holds.

```python
import RsWaveform

w = RsWaveform.load("tests/data/dummy.wv")
print(type(w).__name__)
print(w.clock)
print(w.meta["comment"])
print(w.iq.dtype)
```

```text
Waveform
100000000.0
Test waveform file
complex64
```

| File | Result of `RsWaveform.load` |
|---|---|
| wv with one segment | `Waveform` |
| wv with several segments | `MultiSegmentWaveform` |
| iq.tar with one channel | `Waveform` |
| iq.tar with several channels | `MultiChannelWaveform` |
| iqw | `Waveform` |
| npz written by `save` from a collection | the collection type that was saved |
| npz with one entry, other npz files | `Waveform` for one entry, `MultiSegmentWaveform` for several |

The format comes from the suffix (`.wv`, `.iqw`, `.iq.tar`, `.npz`, in any letter case).
A stream has no suffix and needs `format=`, one of `"wv"`, `"iqw"`, `"iqtar"` and
`"npz"` (the iq.tar format is `"iqtar"`).

#### Ask for a type

The class that you call decides the type of the result. Use it when you know what the
file holds. `Waveform.load` of a file with several parts raises `RsWaveformError`, with
a hint to the collection to use.

```python
import RsWaveform
from RsWaveform import MultiSegmentWaveform, Waveform

segments = MultiSegmentWaveform.load("tests/data/dummy_mwv.wv")
print(len(segments))

one = MultiSegmentWaveform.load("tests/data/dummy.wv")  # one segment as a collection
print(len(one))

try:
    Waveform.load("tests/data/dummy_mwv.wv")
except RsWaveform.RsWaveformError as error:
    print(error)
```

```text
2
1
the file holds 2 segments, not one waveform; use MultiSegmentWaveform.load to read all of them
```

`RsWaveform.load(path, as_type=cls)` is the function behind the classmethods. A format
accepts only some types, see [Which format holds which type](#which-format-holds-which-type).

#### Options

All formats take `format`, `offset`, `count` and `as_type`. The other options depend on
the format. An option that the format does not know raises `TypeError` and the message
lists the options of the format.

| Format | Options of `load` | Options of `save` |
|---|---|---|
| wv | `dtype`, `strict` | `gain`, `rounding` |
| iqw | `dtype`, `clock` | `scale`, `gain` (both ignored with a `UserWarning`) |
| iq.tar | `dtype`, `strict`, `legacy_block_layout` | `scale`, `legacy_block_layout` |
| npz | `dtype`, `allow_pickle` | `dtype`, `scale`, `gain` (the last two ignored with a `UserWarning`) |

```python
import numpy as np
import RsWaveform

tail = RsWaveform.load("tests/data/dummy.wv", offset=1)
print(len(tail.iq))

both = RsWaveform.load("tests/data/dummy.wv", dtype=np.complex128)
print(both.iq.dtype)

with open("tests/data/dummy.wv", "rb") as handle:
    from_stream = RsWaveform.load(handle, format="WV")
print(from_stream.clock)
```

```text
1
complex128
100000000.0
```

- `offset` and `count` skip samples and limit the number of samples. Both are
  non-negative integers.
- `dtype` is `complex64` (the default) or `complex128`.
- `strict=True` raises on files that deviate from the specification, where the default
  warns (`WvSpecWarning`, `IqTarSpecWarning`).
- `legacy_block_layout=True` reads or writes iq.tar channels one after another, as
  0.5.x did.
- `allow_pickle=True` reads npz files of 0.5.x and older, which store pickled objects.
  Use it only for files that you trust.
- An iqw file has no clock. A loaded iqw waveform has the clock 1 GHz unless you pass
  `clock=`.

#### Typed load is stricter than the legacy loaders

A `Waveform` needs a clock that is a finite number above zero. A file that stores
another clock does not load through `RsWaveform.load`: a wv file with `CLOCK:0` raises
`WvParseError`. The legacy loaders still accept such files.

A file or stream that the decoder cannot read raises an `RsWaveformError` that is also
a `ValueError`. An empty or damaged wv file raises `WvParseError`. An empty or damaged
iq.tar or npz file, or one of another format, raises `WaveformFileError` (iq.tar can also
raise `IqTarParseError`). iqw has no header, so an empty iqw file loads as a waveform
with 0 samples, and other bytes load as samples (pairs of float32) when their size
fits. A size that does not fit raises `WaveformFileError`.

### Save

`w.save(path)` and `RsWaveform.save(w, path)` do the same. The format comes from the
suffix or from `format=`.

```python
import numpy as np
import RsWaveform
from RsWaveform import Waveform

tone = (0.5 * np.exp(2j * np.pi * np.arange(1000) / 100)).astype(np.complex64)
w = Waveform(tone, 1e6, {"comment": "tone"})

w.save("tone.wv")
w.save("tone.iq.tar")
w.save("tone.npz")

back = RsWaveform.load("tone.wv")
print(back.clock)
print(back.meta["comment"])
print(bool(np.max(np.abs(back.iq - tone)) < 1e-4))
```

```text
1000000.0
tone
True
```

- A path is written atomically. The data goes to a staged file next to the target, which
  replaces the target when the save has succeeded. A failing save leaves no file and
  keeps an existing file.
- wv stores int16 samples, so a round trip through wv is not sample-exact. The error is
  at most about 3e-5 of full scale.
- iqw stores no clock, see [Warnings on save](#warnings-on-save-and-staging).
- A stream needs `format=`. It is written in place and not closed.

```python
import io

import numpy as np
import RsWaveform
from RsWaveform import Waveform

w = Waveform(np.zeros(8, dtype=np.complex64), 1e6)
buffer = io.BytesIO()
w.save(buffer, format="npz")
buffer.seek(0)
print(RsWaveform.load(buffer, format="npz") == w)
```

```text
True
```

An iq.tar save needs a stream with a `tell()` method. It does not need to seek, and a
stream without `tell()` raises `AttributeError`. To save to a pipe or a socket, write to an
`io.BytesIO` first and send its bytes. Loading iq.tar and npz files needs a stream that
can seek (`io.UnsupportedOperation` otherwise); wv and iqw files load from any readable
stream.

### Multi-segment and multi-channel files

A segment is one part of a sequence. A channel is one of several parallel signals.
They have different rules, so they have different types.

- `MultiSegmentWaveform` holds sequential segments. Segments may differ in length and
  clock. A multi-segment wv file loads as this type.
- `MultiChannelWaveform` holds parallel channels. All channels must have the same
  length and the same clock. A multi-channel iq.tar file loads as this type.

#### Which format holds which type

| Format | `Waveform` | `MultiSegmentWaveform` | `MultiChannelWaveform` |
|---|---|---|---|
| wv | yes | yes | no |
| iqw | yes | no | no |
| iq.tar | yes | no | yes |
| npz | yes | yes | yes |

Saving or loading a type that the format cannot hold raises `TypeError` that names the
accepted types, before anything is written.

```python
import dataclasses

import numpy as np
import RsWaveform
from RsWaveform import MultiChannelWaveform, MultiSegmentWaveform, Waveform

tone = (0.5 * np.exp(2j * np.pi * np.arange(1000) / 100)).astype(np.complex64)
a = Waveform(tone, 1e6, {"comment": "first"})
b = Waveform(tone[:500], 2e6, {"comment": "second"})

segments = MultiSegmentWaveform([a, b], {"copyright": "Example"})
segments.save("segments.wv")
loaded = RsWaveform.load("segments.wv")
print(type(loaded).__name__, len(loaded))
print([part.clock for part in loaded.parts])
print(loaded.parts[1].meta["comment"])

channels = MultiChannelWaveform.join([a, dataclasses.replace(a, meta={})])
channels.save("channels.iq.tar")
print(type(RsWaveform.load("channels.iq.tar")).__name__)

try:
    MultiChannelWaveform.join([a, b])
except ValueError as error:
    print(error)

try:
    segments.save("segments.iqw")
except TypeError as error:
    print(error)
```

```text
MultiSegmentWaveform 2
[1000000.0, 2000000.0]
second
MultiChannelWaveform
channel 1 has 500 samples, channel 0 has 1000
iqw files cannot hold MultiSegmentWaveform; accepted types: Waveform
```

#### Parts are read-only

A collection keeps its parts in the read-only attribute `parts`, a tuple. You can
iterate over a collection, index it with an integer and ask for `len()`. A slice or a
`bool` raises `TypeError`. Assigning to `parts` raises `AttributeError`. To get another
collection, call `join` (it checks the rules of the type) or `dataclasses.replace`.

```python
import dataclasses

import numpy as np
from RsWaveform import MultiSegmentWaveform, Waveform

a = Waveform(np.zeros(4, dtype=np.complex64), 1e6, {"comment": "a"})
b = Waveform(np.zeros(2, dtype=np.complex64), 2e6)
segments = MultiSegmentWaveform.join([a, b], {"copyright": "Example"})

print(len(segments), segments[0] is a, segments.parts[-1] is b)

try:
    segments.parts = []
except AttributeError as error:
    print(error)

only_a = dataclasses.replace(segments, parts=[a])
print(len(only_a))

merged = segments.split()
print(merged[0].meta)
```

```text
2 True True
parts of a MultiSegmentWaveform is read-only; build a new collection with join()
1
{'copyright': 'Example', 'comment': 'a'}
```

`split()` returns one plain `Waveform` per part, with the file metadata merged into each
part. A key that the part already has wins. The merge is shallow, so nested values are
shared.

`Waveform.parts` is a property that returns `(self,)`, so code can treat a `Waveform`
and a collection alike. The protocol `WaveformLike` names this: it has the read-only
`parts` and a `save` method. All three types satisfy it.

The model classes are mutable dataclasses. A `Waveform` keeps the array that you give
it, without a copy. The constructor checks its fields once. Equality compares the
clock, the metadata and the samples by value.

### Metadata

The metadata of a `Waveform` is a plain `dict`. The keys are the names that the legacy
`Meta` uses, with one rename: the iq.tar `ScalingFactor` is `full_scale_volts`. A key
that RsWaveform does not know stays in the dict. npz writes it back. wv and iq.tar have
no place for it and drop it.

Type hints for the keys of each format live in `RsWaveform.model.meta_types`
(`CommonMeta`, `WvMeta`, `WvsMeta`, `IqTarMeta`, `IqwMeta` and `NpzMeta`). They are
`TypedDict` classes for type checkers. At run time the metadata is a dict. The hints
are not part of the stable API and are not exported from the package root.

```python
import numpy as np
from RsWaveform import Waveform
from RsWaveform.model.meta_types import WvMeta

meta: WvMeta = {"comment": "tone", "reflevel": -20.0}
w = Waveform(np.zeros(4, dtype=np.complex64), 1e6, meta)
print(w.meta)
```

```text
{'comment': 'tone', 'reflevel': -20.0}
```

A loaded wv file can hold more keys than the file has tags, such as `center_frequency`
or `scalingfactor`. The legacy `Meta` merges them in as defaults. They mean nothing
for wv.

#### The format decides how metadata is split

A file with several parts has metadata for the whole file and metadata for each part.
A file with one part loaded as a collection splits its metadata the same way, so it
looks like a file with several parts of the same format.

| Format | Metadata on each part | Metadata on the collection |
|---|---|---|
| wv | `comment`, `rms`, `peak` | all other keys |
| iq.tar | none | all keys |
| npz without `layout` | all keys of its entry | none |
| npz written from a collection | the keys of its entry | the file metadata (`file_meta`) |
| iqw | none (the file has no metadata) | none |

A `Waveform` loaded from a file with one part keeps all keys in its `meta`. A key that
the part has wins when `split()` merges the file metadata.

For wv, the typed metadata names `filename` for a multi-segment file (the saver writes
it as `MWV_SEGMENT_FILES`), `rms` and `peak` for the levels, and a `marker_mode` dict
with keys 1 to 4 (int-like strings such as `"1"` are also accepted). When metadata is
mapped from a legacy `Meta`, the legacy spellings `level_offs` (also `level offs`;
`level_offs` takes precedence when its key is present) and `marker_mode_1` to
`marker_mode_4` are still accepted.

```python
import RsWaveform
from RsWaveform import MultiSegmentWaveform

collection = MultiSegmentWaveform.load("tests/data/dummy.wv")
print(sorted(collection.parts[0].meta))
print("copyright" in collection.meta, "comment" in collection.meta)
```

```text
['comment', 'peak', 'rms']
True False
```

#### The clock is a field

The sample rate is the field `clock` of a `Waveform`. A typed load puts no `clock` key
in `meta`, for every format. A save writes the field and ignores a `clock` key in
`meta`. To change the clock, replace the field.

```python
import dataclasses

import numpy as np
import RsWaveform
from RsWaveform import Waveform

w = Waveform(np.zeros(4, dtype=np.complex64), 1e6, {"clock": 5.0})
faster = dataclasses.replace(w, clock=2e6)
faster.save("faster.iq.tar")

loaded = RsWaveform.load("faster.iq.tar")
print(loaded.clock, "clock" in loaded.meta)
```

```text
2000000.0 False
```

The legacy classes are unchanged: their `Meta` still holds the key `clock`.

### Bulk reading and writing

`read_many` and `write_many` take model objects.

- `read_many(paths, as_type=...)` returns model objects. A model type loads every file
  as that type. `"auto"` or an explicit `None` gives what each file holds, as `load` does.
  If you leave `as_type` out, the result is a list of `ParentStorage` objects, as in 0.6.
  Leaving it out is not the same as passing `as_type=None`.
- `write_many` accepts `Waveform`, `MultiSegmentWaveform` and `MultiChannelWaveform`
  items. They can be mixed with `WaveformItem`, `ParentStorage` and the legacy classes
  in one call. A model object is written as a single `save` writes it.
- A type or an option that a format cannot take raises `TypeError` or `ValueError`
  before the first file is read or written.
- `target_format` of `read_many` and `write_many` is case-sensitive and lower case. The
  `format` of `load` and `save` ignores the letter case.

```python
import numpy as np
from RsWaveform import Waveform, read_many, write_many

tone = (0.5 * np.exp(2j * np.pi * np.arange(100) / 20)).astype(np.complex64)
w = Waveform(tone, 1e6)

paths = write_many([("one.wv", w), ("two.iq.tar", w), ("three.npz", w)])
print([path.name for path in paths])

waveforms = read_many(paths, as_type="auto", workers=2)
print([type(item).__name__ for item in waveforms])

legacy = read_many(paths)
print([type(item).__name__ for item in legacy])

try:
    read_many(["one.wv"], as_type=np.ndarray)
except TypeError as error:
    print(type(error).__name__)
```

```text
['one.wv', 'two.iq.tar', 'three.npz']
['Waveform', 'Waveform', 'Waveform']
['ParentStorage', 'ParentStorage', 'ParentStorage']
TypeError
```

### Warnings on save and staging

A save warns when it loses information. The bytes of the file do not change.

- `ClippingWarning` (a `UserWarning`): a wv save clipped samples beyond full scale. The
  message names the number of clipped values, the peak in times full scale and the fix.
- `ClockNotStoredWarning` (a `UserWarning`): an iqw save got a clock other than 1 GHz.
  iqw stores no clock, so a load gives the default 1 GHz back. Save to iq.tar or npz to
  keep the clock. It stays silent for a missing or default clock and for non-finite,
  `bool`, string, complex or array clocks.
- `ZeroedSamplesWarning` (a `UserWarning`): a typed iq.tar save without `scale` divided
  finite nonzero samples by `full_scale_volts` and stored them as 0, because they are
  too small for the stored type. The message names `full_scale_volts`, their count and
  the type. Use a smaller `full_scale_volts` to keep such values.

All three classes import from the package root. The warning points at the line that calls
`save`. A save of a collection warns once for all parts.

```python
import warnings

import numpy as np
from RsWaveform import (
    ClippingWarning,
    ClockNotStoredWarning,
    Waveform,
    ZeroedSamplesWarning,
)

loud = Waveform(np.full(8, 2 + 0j, dtype=np.complex64), 1e6)
tiny = Waveform(
    np.array([1e-20 + 1j], dtype=np.complex64), 1e6, {"full_scale_volts": 1e30}
)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    loud.save("loud.wv")
    loud.save("loud.iqw")
    tiny.save("tiny.iq.tar")
print([item.category.__name__ for item in caught])

with warnings.catch_warnings():
    warnings.simplefilter("ignore", ClippingWarning)
    loud.save("quiet.wv")
```

```text
['ClippingWarning', 'ClockNotStoredWarning', 'ZeroedSamplesWarning']
```

`write_many` and `convert` write each file to a staging directory first. They move the
files to their targets after the warnings are emitted. For `write_many` the save
warnings above come from the calling thread, after every file is staged and before the
first target is moved: clipping and zeroed-samples warnings merge into one each for
the call, and a clock warning comes once per distinct clock that an iqw file drops.
With the filter `error`, the call raises
and no target is created or replaced, as for a single save.

```python
import os
import warnings

import numpy as np
from RsWaveform import ClippingWarning, Waveform, write_many

quiet = Waveform(np.zeros(8, dtype=np.complex64), 1e6)
loud = Waveform(np.full(8, 2 + 0j, dtype=np.complex64), 1e6)

with warnings.catch_warnings():
    warnings.simplefilter("error", ClippingWarning)
    try:
        write_many([("first.npz", quiet), ("second.wv", loud)])
    except ClippingWarning:
        print("stopped")

print(os.path.exists("first.npz"), os.path.exists("second.wv"))
```

```text
stopped
False False
```

A batch with a wv or iqw target needs room for a second copy of all files until the
call ends. So does a batch with a typed iq.tar save without `scale` whose
`full_scale_volts` is above 1 (only such a save can store values as 0): it stages every
file before it moves the first one. Any other batch of iq.tar and npz targets moves
each file as soon as it is written. If the call is interrupted, the staging directories
are removed.

### npz layout and file metadata

npz stores several entries without saying whether they are segments or channels. A
save of a `MultiSegmentWaveform` or `MultiChannelWaveform` now writes two optional
members next to the entries:

- `layout`: `segments` or `channels`.
- `file_meta`: the metadata of the collection, as JSON text.

`load` returns the same collection type for such a file, also for a file with one entry,
with the file metadata on the collection. An explicit `as_type` still wins and is
checked (channels need equal lengths and clocks). An unknown `layout` value gives a
`UserWarning` and loads like a file without one. A `file_meta` that is not text, or
that holds more than 64 Mi characters, raises `WaveformFileError`.

```python
import numpy as np
import RsWaveform
from RsWaveform import MultiChannelWaveform, Waveform

a = Waveform(np.zeros(8, dtype=np.complex64), 1e6)
channels = MultiChannelWaveform.join([a, a], {"comment": "two channels"})
channels.save("channels.npz")

loaded = RsWaveform.load("channels.npz")
print(type(loaded).__name__, loaded.meta)

with np.load("channels.npz") as archive:
    print("layout" in archive.files, "file_meta" in archive.files)
```

```text
MultiChannelWaveform {'comment': 'two channels'}
True True
```

Files without these members load as before. The legacy writers (`npz.Save`, `convert`
and `write_many` for legacy items) do not write them, so their files are byte for byte
what they were. Readers of 0.6 and the legacy loaders ignore the new members: they read
the same samples and clocks, but see only the metadata of each entry.

### `scale`, `gain` and `full_scale_volts`

The 0.6 keyword `scale` meant one thing per format. The typed API names the meanings.

| Format | Meaning of `scale` in 0.6 | Use in 0.7 |
|---|---|---|
| wv | the int16 full scale (deprecated in 0.7, removed in 1.0) | `gain` in (0, 1] |
| iq.tar | the full-scale voltage in volts | `meta["full_scale_volts"]` for samples in volts; `scale=` for samples stored as they are |
| iqw | ignored, with a `UserWarning` | nothing |
| npz | ignored, with a `UserWarning` | nothing |

- wv: `save(path, gain=0.5)` writes samples at half of full scale. `gain` must be in
  (0, 1]. In 0.7 `scale` emitted a `DeprecationWarning`. 1.0 removes it: a wv save with
  `scale` always raises `TypeError`, whether or not `gain` is also given, and writes
  nothing. There is no `gain` for `scale=32768`, because `gain` cannot exceed 1.
  A wv file gets no volts: the key `full_scale_volts` has no effect on a wv save.
- iq.tar: the file stores a `ScalingFactor` in volts, and a load multiplies the stored
  samples by it, so `Waveform.iq` holds volts. `save(w)` writes `full_scale_volts`
  from the metadata, or 1, and stores the samples divided by it. `save(w, scale=s)`
  writes `s` and the samples unchanged, as `scale` did in 0.6.
- A loaded file therefore saves and loads back with the same `full_scale_volts` and the
  same samples, within the precision of the stored samples (float32 for float32 and
  integer payloads). Do not pass the loaded factor as `scale`:
  `save(w, scale=w.meta["full_scale_volts"])` writes the samples unchanged and applies
  the factor a second time on the next load. A `full_scale_volts` that is 0 or infinite
  at the precision of the samples (such as one above the float32 maximum for `complex64`),
  or that makes a finite sample overflow, raises `ValueError`. So does a text that is
  not a number, such as `"abc"`, and a number that is not positive and finite. A `bool`,
  a complex number, a list, a tuple, a dict or an array with several elements raises
  `TypeError`. `None` means not set, and the factor is 1. Finite nonzero samples that the
  division makes too small for the stored type are stored as 0, with a
  `ZeroedSamplesWarning` before the archive is written (see
  [Warnings on save and staging](#warnings-on-save-and-staging)).
- iqw and npz store neither. They ignore `gain` and `scale` and warn.
- iq.tar takes no `gain`: a typed save raises `TypeError` for it (it is not among the
  options in the table above), while the legacy `IqTar.save` and a global `gain` of
  `write_many` ignore it with a `UserWarning`.

```python
import numpy as np
import RsWaveform
from RsWaveform import Waveform

iq = np.full(4, 1 + 0j, dtype=np.complex64)

Waveform(iq, 1e6).save("half.wv", gain=0.5)
print(round(float(RsWaveform.load("half.wv").iq[0].real), 3))

Waveform(iq, 1e6, {"full_scale_volts": 2.0}).save("volts.iq.tar")
loaded = RsWaveform.load("volts.iq.tar")
print(loaded.meta["full_scale_volts"], round(float(loaded.iq[0].real), 3))

loaded.save("same.iq.tar")
again = RsWaveform.load("same.iq.tar")
print(again.meta["full_scale_volts"], round(float(again.iq[0].real), 3))

loaded.save("twice.iq.tar", scale=loaded.meta["full_scale_volts"])
print(round(float(RsWaveform.load("twice.iq.tar").iq[0].real), 3))
```

```text
0.5
2.0 1.0
2.0 1.0
2.0
```

### Pickle

Pickles of the legacy classes name the module of the class. The classes moved, so the
module names changed.

- Pickles written by 0.6.0 still load. They name the old module paths, which resolve to
  the classes in `RsWaveform.legacy`. Loading them emits no warning.
- Pickles written by 0.7 name `RsWaveform.legacy` and do not load on 0.6 or earlier
  (`ModuleNotFoundError`).
- The model classes are plain dataclasses and add no pickle support of their own. A
  pickle of them is tied to the RsWaveform version that wrote it. Save them to a file
  instead.

Unpickling runs code. Load only pickles that you trust.

```python
import pickle

import RsWaveform

storage = RsWaveform.legacy.RsWaveform(file="tests/data/dummy.wv").parent_storage
data = pickle.dumps(storage)
print(b"RsWaveform.legacy" in data)

with open("tests/data/pickles_060/storage.pkl", "rb") as handle:
    old = pickle.load(handle)  # written by 0.6.0
print(type(old).__module__)
```

```text
True
RsWaveform.legacy.storage
```

### Deprecation timeline

| Release | Old names (root and old modules) | `RsWaveform.legacy` |
|---|---|---|
| 0.6 | work, no warning | does not exist |
| 0.7.0 | work, `DeprecationWarning` once per name | available, no warning |
| 1.0 | removed from the root, see below | frozen; the same API as in 0.7 |
| 2.0 | not applicable | removed |

In 0.7 the old names emitted a `DeprecationWarning` when source code read them as
attributes (`RsWaveform.Storage`, `from RsWaveform import Storage`). 1.0 removes them, so
the same reads now raise:

- Reading an old name as an attribute raises `AttributeError`, and the message names the
  replacement.
- `from RsWaveform import Storage` and `from RsWaveform.storage import Storage` raise
  `ImportError` with the same message.
- `import RsWaveform`, `import RsWaveform.legacy` and the imports of the old modules stay
  silent. Unpickling 0.6.0 files stays silent too, because pickle resolves the old names.
- `hasattr(RsWaveform, "Storage")` is `False` and `getattr(RsWaveform, "Storage", None)`
  returns `None`. This holds for every removed root name except `RsWaveform`, `Iqw` and
  `IqTar`: the pickles of 0.6.0 name only these three at the package root, so they stay
  resolvable, and `hasattr` and `getattr` still see them although reading them in source
  raises. The old modules keep their removed names for the same reason, so
  `hasattr(RsWaveform.storage, "Storage")` is `True`.

```python
import RsWaveform

try:
    storage_class = RsWaveform.Storage
except AttributeError as error:
    print(error)
```

```text
RsWaveform.Storage was removed in 1.0; use RsWaveform.legacy.Storage instead, or the model type Waveform in new code
```

`RsWaveform.legacy` stays through 1.x.

#### Names removed in 1.0

Each row is a name that 1.0 removed. Reading it as an attribute raises `AttributeError`,
and a `from` import raises `ImportError`; both name the second column. The third column
is what to use in new code, where the model has an equivalent.

| Old name | Replacement | New code |
|---|---|---|
| `RsWaveform.RsWaveform` | `RsWaveform.legacy.RsWaveform` | `RsWaveform.load`, `RsWaveform.save` |
| `RsWaveform.Iqw` | `RsWaveform.legacy.Iqw` | `RsWaveform.load`, `RsWaveform.save` |
| `RsWaveform.IqTar` | `RsWaveform.legacy.IqTar` | `RsWaveform.load`, `RsWaveform.save` |
| `RsWaveform.ParentStorage` | `RsWaveform.legacy.ParentStorage` | `Waveform`, `MultiSegmentWaveform`, `MultiChannelWaveform` |
| `RsWaveform.Storage` | `RsWaveform.legacy.Storage` | `Waveform` |
| `RsWaveform.Meta` | `RsWaveform.legacy.Meta` | `Waveform.meta` |
| `RsWaveform.LoadInterface` | `RsWaveform.legacy.LoadInterface` | |
| `RsWaveform.SaveInterface` | `RsWaveform.legacy.SaveInterface` | |
| `RsWaveform.IndexedAccessor` | `RsWaveform.legacy.IndexedAccessor` | |
| `RsWaveform.IntegerIndexedProperty` | `RsWaveform.legacy.IndexedAccessor` | |
| `RsWaveform.META_WV_DEFAULTS` | `RsWaveform.legacy.meta.defaults.META_WV_DEFAULTS` | |
| `RsWaveform.META_IQTAR_DEFAULTS` | `RsWaveform.legacy.meta.defaults.META_IQTAR_DEFAULTS` | |
| `RsWaveform._KNOWN_META_KEYS` | `RsWaveform.legacy.rswaveform._KNOWN_META_KEYS` | |

`RsWaveform.IntegerIndexedProperty` is not in `RsWaveform.__all__`. It is removed in 1.0,
without an alias; use `RsWaveform.legacy.IndexedAccessor`.

The old modules are aliases of the modules in `RsWaveform.legacy`. Importing them is
silent. Reading a name from them raises `AttributeError`, and `from <module> import *`
binds nothing. A name of an old module that is not listed below follows the same rule:
`RsWaveform.<module>.<name>` becomes `RsWaveform.legacy.<module>.<name>`.

Assigning to a root name no longer reaches the legacy classes. In 0.7,
`RsWaveform.ParentStorage = ...` (and the same for `LoadInterface`, `SaveInterface`,
`_KNOWN_META_KEYS`, `io` and `warnings`) changed what the legacy classes used. Assign the
name in `RsWaveform.legacy.rswaveform` instead.

| Old name | Replacement | New code |
|---|---|---|
| `RsWaveform.storage.Storage` | `RsWaveform.legacy.Storage` | `Waveform` |
| `RsWaveform.storage.decode_datetime` | `RsWaveform.legacy.storage.decode_datetime` | |
| `RsWaveform.storage.encode_datetime` | `RsWaveform.legacy.storage.encode_datetime` | |
| `RsWaveform.storage.msgpack_import` | `RsWaveform.legacy.storage.msgpack_import` | |
| `RsWaveform.parent_storage.ParentStorage` | `RsWaveform.legacy.ParentStorage` | `Waveform`, `MultiSegmentWaveform`, `MultiChannelWaveform` |
| `RsWaveform.meta.Meta` | `RsWaveform.legacy.Meta` | `Waveform.meta` |
| `RsWaveform.meta.MetaWv` | `RsWaveform.legacy.meta.MetaWv` | |
| `RsWaveform.meta.MetaIqtar` | `RsWaveform.legacy.meta.MetaIqtar` | |
| `RsWaveform.meta.meta_base.MetaBase` | `RsWaveform.legacy.meta.meta_base.MetaBase` | |
| `RsWaveform.meta.meta_base.META_DATA_DICT` | `RsWaveform.legacy.meta.meta_base.META_DATA_DICT` | |
| `RsWaveform.meta.meta_wv.MetaWv` | `RsWaveform.legacy.meta.meta_wv.MetaWv` | |
| `RsWaveform.meta.meta_wv.META_WV_DEFAULTS` | `RsWaveform.legacy.meta.meta_wv.META_WV_DEFAULTS` | |
| `RsWaveform.meta.meta_iqtar.MetaIqtar` | `RsWaveform.legacy.meta.meta_iqtar.MetaIqtar` | |
| `RsWaveform.meta.meta_iqtar.META_IQTAR_DEFAULTS` | `RsWaveform.legacy.meta.meta_iqtar.META_IQTAR_DEFAULTS` | |
| `RsWaveform.meta.defaults.DEFAULT_CLOCK_HZ` | `RsWaveform.legacy.meta.defaults.DEFAULT_CLOCK_HZ` | |
| `RsWaveform.meta.defaults.DefaultClock` | `RsWaveform.legacy.meta.defaults.DefaultClock` | |
| `RsWaveform.meta.defaults.META_WV_DEFAULTS` | `RsWaveform.legacy.meta.defaults.META_WV_DEFAULTS` | |
| `RsWaveform.meta.defaults.META_IQTAR_DEFAULTS` | `RsWaveform.legacy.meta.defaults.META_IQTAR_DEFAULTS` | |
| `RsWaveform.load_interface.LoadInterface` | `RsWaveform.legacy.LoadInterface` | |
| `RsWaveform.save_interface.SaveInterface` | `RsWaveform.legacy.SaveInterface` | |
| `RsWaveform.save_interface.warn_gain_ignored` | `RsWaveform.legacy.save_interface.warn_gain_ignored` | |
| `RsWaveform.save_interface.warn_gain_and_scale_ignored` | `RsWaveform.legacy.save_interface.warn_gain_and_scale_ignored` | |
| `RsWaveform.utility.integer_indexedproperty.IndexedAccessor` | `RsWaveform.legacy.IndexedAccessor` | |

#### Other names that are removed in 1.0

0.7 warned on use of these names. 1.0 removes them: each one now raises an error or
fails to import.

| Removed | Use instead |
|---|---|
| `scale=` of a wv save (`save`, `WvWriter`, `write_many`, `convert`) | `gain=`, or neither for full scale |
| `IntegerIndexedProperty`, from the root or from `utility.integer_indexedproperty` | `IndexedAccessor` from `RsWaveform.legacy` |
| the `write_many` of the `wv` package | `write_many` from `RsWaveform`, with `target_format="wv"` for files of any suffix |
| a `bool` key such as `wf.data[True]` | an `int` key (in 1.0 it raises `ValueError`) |
| the module `utility.fake_jit` of the package | nothing: RsWaveform no longer uses numba |
| the private `wv.Load` helpers of 0.5 and 0.6 (`_extract_pairs`, `_fix_to_double`, `_extract_iq_chunks` and the regular-expression helpers) | `_extract_iq` for a payload hook, or a codec |

### Subclass hooks and codecs stay

Code that subclasses the legacy `Load` and `Save` classes keeps working, with one
exception for iqw loading, listed below. The hooks and the codec contract are part of
the legacy API. They stay through 1.x, and 0.7 emits no warning for them.

The legacy classes bind the hooks and pass them into the format adapter, so an
overriding subclass controls the payload as in 0.6. This holds for the wv hooks and for
`iqw.Save._prepare_data`. For iqw loading it holds only for `load_in_chunks`, see the
last bullets. `RsWaveform.load` and
`RsWaveform.save` do not call hooks. They decode and encode with the stock code and the
registered codecs.

- `wv.Load._extract_iq(tags, dtype)` is a static method. The core passes `dtype` only
  when it is not `complex64`, so an override with the signature `(tags)` works for the
  default `dtype`. An override replaces the codec step for a `WWAVEFORM` payload, so
  the override must decrypt. The core logs this at debug level only.
- `wv.Save._prepare_data(data, scale, rounding="half_away")` is a static method. The
  first argument is the legacy `Storage` to quantize. The core passes `rounding` only
  when it is not `"half_away"`. For another value it raises `TypeError` if the override
  has neither a `rounding` parameter nor `**kwargs`. An override replaces the encoding
  step, so the override must encrypt.
- `iqw.Save._prepare_data(iq_samples)` works the same way: an override replaces the
  encoding step. With an overridden `iqw.Save._write` or `_write_data`, a failing
  encode instead leaves the opened file (empty or partial) behind, as it did before;
  without such an override a failing encode leaves no file.
- `iqw.Load.load()` does not call an overridden `_extract_iq(content)` (an instance
  method) or `_extract_data`. It decodes through the format adapter. It has done so
  since 0.6.0; 0.5.0 called the overrides. `iqw.Load.load_in_chunks()` still calls
  them. The decision on `load()` is open. If you rely on such an override, test it
  against your version.
- A subclass of `wv.Load` that defines `_extract_iq_chunks` raises `TypeError` when the
  class is created, because 1.0 removed the hook. Override `_extract_iq` instead: a
  window of `load_in_chunks` goes through it too.

```python
import numpy as np
from RsWaveform import wv
from RsWaveform.legacy import RsWaveform as LegacyWaveform

calls = []


class CountingLoad(wv.Load):
    @staticmethod
    def _extract_iq(tags, dtype=np.complex64):
        calls.append("extract")
        return wv.Load._extract_iq(tags, dtype)


class CountingSave(wv.Save):
    @staticmethod
    def _prepare_data(data, scale=32767, rounding="half_away"):
        calls.append("prepare")
        return wv.Save._prepare_data(data, scale, rounding)


wf = LegacyWaveform(
    load=CountingLoad, save=CountingSave, file="tests/data/dummy.wv"
)
wf.save("hooked.wv")
print(calls)
```

```text
['extract', 'prepare']
```

The codec contract is unchanged. A payload codec for a binary tag provides `tags`,
`api_version = 1`, `decode(payload, tags)` and `encode(payload, meta)`. Register it
with `RsWaveform.codecs.register_codec` or the entry-point group `rswaveform.codecs`.
`RsWaveform.load` and `RsWaveform.save` use the registered codecs: an encrypted wv file
loads and saves through them. Without a codec, they raise `CodecNotFoundError`.

```python
import numpy as np
import RsWaveform
from RsWaveform import Waveform
from RsWaveform.codecs import register_codec


class XorCodec:
    tags = ("WWAVEFORM",)
    api_version = 1

    def decode(self, payload, tags):
        return bytes(byte ^ 0x55 for byte in payload)

    def encode(self, payload, meta):
        return bytes(byte ^ 0x55 for byte in payload)


register_codec(XorCodec())

w = Waveform(np.full(8, 0.5 + 0j, dtype=np.complex64), 1e6, {"encryption_flag": True})
w.save("encrypted.wv")
loaded = RsWaveform.load("encrypted.wv")
print(loaded.meta["encryption_flag"], round(float(loaded.iq[0].real), 3))
```

```text
True 0.5
```

#### A `write_many` call with wv and iq.tar targets

A `write_many` call that has a wv target and an iq.tar target cannot pass an iq.tar
`scale` any more. `scale` is removed for wv, so the call raises `TypeError` for the
whole batch and writes no file. Split the batch into two calls, one per format. Use
`gain` for the wv call and `scale` for the iq.tar call:

```python
import numpy as np
from RsWaveform import Waveform, write_many

w = Waveform(np.full(4, 0.5 + 0j, dtype=np.complex64), 1e6)

try:
    write_many([("a.wv", w), ("b.iq.tar", w)], scale=2.0)
except TypeError as error:
    print(error)

write_many([("a.wv", w)], gain=0.5)
write_many([("b.iq.tar", w)], scale=2.0)
```

```text
scale is removed for wv files; use gain instead
```

A batch of both formats without `scale` still works.

### Checklist

1. Run your tests on 0.6 or 0.7 with `-W error::DeprecationWarning`. Each warning names
   a replacement.
2. Replace the old names with `RsWaveform.legacy.<name>`, or move to `RsWaveform.load`
   and `RsWaveform.save`.
3. Replace `scale=` of wv saves with `gain=`. Saves of loaded iq.tar files need no
   `scale=1`; do not pass the loaded `full_scale_volts` as `scale`.
4. If 0.6 must read your pickles, write them with 0.6, or stop using pickle for
   waveform data. Pickles written by 0.7 do not load on 0.6.
5. Items 1 to 3 are also the first steps of the upgrade to 1.0. For 1.0, follow the
   0.7 to 1.0 section at the top of this guide.
