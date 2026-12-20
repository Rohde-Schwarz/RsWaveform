# RsWaveform

[![Documentation Status](https://readthedocs.org/projects/rswaveform/badge/?version=latest)](https://rswaveform.readthedocs.io/en/latest/?badge=latest) [![Build Status](https://github.com/Rohde-Schwarz/RsWaveform/actions/workflows/tests.yml/badge.svg)](https://github.com/Rohde-Schwarz/RsWaveform/actions/) [![PyPI Versions](https://img.shields.io/pypi/pyversions/RsWaveform.svg)](https://pypi.python.org/pypi/RsWaveform) ![PyPI - Downloads](https://img.shields.io/pypi/dm/RsWaveform)  [![PyPI Status](https://img.shields.io/pypi/status/RsWaveform.svg)](https://pypi.python.org/pypi/RsWaveform) [![PyPI License](https://img.shields.io/badge/License-MIT-green)](https://github.com/Rohde-Schwarz/RsWaveform/blob/main/LICENSE)

> Load, manipulate and save R&S waveform files

The RsWaveform package provides a convenient and easy-to-use software solution for creating and modifying waveform files that can be used with Rohde & Schwarz instruments, but it does not provide access to encrypted waveform files that require a license.

## Purpose

### What it does

The RsWaveform package is a software tool developed by Rohde & Schwarz that allows you to create waveform files that can be used with Rohde & Schwarz instruments. This tool can help you to easily create waveform files that match your specific needs, or to load existing waveform files in various formats such as wv, iqtar, and iqw, modify them, and store them again for future use.

### What it not does

The RsWaveform package does not have the capability to load encrypted waveform files that require a license. These waveform files can only be used with a licensed Rohde & Schwarz product, and cannot be modified or analyzed without the appropriate license.

## Installation

Install from pypi.org:

```sh
$ pip install RsWaveform
```

You need at least Python 3.10.

If you load iq.tar files from untrusted sources, install the `iqtar-secure` extra:

```sh
$ pip install "RsWaveform[iqtar-secure]"
```

With it, the iq.tar XML is parsed with [defusedxml](https://pypi.org/project/defusedxml/).
Without it, RsWaveform uses the standard library parser and rejects DOCTYPE and ENTITY
declarations itself, which blocks entity expansion attacks; defusedxml adds further
protection against malicious XML.

## Setup environment

To set up your environment, just run

```sh
pip install -r requirements-dev.txt
```

## Usage

### Quick start

`RsWaveform.load` reads a wv, iqw, iq.tar or npz file and returns what it holds. `save` writes it. The format comes from the file suffix.

```python
import numpy as np
import RsWaveform
from RsWaveform import Waveform

# A waveform: complex samples, the sample rate in Hz, and metadata.
iq = (0.5 * np.exp(2j * np.pi * np.arange(1000) / 100)).astype(np.complex64)
Waveform(iq, 1e6, {"comment": "tone"}).save("tone.wv")

# Load it. The result is a Waveform, because the file holds one segment.
w = RsWaveform.load("tone.wv")
print(type(w).__name__, w.clock, w.meta["comment"])
print(w.iq.dtype, len(w.iq))

# Write the same waveform to other formats.
w.save("tone.iq.tar")
w.save("tone.npz")
```

The class that you call decides the type of the result. A file with several segments (wv) or channels (iq.tar) needs the matching collection:

```python
import RsWaveform
from RsWaveform import MultiSegmentWaveform, Waveform

single = Waveform.load("tests/data/dummy.wv")
segments = MultiSegmentWaveform.load("tests/data/dummy_mwv.wv")
print(len(segments), [part.clock for part in segments.parts])

# Waveform.load raises RsWaveformError for a file with several segments.
try:
    Waveform.load("tests/data/dummy_mwv.wv")
except RsWaveform.RsWaveformError as error:
    print("several segments:", error)
```

Save a collection the same way, and use `MultiChannelWaveform` for iq.tar files with several channels:

```python
import numpy as np
import RsWaveform
from RsWaveform import MultiChannelWaveform, MultiSegmentWaveform, Waveform

iq = np.zeros(8, dtype=np.complex64)
first = Waveform(iq, 1e6)
second = Waveform(iq[:4], 2e6)

MultiSegmentWaveform([first, second]).save("segments.wv")  # segments may differ
MultiChannelWaveform([first, first]).save("channels.iq.tar")  # channels may not
print(type(RsWaveform.load("segments.wv")).__name__)
print(type(RsWaveform.load("channels.iq.tar")).__name__)
```

`Waveform`, `MultiSegmentWaveform` and `MultiChannelWaveform` are dataclasses. `read_many(paths, as_type="auto")` loads many files as these types, and `write_many` accepts them. [MIGRATION.md](https://github.com/Rohde-Schwarz/RsWaveform/blob/main/MIGRATION.md) explains the metadata, the options of each format, `scale` versus `gain` and the deprecation timeline, and maps 0.6 code to the new API. The [versioning and deprecation policy](https://github.com/Rohde-Schwarz/RsWaveform/blob/main/docs/policy.md) says what is public and what counts as a breaking change.

### Legacy classes

```py
import RsWaveform
```

The classes `RsWaveform`, `Iqw` and `IqTar` (and `ParentStorage`, `Storage`, `Meta`, `LoadInterface`, `SaveInterface` and `IndexedAccessor`) live in `RsWaveform.legacy` and stay available, with the behavior of 0.6. Since 1.0, reading them through the package root (`RsWaveform.Iqw`) or through the old modules (`RsWaveform.storage`, `RsWaveform.meta` and so on) raises `AttributeError` with the new path. The same holds for the root constants `META_WV_DEFAULTS` and `META_IQTAR_DEFAULTS` (now in `RsWaveform.legacy.meta.defaults`) and the private `_KNOWN_META_KEYS` (now in `RsWaveform.legacy.rswaveform`). Importing `RsWaveform` and `RsWaveform.legacy` is silent, and so is loading 0.6.0 pickles. The `RsWaveform.legacy` package itself stays, frozen through 1.x, and is removed in 2.0; there is no 0.8 release. The examples below use the new location of the legacy classes and show their results as comments.

### Load waveform files (legacy classes)

```py
import RsWaveform

filename = "tests/data/dummy.wv"
wv = RsWaveform.legacy.RsWaveform(file=filename)
# default loader + saver will be used which is currently a ".wv" type
# This is the same as wv = RsWaveform.legacy.RsWaveform(load=RsWaveform.wv.Load, save=RsWaveform.wv.Save, file=filename)
wv.data[0]
# array([0.20001832+0.40000612j, 0.6000244 +0.80001223j], dtype=complex64)
wv.meta[0]
# {
#     'type': 'SMU-WV',
#     'copyright': 'Rohde & Schwarz',
#     'comment': 'Test waveform file',
#     'clock': 100000000.0,
#     'marker': {'marker_list_1': [[0, 1], [32, 0], [63, 0]]},
#     'control_length': 2,
#     'control_list': array([[0, 1], [1, 0], [1, 0], [0, 1]], dtype=uint8),
#     'rms': 2.220703,
#     'peak': 0.0,
#     'samples': 2,
#     'reflevel': -20.0,
#     'date': datetime.datetime(2025, 7, 29, 9, 43, 51),
#     'encryption_flag': False,
#     'center_frequency': 1000000000.0,
#     'scalingfactor': 1
# }
```

### Save waveform files (legacy classes)

```py
import RsWaveform
import numpy as np
import datetime

wv = RsWaveform.legacy.RsWaveform()  # default loader + saver will be used which is currently a ".wv" type
# This is the same as wv = RsWaveform.legacy.RsWaveform(load=RsWaveform.wv.Load, save=RsWaveform.wv.Save)
wv.data[0] = np.ones((2,)) + 1j * np.zeros((1,))
# Set values as dict
wv.meta[0].update({
    'type': 'SMU-WV',
    'copyright': 'Rohde & Schwarz',
    'level offs': (2.220459, 0.0),
    'date': datetime.datetime.now(),
    'clock': 100000000.0,
    'control length': 2,

})
# or use the meta data properties
wv.meta[0].comment = 'Test waveform file'
wv.meta[0].marker.update({'marker_list_1': [[0, 1], [32, 0], [63, 0]]})
# save to file
wv.save(r"someFileName.wv")
```

Marker dictionary keys use underscores, such as `marker_list_1`. The writer
converts these keys to the waveform file's `MARKER LIST 1` tags.

### Scaling, errors and validation

Full scale is +-1.0 = +-32767 (the wv specification). To write smaller codes, pass `gain` in (0, 1], for example `save(..., gain=0.5)`. The `scale` keyword is removed for wv in 1.0 and raises `TypeError`. Samples beyond full scale are clipped, and the save then warns once with `ClippingWarning` (a `UserWarning`; silence it with `warnings.filterwarnings("ignore", category=ClippingWarning)`). Saving to iqw drops the clock, because iqw stores none; a clock other than 1 GHz, the clock of a loaded iqw file, warns with `ClockNotStoredWarning`. A typed iq.tar save without `scale` stores finite nonzero samples that are too small for the stored type, after division by `full_scale_volts`, as 0 and warns with `ZeroedSamplesWarning` (a `UserWarning`; silence it with `warnings.filterwarnings("ignore", category=ZeroedSamplesWarning)`). All warnings point at the line that calls `save`. Loading returns `complex64`; pass `dtype=np.complex128` for double precision. Malformed files raise `WvParseError` / `IqTarParseError` (both `ValueError`); spec deviations warn with `WvSpecWarning` / `IqTarSpecWarning`, or raise with `strict=True`. Unknown wv tags are kept in `meta["unknown_tags"]`.

Import the warning classes from the package root and filter them as needed:

```python
import warnings
from RsWaveform import ClippingWarning, ClockNotStoredWarning, ZeroedSamplesWarning

warnings.filterwarnings("ignore", category=ClippingWarning)
warnings.filterwarnings("error", category=ClockNotStoredWarning)
warnings.filterwarnings("ignore", category=ZeroedSamplesWarning)
```

The `scale` keyword means one thing per format. For `.wv` it is removed in 1.0: use `gain` in (0, 1], or omit it for full scale. For iq.tar it is the full-scale voltage, written as `<ScalingFactor unit="V">` in volts; the samples are written unchanged and loading multiplies them by it. For the typed API an iq.tar `Waveform.iq` holds volts: `RsWaveform.save(w, path)` without `scale` writes `w.meta["full_scale_volts"]` and stores the samples normalized by it, so a loaded file saves and loads back with the same samples, within the precision of the stored samples, while `save(w, path, scale=w.meta["full_scale_volts"])` writes the samples unchanged and so applies the factor twice on the next load. iqw stores neither, so a typed save ignores `scale` and `gain` there with a `UserWarning`. A typed iq.tar save takes no `gain` and raises `TypeError` for it; the legacy `IqTar.save` and a global `gain` of `write_many` ignore it with a `UserWarning` instead.

### Streaming, bulk writing and conversion

```python
import numpy as np
from RsWaveform import Waveform, WvWriter, convert, write_many

blocks = [np.zeros(1000, dtype=np.complex64), np.ones(1000, dtype=np.complex64)]
with WvWriter("big.wv", clock=100e6) as writer:  # constant memory
    for block in blocks:
        writer.write(block)

# convert needs an existing iqw file; save one first.
Waveform(np.zeros(8, dtype=np.complex64), 1e9).save("capture.iqw")
convert("capture.iqw", "capture.wv", clock=100e6)  # format from the suffix; iqw has no clock

items = [
    (f"part{i}.npz", Waveform(np.zeros(8, dtype=np.complex64), 1e6)) for i in range(2)
]
write_many(items, workers=2)  # many files, shared header work
```

`RsWaveform.legacy.RsWaveform().load_in_chunks(file, nr_samples, samples_offset)` reads a window of a wv file without reading the whole file.

### Bulk reading and writing

`write_many` and `read_many` handle many files in one call, in any format. Each file's format comes from its suffix (`.wv`, `.iqw`, `.iq.tar`, `.npz`) or from `target_format=`. `write_many` takes `(path, item)` pairs or a mapping from path to item. An item is either a `WaveformItem`, a dict with the samples under `data` and the meta data of one segment under `meta`, or a legacy waveform instance: `RsWaveform.legacy.RsWaveform` (also `Iqw` and `IqTar`) or `RsWaveform.legacy.ParentStorage`. An instance is saved as it is, with all of its segments, channels and meta data, including a `date` it holds, so the results of `read_many` can be written back directly. A `WaveformItem` without a `date` gets the start time of the call, so the files of one call share one `DATE` tag. Put meta data that all files share into each item.

Every item is checked before the first write. A malformed item, a duplicate path or an unknown keyword argument (`TypeError`) raises without writing anything. `workers` runs the files on a thread pool, and results keep the input order. A failed file does not stop the batch: the call raises `WriteManyError` or `ReadManyError` (both `BulkError`, a `ValueError`) with `.errors` as `(index, target, exception)`, and `ReadManyError.results` holds the other loaded files.

The formats keep different parts of a multi-segment waveform. npz keeps each segment with its meta data, and wv writes one MWV file. The typed `save` of a `MultiSegmentWaveform` or `MultiChannelWaveform` to npz also records which of the two it is and its file meta data, so `load` returns the same type; `convert` and `write_many` of legacy items (`WaveformItem`, `RsWaveform.legacy.RsWaveform`, `RsWaveform.legacy.ParentStorage`) write the plain entries only; only the typed `save` writes `layout` and the file meta data, and `write_many` uses it for model objects (see below). A legacy item keeps that shape in iq.tar: its segments are stored as channels, which need the same number of samples. iqw stores neither meta data nor segments, so an iqw file holds one segment: saving a legacy waveform with more than one segment raises `ValueError` and writes nothing, also in `write_many` with a legacy item. The typed API is stricter: a `MultiSegmentWaveform` cannot be saved to iqw or iq.tar at all and raises `TypeError` (see below). Save each segment to its own file. npz keeps meta values of Python and numpy types, such as `complex`, `datetime64` and `timedelta64`, exactly, without pickle.

```python
import numpy as np
from RsWaveform import WaveformItem, read_many, write_many

samples_a = np.zeros(4, dtype=np.complex64)
samples_b = np.full(4, 0.5 + 0j, dtype=np.complex64)
wv_item: WaveformItem = {"data": samples_a, "meta": {"clock": 1e6}}
paths = write_many(
    [("a.wv", wv_item), ("b.iqw", {"data": samples_b, "meta": {"clock": 1e9}})],
    workers=2,
)
[a, b] = read_many(paths, workers=2)  # ParentStorage objects, input order
a.storages[0].data  # complex samples of a.wv

write_many(zip(["a.npz", "b.npz"], [a, b]))  # keeps segments and meta data
```

To work with the typed model objects (`Waveform`, `MultiSegmentWaveform`, `MultiChannelWaveform`) instead, pass `as_type=` to `read_many`: a model type loads every file as that type, and `"auto"` (or `None`) gives what each file holds, as `load` does. Without `as_type` the result stays a list of `RsWaveform.legacy.ParentStorage` objects. `write_many` accepts the model objects as items, mixed with the items above. A model object is written by the typed `save`, so a `MultiSegmentWaveform` or `MultiChannelWaveform` in an npz file has the `layout` and file meta data members and `read_many(..., as_type="auto")` gives back the same type, while a legacy item in the same call is written as plain entries without them. A format that cannot hold a type (for example iqw and a `MultiSegmentWaveform`) raises `TypeError` before anything is read or written.

```python
import numpy as np
from RsWaveform import read_many, write_many

wv_item = {"data": np.zeros(4, dtype=np.complex64), "meta": {"clock": 1e6}}
iqw_item = {"data": np.zeros(4, dtype=np.complex64), "meta": {"clock": 1e9}}
paths = write_many([("a.wv", wv_item), ("b.iqw", iqw_item)])

waveforms = read_many(paths, as_type="auto", workers=2)  # Waveform, MultiSegmentWaveform, ...
write_many([("copy.npz", waveforms[0]), ("raw.wv", wv_item)])
```

### Payload codecs

Binary payload tags are decoded by codecs registered in the `rswaveform.codecs` entry-point group (or with `RsWaveform.codecs.register_codec`). A codec provides `tags`, `api_version = 1`, `decode(payload, tags)` and `encode(payload, meta)`. If no codec is installed for a tag, loading raises `CodecNotFoundError`.

### Register a file format

`RsWaveform.registry.register_format` adds a file format. `load`, `save` and `convert` then use its name: `format=` for `load` and `save`, and `source_format=` or `target_format=` for `convert`. A format is a decoder, an encoder and the model types it can hold. A registered format has no suffix, so pass its name. The name is lowercase without surrounding whitespace. `load`, `save` and `convert` match a name in lowercase, built-in or registered, so `"WV"` selects `wv` and `"Samples"` selects `samples`. A built-in name (`wv`, `iqw`, `iqtar`, `npz`) cannot be registered or replaced, and a name that is already registered raises `ValueError` unless you pass `replace=True`. `read_many` and `write_many` support the built-in formats only in 1.0 and raise `ValueError` for a registered name. The registration lasts for the process.

The example registers a text format: a `clock` line and one `real imag` line per sample.

```python
import numpy as np
import RsWaveform
from RsWaveform import Waveform, registry


def read_samples(path):
    with open(path, encoding="utf-8") as file:
        clock = float(file.readline().removeprefix("clock "))
        samples = [complex(*map(float, line.split())) for line in file]
    return Waveform(np.array(samples, dtype=np.complex128), clock)


def write_samples(path, waveform):
    with open(path, "w", encoding="utf-8") as file:
        file.write(f"clock {float(waveform.clock)!r}\n")
        for value in waveform.iq:
            file.write(f"{float(value.real)!r} {float(value.imag)!r}\n")


registry.register_format(
    "samples",
    accepted_types=(Waveform,),
    decode=read_samples,
    encode=write_samples,
)

tone = Waveform(np.full(4, 0.5, dtype=np.complex64), 1e6)
tone.save("tone.samples", format="samples")
loaded = RsWaveform.load("tone.samples", format="samples")
print(loaded.clock, len(loaded.iq))

RsWaveform.convert("tone.samples", "tone.wv", source_format="samples", target_format="wv")
print(type(RsWaveform.load("tone.wv")).__name__)
```

```text
1000000.0 4
Waveform
```

### Performance

1M samples, best of 7 (`python benchmarks/run.py --label <name> --repeat 7`):

| Operation | 0.5.0 | 0.6.0 |
|-----------|------:|------:|
| wv load | 2330 ms | 6 ms |
| wv save | 29 ms | 31 ms |
| iqw load | 218 ms | 2 ms |
| iqw save | 312 ms | 5 ms |
| iq.tar load, 1 channel | 244 ms | 12 ms |
| iq.tar save, 1 channel | 421 ms | 24 ms |
| iq.tar load, 2 channels | 650 ms | 26 ms |
| iq.tar save, 2 channels | 910 ms | 54 ms |

Measured with `benchmarks/run.py` (1M samples, best of 7), 0.5.0 and 0.6.0 back to back on the same machine; see `benchmarks/results/before_full.json` and `after.json`. Timings vary by about 20% between runs. wv save is on par with 0.5.0 although it now also rounds half away from zero, clips and checks for non-finite values. For 0.7.0 against 0.6.0, see the measurement note in `benchmarks/README.md`. For 0.7.0 against 0.6.0 — import time, the first load in a process, and loads of many small files — see `benchmarks/README.md`.

### Load iqw files (legacy classes)

```py
import RsWaveform

filename = "tests/data/dummy.iqw"
iqw = RsWaveform.legacy.Iqw(
    file=filename)  # default loader + saver will be used which is
# currently a ".iqw" type
# This is the same as iqw = RsWaveform.legacy.Iqw(load=RsWaveform.iqw.Load,
# save=RsWaveform.iqw.Save, file=filename)
iqw.data[0]
# array([0.2+0.4j, 0.6+0.8j], dtype=complex64)
```

### Save iqw files (legacy classes)

```py
import RsWaveform
import numpy as np

iqw = RsWaveform.legacy.Iqw()  # default loader + saver will be used which is
# currently a ".iqw" type
# This is the same as iqw = RsWaveform.legacy.Iqw(load=RsWaveform.iqw.Load,
# save=RsWaveform.iqw.Save)
iqw.data[0] = np.ones((2,)) + 1j * np.zeros((1,))
iqw.save(r"someFileName.iqw")  # save to file
```

### Load iqtar files (legacy classes)

```py
import RsWaveform
import datetime

filename = "tests/data/dummy.iq.tar"
iqtar = RsWaveform.legacy.IqTar(file=filename)
# default loader + saver will be used which is
# currently a ".iqw" type
# This is the same as iqtar = RsWaveform.legacy.IqTar(load=RsWaveform.iqtar.Load,
# save=RsWaveform.iqtar.Save, file=filename)
iqtar.data[0]
# array([0.2+0.4j, 0.6+0.8j], dtype=complex64)
iqtar.meta[0]
# {
#     'type': ('SMU-WV', 0),
#     'copyright': 'Rohde & Schwarz',
#     'comment': 'RS WaveForm, TheAE-RA',
#     'clock': 10000.0,
#     'marker': {},
#     'control_length': None,
#     'control_list': None,
#     'rms': None,
#     'peak': None,
#     'samples': 2,
#     'reflevel': None,
#     'date': datetime.datetime(2023, 3, 1, 10, 19, 37, 43312),
#     'scalingfactor': 1.0,
#     'datatype': 'float32',
#     'format': 'complex',
#     'name': 'Python iq.tar Writer (iqdata.py)',
#     'center_frequency': 1000000000.0
# }

```

### Save iqtar files (legacy classes)

```py
import RsWaveform
import datetime
import numpy as np

iqtar = RsWaveform.legacy.IqTar()
# default loader + saver will be used which is
# currently a ".iqw" type
# This is the same as iqtar = RsWaveform.legacy.IqTar(load=RsWaveform.iqtar.Load,
# save=RsWaveform.iqtar.Save, file=filename)
iqtar.data[0] = np.ones((2,)) + 1j * np.zeros((1,))
# Set values as dict
iqtar.meta[0].update({
    'clock': 10000.0,
    'scalingfactor': 1.0,
    'datatype': 'float32',
    'format': 'complex',
    'name': 'Python iq.tar Writer (iqdata.py)',
    "datetime": datetime.datetime.now(),
})
# or use the meta data properties
iqtar.meta[0].comment = 'RS WaveForm, TheAE-RA'
# save to file
iqtar.save("somefilename.iq.tar")
```

### Digital signal processing utilities

The RsWaveform package provides also these convenience functions for digital
signal processing

- normalize
- calculate_peak - output as dB
- calculate_rms - output as dB
- calculate_par - output as dB
- convert_to_db - amplitude based

You can use them as following

```py
import RsWaveform
import numpy as np

data = RsWaveform.normalize(np.ones((2,)) + 1j * np.zeros((1,)))

RsWaveform.calculate_peak(data)
# 0.0
RsWaveform.calculate_rms(data)
# 0.0
RsWaveform.calculate_par(data)
# 0.0
```

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, tests, rules and the pull request flow.
