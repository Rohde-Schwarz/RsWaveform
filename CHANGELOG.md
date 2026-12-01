## Changelog

### 0.6.0 (unreleased)

#### Performance

Median of 7 runs, 1M complex samples, 0.5.0 compared with this release (#5):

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

#### Removed

- Python 3.9 (end of life since October 2025). RsWaveform now requires Python 3.10 or newer.

#### Fixed

- Loading a wv file is up to several hundred times faster (vectorized decoding, tag
  tokenizer instead of whole-file regular expressions).
- wv samples use the specified full scale: +-1.0 maps to +-32767. 0.5.x loaded with
  32767 but saved with 32768, so loading and saving a file changed up to 53,247 of
  the 65,536 sample codes by up to 8 LSB. `save(..., scale=32768)` together with
  `rounding="half_even"` reproduces the 0.5.x bytes.
- Level calculations (`calculate_peak`, `calculate_rms`, `LEVEL OFFS`) no longer round
  through float16.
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

#### Added

- Typed errors: `WvParseError`, `IqTarParseError` (both `ValueError`), warnings
  `WvSpecWarning` and `IqTarSpecWarning`; `strict=True` turns warnings into errors.
- `meta["unknown_tags"]` keeps unknown wv tags as `(name, raw bytes)`.
- `RsWaveform.formats` (sample formats) and `RsWaveform.codecs` (payload codec
  registry, entry-point group `rswaveform.codecs`).
- `WvWriter` for streaming writes (#35), `write_many` (#37) and `convert` plus
  `iqw2iqtar`, `iqtar2wv`, ... (#16).
- `RsWaveform(clock=1e9)` keyword arguments populate the metadata (#7).
- `dtype=np.complex128` read option; `complex64` stays the default.
- Benchmarks (`benchmarks/`), golden files, fuzz tests and an optional corpus test
  (`RSWAVEFORM_TESTDATA`).

#### Deprecated

- `RsWaveform.utility.fake_jit` (numba is no longer used) and the private
  `wv.Load._extract_pairs`, `_fix_to_double`, `_extract_iq_chunks`.

#### Changed

- Linting moved from black, isort, flake8, pydocstyle, pylint and mypy to ruff
  (format, style, imports, docstrings, complexity, security) and ty (types).
- Encrypted payloads (`WWAVEFORM`) need a codec from the `rswaveform.codecs` entry
  point group; without one, loading raises `CodecNotFoundError`.
- Unknown or deviating tags warn instead of being silently dropped or truncated;
  comments are no longer cut at punctuation.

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