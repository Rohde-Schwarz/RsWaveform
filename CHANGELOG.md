## Changelog

### 0.6.0 (unreleased)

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

- Encrypted payloads (`WWAVEFORM`) need a codec from the `rswaveform.codecs` entry
  point group; without one, loading raises `CodecNotFoundError`.
- Unknown or deviating tags warn instead of being silently dropped or truncated;
  comments are no longer cut at punctuation.

### Unreleased (0.5.x)

- Initial version with support for ".wv", ".iqtar" and ".iqw" waveform files
