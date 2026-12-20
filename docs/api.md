## API Documentation

```{eval-rst}
.. automodule:: RsWaveform
  :members:
```

### Format registry

`RsWaveform.registry` registers a file format for `load`, `save` and `convert`. See
the example in the usage guide.

```{eval-rst}
.. automodule:: RsWaveform.registry
  :members:
```

## Public names

These are the names of `RsWaveform.__all__`. Adding a name is a minor release; removing
one is a breaking change. See the [versioning and deprecation policy](policy.md).

### Loading and saving

- `load`
- `save`
- `Waveform`
- `MultiSegmentWaveform`
- `MultiChannelWaveform`
- `WaveformLike`
- `WvWriter`

### Bulk and conversion

- `read_many`
- `write_many`
- `WaveformItem`
- `convert`

### Signal processing

- `calculate_par`
- `calculate_peak`
- `calculate_rms`
- `convert_to_db`
- `normalize`

### Format registry

- `registry`

### Errors and warnings

- `RsWaveformError`
- `WaveformFileError`
- `WvParseError`
- `IqTarParseError`
- `CodecError`
- `CodecNotFoundError`
- `EncryptionNotSupportedError`
- `BulkError`
- `WriteManyError`
- `ReadManyError`
- `WvSpecWarning`
- `IqTarSpecWarning`
- `ClippingWarning`
- `ClockNotStoredWarning`
- `ZeroedSamplesWarning`

### Old module aliases

These two names are the old module paths of `RsWaveform.legacy.load_interface` and
`RsWaveform.legacy.save_interface`, from 0.6.0. They stay in `__all__` through 1.x, for
old imports and for pickles. Reading a name that the legacy module does not have raises
`AttributeError`. They are removed in 2.0 at the earliest.

- `load_interface`
- `save_interface`

## Frozen packages

These packages are not in `__all__`. Their contracts are frozen, as the policy describes.

- `legacy`: the classes of 0.6 (`RsWaveform.legacy.RsWaveform`, `Iqw`, `IqTar`, ...).
  Frozen through 1.x and removed in 2.0.
- `codecs`: the payload codec contract (`PayloadCodec`, `register_codec`, `api_version = 1`
  and the entry-point group `rswaveform.codecs`). Frozen through 1.x.
