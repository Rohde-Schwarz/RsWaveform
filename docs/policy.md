# Versioning and deprecation policy

RsWaveform uses [semantic versioning](https://semver.org/) from 1.0.0 on: `MAJOR.MINOR.PATCH`.
Breaking changes come only in a major release. Versions before 1.0 are not covered by
this policy.

## What is public

- The names in `RsWaveform.__all__`, listed in the [API reference](api.md).
- `RsWaveform.registry`: `register_format` and its arguments.
- `RsWaveform.legacy`: the classes of 0.6 and their behavior. Frozen through 1.x and
  removed in 2.0.
- The payload codec contract: the `PayloadCodec` protocol, `api_version = 1` and the
  entry-point group `rswaveform.codecs`. Frozen through 1.x.
- The legacy subclass hooks `_extract_iq` (the wv loader) and `_prepare_data` (the wv and
  iqw savers). They keep working through 1.x, see below.

Names that start with an underscore are internal. So is everything that the list above
does not name.

The format packages (`RsWaveform.wv`, `iqw`, `iqtar`, `npz`) are public only for the
names that [docs/api.md](api.md) documents. It documents none of their names yet, so
this policy freezes none of them, apart from the hooks listed above and the legacy
classes in `RsWaveform.legacy`. Whether to document them is an open question.

## What is breaking

A change is breaking if it:

- removes or renames a public name, or removes it from `__all__`;
- changes a public function or class so that existing calls fail (a new parameter with a
  default does not);
- changes what a documented load returns, or the bytes a documented save writes, for the
  input the documentation describes. A fix that makes the output match the documentation
  is a fix, listed under Fixed;
- changes the exception type that a documented error raises;
- changes the codec contract or the entry-point group;
- drops a supported Python version.

Adding a name, a parameter with a default or an optional feature is not breaking. Adding
a warning is not breaking either, but it is listed under Changed, because code that turns
warnings into errors may fail.

## Deprecations

- A deprecated name, parameter or behavior emits a `DeprecationWarning` that names the
  replacement. It does so for at least one minor release before it is removed.
- Removals happen only in a major release. A name deprecated in 1.2 is removed in 2.0 at
  the earliest.
- Each deprecation is listed under Deprecated in the [changelog](https://github.com/Rohde-Schwarz/RsWaveform/blob/main/CHANGELOG.md).
  Each removal is listed under Removed, and the breaking ones under Breaking changes, and
  both are explained in the [migration guide](https://github.com/Rohde-Schwarz/RsWaveform/blob/main/MIGRATION.md).

## Legacy hooks

The hooks `wv.Load._extract_iq`, `wv.Save._prepare_data` and `iqw.Save._prepare_data`
work through 1.x. A 1.x minor release may warn about them with a `DeprecationWarning`.
They are removed in 2.0 at the earliest, after such a warning. Helper methods that 0.5
had and that 1.0 removed, such as `_extract_iq_chunks`, were not hooks; they are gone.

## Old module aliases

`load_interface` and `save_interface` are the old module paths of
`RsWaveform.legacy.load_interface` and `RsWaveform.legacy.save_interface`. They stay in
`RsWaveform.__all__` through 1.x, for old imports and for pickles. Reading a name that
the legacy module does not have raises `AttributeError`. They are removed in 2.0 at the
earliest.

## Pickles

Pickles written by 0.6.0 keep loading through 1.x without a warning. A pickle is not a
file format. Do not use pickles for waveform data.
