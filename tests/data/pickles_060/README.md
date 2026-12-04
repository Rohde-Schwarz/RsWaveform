# Pickles written by RsWaveform 0.6.0

Pickles of the legacy classes (`Storage`, `ParentStorage`, `Meta`, `RsWaveform`,
`Iqw`, `IqTar`) as the 0.6.0 release writes them. They name the old module paths, for
example `RsWaveform.storage.Storage`. `tests/test_legacy_move.py` loads them with the
current code and compares them with the objects that `tools/make_pickles_060.py` builds.

Do not regenerate them with a newer build: the script refuses to run once
`RsWaveform.legacy` exists. To recreate them, check out the 0.6.0 tag in a separate
worktree and run, from there:

    uv run python <path to this repository>/tools/make_pickles_060.py

The pickles use protocol 5, except `parent_storage_protocol2.pkl`. Unpickling runs code:
load only these committed files.

## SHA-256

`tests/test_legacy_move.py` compares these hashes with the files, so a changed fixture fails the test.

| File | SHA-256 |
| --- | --- |
| `iqtar.pkl` | 884b5b75822c8ebc01269d25b30224cfaf0c69d24e4b4eb5a8c17fe6920dd6d7 |
| `iqw.pkl` | bfda861bff88a203e4eef2c05d47d5389e90d940d56092370a5fa29e7bcabcda |
| `meta_no_defaults.pkl` | 1dbc08fd7fbfc86705bc52ce34705594874e95b9ed984d6b07f64994a4661223 |
| `meta.pkl` | 34bca4dcf26f276866034a4601b8b176875528cf65bb68cf97d3cd9bc4c82411 |
| `parent_storage_protocol2.pkl` | 9872b970756814d19be1c4d75b2981bff13b66718ba43c1ab0218a561198f55f |
| `parent_storage.pkl` | 049f51c8269734fa2d8c3850c3abaab7ee6bff73bbca340af9435606f1935d47 |
| `rswaveform.pkl` | 58909d2ac0a2fac167cc43fd7db079134abe7041d8dc6c66e35b829d566c3faa |
| `storage_default_clock.pkl` | bbc382d2c3ae28a766304b63b4aa4d999cb9e28e63b552ac2305481d12c53335 |
| `storage.pkl` | 7af59ab185c9962fa28fe756862563371a1bde04e2f2870c15fc84029d64bc12 |
