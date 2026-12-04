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
