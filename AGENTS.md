# AGENTS.md

Guidance for coding agents (and humans) working on RsWaveform. The README is the
user documentation and the PyPI page; this file covers how to change the code.

## Project

- Pure-Python library that loads and saves Rohde & Schwarz waveform files: `.wv`,
  `.iqw`, `.iq.tar` and `.npz`. Python 3.10 to 3.15, runtime dependency `numpy` only
  (plus `indexedproperty`).
- Optional extras: `msgpack` (Storage serialization), `jit` (numba), `iqtar-secure`
  (defusedxml).
- Source in `src/RsWaveform/`, tests in `tests/`, docs (Sphinx, MyST) in `docs/`,
  benchmarks in `benchmarks/`, maintenance scripts in `tools/`.

## Layout

- `__init__.py`: public API (`RsWaveform`, `Iqw`, `IqTar`, `convert`, `read_many`,
  `write_many`, `WvWriter`, errors, DSP helpers). Everything public is listed in
  `__all__` and checked by `tests/test_public_exports.py`.
- `wv/`, `iqw/`, `iqtar/`, `npz/`: one package per format with `Load` and `Save`
  classes (`load_interface.py`, `save_interface.py`). `wv/writer.py` streams wv files.
- `storage.py`, `parent_storage.py`, `meta/`: in-memory model. A `ParentStorage` holds
  one `Storage` per segment or channel; each `Storage` has `data` (complex samples)
  and `meta`.
- `conversion.py`: private format registry `_FORMATS` (name to `Load`/`Save`, selected
  by suffix) and `convert()`. `bulk.py`: `read_many` / `write_many` on top of it.
- `codecs/`: payload codec registry for encrypted wv tags (`WWAVEFORM`), extensible via
  the `rswaveform.codecs` entry-point group. Not related to the format registry.
- `formats/`: sample layouts (int16, float32, ...). Not the format registry.
- `errors.py`: `WvParseError`, `IqTarParseError`, spec warnings, codec and bulk errors.

## Commands

Use tox; the env names are the CI job names. Packages come from pypi.org unless
`PIP_INDEX_URL` points to another index.

- `tox -e format`: autoformat (ruff format, import order).
- `tox -e lint`: ruff check plus ty type check. Must pass before every commit.
- `tox -e test` / `tox -e test-msgpack`: pytest with coverage, without and with msgpack.
- `tox -e security`: bandit and pip-audit. `tox -e sbom`: CycloneDX SBOM.
- `tox -e docs`: Sphinx build with warnings as errors.
- Single test: `tox -e test -- tests/test_wv.py -k name`.
- Do not use tox-uv: `install_command` uses pip on purpose.

## Rules

- **Backwards compatibility first.** 0.5.x behavior is the baseline. A change that
  makes an existing file load or save differently needs a test, a CHANGELOG entry under
  "Breaking changes" with the workaround, and a deprecation path where possible
  (`DeprecationWarning` with `stacklevel=2`, naming the replacement).
- `tests/test_compat_050.py` and the golden files in `tests/goldens/` pin byte-exact
  0.5.0 output. Never regenerate goldens to make a test pass; `tools/make_goldens.py`
  only runs against 0.5.x.
- Saving must be atomic: a failing save or `convert()` leaves no partial target file.
- Untrusted input: file parsers must not use pickle by default, must bound sizes and
  counts, and must not extract to disk (see `tests/test_fuzz_safety.py`,
  `tests/test_load_bounds.py`).
- Real instrument files must not be committed. `tools/check_binaries.py` enforces size
  and location of binary test data; use `RSWAVEFORM_TESTDATA` for a local corpus.
- Style: ruff (line length 88, Google docstrings), type hints on public functions,
  American English in code, comments and docs. Comments state constraints the code
  cannot show, not what the next line does.
- Tests: pytest, one behavior per test, deterministic (pin dates and seeds; two saves
  in one test must not depend on the wall clock). New behavior needs a test.
- Tests come from the spec, not from the implementation. Let an independent test
  writer (a separate agent or person that has not read the new code) write behavior
  tests from the requirement, the file format specification and the public API.
  Tests derived from the code tend to mirror its logic, including its bugs: they
  raise coverage but do not check that the behavior is right.

## Changes and pull requests

- Work on a feature branch, Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`,
  `ci:`, `build(deps):`), one pull request against `main`. Never push to `main`.
- Add a CHANGELOG entry under the top `(unreleased)` section for every user-visible
  change. Keep README examples runnable against `tests/data`.
- CI (`tests`, `linting`, `security`, CodeQL) must be green; a code owner approves.
- Merge with "Create a merge commit" or "Squash and merge"; branches with merge
  commits cannot be rebased by GitHub.
- GitHub Actions are pinned to commit SHAs with the version in a comment.

## Common tasks

- **New file format:** add a package with `Load`/`Save`, register it in
  `conversion._FORMATS` with its suffix, add round-trip, compat and bulk tests
  (`tests/test_bulk_formats.py`), document it in the README.
- **New payload codec:** implement the `PayloadCodec` protocol (`tags`,
  `api_version = 1`, thread-safe `decode`/`encode`) in a separate package and expose it
  through the `rswaveform.codecs` entry point; test it with `register_codec`.
- **Supported Python versions:** update `requires-python`, the classifiers, the CI
  matrices in `.github/workflows/` and `tests/test_classifiers.py` together.

## Release

Only on an explicit request by a maintainer.

1. Date the top CHANGELOG section (`### X.Y.Z (YYYY-MM-DD)`) via a pull request.
2. CI on `main` green; README examples checked.
3. Create a GitHub release with tag `X.Y.Z` (no `v` prefix). The version comes from
   the tag (setuptools-scm); `.github/workflows/python-publish.yml` builds and publishes
   to PyPI.
