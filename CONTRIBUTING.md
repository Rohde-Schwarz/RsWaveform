# Contributing to RsWaveform

Contributions, enhancements and bug fixes are welcome. Open an
[issue](https://github.com/Rohde-Schwarz/RsWaveform/issues) and
[submit a pull request](https://github.com/Rohde-Schwarz/RsWaveform/pulls).

Maintainers and code owners:

- Carsten Sauerbrey (<carsten.sauerbrey@rohde-schwarz.com>)
- Daniela Rossetto (<daniela.rossetto@rohde-schwarz.com>)

## Project layout

- `src/RsWaveform/__init__.py`: public API (`RsWaveform`, `Iqw`, `IqTar`, `convert`,
  `read_many`, `write_many`, `WvWriter`, errors, DSP helpers). Everything public is
  listed in `__all__`; `tests/test_public_exports.py` checks the error classes.
- `wv/`, `iqw/`, `iqtar/`, `npz/`: one package per file format with `Load` and `Save`
  classes (`load.py`, `save.py`) on top of the base classes in `load_interface.py` and
  `save_interface.py`. `wv/writer.py` streams wv files.
- `storage.py`, `parent_storage.py`, `meta/`: in-memory model. A `ParentStorage` holds
  one `Storage` per segment or channel; each `Storage` has `data` (complex samples)
  and `meta`.
- `conversion.py`: private format registry `_FORMATS` (name to `Load`/`Save`, selected
  by suffix) and `convert()`. `bulk.py`: `read_many` / `write_many` on top of it.
- `codecs/`: payload codec registry for encrypted wv tags (`WWAVEFORM`), extensible via
  the `rswaveform.codecs` entry-point group. Not related to the format registry.
- `formats/`: sample layouts (int16, float32, ...). Not the format registry.
- `errors.py`: parse errors, spec warnings, codec and bulk errors.
- `tests/` (pytest), `docs/` (Sphinx, MyST), `benchmarks/`, `tools/` (maintenance
  scripts).

## Development setup and checks

tox creates all environments with [uv](https://docs.astral.sh/uv/) through the
`tox-uv` plugin (`requires` in `tox.ini`). Install tox in one of two ways:

- With uv (recommended): `uv tool install tox --with tox-uv`, or run it without
  installing: `uvx --with tox-uv tox -e test`. uv also provides missing Python versions
  for the `test-py3xx` envs.
- With pip: `pip install tox tox-uv`. A plain `pip install tox` works as well; tox then
  provisions `tox-uv` on first use.

CI runs the same tox envs:

- `tox -e format`: autoformat (ruff format, import order). `tox -e format-check` only checks.
- `tox -e lint`: `tox -e check` (ruff) plus `tox -e types` (ty). CI runs
  `format-check`, `check`, `types` and `python tools/check_binaries.py`.
- `tox -e test` / `tox -e test-msgpack`: pytest with coverage, without and with msgpack.
  Single test: `tox -e test -- tests/test_wv.py -k name`.
- `tox -e security`: bandit and pip-audit. `tox -e sbom`: CycloneDX SBOM.
- `tox -e docs`: Sphinx build with warnings as errors.

## Rules

- **Backwards compatibility first.** 0.5.x behavior is the baseline. A change that
  makes an existing file load or save differently needs a test, a CHANGELOG entry under
  "Changed" (marked as a breaking change) with the workaround, and a deprecation
  path where possible (`DeprecationWarning` with `stacklevel=2`, naming the
  replacement).
- `tests/test_compat_050.py` and the golden files in `tests/goldens/` pin byte-exact
  0.5.0 output. Goldens are never regenerated to make a test pass;
  `tools/make_goldens.py` refuses to run against builds other than 0.5.x.
- Saving is atomic: a failing save or `convert()` leaves no partial target file.
- Files are untrusted input: parsers do not use pickle by default, bound sizes and
  counts, and never extract to disk (see `tests/test_fuzz_safety.py`,
  `tests/test_load_bounds.py`).
- Real instrument files are not committed. `tools/check_binaries.py` limits size and
  location of binary test data; use `RSWAVEFORM_TESTDATA` for a local corpus.
- Style: ruff (line length 88, Google docstrings), type hints on public functions,
  American English in code, comments and docs. Comments state constraints the code
  cannot show, not what the next line does.

## Tests

- pytest, one behavior per test. New behavior needs a test; a bug fix starts with a
  test that fails without the fix.
- Deterministic: pin dates and seeds. Two saves in one test must not depend on the
  wall clock.
- Tests come from the spec, not from the implementation. Behavior tests are written
  from the requirement, the file format specification and the public API, ideally by
  someone who has not read the new code. Tests derived from the code tend to mirror its
  logic, including its bugs: they raise coverage but do not check that the behavior is
  right.

## Pull requests

- Work on a feature branch and use Conventional Commits (`feat:`, `fix:`, `docs:`,
  `test:`, `ci:`, `build(deps):`). Open one pull request against `main`.
- Add a CHANGELOG entry under `## [Unreleased]` for every user-visible change,
  under Added, Changed, Deprecated, Removed, Fixed or Security. Keep README
  examples runnable against `tests/data`.
- CI (`tests`, `linting`, `security` workflows and CodeQL) must be green, and at least one code
  owner approves.
- Merge with "Create a merge commit" or "Squash and merge"; GitHub cannot rebase
  branches that contain merge commits. Delete the branch after the merge.
- GitHub Actions are pinned to commit SHAs with the version in a comment.

Before approving, reviewers check for:

- Repeated (copy and paste) code that belongs in a function.
- Stale or commented-out code.
- Duplicated functionality that existing code already covers.
- Unused imports.
- Files whose location does not match the feature they belong to.
- Outdated or needlessly complex Python where modern language features are simpler.
- Missing or weak tests.

## Common tasks

- **New file format:** add a package with `Load`/`Save`, register it in
  `conversion._FORMATS` with its suffix, add round-trip, compat and bulk tests
  (`tests/test_bulk_formats.py`), and document it in the README.
- **New payload codec:** implement the `PayloadCodec` protocol (`tags`,
  `api_version = 1`, thread-safe `decode`/`encode`) in a separate package and expose it
  through the `rswaveform.codecs` entry point; test it with `register_codec`.
- **Supported Python versions:** update `requires-python`, the classifiers, the CI
  matrices in `.github/workflows/` and `tests/test_classifiers.py` together.

## Release

Maintainers only.

1. Date the top CHANGELOG section (`## [X.Y.Z] - YYYY-MM-DD`, moving it out of
   `## [Unreleased]`) via a pull request, and update the link references below it.
2. CI on `main` is green and the README examples run.
3. Create a GitHub release with tag `X.Y.Z` (no `v` prefix). The version comes from
   the tag (setuptools-scm); `.github/workflows/python-publish.yml` builds and publishes
   to PyPI.
