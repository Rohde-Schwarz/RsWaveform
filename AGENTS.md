# AGENTS.md

Instructions for coding agents. Read [CONTRIBUTING.md](CONTRIBUTING.md) first: layout,
commands, rules, tests and the pull request flow there apply to agents as well. This
file only adds what is specific to agents.

## Before you change code

- Read the affected format package and its tests before editing. Several names are
  easy to confuse: `codecs/` (payload codecs), `formats/` (sample layouts) and
  `conversion._FORMATS` (file format registry) are three different things.
- Keep the change to what was asked. Behavior changes, renames and refactors outside
  the task need the maintainer's approval first.

## Tests

- Use an independent test writer: a separate agent that gets the requirement, the
  file format specification and the public API, but not the new implementation. The
  implementing agent must not write the behavior tests for its own code. This avoids
  tests that only mirror the implementation and reach coverage without checking the
  behavior.
- Do not weaken, skip or delete a failing test to get green. Do not regenerate goldens
  or change `tests/test_compat_050.py` expectations; a failing compat test means the
  change breaks 0.5.x behavior.
- Run `tox -e lint` and `tox -e test` before every commit, `tox -e format` if lint
  reports formatting.

## Reviewing

Review a pull request against its issue or description, not against its own code. The
checklist in CONTRIBUTING.md applies; in addition:

- **Verify before reporting.** Reproduce each finding with a snippet or test you ran.
  Drop findings you could not confirm. Report file, line, evidence and a fix.
- **Classify** each finding: showstopper (data corruption, security hole, cannot
  release), blocker (wrong behavior in a supported use case), major (breaking change
  without CHANGELOG entry or deprecation, missing test for new behavior, wrong docs on
  the PyPI page), minor (style, naming, wording).
- **Check these risks in every change to a format package:**
  - Byte identity: files saved before and after the change match, or the difference
    is intended and listed under "Breaking changes".
  - Sample scaling and clipping (wv full scale 32767, `gain`, iq.tar `ScalingFactor`),
    clock handling (default 1 GHz with warning, invalid clocks raise), segment and
    channel order, metadata round trip.
  - Files written by 0.5.x still load; files written now load in 0.5.x where the
    format allows it.
  - Untrusted input: size and count limits, no pickle by default, no extraction to
    disk, malformed files raise the documented parse error.
  - Failed saves leave no partial file; shared state (codec registry, bulk thread
    pool) stays thread-safe.
- **Check the tests:** they would fail without the change, test behavior from the
  spec, and are deterministic.
- **Run the README examples** touched by the change against `tests/data`.
- For large pull requests, review in parallel units (one agent per format package or
  per few hundred changed lines) and let a final pass deduplicate and re-verify the
  findings.

## Repository hygiene

- This repository is public. Do not commit or post (in code, docs, commit messages or
  pull request text) internal host names, package mirrors, local paths, user names or
  credentials.
- Do not commit tool artifacts such as `uv.lock`, virtual environments, `.tox/`, logs
  or scratch files.
- Never push to `main`, never merge your own pull request, never create tags or
  releases unless a maintainer explicitly asks.
- Released CHANGELOG sections are history; add new entries only to the top
  `### X.Y.Z (unreleased)` section, and open one if the top section is dated.
