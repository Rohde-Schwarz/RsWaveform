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
