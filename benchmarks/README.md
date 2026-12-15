# Benchmarks

Run `uv run python benchmarks/run.py --label <name> --repeat 7` to time the scenarios for 1M samples (best of 7, the setting behind the published tables; the script default is 3). Results are written to `benchmarks/results/<name>.json`. `--only wv_meta,wv_save` runs only the named scenarios (a focused rerun).

## Result files

| File | Scenarios | Role |
|------|-----------|------|
| `before_full.json` | all nine | 0.5.0 baseline. Source of the 0.5.0 columns in the README and CHANGELOG tables. |
| `after.json` | all nine | 0.6.0 numbers for the same tables. |
| `before.json` | five (wv and iqw only) | Earlier 0.5.0 run without the iq.tar scenarios. Kept for reference; not used for any comparison. Its timings differ from `before_full.json` (for example `wv_load` 2.03 s versus 2.33 s). |
| `0.6.json` | eleven (legacy classes) | RsWaveform 0.6.0, the full run: best of 15 alternating rounds of 31 repeats. |
| `0.7.json` | eleven plus eight `model_*` | The same measurement of the current build. |
| `0.6-focused.json` | four | RsWaveform 0.6.0, the focused rerun: `wv_save`, `wv_meta`, `iqw_save`, `iqtar_save`, best of 12 alternating rounds of 121 repeats. |
| `0.7-focused.json` | four | The same rerun of the current build. |

Besides `seconds` (the best time of each scenario), the merged files hold `median_seconds` (the median over the rounds of each round's median) and `worst_seconds`. The focused files also hold a `note` with the machine load.

`before_full.json` and `before.json` were recorded on RsWaveform 0.5.0 (commit `4e94abc` on `main`). Use `before_full.json` when comparing against 0.6.0.

## Comparability

- 0.6.0 changes the work that some scenarios do: the default `save()` scale is 32767 instead of 32768, and iq.tar files are written with the interleaved multichannel layout and `ScalingFactor` 1. Timings measure the default API of each release, not identical work.
- Each result file records the RsWaveform, Python and NumPy versions, the platform, the processor and the repeat count. Compare runs made on the same machine. `compare.py` refuses (exit status 2) to compare files whose sample count, Python, NumPy, platform or processor differ, and `merge.py` refuses to merge such runs.
- `run.py` refuses to overwrite an existing `results/<label>.json`; pass `--force` to replace it.

## Comparing builds

`0.6.json` and `0.7.json` compare the typed code with 0.6.0 on one machine in one session. The rounds ran alternately, one for each build, so a slow period of the machine hits both builds.

1. Install the release to compare against into a clean virtual environment (from PyPI or your package index) and run `run.py` with that interpreter. Run `run.py` with the development environment for the build under test. Use a different `--label` for every run, for example `r060_1`, `r070_1`, `r060_2`, `r070_2`, and so on.
2. `uv run python benchmarks/merge.py --label 0.7 --out benchmarks/results/0.7.json benchmarks/results/r070_*.json` keeps the best timing of each scenario (and the median and worst of the rounds). Merge the runs of the other build the same way. `--note "text"` stores a text such as the machine load in the result. Delete the single-run files after merging.
3. Compare:

   ```
   uv run python benchmarks/compare.py benchmarks/results/0.6.json benchmarks/results/0.7.json \
       --focused-base benchmarks/results/0.6-focused.json --focused-new benchmarks/results/0.7-focused.json
   ```

The scenarios named `model_*` exercise the typed API (`load`, `Waveform.save`). They do not exist in 0.6.0, so `compare.py` lists them and does not compare them. The scenarios without that prefix run the legacy classes on both builds, and `npz_load` and `npz_save` were added to the set with this comparison.

### The rule

The 5 percent rule applies to the best time of each of the eleven legacy scenarios, and it is applied in two steps:

1. A scenario passes if its best time in `0.7.json` is at most 5 percent slower than in `0.6.json` (the full run).
2. A scenario that is over 5 percent in the full run is judged again by the focused files, which hold a rerun of only that scenario with more alternating rounds and more repeats. The change of the focused best time decides. A scenario that is over 5 percent in the full run and has no focused result fails.

`compare.py` prints one line for each scenario with the change in the full run, the change of the medians (for information), which run judged it, the judged change, the direction (slower, faster, equal) and `PASS` or `FAIL`. Its exit status is 0 if every scenario passes, 1 if one fails or if a scenario of `0.6.json` is missing from `0.7.json`, and 2 if the files cannot be compared. The check is run by hand; CI does not run it, but the lint and format checks cover `benchmarks/`.

### A record of one session, not a baseline

The numbers below are a record of one session on one machine that was not quiet. They are not a baseline to reuse: another machine, another load or another Python gives other numbers, and the comparison has to be measured again there.

The machine was shared. Other jobs kept 14 of its 16 logical processors at about 99 percent. Every run was pinned to one of the two idle logical processors (`start /affinity 4000`) at above-normal priority, so CPU time was not shared, but memory bandwidth and caches were. That core is slower than the earlier unpinned runs: all timings are about twice as long as unpinned.

- Full run (`0.6.json`, `0.7.json`): 15 rounds, 0.6.0 first in odd rounds and the current build first in even rounds, 31 repeats each. Total machine load was 83 percent (59 to 88 percent before the rounds). Three further rounds, whose run of the current build failed to produce a file, were repeated as extra rounds before the merge.
- Focused rerun (`0.6-focused.json`, `0.7-focused.json`): 12 rounds in the same way, 121 repeats each, on the same machine and the same day. Total load before the rounds was 86, 87, 85, 82, 86, 84, 44, 57, 67, 66, 53 and 35 percent (mean 67): it fell during the session because other jobs finished.

### Result of the full run

Lower is better for every time. "Change" is the new best time against the 0.6.0 best time: positive means slower. The limit is +5 percent.

| Scenario | 0.6.0 best (ms) | Current best (ms) | Change | Change of the medians | Over the limit |
|----------|----------------:|------------------:|-------:|----------------------:|----------------|
| `wv_load` | 9.218 | 9.139 | -0.9% | +27.2% | no |
| `wv_save` | 101.794 | 108.110 | +6.2% | +4.2% | **yes** |
| `wv_meta` | 0.211 | 0.246 | +16.7% | +2.3% | **yes** |
| `iqw_load` | 3.412 | 3.380 | -0.9% | +1.2% | no |
| `iqw_save` | 6.698 | 6.501 | -2.9% | -5.2% | no |
| `iqtar_load` | 16.432 | 16.207 | -1.4% | -1.7% | no |
| `iqtar_save` | 50.492 | 46.612 | -7.7% | -15.9% | no |
| `iqtar_load_2ch` | 41.849 | 42.717 | +2.1% | -2.8% | no |
| `iqtar_save_2ch` | 93.362 | 97.118 | +4.0% | +6.2% | no |
| `npz_load` | 70.762 | 63.915 | -9.7% | -6.0% | no |
| `npz_save` | 704.111 | 702.292 | -0.3% | +0.2% | no |

Two scenarios are over the limit in the full run: `wv_save` and `wv_meta`. They are judged by the focused rerun.

### Result of the focused rerun

The four scenarios are `wv_save` and `wv_meta` (the two that are over the limit in the full run) and `iqw_save` and `iqtar_save` (which an earlier, noisier run had put over the limit). Same rule: lower is better, the limit is +5 percent, the best time decides.

| Scenario | 0.6.0 best (ms) | Current best (ms) | Change of the best | Change of the medians | Result |
|----------|----------------:|------------------:|-------------------:|----------------------:|--------|
| `wv_save` | 90.721 | 95.085 | +4.8% (slower) | -3.0% | pass, 0.2 points below the limit |
| `wv_meta` | 0.208 | 0.211 | +1.4% (slower) | +2.3% | pass |
| `iqw_save` | 5.752 | 5.724 | -0.5% (faster) | -19.8% | pass |
| `iqtar_save` | 45.991 | 45.246 | -1.6% (faster) | -6.7% | pass |

With the focused files, `compare.py` exits with 0 for the committed results.

Reading (an interpretation, not a measurement):

- `wv_save` is close to the limit: +4.8 percent by the best time, -3.0 percent by the median. The margin of 0.2 points is smaller than the spread between rounds on this machine, so the data neither shows a regression above 5 percent nor rules out one just below it. A run on a quiet machine would tighten this.
- `wv_meta` takes about 0.2 ms, so a fixed cost of a few microseconds per call is a few percent. The full run gave +16.7 percent (+35 microseconds) and the focused rerun +1.4 percent (+3 microseconds). An earlier, shorter focused rerun (8 runs of each build, not committed) gave +9 percent (about 20 microseconds). The three results disagree by more than their own size, which says that this scenario cannot be measured below about 10 percent on this machine. The cost of the typed adapter layer on the legacy classes is real but small (a few to a few tens of microseconds per call); it cannot be told more exactly from these runs.

### Typed API against the legacy classes in the same build

These come from the full run of the current build (`0.7.json`), not from the focused rerun. Both scenarios of each pair write to the same kind of target (an in-memory buffer for iqw, a file path for iq.tar). They are not the same work: the legacy scenarios build their `Iqw` or `IqTar` object inside the timed call, the typed scenarios save an object that was built once. The 5 percent rule does not apply to this comparison, because 0.6.0 has no typed API.

| Pair | Legacy best (ms) | Typed best (ms) | Typed against legacy (best) | (median) |
|------|-----------------:|----------------:|----------------------------:|---------:|
| `iqtar_save` and `model_iqtar_save` | 46.612 | 56.270 | +20.7% (slower) | +32.3% |
| `iqw_save` and `model_iqw_save` | 6.501 | 7.063 | +8.6% (slower) | +1.7% |

The typed iq.tar save was 21 percent slower than the legacy one in this run, and the typed iqw save 8.6 percent slower by the best time (1.7 percent by the median). The other typed scenarios were within 3.5 percent of their legacy counterparts. Why the typed iq.tar save is slower has not been investigated.

### Import time and first load: 0.7.0 compared with 0.6.0

A separate measurement of import time and of the first load in a process, on a dev-vm (Python 3.12.3, NumPy 2.5.5, pinned to one CPU core, 30 alternating fresh processes per build and format, medians; lower is better). These are measured values on that machine, not a guarantee for other machines or versions:

- `import RsWaveform`: parity with 0.6.0 (39.3 to 41.5 ms against 39.9 to 41.8 ms).
- First load of a file in a process, about 4 ms longer than in 0.6.0, because the typed modules are imported on first use instead of at import:

  | Format | 0.7.0 (ms) | 0.6.0 (ms) |
  |--------|-----------:|-----------:|
  | wv | 5.1 | 1.2 |
  | iqw | 4.0 | 0.2 |
  | iq.tar | 4.7 | 0.6 |
  | npz | 5.4 | 0.9 |

- Second and later loads and all saves: the same as 0.6.0 within noise. A wv save of 1M samples took the same time and the same peak memory (64 MB).
- Small known slowdowns against 0.6.0: `read_many` of 20 small files about 0.3 ms in total (about 10% slower); loading 200 small wv files one by one about 3.4 ms in total (about 13% slower); a wv save that clips about 1.8 ms per 1M samples (about 8% slower).

### 0.7.0 compared with 0.6.0: import, first load, and small files

These numbers were measured on a dev-vm, not on the shared machine above:
Python 3.12.3, NumPy 2.5.5, pinned to one CPU core, 30 alternating fresh
processes per build and format; medians, lower is better. They are a record
for that machine and setup, not a guarantee for other machines.

- `import RsWaveform`: 39.3 to 41.5 ms for 0.7.0 against 39.9 to 41.8 ms for
  0.6.0 — parity.
- First load of a file in a process: wv 5.1 ms against 1.2 ms, iqw 4.0 ms
  against 0.2 ms, iq.tar 4.7 ms against 0.6 ms, npz 5.4 ms against 0.9 ms —
  about 4 ms longer, because the typed modules are imported on first use
  instead of at import.
- Second and later loads and all saves: the same as 0.6.0 within noise. A wv
  save of 1M samples takes the same time and the same peak memory (64 MB).
- Small known slowdowns: `read_many` of 20 small files about +0.3 ms in total
  (about 10%); loading 200 small wv files one by one about +3.4 ms in total
  (about 13%); a wv save that clips about +1.8 ms per 1M samples (about 8%).
