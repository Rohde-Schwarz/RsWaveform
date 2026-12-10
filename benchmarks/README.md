# Benchmarks

Run `uv run python benchmarks/run.py --label <name> --repeat 7` to time the scenarios for 1M samples (best of 7, the setting behind the published tables; the script default is 3). Results are written to `benchmarks/results/<name>.json`.

## Result files

| File | Scenarios | Role |
|------|-----------|------|
| `before_full.json` | all nine | 0.5.0 baseline. Source of the 0.5.0 columns in the README and CHANGELOG tables. |
| `after.json` | all nine | 0.6.0 numbers for the same tables. |
| `0.6.json` | eleven (legacy classes) | RsWaveform 0.6.0: best of 15 alternating rounds of 31 repeats, measured in the same session as `0.7.json`. See [Comparing builds](#comparing-builds). |
| `0.7.json` | eleven plus six `model_*` | The same measurement of the current build. |

Besides `seconds` (the best time of each scenario), the two files hold `median_seconds` (the median over the rounds of each round
| `before.json` | five (wv and iqw only) | Earlier 0.5.0 run without the iq.tar scenarios. Kept for reference; not used for any comparison. Its timings differ from `before_full.json` (for example `wv_load` 2.03 s versus 2.33 s). |

`before_full.json` and `before.json` were recorded on RsWaveform 0.5.0 (commit `4e94abc` on `main`). Use `before_full.json` when comparing against 0.6.0.

## Comparability

- 0.6.0 changes the work that some scenarios do: the default `save()` scale is 32767 instead of 32768, and iq.tar files are written with the interleaved multichannel layout and `ScalingFactor` 1. Timings measure the default API of each release, not identical work.
- Each result file records the RsWaveform, Python and NumPy versions, the platform, the processor and the repeat count. Compare runs made on the same machine.
- `run.py` refuses to overwrite an existing `results/<label>.json`; pass `--force` to replace it.

## Comparing builds

`results/0.6.json` and `results/0.7.json` compare the typed 0.7 code with 0.6.0 on one machine in one session. Each file holds the best timing of every scenario over several rounds; the rounds ran alternately, one for each build, so a slow period of the machine hits both builds.

1. Install the release to compare against into a clean virtual environment (from the internal index) and run `run.py` with that interpreter. Run `run.py` with the development environment for the build under test. Use a different `--label` for every run, for example `r060_1`, `r070_1`, `r060_2`, `r070_2`, and so on.
2. `uv run python benchmarks/merge.py --label 0.7 --out benchmarks/results/0.7.json benchmarks/results/r070_*.json` keeps the best timing of each scenario. Merge the runs of the other build the same way.
3. `uv run python benchmarks/compare.py benchmarks/results/0.6.json benchmarks/results/0.7.json` prints the change of every scenario and exits with 1 if one is slower by more than `--limit` percent (default 5).

The scenarios named `model_*` exercise the typed API (`load`, `Waveform.save`). They do not exist in 0.6.0, so `compare.py` skips them. The scenarios without that prefix run the legacy classes on both builds, and `npz_load` and `npz_save` were added to the set with this comparison. Delete the single-run files after merging.

### Conditions of `0.6.json` and `0.7.json`

The machine was not idle: other jobs kept 14 of its 16 logical processors at about 99 percent (83 percent total load, 59 to 88 percent before the rounds). Every run was pinned to one of the two idle logical processors (`start /affinity 4000`) at above-normal priority, so the CPU time was not shared, but memory bandwidth and caches were. That core is slower than the earlier unpinned runs: all timings are about twice as long. Fifteen rounds ran alternately (0.6.0 first in odd rounds, the current build first in even rounds). Three further rounds, whose run of the current build failed to produce a file, were repeated as extra rounds before the merge.

With that noise the best times of the scenarios that take less than a millisecond (`wv_meta`) move by 10 percent or more between rounds. A focused rerun of `wv_save` and `wv_meta` (8 alternating runs of each build) gave `wv_save` 99.7 ms against 100.2 ms (+0.5 percent) and `wv_meta` 0.220 ms against 0.240 ms (+9 percent, about 20 microseconds).