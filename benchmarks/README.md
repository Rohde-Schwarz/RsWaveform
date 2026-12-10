# Benchmarks

Run `uv run python benchmarks/run.py --label <name> --repeat 7` to time the scenarios for 1M samples (best of 7, the setting behind the published tables; the script default is 3). Results are written to `benchmarks/results/<name>.json`.

## Result files

| File | Scenarios | Role |
|------|-----------|------|
| `before_full.json` | all nine | 0.5.0 baseline. Source of the 0.5.0 columns in the README and CHANGELOG tables. |
| `after.json` | all nine | 0.6.0 numbers for the same tables. |
| `0.6.json` | eleven (legacy classes) | Best of 7 alternating rounds of RsWaveform 0.6.0, measured in the same session as `0.7.json`. See [Comparing builds](#comparing-builds). |
| `0.7.json` | eleven plus six `model_*` | The same measurement of the current build. |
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
