# Benchmarks

Run `uv run python benchmarks/run.py --label <name> --repeat 7` to time the scenarios for 1M samples (best of 7, the setting behind the published tables; the script default is 3). Results are written to `benchmarks/results/<name>.json`.

## Result files

| File | Scenarios | Role |
|------|-----------|------|
| `before_full.json` | all nine | 0.5.0 baseline. Source of the 0.5.0 columns in the README and CHANGELOG tables. |
| `after.json` | all nine | 0.6.0 numbers for the same tables. |
| `before.json` | five (wv and iqw only) | Earlier 0.5.0 run without the iq.tar scenarios. Kept for reference; not used for any comparison. Its timings differ from `before_full.json` (for example `wv_load` 2.03 s versus 2.33 s). |

`before_full.json` and `before.json` were recorded on RsWaveform 0.5.0 (commit `4e94abc` on `main`). Use `before_full.json` when comparing against 0.6.0.

## Comparability

- 0.6.0 changes the work that some scenarios do: the default `save()` scale is 32767 instead of 32768, and iq.tar files are written with the interleaved multichannel layout and `ScalingFactor` 1. Timings measure the default API of each release, not identical work.
- Each result file records the RsWaveform, Python and NumPy versions, the platform, the processor and the repeat count. Compare runs made on the same machine.
- `run.py` refuses to overwrite an existing `results/<label>.json`; pass `--force` to replace it.
