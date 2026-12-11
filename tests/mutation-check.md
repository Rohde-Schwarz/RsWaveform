# Mutation check of the equivalence tests

Each of the 22 faults below was put into `src/RsWaveform` by hand, one at a time, and
`pytest tests/test_equivalence.py tests/test_roundtrip_model.py tests/test_written_by_060.py -x`
was run on it. The result of the last run: every fault made at least one test fail.
The source tree was restored after each run.

To repeat one fault, replace the text in the second column with the text in the third
column in the file of the first column (all paths are below `src/RsWaveform/`), run the
three test files, and restore the file. The text appears once in its file.

Faults 1 to 19 were written together with the tests. Faults 20 to 22 were added after
a review found that a rounding tie, a legacy metadata default and a legacy default
comment were not pinned by a file from outside this version; the files in
`tests/data/from_060` pin them now.

The faults sit in the code that both the legacy classes and the typed API use, and in
the adapters between them. A fault in shared code is caught only by a test that does not
compare the two current paths with each other, such as the checks against
`tests/data/from_060`, against the golden files, or against literal values.

| # | File | Original | Replaced by |
|---|------|----------|-------------|
| 1 | `npz/_model.py` | `LAYOUT_KEY: np.array(layout),` | `LAYOUT_KEY: np.array(LAYOUT_SEGMENTS),` |
| 2 | `npz/_model.py` | `FILE_META_KEY: np.array(meta_json.dumps(dict(waveform.meta))),` | `FILE_META_KEY: np.array(meta_json.dumps({})),` |
| 3 | `npz/_model.py` | `np.array(meta_json.dumps(_stored_meta(part)))` | `np.array(meta_json.dumps({}))` |
| 4 | `npz/_model.py` | `arrays[f"iq_{index}"] = _complex_samples(samples, stored)` | `arrays[f"iq_{index}"] = _complex_samples(samples[::-1], stored)` |
| 5 | `npz/_model.py` | `if layout is not None and layout not in LAYOUTS:` | `if False:` |
| 6 | `wv/_model.py` | `parent.storages, clocks, part_metas, strict=True` | `parent.storages, clocks[::-1], part_metas, strict=True` |
| 7 | `wv/_model.py` | `if key not in _SEGMENT_KEYS` | `if key not in {"clock"}` |
| 8 | `wv/_model.py` | `clocks[0], metas[0])` | `clocks[0], {})` |
| 9 | `wv/_decode.py` | `if extract is _stock_load()._extract_iq:` | `if extract is not _stock_load()._extract_iq:` |
| 10 | `wv/_encode.py` | `if encrypted and cls._prepare_data is _stock_save()._prepare_data:` | `if encrypted and cls._prepare_data is not _stock_save()._prepare_data:` |
| 11 | `iqtar/_model.py` | `values *= real_type(scaling)` | `values *= real_type(1)` |
| 12 | `iqtar/_model.py` | `blocks = values.reshape(-1, channels, per_sample).transpose(1, 0, 2)` | `blocks = values.reshape(channels, -1, per_sample)` |
| 13 | `iqtar/_model.py` | `ordered = np.stack(channels, axis=1)` | `ordered = np.concatenate(channels)` |
| 14 | `iqtar/_model.py` | `values /= real_type(2 ** (bits - 1))` | `values /= real_type(2 ** bits)` |
| 15 | `iqtar/_model.py` | `return {key: value for key, value in meta.items() if key != "clock"}` | `return dict(meta)` |
| 16 | `iqtar/_model.py` | `parts = [Waveform(a, built_clock, {}) for a in arrays]` | `parts = [Waveform(a, built_clock, {}) for a in arrays[::-1]]` |
| 17 | `iqw/_model.py` | `DefaultClock(DEFAULT_CLOCK_HZ) if clock is None else clock` | `DEFAULT_CLOCK_HZ if clock is None else clock` |
| 18 | `iqw/_model.py` | `report_iqw_clock(waveform.clock, logical_stacklevel(3, skip=1))` | `None` |
| 19 | `iqw/save.py` | `if type(self)._prepare_data is Save._prepare_data:` | `if type(self)._prepare_data is not Save._prepare_data:` |
| 20 | `formats/int16_iq.py` | `if rounding == "half_even":` | `if rounding in ("half_even", "half_away"):` |
| 21 | `legacy/meta/defaults.py` | `"center_frequency": 1e9,` | `"center_frequency": 2e9,` |
| 22 | `legacy/meta/defaults.py` | `"copyright": "Rohde & Schwarz",` | `"copyright": "R&S",` |

A short reading of what each fault changes, in order: 1 the stored layout of an npz collection; 2 the file
metadata of an npz collection; 3 the metadata of every npz entry; 4 the sample order in
an npz entry; 5 the check of the layout name on load; 6 the clock of each wv segment;
7 which metadata keys are kept per segment; 8 the metadata of the first wv segment;
9 and 10 the check that decides whether a user hook replaces the stock wv decode or
encode step; 11 the iq.tar scaling factor on load; 12 and 13 the interleaving of
iq.tar channels; 14 the iq.tar integer full scale; 15 the clock in the iq.tar file
metadata; 16 the channel order on iq.tar load; 17 the default clock of an iqw file;
18 the warning about the missing iqw clock; 19 the check that decides whether a user
hook replaces the stock iqw save step; 20 half-away-from-zero rounding of wv ties
(it becomes half-even); 21 and 22 two defaults of the legacy metadata.
