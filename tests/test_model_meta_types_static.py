"""Static check: the declared metadata types reject wrong value types.

``tox -e types`` runs ty over this file. Each ``ty: ignore`` comment must suppress an
error. If a declared type becomes looser, the comment is unused, ty reports it, and the
check fails.
"""

from RsWaveform.model.meta_types import IqTarMeta, IqwMeta, NpzMeta, WvMeta, WvsMeta

wrong_clock: WvMeta = {"clock": "fast"}  # ty: ignore[invalid-argument-type]
wrong_rms: WvMeta = {"rms": "loud"}  # ty: ignore[invalid-argument-type]
wrong_peak: WvsMeta = {"peak": "loud"}  # ty: ignore[invalid-argument-type]
wrong_marker_mode: WvMeta = {"marker_mode": {1: 3}}  # ty: ignore[invalid-argument-type]
wrong_marker_mode_key: WvMeta = {"marker_mode": {"1": "TRIGGERED"}}  # ty: ignore[invalid-argument-type]
wrong_samples: WvMeta = {"samples": "many"}  # ty: ignore[invalid-argument-type]
wrong_full_scale: IqTarMeta = {"full_scale_volts": "loud"}  # ty: ignore[invalid-argument-type]
wrong_iqtar_clock: IqTarMeta = {"clock": "fast"}  # ty: ignore[invalid-argument-type]
wrong_segment_clock_mode: WvsMeta = {"mwv_segment_clock_mode": 3}  # ty: ignore[invalid-argument-type]
wrong_segment_level_mode: WvsMeta = {"mwv_segment_level_mode": 3}  # ty: ignore[invalid-argument-type]
wrong_segment_clock: WvsMeta = {"clock": "fast"}  # ty: ignore[invalid-argument-type]
wrong_segment_filename: WvsMeta = {"filename": 3}  # ty: ignore[invalid-argument-type]
wrong_npz_scalingfactor: NpzMeta = {"scalingfactor": "loud"}  # ty: ignore[invalid-argument-type]
wrong_iqw_comment: IqwMeta = {"comment": 3}  # ty: ignore[invalid-argument-type]

wrong_iqtar_samples: IqTarMeta = {"samples": "many"}  # ty: ignore[invalid-argument-type]
# The default Meta holds None for samples and scalingfactor, so the types accept None.
none_samples: WvMeta = {"samples": None}
none_npz_scalingfactor: NpzMeta = {"scalingfactor": None}
# npz stores the value a caller gave it, so a float sample count is accepted.
float_samples_npz: NpzMeta = {"samples": 4.0}
# Leaked default keys are not named, so extra_items accepts them without an ignore.
leaked_on_iqtar: IqTarMeta = {"type": "SMU-WV", "marker": {}, "rms": None}
leaked_on_npz: NpzMeta = {"type": "SMU-WV", "control_list": None}
leaked_on_wv: WvMeta = {"scalingfactor": 1, "center_frequency": 1e9}
