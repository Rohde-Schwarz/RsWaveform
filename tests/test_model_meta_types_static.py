"""Static check: the declared metadata types reject wrong value types.

``tox -e types`` runs ty over this file. Each ``ty: ignore`` comment must suppress an
error. If a declared type becomes looser, the comment is unused, ty reports it, and the
check fails.
"""

from RsWaveform.model.meta_types import IqTarMeta, WvMeta, WvsMeta

wrong_clock: WvMeta = {"clock": "fast"}  # ty: ignore[invalid-argument-type]
wrong_samples: WvMeta = {"samples": "many"}  # ty: ignore[invalid-argument-type]
wrong_full_scale: IqTarMeta = {"full_scale_volts": "loud"}  # ty: ignore[invalid-argument-type]
wrong_segment_clock_mode: WvsMeta = {"mwv_segment_clock_mode": 3}  # ty: ignore[invalid-argument-type]
wrong_segment_level_mode: WvsMeta = {"mwv_segment_level_mode": 3}  # ty: ignore[invalid-argument-type]
wrong_segment_clock: WvsMeta = {"clock": "fast"}  # ty: ignore[invalid-argument-type]
