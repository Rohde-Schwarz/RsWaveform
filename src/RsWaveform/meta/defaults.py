"""Defaults for WV meta data."""


class DefaultClock(float):
    """The clock that new meta data hold before anyone sets one.

    It reads as 1e9 like any float, so loaded and new objects keep their value.
    Savers write the value and warn once per save, because no one chose it.
    """


META_WV_DEFAULTS = {
    "type": ("SMU-WV", 0),
    "copyright": "Rohde & Schwarz",
    "comment": "Created with RsWaveform",
    "clock": DefaultClock(1e9),
    "marker": {},
    "control_length": None,
    "control_list": None,
    "rms": None,
    "peak": None,
    "samples": None,
    "reflevel": None,
    "date": None,
}

META_IQTAR_DEFAULTS = {
    "center_frequency": 1e9,
    "comment": "Created with RsWaveform",
    "clock": DefaultClock(1e9),
    "scalingfactor": 1,
}
