"""Defaults for WV meta data."""

DEFAULT_CLOCK_HZ = 1e9
"""The clock of new meta data and of a loaded file that stores none, in hertz."""


class DefaultClock(float):
    """The clock that new meta data hold before anyone sets one.

    It reads as 1e9 like any float, so loaded and new objects keep their value.
    Savers write the value and warn once per save, because no one chose it.
    """


META_WV_DEFAULTS = {
    "type": ("SMU-WV", 0),
    "copyright": "Rohde & Schwarz",
    "comment": "Created with RsWaveform",
    "clock": DefaultClock(DEFAULT_CLOCK_HZ),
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
    "clock": DefaultClock(DEFAULT_CLOCK_HZ),
    "scalingfactor": 1,
}
