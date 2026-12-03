"""Shared expectations for the typed metadata tests."""

# Default keys that a loaded storage holds but its format does not produce. The loaders
# merge META_WV_DEFAULTS and META_IQTAR_DEFAULTS into every Meta object, so these keys
# show up in storages of other formats. They pass through extra_items. Fixing the
# leak is later behavior work (ADR 0001).
LEAKED_DEFAULT_KEYS = {
    # iq.tar defaults: scalingfactor (not renamed for wv) and center_frequency.
    "wv": {"center_frequency", "scalingfactor"},
    "wvs": {"center_frequency", "scalingfactor"},
    # wv defaults: the wv-only keys, and rms and peak (iq.tar does not pack them).
    "iqtar": {
        "control_length",
        "control_list",
        "copyright",
        "marker",
        "peak",
        "reflevel",
        "rms",
        "type",
    },
    # Both default sets, held by the chunk load only. The full load holds no metadata.
    "iqw": {
        "center_frequency",
        "clock",
        "control_length",
        "control_list",
        "copyright",
        "marker",
        "peak",
        "reflevel",
        "rms",
        "samples",
        "scalingfactor",
        "type",
    },
    # A 0.5 storage that held the wv and iq.tar defaults. npz keeps the keys unchanged,
    # and NpzMeta does not name the keys of a single origin.
    "npz": {
        "center_frequency",
        "control_length",
        "control_list",
        "copyright",
        "marker",
        "reflevel",
        "type",
    },
}
