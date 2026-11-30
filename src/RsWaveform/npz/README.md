# The Npz loader and saver

The Npz loader and saver comes also with an extended interface providing a `dtype` parameter
for setting the format of the output `i` and `q` values accordingly for loading and saving.
Since 0.6.0, `Save` writes plain arrays (`i_<n>`, `q_<n>`) and the metadata as JSON text.
Such files load without pickle. Files written by RsWaveform 0.5 or older store their metadata
as pickled objects, and unpickling can execute arbitrary code. `Load.load` therefore refuses
them unless you pass `allow_pickle=True`, which you should only do for files you trust. For
`convert`, use `load_options={"allow_pickle": True}`. Files written by 0.6.0 cannot be read by
older versions.
