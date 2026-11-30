# The Npz loader and saver

The Npz loader and saver comes also with an extended interface providing a `dtype` parameter
for setting the format of the output `i` and `q` values accordingly for loading and saving.
Npz files written by RsWaveform store their metadata as pickled objects, and unpickling
can execute arbitrary code. `Load.load` therefore refuses them unless you pass
`allow_pickle=True`, which you should only do for files you trust. For `convert`, use
`load_options={"allow_pickle": True}`.
