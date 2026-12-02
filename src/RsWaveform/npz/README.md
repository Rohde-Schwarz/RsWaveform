# The Npz loader and saver

The Npz loader and saver comes also with an extended interface providing a `dtype` parameter
for setting the format of the samples for loading and saving.

By default (`dtype=None`), `Save` stores the samples of each storage as one complex array
(`iq_<n>`) with their own precision: complex64 stays complex64 and complex128 stays
complex128. Real input is stored as complex64. The file format is `rswaveform-npz-3`. Loading
keeps the stored precision as well, so a round trip is bit-exact.

Setting `dtype` changes this:

- A complex dtype, for example `np.complex64`, casts the samples to it before writing (`iq_<n>`).
- A real float dtype, for example `np.float16`, writes the split layout of `rswaveform-npz-2`:
  `i_<n>` and `q_<n>` with that dtype. Files written this way are smaller but lose precision.

`Load` reads both layouts. Files of format `rswaveform-npz-2` (split `i_<n>`/`q_<n>`) load
with their stored precision: float16 and float32 as complex64, float64 as complex128. An explicit
`dtype` on the loader is honored.

Since 0.6.0, `Save` writes plain arrays (`iq_<n>` or `i_<n>`/`q_<n>`) and the metadata as JSON
text. Such files load without pickle. Files written by RsWaveform 0.5 or older store their
metadata as pickled objects, and unpickling can execute arbitrary code. `Load.load` therefore
refuses them unless you pass `allow_pickle=True`, which you should only do for files you trust.
For `convert`, use `load_options={"allow_pickle": True}`. Files written by 0.6.0 cannot be read
by older versions.
