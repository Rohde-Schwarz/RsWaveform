"""Type aliases shared by the public load and save API."""

import os
from typing import IO

# Where a waveform file is read from or written to: a path or a binary stream.
PathOrStream = str | os.PathLike[str] | IO[bytes]
