"""Storage wrapper class for waveform data."""

import abc

import numpy as np

from .meta import Meta

try:
    msgpack_import = True
    import msgpack as pickle
    import msgpack_numpy as m

    m.patch()

except ImportError:
    msgpack_import = False
    import pickle
from datetime import datetime


def decode_datetime(obj):
    """Decode datetime for msgpack."""
    if "__datetime__" in obj:
        obj = datetime.strptime(obj["as_str"], "%Y%m%dT%H:%M:%S.%f")
    return obj


def encode_datetime(obj):
    """Encode datetime for msgpack."""
    if isinstance(obj, datetime):
        obj = {"__datetime__": True, "as_str": obj.strftime("%Y%m%dT%H:%M:%S.%f")}
    return obj


class Storage(abc.ABC):  # noqa: B024 - base class kept abstract for API compatibility
    """Storage class implementation.

    Args:
        serialized (typing.Optional[bytes], optional): Serialized data.
            Defaults to None.
        no_defaults (bool, optional): Storage meta data should have no defaults at
            initialization. Defaults to False.
        allow_pickle (bool, optional): Allow unpickling ``serialized`` if msgpack
            is not installed. Unpickling untrusted data can execute arbitrary code.
            Defaults to False.
    """

    def __init__(
        self,
        serialized: bytes | None = None,
        no_defaults: bool = False,
        allow_pickle: bool = False,
    ) -> None:
        """Initialize Storage class."""
        if serialized:
            self.deserialize(serialized, allow_pickle=allow_pickle)
        else:
            self.data: np.ndarray = np.zeros((1024,), dtype=np.complex128)
            self.meta: Meta = Meta(no_defaults=no_defaults)

    @property
    def samples(self) -> int:
        """Number of waveform samples."""
        return len(self.data)

    def serialize(self) -> bytes:
        """Serialize content from storage."""
        if msgpack_import:
            content = pickle.dumps(self.__dict__, default=encode_datetime)  # ty: ignore[unknown-argument]
        else:
            content = pickle.dumps(self.__dict__)
        return content

    def deserialize(self, bins: bytes, allow_pickle: bool = False) -> None:
        """Deserialize content from binary.

        Without msgpack, the data are pickled. Unpickling untrusted data can
        execute arbitrary code, so it needs ``allow_pickle=True``.

        Raises:
            ValueError: If msgpack is missing and ``allow_pickle`` is False.
        """
        if msgpack_import:
            content = pickle.loads(bins, object_hook=decode_datetime)  # noqa: S301 - storage format, see docstring  # ty: ignore[unknown-argument]
        elif allow_pickle:
            content = pickle.loads(bins)  # nosec B301  # noqa: S301 - opted in by caller
        else:
            raise ValueError(
                "Cannot read the serialized data because the msgpack extra is not "
                "installed. Install it with 'pip install RsWaveform[msgpack]', "
                "or pass allow_pickle=True if the data are trusted pickles from "
                "RsWaveform 0.5.x."
            )
        self.__dict__ = content
