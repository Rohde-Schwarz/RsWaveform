"""Common DSP methods (float64 internally)."""

import typing

import numpy as np


def normalize(data: np.ndarray, reference: typing.Optional[float] = None):
    """Normalize data against a reference value (default 1.0 = full scale)."""
    if not reference:
        reference = 1.0
    peak = np.max(np.abs(data))
    if peak != 0:
        return np.multiply(data, reference / peak)
    return data


def convert_to_db(value: np.ndarray) -> np.ndarray:
    """Convert value from amplitude to dB."""
    with np.errstate(divide="ignore"):
        return 20 * np.log10(np.asarray(value, dtype=np.float64))[()]


def calculate_peak(data: np.ndarray) -> np.ndarray:
    """Calculate peak value in dB."""
    maximum_value = np.max(np.abs(data))
    return convert_to_db(maximum_value)


def calculate_rms(data: np.ndarray) -> np.ndarray:
    """Calculate root-mean-square (RMS) value in dB."""
    samples = np.asarray(data)
    if np.iscomplexobj(samples):
        power = np.mean(
            samples.real.astype(np.float64) ** 2 + samples.imag.astype(np.float64) ** 2
        )
    else:
        power = np.mean(samples.astype(np.float64) ** 2)
    return convert_to_db(np.sqrt(power))


def calculate_par(data) -> float:
    """Calculate peak-to-average-ratio (PAR) value in dB."""
    return calculate_peak(data) - calculate_rms(data)
