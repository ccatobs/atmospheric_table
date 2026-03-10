"""Wavelet compression for atmospheric table data.

Uses GSL B-spline 301 wavelet via ctypes for bit-compatibility with the
kalibrate C++ reader.  Falls back to a pure-NumPy sparse representation
when GSL is not available (not compatible with legacy kalibrate reader).
"""

from __future__ import annotations

import ctypes
import ctypes.util
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# ---- GSL ctypes bindings (lazy-loaded) ----

_gsl = None
_GSL_AVAILABLE = None


def _load_gsl():
    """Try to load libgsl and set up the wavelet function signatures."""
    global _gsl, _GSL_AVAILABLE

    if _GSL_AVAILABLE is not None:
        return _GSL_AVAILABLE

    lib_path = ctypes.util.find_library("gsl")
    if lib_path is None:
        _GSL_AVAILABLE = False
        return False

    try:
        _gsl = ctypes.CDLL(lib_path)
    except OSError:
        _GSL_AVAILABLE = False
        return False

    # gsl_wavelet * gsl_wavelet_alloc(const gsl_wavelet_type *T, size_t k)
    _gsl.gsl_wavelet_alloc.restype = ctypes.c_void_p
    _gsl.gsl_wavelet_alloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

    _gsl.gsl_wavelet_free.restype = None
    _gsl.gsl_wavelet_free.argtypes = [ctypes.c_void_p]

    # gsl_wavelet_workspace * gsl_wavelet_workspace_alloc(size_t n)
    _gsl.gsl_wavelet_workspace_alloc.restype = ctypes.c_void_p
    _gsl.gsl_wavelet_workspace_alloc.argtypes = [ctypes.c_size_t]

    _gsl.gsl_wavelet_workspace_free.restype = None
    _gsl.gsl_wavelet_workspace_free.argtypes = [ctypes.c_void_p]

    # int gsl_wavelet_transform_forward(w, data, stride, n, work)
    _gsl.gsl_wavelet_transform_forward.restype = ctypes.c_int
    _gsl.gsl_wavelet_transform_forward.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]

    _gsl.gsl_wavelet_transform_inverse.restype = ctypes.c_int
    _gsl.gsl_wavelet_transform_inverse.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]

    # gsl_wavelet_bspline is a global pointer in libgsl
    _gsl.gsl_wavelet_bspline = ctypes.c_void_p.in_dll(_gsl, "gsl_wavelet_bspline")

    _GSL_AVAILABLE = True
    return True


def gsl_available() -> bool:
    """Check if GSL is available for wavelet compression."""
    return _load_gsl()


@dataclass
class SparseCoeffs:
    """Sparse wavelet coefficient representation."""

    indices: NDArray[np.uint64]  # wavelet coefficient indices
    values: NDArray[np.float64]  # wavelet coefficient values
    n_total: int  # total number of coefficients (= ngrids)


def wavelet_compress(signal: NDArray[np.float64], ratio: float) -> SparseCoeffs:
    """Compress a signal using GSL B-spline 301 forward wavelet transform.

    Keeps only the top n/ratio coefficients by absolute value.

    Parameters
    ----------
    signal : array
        Input signal.  Length must be a power of 2.
    ratio : float
        Compression ratio (e.g. 64 keeps 1/64th of coefficients).

    Returns
    -------
    SparseCoeffs
        The sparse wavelet coefficients.
    """
    if not _load_gsl():
        raise RuntimeError(
            "GSL not available. Install libgsl-dev (Debian/Ubuntu) or gsl (Homebrew)."
        )

    n = len(signal)
    m = int(n / ratio)

    # Copy into a C-contiguous double array
    coeffs = np.array(signal, dtype=np.float64, copy=True)
    c_data = coeffs.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    # Allocate wavelet and workspace
    w = _gsl.gsl_wavelet_alloc(_gsl.gsl_wavelet_bspline, 301)
    work = _gsl.gsl_wavelet_workspace_alloc(n)

    try:
        ret = _gsl.gsl_wavelet_transform_forward(w, c_data, 1, n, work)
        if ret != 0:
            raise RuntimeError(f"GSL wavelet forward transform failed (error {ret})")
    finally:
        _gsl.gsl_wavelet_workspace_free(work)
        _gsl.gsl_wavelet_free(w)

    # Keep top m coefficients by absolute value
    abs_coeffs = np.abs(coeffs)
    # argsort ascending, take last m
    sorted_idx = np.argsort(abs_coeffs)
    top_idx = sorted_idx[-m:]

    # Sort by index for deterministic output
    order = np.argsort(top_idx)
    indices = top_idx[order].astype(np.uint64)
    values = coeffs[indices]

    return SparseCoeffs(indices=indices, values=values, n_total=n)


def wavelet_decompress(sparse: SparseCoeffs) -> NDArray[np.float64]:
    """Reconstruct a signal from sparse wavelet coefficients using GSL inverse transform.

    Parameters
    ----------
    sparse : SparseCoeffs
        Sparse wavelet coefficients from wavelet_compress().

    Returns
    -------
    array
        Reconstructed signal of length sparse.n_total.
    """
    if not _load_gsl():
        raise RuntimeError("GSL not available.")

    n = sparse.n_total
    coeffs = np.zeros(n, dtype=np.float64)
    coeffs[sparse.indices] = sparse.values

    c_data = coeffs.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    w = _gsl.gsl_wavelet_alloc(_gsl.gsl_wavelet_bspline, 301)
    work = _gsl.gsl_wavelet_workspace_alloc(n)

    try:
        ret = _gsl.gsl_wavelet_transform_inverse(w, c_data, 1, n, work)
        if ret != 0:
            raise RuntimeError(f"GSL wavelet inverse transform failed (error {ret})")
    finally:
        _gsl.gsl_wavelet_workspace_free(work)
        _gsl.gsl_wavelet_free(w)

    return coeffs
