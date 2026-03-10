"""Run the 'am' atmospheric model as a subprocess and parse its output."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass
class AmResult:
    """Result from a single am model run."""

    freq_ghz: NDArray[np.float64]  # GHz
    tau: NDArray[np.float64]  # neper (opacity)
    trj: NDArray[np.float64]  # K (Rayleigh-Jeans brightness temperature)


# ---- am configuration templates ----

_AM_HEADER = """\
f {f_min:.6f} MHz  {f_max:.6f} MHz  {df:.6f} MHz
output f GHz  tau  Trj K
tol 1e-4
T0 2.7 K
za {za:.4f} deg
PTmode Pbase Tbase
"""

_AM_LAYER = """\
layer
Pbase {pbase:.1f} Pa
Tbase {tbase:.3f} K
lineshape Voigt-Kielkopf co h2o_lines o3
column n2air hydrostatic
column o2air hydrostatic
column o2 hydrostatic
column ch4 hydrostatic
column o1 hydrostatic {x_o1:.4e}
column n2o hydrostatic {x_n2o:.4e}
column co hydrostatic {x_co:.4e}
column o3 hydrostatic {x_o3:.4e}
column h2o {mm_pwv:.8f} mm_pwv
"""

# Default US standard atmosphere layers (tropical/mid-latitude mix).
# These provide a reasonable default when we only need opacity vs PWV.
# The am model will compute a self-consistent profile from Pbase/Tbase.
_DEFAULT_ATMOSPHERE = [
    # (Pbase_Pa, Tbase_K, mm_pwv_placeholder, x_o3, x_co, x_n2o, x_o1)
    # We scale mm_pwv from the total column; other species use defaults.
]


def find_am() -> Path:
    """Locate the am executable."""
    am = shutil.which("am")
    if am is None:
        raise FileNotFoundError(
            "'am' not found in PATH. Install it with: ./scripts/install_am.sh"
        )
    return Path(am)


def build_config(
    f_min_mhz: float,
    f_max_mhz: float,
    df_mhz: float,
    p_base_pa: float,
    t_base_k: float,
    pwv_mm: float,
    elevation_deg: float = 90.0,
) -> str:
    """Build a minimal am configuration for a single-layer zenith opacity calculation.

    For generating lookup tables we use zenith (elevation=90, za=0) and a simple
    single-layer model.  The am model computes the full radiative transfer through
    the US standard atmosphere with the specified base pressure and temperature.
    """
    za = 90.0 - elevation_deg

    config = _AM_HEADER.format(
        f_min=f_min_mhz,
        f_max=f_max_mhz,
        df=df_mhz,
        za=za,
    )

    # Single-layer model — am builds the atmosphere above Pbase automatically
    # when using "hydrostatic" columns.
    config += _AM_LAYER.format(
        pbase=p_base_pa,
        tbase=t_base_k,
        mm_pwv=pwv_mm,
        x_o1=0.0,
        x_n2o=0.32e-6,
        x_co=1.5e-7,
        x_o3=2.8e-6,
    )

    return config


def run_am(config: str, am_path: Path | None = None, timeout: int = 600) -> AmResult:
    """Run am with the given configuration and return parsed results.

    Parameters
    ----------
    config : str
        The am configuration file content.
    am_path : Path, optional
        Path to the am binary. Auto-detected if None.
    timeout : int
        Maximum execution time in seconds.

    Returns
    -------
    AmResult
        Parsed frequency, tau, and Trj arrays.
    """
    if am_path is None:
        am_path = find_am()

    with tempfile.NamedTemporaryFile(mode="w", suffix=".amc", delete=False) as tmp:
        tmp.write(config)
        tmp.flush()
        tmp_path = tmp.name

    try:
        result = subprocess.run(
            [str(am_path), tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    if result.returncode != 0:
        raise RuntimeError(f"am failed (exit {result.returncode}):\n{result.stderr}")

    # Parse output: columns are f(GHz) tau Trj(K)
    lines = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        lines.append(line)

    if not lines:
        raise RuntimeError(f"am produced no output.\nstderr: {result.stderr}")

    data = np.loadtxt(lines, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)

    return AmResult(
        freq_ghz=data[:, 0],
        tau=data[:, 1],
        trj=data[:, 2],
    )


def compute_opacity(
    f_min_mhz: float,
    f_max_mhz: float,
    df_mhz: float,
    p_base_pa: float,
    t_base_k: float,
    pwv_mm: float,
    am_path: Path | None = None,
    chunk_size: int = 262_144,
    progress_callback=None,
) -> AmResult:
    """Compute atmospheric opacity over a frequency range, chunked for large grids.

    Parameters
    ----------
    chunk_size : int
        Maximum number of frequency channels per am invocation.
    progress_callback : callable, optional
        Called with (chunk_index, total_chunks) for progress reporting.
    """
    if am_path is None:
        am_path = find_am()

    total_channels = int((f_max_mhz - f_min_mhz) / df_mhz) + 1
    n_chunks = (total_channels + chunk_size - 1) // chunk_size

    all_freq = []
    all_tau = []
    all_trj = []

    for i in range(n_chunks):
        if progress_callback:
            progress_callback(i, n_chunks)

        chunk_f_min = f_min_mhz + i * chunk_size * df_mhz
        chunk_f_max = min(chunk_f_min + (chunk_size - 1) * df_mhz, f_max_mhz)

        config = build_config(
            f_min_mhz=chunk_f_min,
            f_max_mhz=chunk_f_max,
            df_mhz=df_mhz,
            p_base_pa=p_base_pa,
            t_base_k=t_base_k,
            pwv_mm=pwv_mm,
        )
        res = run_am(config, am_path=am_path)
        all_freq.append(res.freq_ghz)
        all_tau.append(res.tau)
        all_trj.append(res.trj)

    return AmResult(
        freq_ghz=np.concatenate(all_freq),
        tau=np.concatenate(all_tau),
        trj=np.concatenate(all_trj),
    )
