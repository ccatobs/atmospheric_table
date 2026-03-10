"""Read and write atmospheric table files in kalibrate-compatible .dat format."""

from __future__ import annotations

import gzip
import hashlib
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .compress import SparseCoeffs, gsl_available, wavelet_compress


@dataclass
class AtmTable:
    """In-memory representation of an atmospheric opacity table.

    The model is:  tau(nu) = b(nu) * pwv_mm + c(nu)
    where b and c are stored per frequency grid point, per pressure layer.
    """

    uuid: str
    model: str

    # Frequency grid (GHz)
    f_min_ghz: float
    f_resol_ghz: float
    ngrids: int

    # Pressure layers (Pa), sorted ascending
    pressures_pa: list[int]

    # Coefficients: b[layer_idx][freq_idx], c[layer_idx][freq_idx]
    b: dict[int, NDArray[np.float64]]  # keyed by pressure_pa
    c: dict[int, NDArray[np.float64]]

    # Optional metadata
    altitudes_km: dict[int, float] = field(default_factory=dict)
    pwv_low: dict[int, float] = field(default_factory=dict)
    pwv_high: dict[int, float] = field(default_factory=dict)

    @property
    def freq_ghz(self) -> NDArray[np.float64]:
        """Full frequency grid in GHz."""
        return self.f_min_ghz + self.f_resol_ghz * np.arange(self.ngrids)


def write_table(
    table: AtmTable,
    output_path: Path,
    compression_ratio: float = 64.0,
    gzip_output: bool = True,
) -> Path:
    """Write an atmospheric table in kalibrate-compatible format.

    Parameters
    ----------
    table : AtmTable
        The table data.
    output_path : Path
        Output file path (without .gz extension; added automatically if gzip_output).
    compression_ratio : float
        Wavelet compression ratio. Use 0 for plain (uncompressed) table.
    gzip_output : bool
        Whether to gzip the final file.

    Returns
    -------
    Path
        Path to the written file.
    """
    use_wavelet = compression_ratio > 0 and gsl_available()
    pressures = sorted(table.pressures_pa)
    n_layers = len(pressures)

    # --- Build header (part of MD5'd section) ---
    lines = []
    lines.append(f'! = atm-table from model "{table.model}"')
    lines.append(f"! = Frequency range {table.f_min_ghz:.0f} to "
                 f"{table.f_min_ghz + table.f_resol_ghz * (table.ngrids - 1):.0f} GHz")
    lines.append("! =")
    lines.append("! = grep '^! ' through this file to see all comments")
    lines.append("! =")
    lines.append(f"! UUID     = {table.uuid}")
    lines.append(f"! n_grids  =       1 ! Number of frequency points")

    p_line = "! P_amb    ="
    for p in pressures:
        p_line += f" {p:7g} "
    p_line += "! (Pa)"
    lines.append(p_line)

    if table.altitudes_km:
        alt_line = "! Altitude ="
        for p in pressures:
            alt_line += f" {table.altitudes_km.get(p, 0.0):7.3f} "
        alt_line += "! (km) - For Reference"
        lines.append(alt_line)

    if table.pwv_low:
        low_line = "! h2o_low  ="
        for p in pressures:
            low_line += f" {table.pwv_low.get(p, 0.0):7.5f} "
        low_line += "! (mm) - For Reference"
        lines.append(low_line)

    if table.pwv_high:
        high_line = "! h2o_high ="
        for p in pressures:
            high_line += f" {table.pwv_high.get(p, 0.0):7.5f} "
        high_line += "! (mm) - For Reference"
        lines.append(high_line)

    lines.append("!EOC")

    # NaN placeholder line (one NaN pair per layer)
    nan_line = "".join("   NaN NaN" for _ in pressures)
    lines.append(nan_line)

    # Join with newlines
    header_text = "\n".join(lines) + "\n"

    # MD5 of the header section
    md5 = hashlib.md5(header_text.encode()).hexdigest()

    # --- Wavelet section ---
    wavelet_header = []
    wavelet_header.append(f"! md5sum {md5}")
    wavelet_header.append(
        f"! n_grids  = {table.ngrids:<15d} "
        "! Total coefficients of bspline 301 wavelet transform (GSL)"
    )
    n_coeffs = int(table.ngrids / compression_ratio) if use_wavelet else 0
    wavelet_header.append(
        f"! n_coeffs = {n_coeffs:<15d} ! Recorded coefficients"
    )
    wavelet_header.append(
        f"! f_min    = {table.f_min_ghz:15.9e} ! Start frequency"
    )
    wavelet_header.append(
        f"! f_resol  = {table.f_resol_ghz:15.9e} ! Grid bandwidth"
    )

    # Compress each layer
    sparse_b: dict[int, SparseCoeffs] = {}
    sparse_c: dict[int, SparseCoeffs] = {}

    if use_wavelet:
        for p in pressures:
            sparse_b[p] = wavelet_compress(table.b[p], compression_ratio)
            sparse_c[p] = wavelet_compress(table.c[p], compression_ratio)

    # --- Write output ---
    out_path = Path(output_path)
    if gzip_output and not str(out_path).endswith(".gz"):
        out_path = out_path.with_suffix(out_path.suffix + ".gz")

    opener = gzip.open if gzip_output else open
    with opener(out_path, "wt") as fh:
        fh.write(header_text)

        if use_wavelet:
            for wh_line in wavelet_header:
                fh.write(wh_line + "\n")

            for i in range(n_coeffs):
                parts = ["!@"]
                for p in pressures:
                    parts.append(
                        f"    {sparse_b[p].indices[i]:8d}  {sparse_b[p].values[i]:+12.5e}"
                        f"  {sparse_c[p].indices[i]:8d}  {sparse_c[p].values[i]:+12.5e}"
                    )
                fh.write("".join(parts) + "\n")
        else:
            # Plain table format
            freq = table.freq_ghz
            for i in range(table.ngrids):
                parts = [f"{freq[i]:16.8e}"]
                for p in pressures:
                    parts.append(f"    {table.b[p][i]:+12.6e}    {table.c[p][i]:+12.6e}")
                fh.write("".join(parts) + "\n")

    return out_path


def read_table(path: Path) -> AtmTable:
    """Read a kalibrate-format atmospheric table (plain or wavelet-compressed).

    Supports both .dat and .dat.gz files.
    """
    opener = gzip.open if str(path).endswith(".gz") else open

    with opener(path, "rt") as fh:
        raw_lines = fh.readlines()

    table_uuid = ""
    model_name = "am"
    pressures: list[int] = []
    altitudes: dict[int, float] = {}
    pwv_lo: dict[int, float] = {}
    pwv_hi: dict[int, float] = {}
    ngrids = 0
    n_coeffs = 0
    f_min = 0.0
    f_resol = 0.0

    # Parse header
    in_header = True
    data_lines: list[str] = []
    coeff_lines: list[str] = []
    md5_found = False

    for line in raw_lines:
        stripped = line.rstrip("\n")

        if in_header:
            if stripped == "!EOC":
                in_header = False
                continue
            if "UUID" in stripped and "=" in stripped:
                table_uuid = stripped.split("=")[1].strip()
            elif "model" in stripped and "=" in stripped:
                model_name = stripped.split("=")[1].strip()
            elif "P_amb" in stripped and "=" in stripped and "!" in stripped:
                # Parse pressure values
                parts = stripped.split("=")[1].strip()
                # Remove trailing comment
                if "!" in parts:
                    parts = parts[: parts.index("!")].strip()
                pressures = [int(float(x)) for x in parts.split()]
            continue

        # After !EOC
        if stripped.startswith("! md5sum"):
            md5_found = True
            continue

        if stripped.startswith("! n_grids") and md5_found:
            ngrids = int(stripped.split("=")[1].split("!")[0].strip())
            continue
        if stripped.startswith("! n_coeffs"):
            n_coeffs = int(stripped.split("=")[1].split("!")[0].strip())
            continue
        if stripped.startswith("! f_min"):
            f_min = float(stripped.split("=")[1].split("!")[0].strip())
            continue
        if stripped.startswith("! f_resol"):
            f_resol = float(stripped.split("=")[1].split("!")[0].strip())
            continue

        if stripped.startswith("!@"):
            coeff_lines.append(stripped)
        elif not stripped.startswith("!"):
            data_lines.append(stripped)

    n_layers = len(pressures)

    # Determine if this is a wavelet-compressed table
    if coeff_lines and ngrids > 0:
        # Wavelet-compressed table
        from .compress import SparseCoeffs, wavelet_decompress

        b_sparse: dict[int, tuple[list, list]] = {p: ([], []) for p in pressures}
        c_sparse: dict[int, tuple[list, list]] = {p: ([], []) for p in pressures}

        for line in coeff_lines:
            tokens = line[2:].split()  # skip "!@"
            idx = 0
            for p in pressures:
                bi_idx = int(tokens[idx])
                bi_val = float(tokens[idx + 1])
                ci_idx = int(tokens[idx + 2])
                ci_val = float(tokens[idx + 3])
                b_sparse[p][0].append(bi_idx)
                b_sparse[p][1].append(bi_val)
                c_sparse[p][0].append(ci_idx)
                c_sparse[p][1].append(ci_val)
                idx += 4

        b_data = {}
        c_data = {}
        for p in pressures:
            sb = SparseCoeffs(
                indices=np.array(b_sparse[p][0], dtype=np.uint64),
                values=np.array(b_sparse[p][1], dtype=np.float64),
                n_total=ngrids,
            )
            sc = SparseCoeffs(
                indices=np.array(c_sparse[p][0], dtype=np.uint64),
                values=np.array(c_sparse[p][1], dtype=np.float64),
                n_total=ngrids,
            )
            b_data[p] = wavelet_decompress(sb)
            c_data[p] = wavelet_decompress(sc)
    else:
        # Plain table
        b_data = {p: [] for p in pressures}
        c_data = {p: [] for p in pressures}
        freqs = []

        for line in data_lines:
            if "NaN" in line:
                continue
            tokens = line.split()
            freqs.append(float(tokens[0]))
            idx = 1
            for p in pressures:
                b_data[p].append(float(tokens[idx]))
                c_data[p].append(float(tokens[idx + 1]))
                idx += 2

        ngrids = len(freqs)
        if ngrids > 1:
            f_min = freqs[0]
            f_resol = freqs[1] - freqs[0]
        b_data = {p: np.array(v) for p, v in b_data.items()}
        c_data = {p: np.array(v) for p, v in c_data.items()}

    return AtmTable(
        uuid=table_uuid,
        model=model_name,
        f_min_ghz=f_min,
        f_resol_ghz=f_resol,
        ngrids=ngrids,
        pressures_pa=pressures,
        b=b_data,
        c=c_data,
        altitudes_km=altitudes,
        pwv_low=pwv_lo,
        pwv_high=pwv_hi,
    )
