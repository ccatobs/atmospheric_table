"""Benchmark a newly generated table against a reference table."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table as RichTable

from .table_io import AtmTable, read_table

console = Console()


def compare_tables(
    new: AtmTable,
    ref: AtmTable,
    freq_range_ghz: tuple[float, float] | None = None,
) -> dict:
    """Compare two atmospheric tables and return statistics.

    Parameters
    ----------
    new : AtmTable
        The newly generated table.
    ref : AtmTable
        The reference table to compare against.
    freq_range_ghz : tuple, optional
        Only compare within this frequency range (min, max) in GHz.

    Returns
    -------
    dict
        Comparison statistics per pressure layer.
    """
    # Find common pressure layers
    common_pressures = sorted(set(new.pressures_pa) & set(ref.pressures_pa))
    if not common_pressures:
        raise ValueError("No common pressure layers between tables.")

    # Build frequency grids
    new_freq = new.freq_ghz
    ref_freq = ref.freq_ghz

    results = {}

    for p_pa in common_pressures:
        # Interpolate new table onto reference frequency grid
        from scipy.interpolate import interp1d

        # Determine common frequency range
        f_lo = max(new_freq[0], ref_freq[0])
        f_hi = min(new_freq[-1], ref_freq[-1])

        if freq_range_ghz:
            f_lo = max(f_lo, freq_range_ghz[0])
            f_hi = min(f_hi, freq_range_ghz[1])

        # Reference indices in range
        ref_mask = (ref_freq >= f_lo) & (ref_freq <= f_hi)
        ref_f = ref_freq[ref_mask]
        ref_b = ref.b[p_pa][ref_mask]
        ref_c = ref.c[p_pa][ref_mask]

        # Interpolate new onto reference grid
        interp_b = interp1d(new_freq, new.b[p_pa], kind="linear", bounds_error=False)
        interp_c = interp1d(new_freq, new.c[p_pa], kind="linear", bounds_error=False)
        new_b = interp_b(ref_f)
        new_c = interp_c(ref_f)

        # Only compare where both are nonzero (inside mask)
        valid = (np.abs(ref_b) > 1e-30) | (np.abs(ref_c) > 1e-30)
        if not np.any(valid):
            continue

        db = new_b[valid] - ref_b[valid]
        dc = new_c[valid] - ref_c[valid]

        # Relative errors where reference is nonzero
        rel_b = np.where(np.abs(ref_b[valid]) > 1e-30, db / ref_b[valid], 0.0)
        rel_c = np.where(np.abs(ref_c[valid]) > 1e-30, dc / ref_c[valid], 0.0)

        results[p_pa] = {
            "n_points": int(np.sum(valid)),
            "b_max_abs_err": float(np.max(np.abs(db))),
            "b_rms_err": float(np.sqrt(np.mean(db**2))),
            "b_max_rel_err": float(np.max(np.abs(rel_b))),
            "c_max_abs_err": float(np.max(np.abs(dc))),
            "c_rms_err": float(np.sqrt(np.mean(dc**2))),
            "c_max_rel_err": float(np.max(np.abs(rel_c))),
        }

    return {"common_pressures": common_pressures, "layers": results}


def print_comparison(stats: dict) -> None:
    """Pretty-print comparison results."""
    table = RichTable(title="Table Comparison (new vs reference)")
    table.add_column("P (Pa)", justify="right")
    table.add_column("Points", justify="right")
    table.add_column("b RMS err", justify="right")
    table.add_column("b max |rel|", justify="right")
    table.add_column("c RMS err", justify="right")
    table.add_column("c max |rel|", justify="right")

    for p_pa in stats["common_pressures"]:
        if p_pa not in stats["layers"]:
            continue
        s = stats["layers"][p_pa]
        table.add_row(
            str(p_pa),
            str(s["n_points"]),
            f"{s['b_rms_err']:.3e}",
            f"{s['b_max_rel_err']:.3e}",
            f"{s['c_rms_err']:.3e}",
            f"{s['c_max_rel_err']:.3e}",
        )

    console.print(table)
