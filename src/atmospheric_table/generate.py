"""Core table generation logic: run am for each pressure/PWV pair, compute b & c."""

from __future__ import annotations

import uuid as _uuid
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn

from .am_runner import compute_opacity, find_am
from .config import TableConfig
from .table_io import AtmTable, write_table

console = Console()

# Standard atmosphere temperature estimate (simple lapse rate model).
# For a more accurate profile, am computes it internally.
_LAPSE_RATE_K_PER_M = 0.0065
_T_SEA_LEVEL_K = 288.15
_P_SEA_LEVEL_PA = 101325.0


def _estimate_temperature(p_pa: float) -> float:
    """Estimate temperature at a given pressure using barometric formula."""
    # Inverse barometric: T = T0 * (P/P0)^(R*L/g)
    # Simplified: just use the standard atmosphere
    ratio = p_pa / _P_SEA_LEVEL_PA
    # Approximate altitude from pressure
    alt_m = 44330.0 * (1.0 - ratio ** 0.1903)
    return max(_T_SEA_LEVEL_K - _LAPSE_RATE_K_PER_M * alt_m, 200.0)


def _estimate_altitude_km(p_pa: float) -> float:
    """Estimate altitude from pressure using barometric formula."""
    ratio = p_pa / _P_SEA_LEVEL_PA
    return 44.330 * (1.0 - ratio ** 0.1903)


def generate_table(config: TableConfig, am_path: Path | None = None) -> AtmTable:
    """Generate a full atmospheric opacity table from configuration.

    For each pressure layer and two PWV values, runs am to get tau(nu),
    then fits the linear model  tau = b * pwv + c.
    """
    if am_path is None:
        am_path = find_am()

    pressures = config.pressures_pa
    n_layers = len(pressures)
    ngrids = config.ngrids

    # Frequency grid in MHz
    f_mhz = config.f_min_mhz + config.df_mhz * np.arange(ngrids)
    f_max_mhz = f_mhz[-1]

    # Build frequency mask (zero outside [mask_min, mask_max])
    mask = np.ones(ngrids, dtype=bool)
    f_ghz_grid = f_mhz * 1e-3
    mask &= f_ghz_grid >= config.mask_f_min_mhz * 1e-3
    mask &= f_ghz_grid <= config.mask_f_max_mhz * 1e-3

    b_data: dict[int, np.ndarray] = {}
    c_data: dict[int, np.ndarray] = {}
    altitudes: dict[int, float] = {}
    pwv_lo: dict[int, float] = {}
    pwv_hi: dict[int, float] = {}

    total_runs = n_layers * 2  # two PWV values per layer
    run_idx = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Computing opacity...", total=total_runs)

        for p_pa in pressures:
            pwv_low, pwv_high = config.pwv_for_pressure(p_pa)
            t_base = _estimate_temperature(p_pa)
            alt_km = _estimate_altitude_km(p_pa)

            altitudes[p_pa] = alt_km
            pwv_lo[p_pa] = pwv_low
            pwv_hi[p_pa] = pwv_high

            tau_runs = []
            for pwv in (pwv_low, pwv_high):
                progress.update(
                    task,
                    description=(
                        f"P={p_pa} Pa ({alt_km:.1f} km), "
                        f"PWV={pwv:.5f} mm"
                    ),
                )

                result = compute_opacity(
                    f_min_mhz=config.f_min_mhz,
                    f_max_mhz=f_max_mhz,
                    df_mhz=config.df_mhz,
                    p_base_pa=p_pa,
                    t_base_k=t_base,
                    pwv_mm=pwv,
                    am_path=am_path,
                    progress_callback=None,
                )

                # am may return slightly different grid size — truncate/pad to ngrids
                tau = np.zeros(ngrids)
                n = min(len(result.tau), ngrids)
                tau[:n] = result.tau[:n]
                tau_runs.append(tau)

                run_idx += 1
                progress.advance(task)

            # Linear fit: tau = b * pwv + c
            # Two points: (pwv_low, tau_low), (pwv_high, tau_high)
            b = (tau_runs[0] - tau_runs[1]) / (pwv_low - pwv_high)
            c = tau_runs[0] - b * pwv_low

            # Apply mask
            b[~mask] = 0.0
            c[~mask] = 0.0

            b_data[p_pa] = b
            c_data[p_pa] = c

    table = AtmTable(
        uuid=str(_uuid.uuid4()),
        model="am",
        f_min_ghz=config.f_min_mhz * 1e-3,
        f_resol_ghz=config.df_mhz * 1e-3,
        ngrids=ngrids,
        pressures_pa=pressures,
        b=b_data,
        c=c_data,
        altitudes_km=altitudes,
        pwv_low=pwv_lo,
        pwv_high=pwv_hi,
    )

    return table
