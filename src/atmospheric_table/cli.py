"""CLI for atmospheric table generation and benchmarking."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console

app = typer.Typer(
    name="atm-table",
    help="Generate atmospheric opacity lookup tables using the am model.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def generate(
    config_path: Annotated[Path, typer.Argument(help="TOML configuration file")],
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output file path")
    ] = Path("atm-table.dat"),
    plain: Annotated[
        bool, typer.Option("--plain", help="Write plain table (no wavelet compression)")
    ] = False,
    no_gzip: Annotated[
        bool, typer.Option("--no-gzip", help="Don't gzip the output")
    ] = False,
    am_path: Annotated[
        Optional[Path], typer.Option("--am", help="Path to am binary")
    ] = None,
):
    """Generate an atmospheric table from a TOML configuration."""
    from .config import load_config
    from .generate import generate_table
    from .table_io import write_table

    console.print(f"[bold]Loading config:[/] {config_path}")
    cfg = load_config(config_path)

    console.print(f"[bold]Sites:[/] {len(cfg.sites)} pressure layers")
    console.print(
        f"[bold]Frequency:[/] {cfg.mask_f_min_mhz*1e-3:.0f}–"
        f"{cfg.mask_f_max_mhz*1e-3:.0f} GHz, "
        f"df={cfg.df_mhz} MHz, ngrids={cfg.ngrids:,}"
    )

    table = generate_table(cfg, am_path=am_path)

    compression = 0.0 if plain else cfg.compression_ratio
    out_path = write_table(
        table, output, compression_ratio=compression, gzip_output=not no_gzip
    )
    console.print(f"[bold green]Written:[/] {out_path}")


@app.command()
def benchmark(
    new_table: Annotated[Path, typer.Argument(help="Newly generated table (.dat or .dat.gz)")],
    reference: Annotated[Path, typer.Argument(help="Reference table to compare against")],
    freq_min: Annotated[
        Optional[float], typer.Option("--freq-min", help="Min frequency (GHz) for comparison")
    ] = None,
    freq_max: Annotated[
        Optional[float], typer.Option("--freq-max", help="Max frequency (GHz) for comparison")
    ] = None,
):
    """Compare a new table against a reference table."""
    from .benchmark import compare_tables, print_comparison
    from .table_io import read_table

    console.print(f"[bold]New table:[/]  {new_table}")
    console.print(f"[bold]Reference:[/]  {reference}")

    new = read_table(new_table)
    ref = read_table(reference)

    freq_range = None
    if freq_min is not None or freq_max is not None:
        freq_range = (freq_min or 0.0, freq_max or 1e6)

    stats = compare_tables(new, ref, freq_range_ghz=freq_range)
    print_comparison(stats)


@app.command()
def info(
    table_path: Annotated[Path, typer.Argument(help="Table file (.dat or .dat.gz)")],
):
    """Show metadata about an atmospheric table."""
    from .table_io import read_table

    t = read_table(table_path)
    console.print(f"[bold]UUID:[/]       {t.uuid}")
    console.print(f"[bold]Model:[/]      {t.model}")
    console.print(f"[bold]Freq range:[/] {t.f_min_ghz:.3f} – "
                  f"{t.f_min_ghz + t.f_resol_ghz * (t.ngrids - 1):.3f} GHz")
    console.print(f"[bold]Resolution:[/] {t.f_resol_ghz * 1e3:.3f} MHz")
    console.print(f"[bold]Grid points:[/] {t.ngrids:,}")
    console.print(f"[bold]Layers:[/]     {len(t.pressures_pa)}")
    for p in t.pressures_pa:
        alt = t.altitudes_km.get(p, 0.0)
        console.print(f"  {p:>6d} Pa  ({alt:.1f} km)")


@app.command()
def check_am():
    """Verify that the am model is installed and working."""
    from .am_runner import find_am, run_am, build_config

    try:
        am = find_am()
        console.print(f"[bold green]Found am:[/] {am}")
    except FileNotFoundError as e:
        console.print(f"[bold red]Error:[/] {e}")
        raise typer.Exit(1)

    # Quick smoke test
    config = build_config(
        f_min_mhz=230000,
        f_max_mhz=230010,
        df_mhz=1.0,
        p_base_pa=55000,
        t_base_k=270.0,
        pwv_mm=1.0,
    )
    try:
        result = run_am(config, am_path=am)
        console.print(
            f"[bold green]Smoke test passed:[/] "
            f"{len(result.freq_ghz)} channels, "
            f"tau range [{result.tau.min():.4f}, {result.tau.max():.4f}]"
        )
    except Exception as e:
        console.print(f"[bold red]Smoke test failed:[/] {e}")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
