# atmospheric_table

Standalone Python tool for generating atmospheric opacity lookup tables
using the `am` model (Scott Paine, CfA).

## Architecture

- `src/atmospheric_table/` — Python package
  - `cli.py` — Typer CLI entry point (`atm-table` command)
  - `config.py` — TOML configuration loading
  - `am_runner.py` — Subprocess invocation of `am` model
  - `generate.py` — Main generation loop (runs am per layer/PWV pair)
  - `compress.py` — GSL B-spline 301 wavelet compression via ctypes
  - `table_io.py` — Read/write kalibrate-compatible .dat format
  - `benchmark.py` — Compare tables statistically
- `configs/` — TOML configurations for different telescope setups
- `scripts/install_am.sh` — Build am from source
- `tests/` — pytest test suite

## Key design decisions

- Uses GSL via ctypes (not Cython) for bit-compatible wavelet compression
  with the kalibrate C++ reader
- Calls `am` via subprocess (not linked as library) for simplicity
- Output format is backward-compatible with kalibrate's atm_table.cpp reader
- Frequency grid size must be power of 2 (wavelet transform requirement)

## Dependencies

- `am` binary (installed via `scripts/install_am.sh`)
- `libgsl` (for wavelet compression; am also requires it)
- Python: numpy, scipy, typer, rich
