"""Configuration schema for atmospheric table generation."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SiteConfig:
    """Geographic and atmospheric parameters for one observing site."""

    name: str
    pressure_pa: int
    pwv_low_mm: float
    pwv_high_mm: float


@dataclass
class TableConfig:
    """Full configuration for generating an atmospheric table."""

    # Frequency grid (all in MHz internally)
    f_min_mhz: float
    f_max_mhz: float
    df_mhz: float

    # Mask: only keep data inside [mask_f_min, mask_f_max]
    mask_f_min_mhz: float
    mask_f_max_mhz: float

    # Sites / pressure layers
    sites: list[SiteConfig]

    # Geography (for am model atmosphere profile)
    latitude: float
    longitude: float
    localtime: str

    # Wavelet compression ratio (0 = no compression, plain table)
    compression_ratio: float = 64.0

    # Output
    output_name: str = "atm-table"

    @property
    def ngrids(self) -> int:
        """Number of frequency grid points (rounded up to next power of 2)."""
        n = int((self.mask_f_max_mhz - self.f_min_mhz) / self.df_mhz) + 1
        # Round up to power of 2 (required for wavelet transform)
        p = 1
        while p < n:
            p <<= 1
        return p

    @property
    def pressures_pa(self) -> list[int]:
        return sorted(s.pressure_pa for s in self.sites)

    def pwv_for_pressure(self, p_pa: int) -> tuple[float, float]:
        for s in self.sites:
            if s.pressure_pa == p_pa:
                return (s.pwv_low_mm, s.pwv_high_mm)
        raise KeyError(f"No site with pressure {p_pa} Pa")


def load_config(path: Path) -> TableConfig:
    """Load a TOML configuration file."""
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)

    freq = raw["frequency"]
    geo = raw["geography"]
    out = raw.get("output", {})

    sites = []
    for entry in raw["sites"]:
        sites.append(
            SiteConfig(
                name=entry["name"],
                pressure_pa=entry["pressure_pa"],
                pwv_low_mm=entry["pwv_low_mm"],
                pwv_high_mm=entry["pwv_high_mm"],
            )
        )

    return TableConfig(
        f_min_mhz=freq["f_min_mhz"],
        f_max_mhz=freq.get("f_max_mhz", freq["mask_f_max_mhz"] + freq["df_mhz"]),
        df_mhz=freq["df_mhz"],
        mask_f_min_mhz=freq["mask_f_min_mhz"],
        mask_f_max_mhz=freq["mask_f_max_mhz"],
        compression_ratio=out.get("compression_ratio", 64.0),
        output_name=out.get("name", "atm-table"),
        latitude=geo["latitude"],
        longitude=geo["longitude"],
        localtime=geo["localtime"],
        sites=sites,
    )
