"""Tests for wavelet compression roundtrip."""

import numpy as np
import pytest


def test_gsl_available():
    """Check that GSL can be loaded."""
    from atmospheric_table.compress import gsl_available

    assert gsl_available(), "GSL not found — install libgsl-dev"


@pytest.mark.skipif(
    not __import__("atmospheric_table.compress", fromlist=["gsl_available"]).gsl_available(),
    reason="GSL not available",
)
class TestWaveletCompression:
    def test_roundtrip_sine(self):
        """A smooth sine wave should compress and reconstruct well."""
        from atmospheric_table.compress import wavelet_compress, wavelet_decompress

        n = 1024
        x = np.sin(2 * np.pi * np.arange(n) / n)
        sparse = wavelet_compress(x, ratio=4.0)
        reconstructed = wavelet_decompress(sparse)

        assert len(sparse.indices) == n // 4
        assert sparse.n_total == n
        # Smooth signal should reconstruct very well
        assert np.max(np.abs(x - reconstructed)) < 0.01

    def test_roundtrip_noisy(self):
        """A noisy signal loses detail but keeps the trend."""
        from atmospheric_table.compress import wavelet_compress, wavelet_decompress

        rng = np.random.default_rng(42)
        n = 2048
        x = np.sin(2 * np.pi * 3 * np.arange(n) / n) + 0.1 * rng.standard_normal(n)
        sparse = wavelet_compress(x, ratio=8.0)
        reconstructed = wavelet_decompress(sparse)

        # RMS error should be small relative to signal amplitude
        rms = np.sqrt(np.mean((x - reconstructed) ** 2))
        assert rms < 0.15

    def test_compression_ratio(self):
        """Verify the correct number of coefficients are kept."""
        from atmospheric_table.compress import wavelet_compress

        n = 4096
        x = np.random.default_rng(0).standard_normal(n)
        sparse = wavelet_compress(x, ratio=64.0)

        assert len(sparse.indices) == n // 64
        assert len(sparse.values) == n // 64
        assert sparse.n_total == n


def test_config_load(tmp_path):
    """Test loading a TOML config file."""
    from atmospheric_table.config import load_config

    cfg_text = """
[frequency]
f_min_mhz = 200000
df_mhz = 10.0
mask_f_min_mhz = 200000
mask_f_max_mhz = 400000

[geography]
latitude = -23.0
longitude = -67.75
localtime = "2024-01-01T00:00:00"

[output]
name = "test"
compression_ratio = 0

[[sites]]
name = "test-site"
pressure_pa = 55000
pwv_low_mm = 0.1
pwv_high_mm = 1.0
"""
    cfg_file = tmp_path / "test.toml"
    cfg_file.write_text(cfg_text)

    cfg = load_config(cfg_file)
    assert cfg.f_min_mhz == 200000
    assert len(cfg.sites) == 1
    assert cfg.sites[0].pressure_pa == 55000
    # ngrids should be power of 2
    assert cfg.ngrids & (cfg.ngrids - 1) == 0
