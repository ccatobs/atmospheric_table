#!/usr/bin/env bash
# Install the 'am' atmospheric model from source.
# https://doi.org/10.5281/zenodo.640645
#
# Usage:
#   ./scripts/install_am.sh              # install to /usr/local
#   ./scripts/install_am.sh /opt/am      # install to custom prefix
#   AM_VERSION=14.0 ./scripts/install_am.sh  # specific version
#
# Prerequisites (Debian/Ubuntu):
#   sudo apt-get install build-essential gfortran libgsl-dev
#
# Prerequisites (macOS with Homebrew):
#   brew install gsl gcc

set -euo pipefail

PREFIX="${1:-/usr/local}"
AM_VERSION="${AM_VERSION:-14.0}"
AM_URL="https://zenodo.org/records/14538951/files/am-${AM_VERSION}.tgz"
WORKDIR="$(mktemp -d)"

cleanup() { rm -rf "$WORKDIR"; }
trap cleanup EXIT

echo "==> Downloading am ${AM_VERSION} ..."
curl -fSL "$AM_URL" -o "$WORKDIR/am.tgz"

echo "==> Extracting ..."
tar xzf "$WORKDIR/am.tgz" -C "$WORKDIR"

echo "==> Building ..."
cd "$WORKDIR/am-${AM_VERSION}"
make -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

echo "==> Installing to ${PREFIX}/bin ..."
install -d "${PREFIX}/bin"
install -m 755 am "${PREFIX}/bin/am"

echo "==> Done. Verify with: am --version"
am --version 2>&1 | head -1
