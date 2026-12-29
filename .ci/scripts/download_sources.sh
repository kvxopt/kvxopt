#!/bin/bash
# Download and verify the source archives of the libraries shipped in the wheels.
# Usage: download_sources.sh <directory> <unix|windows|all>
set -euo pipefail

source "$(dirname "$0")/../config/versions.env"

dest=$1
target=$2
mkdir -p "$dest"

sha256() {
    if command -v sha256sum > /dev/null; then
        sha256sum "$1"
    else
        shasum -a 256 "$1"
    fi | awk '{print $1}' | tr -d '\\'
}

# fetch <file name> <sha256> <url> [mirror url]
fetch() {
    local file="$dest/$1" expected=$2 url actual
    shift 2
    for url in "$@"; do
        if [ ! -f "$file" ]; then
            curl -fsSL --retry 5 --connect-timeout 30 -o "$file.part" "$url" || continue
            mv "$file.part" "$file"
        fi
        actual=$(sha256 "$file")
        if [ "$actual" = "$expected" ]; then
            echo "Verified $file"
            return 0
        fi
        echo "SHA256 mismatch for $file: expected $expected, got $actual" >&2
        rm -f "$file"
    done
    echo "Error: could not download $file" >&2
    return 1
}

github=https://github.com
fetch "openblas-${OPENBLAS_VERSION}.tar.gz" "$OPENBLAS_SRC_SHA256" \
    "$github/OpenMathLib/OpenBLAS/archive/refs/tags/v${OPENBLAS_VERSION}.tar.gz"
fetch "suitesparse-${SUITESPARSE_VERSION}.tar.gz" "$SUITESPARSE_SHA256" \
    "$github/DrTimothyAldenDavis/SuiteSparse/archive/refs/tags/v${SUITESPARSE_VERSION}.tar.gz"
fetch "osqp-${OSQP_VERSION}.tar.gz" "$OSQP_SHA256" \
    "$github/osqp/osqp/archive/refs/tags/v${OSQP_VERSION}.tar.gz"
fetch "qdldl-${QDLDL_VERSION}.tar.gz" "$QDLDL_SHA256" \
    "$github/osqp/qdldl/archive/refs/tags/v${QDLDL_VERSION}.tar.gz"
fetch "glpk-${GLPK_VERSION}.tar.gz" "$GLPK_SHA256" \
    "https://ftp.gnu.org/gnu/glpk/glpk-${GLPK_VERSION}.tar.gz" \
    "https://ftpmirror.gnu.org/glpk/glpk-${GLPK_VERSION}.tar.gz"
fetch "fftw-${FFTW_VERSION}.tar.gz" "$FFTW_SHA256" \
    "https://www.fftw.org/fftw-${FFTW_VERSION}.tar.gz" \
    "https://fftw.org/pub/fftw/fftw-${FFTW_VERSION}.tar.gz"

if [ "$target" != windows ]; then
    fetch "gsl-${GSL_VERSION}.tar.gz" "$GSL_SHA256" \
        "https://ftp.gnu.org/gnu/gsl/gsl-${GSL_VERSION}.tar.gz" \
        "https://ftpmirror.gnu.org/gsl/gsl-${GSL_VERSION}.tar.gz"
fi
if [ "$target" != unix ]; then
    fetch "gsl-ampl-${GSL_COMMIT_HASH}.tar.gz" "$GSL_COMMIT_SHA256" \
        "$github/ampl/gsl/archive/${GSL_COMMIT_HASH}.tar.gz"
fi
