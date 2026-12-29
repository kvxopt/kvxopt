#!/bin/bash
# Build the bundled libraries from source on Linux and macOS.
# SuiteSparse is only unpacked: setup.py compiles it into the extension modules.
set -euo pipefail

prefix=${KVXOPT_DEPS_PREFIX:-/tmp/kvxopt-deps}
sources="$prefix/sources"
src="$prefix/src"
jobs=$(getconf _NPROCESSORS_ONLN)

bash .ci/scripts/download_sources.sh "$sources" unix
bash .ci/scripts/collect_licenses.sh "$sources" unix

source .ci/config/versions.env

# setuptools only accepts source paths relative to setup.py.
rm -rf suitesparse
mkdir suitesparse
tar -xzf "$sources/suitesparse-$SUITESPARSE_VERSION.tar.gz" -C suitesparse --strip-components=1

# CI keeps the compiled libraries in this archive between runs.
archive=${KVXOPT_DEPS_ARCHIVE:-}
if [ -n "$archive" ] && [ -f "$archive" ]; then
    echo "Using the compiled libraries in $archive"
    tar -xzf "$archive" -C "$prefix"
    ls -l "$prefix/lib"
    exit 0
fi

# ccache is only for the extension modules: these libraries are built once.
export CCACHE_DISABLE=1

unpack() {
    rm -rf "${src:?}/$1"
    mkdir -p "$src/$1"
    tar -xzf "$sources/$1-$2.tar.gz" -C "$src/$1" --strip-components=1
}

autotools() {
    local name=$1
    shift
    (
        cd "$src/$name"
        ./configure --prefix="$prefix" --libdir="$prefix/lib" \
            --enable-shared --disable-static "$@"
        make -s -j"$jobs"
        make -s install
    )
}

unpack openblas "$OPENBLAS_VERSION"
unpack osqp "$OSQP_VERSION"
unpack qdldl "$QDLDL_VERSION"
unpack glpk "$GLPK_VERSION"
unpack gsl "$GSL_VERSION"
unpack fftw "$FFTW_VERSION"

# NOFORTRAN selects the C translation of LAPACK, so the wheels do not need
# libgfortran and libquadmath. DYNAMIC_LIST leaves out kernels for old processors,
# which then use the generic one of TARGET.
openblas=(NOFORTRAN=1 USE_OPENMP=0 USE_THREAD=1 NUM_THREADS=64 NO_LAPACKE=1)
fftw_simd=()
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64)
        openblas+=(TARGET=VORTEX)
        fftw_simd=(--enable-neon)
        ;;
    Linux-aarch64)
        openblas+=(DYNAMIC_ARCH=1 TARGET=ARMV8
            DYNAMIC_LIST="NEOVERSEN1 NEOVERSEV1 NEOVERSEN2 ARMV8SVE")
        fftw_simd=(--enable-neon)
        ;;
    Linux-x86_64)
        openblas+=(DYNAMIC_ARCH=1 TARGET=PRESCOTT
            DYNAMIC_LIST="NEHALEM SANDYBRIDGE HASWELL ZEN SKYLAKEX COOPERLAKE SAPPHIRERAPIDS")
        fftw_simd=(--enable-sse2 --enable-avx --enable-avx2)
        ;;
    *)
        echo "Error: unsupported platform $(uname -s)-$(uname -m)" >&2
        exit 1
        ;;
esac
(
    cd "$src/openblas"
    # shared has to be the only goal: libs and netlib write to the same archive, and
    # OpenBLAS only builds them one after the other as prerequisites of shared.
    make -s MAKE_NB_JOBS="$jobs" "${openblas[@]}" shared
    make -s "${openblas[@]}" PREFIX="$prefix" install
    # Only the shared library may be linked: all modules must share one BLAS.
    rm -f "$prefix"/lib/libopenblas*.a
)

autotools glpk
autotools gsl
autotools fftw --disable-fortran --disable-doc "${fftw_simd[@]}"

cmake -S "$src/osqp" -B "$src/osqp/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_INSTALL_NAME_DIR="$prefix/lib" \
    -DOSQP_BUILD_STATIC_LIB=OFF \
    -DFETCHCONTENT_SOURCE_DIR_QDLDL="$src/qdldl"
cmake --build "$src/osqp/build" --target install -j "$jobs"

ls -l "$prefix/lib"

if [ -n "$archive" ]; then
    mkdir -p "$(dirname "$archive")"
    tar -czf "$archive" -C "$prefix" lib include
fi
