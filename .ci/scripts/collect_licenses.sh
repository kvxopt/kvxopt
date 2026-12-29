#!/bin/bash
# Copy the license texts of the bundled libraries into licenses/third_party, from
# where the license-files setting in pyproject.toml puts them in the wheel.
# Usage: collect_licenses.sh <directory with source archives> <unix|windows>
set -euo pipefail

cd "$(dirname "$0")/../.."
source .ci/config/versions.env

sources=$1
target=$2
out=licenses/third_party
rm -rf "$out"

# collect <component> <archive> <extended regex, relative to the archive root>...
# Every expression has to match, so that a moved license file fails the build.
collect() {
    local component=$1 archive="$sources/$2" root members pattern matches path
    shift 2
    # Redirected, because tar on Windows reads the C: in a file name as a host.
    members=$(tar -tzf - < "$archive")
    root=${members%%/*}
    mkdir -p "$out/$component"
    for pattern in "$@"; do
        matches=$(grep -E "^[^/]+/($pattern)\$" <<< "$members") || {
            echo "Error: $archive has no license file matching $pattern" >&2
            return 1
        }
        while IFS= read -r path; do
            local name=${path#"$root"/}
            tar -xzOf - "$path" < "$archive" > "$out/$component/${name//\//_}"
        done <<< "$matches"
    done
}

collect openblas "openblas-${OPENBLAS_VERSION}.tar.gz" \
    'LICENSE' 'GotoBLAS_00License\.txt' 'lapack-netlib/LICENSE' 'relapack/LICENSE'
collect suitesparse "suitesparse-${SUITESPARSE_VERSION}.tar.gz" \
    'LICENSE\.txt' '(AMD|BTF|CHOLMOD|COLAMD|KLU|UMFPACK)/Doc/License\.txt' \
    'KLU/Doc/lesser\.txt' 'CHOLMOD/Supernodal/gpl\.txt'
collect osqp "osqp-${OSQP_VERSION}.tar.gz" \
    'LICENSE' 'NOTICE' 'algebra/_common/lin_sys/qdldl/amd/LICENSE'
collect qdldl "qdldl-${QDLDL_VERSION}.tar.gz" 'LICENSE'
collect glpk "glpk-${GLPK_VERSION}.tar.gz" \
    'COPYING' 'README' 'src/(amd|colamd)/(COPYING|README)' \
    'src/minisat/LICENSE' 'src/zlib/README'
collect fftw "fftw-${FFTW_VERSION}.tar.gz" 'COPYING' 'COPYRIGHT'
if [ "$target" = windows ]; then
    collect gsl "gsl-ampl-${GSL_COMMIT_HASH}.tar.gz" 'COPYING' 'AUTHORS'
else
    collect gsl "gsl-${GSL_VERSION}.tar.gz" 'COPYING' 'AUTHORS'
fi

find "$out" -type f | sort
