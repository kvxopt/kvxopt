#!/bin/bash
set -e

# Build tools only: the libraries themselves are built from source. ccache saves
# compiling SuiteSparse again for every Python version.
if command -v dnf &> /dev/null; then
    dnf install -y epel-release
    dnf install -y ccache cmake make gcc-c++ perl curl tar gzip
elif command -v yum &> /dev/null; then
    yum install -y epel-release
    yum install -y ccache cmake make gcc-c++ perl curl tar gzip
elif command -v apt-get &> /dev/null; then
    apt-get update
    apt-get install -y ccache cmake build-essential perl curl
elif command -v apk &> /dev/null; then
    apk add ccache cmake build-base perl curl linux-headers
else
    echo "Error: No supported package manager found (dnf, yum, apt-get, or apk)"
    exit 1
fi

bash .ci/library_builders/build_unix.sh
