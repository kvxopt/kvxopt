#!/bin/bash
set -e

# Build tools only: the libraries themselves are built from source.
if command -v dnf &> /dev/null; then
    dnf install -y cmake make gcc-c++ perl curl tar gzip
elif command -v yum &> /dev/null; then
    yum install -y cmake make gcc-c++ perl curl tar gzip
elif command -v apt-get &> /dev/null; then
    apt-get update
    apt-get install -y cmake build-essential perl curl
elif command -v apk &> /dev/null; then
    apk add cmake build-base perl curl linux-headers
else
    echo "Error: No supported package manager found (dnf, yum, apt-get, or apk)"
    exit 1
fi

bash .ci/library_builders/build_unix.sh
