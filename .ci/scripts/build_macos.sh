#!/bin/bash
set -e

# The compilers, make and perl are part of the runner images, and cmake only of the
# one of GitHub. ccache saves compiling SuiteSparse again for every Python version.
brew install ccache
command -v cmake > /dev/null || brew install cmake
bash .ci/library_builders/build_unix.sh
