#!/bin/bash
set -e

# The compilers, make, perl and cmake are part of the runner image. ccache saves
# compiling SuiteSparse again for every Python version.
brew install ccache
bash .ci/library_builders/build_unix.sh
