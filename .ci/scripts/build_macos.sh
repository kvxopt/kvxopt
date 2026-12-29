#!/bin/bash
set -e

# The compilers, make, perl and cmake are part of the runner image.
bash .ci/library_builders/build_unix.sh
