#!/bin/bash
# Choose the wheels to build for the commits in <base>..HEAD, or for a tag.
#
# Usage: select_wheels.sh tag | select_wheels.sh <base commit>
#
# Prints two key=value lines:
#   scope  full     every wheel: tags and changes to the packaging
#          minimal  the oldest and the newest Python on manylinux x86_64, Windows
#                   and macOS: any other change
#          none     no wheels: only documentation or unrelated CI files changed
#   build  the value of CIBW_BUILD
#
# The full list is also in pyproject.toml and, in two halves, in
# .github/workflows/build_wheels_windows.yml.
set -euo pipefail

scope=none
if [ "$1" = tag ]; then
  scope=full
else
  # Without rename detection, a moved file counts at its old and new paths
  files=$(git diff --name-only --no-renames "$1" HEAD)
  while IFS= read -r file; do
    case $file in
      .ci/* | .circleci/* | .github/workflows/build_wheels* | licenses/* | LICENSE | \
        MANIFEST.in | pyproject.toml | setup.py | setup.cfg | tools/check_wheel_licenses.py)
        scope=full
        break
        ;;
      "" | doc/* | examples/* | .github/* | README.md | INSTALL) ;;
      *) scope=minimal ;;
    esac
  done <<<"$files"
fi

echo "scope=$scope"
case $scope in
  full) echo "build=cp311-* cp312-* cp313-* cp314-* cp314t-* cp315-* cp315t-*" ;;
  minimal) echo "build=cp311-* cp315t-*" ;;
  none) echo "build=" ;;
esac
