"""Check the third-party libraries and license texts of the installed KVXOPT wheel."""

import importlib.metadata
import re
import sys

COMPONENTS = {"fftw", "glpk", "gsl", "openblas", "osqp", "qdldl", "suitesparse"}

# Shared libraries that licenses/THIRD_PARTY.md accounts for.
LIBRARIES = re.compile(r"(lib)?(fftw3|glpk|gsl|gslcblas|openblasp?|osqp)[-_.]")


def main() -> int:
    files = importlib.metadata.files("kvxopt") or []
    texts = [f.parts for f in files if ".dist-info" in f.parts[0]]
    found = {
        parts[parts.index("third_party") + 1]
        for parts in texts
        if "third_party" in parts
    }
    libraries = sorted(
        f.name
        for f in files
        if f.parent.name in {"kvxopt.libs", ".libs", ".dylibs"}
        and re.search(r"\.(so|dylib|dll)\b", f.name)
    )
    print("Bundled libraries:", ", ".join(libraries))
    unknown = [name for name in libraries if not LIBRARIES.match(name)]
    if unknown:
        print("Libraries without a license in the wheel:", ", ".join(unknown))
        return 1

    missing = sorted(COMPONENTS - found)
    if not any(parts[-1] == "THIRD_PARTY.md" for parts in texts):
        missing.append("THIRD_PARTY.md")
    if missing:
        print("Missing from the wheel licenses:", ", ".join(missing))
        return 1
    print("Third-party licenses found:", ", ".join(sorted(found)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
