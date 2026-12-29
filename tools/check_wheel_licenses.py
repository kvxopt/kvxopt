"""Check that the installed KVXOPT wheel carries the third-party license texts."""

import importlib.metadata
import sys

COMPONENTS = {"fftw", "glpk", "gsl", "openblas", "osqp", "qdldl", "suitesparse"}


def main() -> int:
    files = importlib.metadata.files("kvxopt") or []
    texts = [f.parts for f in files if ".dist-info" in f.parts[0]]
    found = {
        parts[parts.index("third_party") + 1]
        for parts in texts
        if "third_party" in parts
    }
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
