"""Wait for the CircleCI build of a commit and download its macOS wheels.

Usage: fetch_circleci_wheels.py <commit> <branch|tag> <branch or tag name> <directory>

Environment:
  CIRCLECI_PROJECT_SLUG  default gh/kvxopt/kvxopt; circleci/<org id>/<project id>
                         if the project is connected through the CircleCI GitHub App
  CIRCLECI_TOKEN         optional, only if the project does not allow public access
  CIRCLECI_TIMEOUT       minutes to wait for the build, default 100
"""

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://circleci.com/api/v2"
WORKFLOW = "macos_wheels"
JOB = "macos_arm64"
POLL_SECONDS = 30
MAX_PAGES = 5
FAILED = {"failed", "error", "failing", "canceled", "unauthorized", "not_run"}

slug = os.environ.get("CIRCLECI_PROJECT_SLUG") or "gh/kvxopt/kvxopt"
token = os.environ.get("CIRCLECI_TOKEN")


def get(url):
    # The token goes only to the API, never to the host that serves the artifacts
    headers = {"Accept": "application/json"} if url.startswith(API) else {}
    if token and url.startswith(API):
        headers["Circle-Token"] = token
    request = urllib.request.Request(url, headers=headers)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code < 500 and error.code != 429:
                raise
            reason = error
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            reason = error
        time.sleep(5 * 2**attempt)
    raise SystemExit(f"Error: could not read {url}: {reason}")


def items(path, pages=MAX_PAGES, **query):
    for _ in range(pages):
        url = f"{API}/{path}"
        if query:
            url += "?" + urllib.parse.urlencode(query)
        page = json.loads(get(url))
        yield from page["items"]
        if not page.get("next_page_token"):
            return
        query["page-token"] = page["next_page_token"]


def is_build_of(pipeline, commit, ref_type, ref):
    # vcs describes OAuth pipelines and trigger_parameters.git GitHub App ones
    vcs = pipeline.get("vcs") or {}
    git = (pipeline.get("trigger_parameters") or {}).get("git") or {}
    full_ref = f"refs/{'heads' if ref_type == 'branch' else 'tags'}/{ref}"
    return commit in (vcs.get("revision"), git.get("checkout_sha")) and (
        vcs.get(ref_type) == ref or git.get("ref") == full_ref
    )


def find_workflow(commit, ref_type, ref):
    query = {"branch": ref} if ref_type == "branch" else {}
    for pipeline in items(f"project/{slug}/pipeline", **query):
        if is_build_of(pipeline, commit, ref_type, ref):
            runs = [
                run
                for run in items(f"pipeline/{pipeline['id']}/workflow")
                if run["name"] == WORKFLOW
            ]
            if runs:
                # A rerun is another workflow of the same pipeline
                return max(runs, key=lambda run: run["created_at"])
    return None


def wait_for_workflow(commit, ref_type, ref):
    deadline = time.monotonic() + 60 * float(os.environ.get("CIRCLECI_TIMEOUT") or 100)
    previous = None
    while True:
        workflow = find_workflow(commit, ref_type, ref)
        status = workflow["status"] if workflow else "not started"
        if status != previous:
            print(f"CircleCI build of {ref} ({commit}): {status}", flush=True)
            previous = status
        if status == "success":
            return workflow
        if status in FAILED:
            raise SystemExit(
                f"Error: the CircleCI build is {status}. Rerun it in CircleCI, then "
                f"rerun this job: https://app.circleci.com/pipelines/{slug}"
            )
        if time.monotonic() > deadline:
            raise SystemExit(f"Error: timed out, the CircleCI build is {status}")
        time.sleep(POLL_SECONDS)


def main():
    commit, ref_type, ref, directory = sys.argv[1:]
    if ref_type not in ("branch", "tag"):
        raise SystemExit(__doc__)
    try:
        workflow = wait_for_workflow(commit, ref_type, ref)
        job = next(j for j in items(f"workflow/{workflow['id']}/job") if j["name"] == JOB)
        artifacts = list(items(f"project/{slug}/{job['job_number']}/artifacts"))
        wheels = [a["url"] for a in artifacts if a["path"].endswith(".whl")]
        if not wheels:
            raise SystemExit("Error: the CircleCI job has no wheels")
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        for url in wheels:
            name = urllib.parse.unquote(url.rsplit("/", 1)[1])
            if not (name.startswith("kvxopt-") and "-macosx_" in name):
                raise SystemExit(f"Error: unexpected artifact {name}")
            (destination / name).write_bytes(get(url))
            print(f"Downloaded {name}")
    except urllib.error.HTTPError as error:
        raise SystemExit(
            f"Error: CircleCI answered {error.code} for {error.url}. Check that {slug} "
            "is set up in CircleCI and public, or set CIRCLECI_TOKEN."
        )


if __name__ == "__main__":
    main()
