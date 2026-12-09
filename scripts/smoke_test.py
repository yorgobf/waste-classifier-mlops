"""Smoke-test a running instance of the API: CI container, staging, or production.

    python scripts/smoke_test.py http://localhost:8000 --expect-version local
    python scripts/smoke_test.py https://<prod-url> --expect-sha <commit> --expect-version 3 \
        --expect-model waste-classifier --timeout 900

1. waits until GET /ready returns 200 (the model is loaded), up to --timeout seconds.
   Right after a deploy is triggered the OLD instance keeps answering (and is ready), so:
   with --expect-sha it also waits until GET /health reports that commit (a code deploy), and
   with --expect-version until /ready reports that model version (a model change, same image),
   and with --expect-model until /model-info reports that registered model name (version 1 of
   the old name would otherwise pass for version 1 of the new one).
2. checks GET /model-info (and that the version is --expect-version, if given)
3. POSTs a generated image to /predict and checks the response fields
4. POSTs a text file to /predict and checks it is rejected with a 4xx

Standard library only, so it runs on any CI runner without installing anything.
Exits 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
import urllib.error
import urllib.request
import uuid
import zlib

CLASSES = {
    "Cardboard",
    "Food Organics",
    "Glass",
    "Metal",
    "Miscellaneous Trash",
    "Paper",
    "Plastic",
    "Textile Trash",
    "Vegetation",
}
BINS = {"recycling", "compost", "landfill"}


def make_png(width: int = 64, height: int = 48) -> bytes:
    """A small RGB gradient PNG, encoded with zlib only (no Pillow needed)."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    rows = b"".join(
        b"\x00" + bytes(v for x in range(width) for v in (x * 4 % 256, y * 5 % 256, 128))
        for y in range(height)
    )
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def request(method: str, url: str, body: bytes | None = None, headers=None, timeout=30):
    """Return (status, parsed JSON or None). HTTP errors are returned, not raised."""
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, None


def post_file(url: str, filename: str, data: bytes, content_type: str):
    boundary = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    return request("POST", url, body, headers)


def wait_ready(
    base: str,
    timeout: float,
    expected_sha: str | None = None,
    expected_version: str | None = None,
    expected_model: str | None = None,
) -> dict:
    deadline = time.monotonic() + timeout
    last = "no response"
    while time.monotonic() < deadline:
        try:
            if expected_sha is not None:
                status, health = request("GET", f"{base}/health", timeout=10)
                sha = health.get("git_sha") if isinstance(health, dict) else None
                if status != 200 or sha != expected_sha:
                    last = f"/health {status}, serving commit {sha} (waiting for {expected_sha})"
                    time.sleep(5)
                    continue
            status, body = request("GET", f"{base}/ready", timeout=10)
            version = body.get("model_version") if isinstance(body, dict) else None
            if status == 200 and (expected_version is None or str(version) == expected_version):
                if expected_model is None:
                    return body
                # A version number alone is ambiguous when the model NAME changes (e.g. version 1
                # of the old name is still served): also check the name in /model-info.
                status, info = request("GET", f"{base}/model-info", timeout=10)
                name = info.get("name") if isinstance(info, dict) else None
                if status == 200 and name == expected_model:
                    return body
                last = f"/model-info {status}, serving model {name} (waiting for {expected_model})"
                time.sleep(3)
                continue
            last = f"/ready {status} {body}"
            if status == 200:
                last += f" (waiting for model version {expected_version})"
        except (urllib.error.URLError, OSError) as e:  # not listening yet / cold start
            last = str(e)
        time.sleep(3)
    raise SystemExit(f"FAIL not ready within {timeout:.0f}s (last: {last})")


def check(condition: bool, message: str, failures: list[str]) -> None:
    print(("ok    " if condition else "FAIL  ") + message)
    if not condition:
        failures.append(message)


def check_prediction(body, expected_version: str | None, failures: list[str]) -> None:
    ok = isinstance(body, dict)
    check(ok, "predict returns a JSON object", failures)
    if not ok:
        return
    fields = {"label", "confidence", "top3", "bin", "probabilities", "model_version"}
    check(fields <= set(body), f"predict has fields {sorted(fields)}", failures)
    check(body.get("label") in CLASSES, f"label is a known class ({body.get('label')})", failures)
    check(body.get("bin") in BINS, f"bin is valid ({body.get('bin')})", failures)
    probs = body.get("probabilities") or {}
    check(set(probs) == CLASSES, "probabilities cover the 9 classes", failures)
    check(
        math.isclose(sum(probs.values()), 1.0, abs_tol=1e-4), "probabilities sum to 1", failures
    )
    check(len(body.get("top3") or []) == 3, "top3 has 3 entries", failures)
    if expected_version is not None:
        check(
            str(body.get("model_version")) == expected_version,
            f"predict model_version is {expected_version} (got {body.get('model_version')})",
            failures,
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Smoke-test a running waste-classifier API.")
    p.add_argument("base_url", help="e.g. http://localhost:8000")
    p.add_argument("--expect-version", help="fail unless the served model has this version")
    p.add_argument("--expect-sha", help="wait until /health reports this git commit")
    p.add_argument("--expect-model", help="wait until /model-info reports this registered name")
    p.add_argument("--timeout", type=float, default=120, help="seconds to wait for /ready")
    args = p.parse_args(argv)
    base = args.base_url.rstrip("/")
    failures: list[str] = []

    print(f"smoke test {base}", flush=True)
    ready = wait_ready(
        base, args.timeout, args.expect_sha, args.expect_version, args.expect_model
    )
    if args.expect_sha:
        print(f"ok    /health serves commit {args.expect_sha}")
    if args.expect_model:
        print(f"ok    /model-info serves model {args.expect_model}")
    print(f"ok    /ready: {ready}")

    status, info = request("GET", f"{base}/model-info")
    check(status == 200 and isinstance(info, dict), f"/model-info returns 200 ({info})", failures)
    if args.expect_version is not None and isinstance(info, dict):
        check(
            str(info.get("version")) == args.expect_version,
            f"/model-info version is {args.expect_version} (got {info.get('version')})",
            failures,
        )

    status, body = post_file(f"{base}/predict", "smoke.png", make_png(), "image/png")
    check(status == 200, f"/predict with an image returns 200 (got {status})", failures)
    if status == 200:
        check_prediction(body, args.expect_version, failures)
        print(f"      predicted {body.get('label')} ({body.get('bin')})")

    status, _ = post_file(f"{base}/predict", "notes.txt", b"not an image", "text/plain")
    check(400 <= status < 500, f"/predict with a text file returns 4xx (got {status})", failures)

    if failures:
        print(f"\n{len(failures)} check(s) failed")
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
