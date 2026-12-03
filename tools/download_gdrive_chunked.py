#!/usr/bin/env python
"""Resume a large Google Drive file with explicit, bounded byte ranges.

Why this exists
---------------
``gdown --continue`` and ``curl -C -`` both fail on the Drive
``drive.usercontent.google.com`` endpoint for large files: an *open-ended*
``Range: bytes=N-`` request is answered with a 200 + HTML "confirm download"
page, so the client either restarts from zero or (worse) renames the partial
file to the final name without appending anything. A *bounded* range
``bytes=N-M`` is answered with a normal 206, so this script walks the file in
fixed-size windows and appends each one.

It is restartable: the output file itself is the resume state. A file that is
shorter than ``Content-Range`` is a prefix and is continued; a file that is
longer is truncated back to the advertised size. The HTTP layer is stdlib only
(``urllib`` honours ``http_proxy`` / ``https_proxy``), and the optional md5 is
checked at the end.

Usage::

    python tools/download_gdrive_chunked.py --id 1jio4... --out x.tar
    python tools/download_gdrive_chunked.py --url 'https://...&confirm=t' \
        --out x.tar --chunk-mb 256 --expect-md5 8ade7d...
"""

import argparse
import hashlib
import os
import re
import sys
import time
import urllib.error
import urllib.request

UA = "Mozilla/5.0 (X11; Linux x86_64) download_gdrive_chunked/1.0"
CONTENT_RANGE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)")


def _request(url, start, end, timeout):
    req = urllib.request.Request(url, headers={
        "Range": "bytes={}-{}".format(start, end),
        "User-Agent": UA,
        "Accept-Encoding": "identity",
    })
    return urllib.request.urlopen(req, timeout=timeout)


def probe(url, timeout=60, retries=8):
    """Return (total_size, first_byte) using a one-byte bounded range."""
    last = None
    for attempt in range(retries):
        try:
            with _request(url, 0, 0, timeout) as res:
                if res.status != 206:
                    raise RuntimeError(
                        "range probe got HTTP {} (expected 206)".format(res.status))
                cr = res.headers.get("Content-Range", "")
                m = CONTENT_RANGE.match(cr)
                if not m or m.group(3) == "*":
                    raise RuntimeError(
                        "unparseable Content-Range: {!r}".format(cr))
                first = res.read(1)
                return int(m.group(3)), first
        except (urllib.error.URLError, urllib.error.HTTPError, OSError,
                RuntimeError) as exc:
            last = exc
            wait = min(60, 2 ** attempt)
            print("  probe failed ({}); retry in {}s".format(exc, wait),
                  file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError("could not probe {}: {}".format(url, last))


def md5_file(path, block=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, out, chunk, retries, timeout):
    total, first_byte = probe(url, timeout=timeout)

    if os.path.isfile(out):
        have = os.path.getsize(out)
        if have > total:
            print("== {} is {} B > {} B advertised; truncating".format(
                out, have, total))
            with open(out, "r+b") as f:
                f.truncate(total)
            have = total
    else:
        have = 0

    print("== {}: {} / {:.1f} GiB already present ({:.1f}%)".format(
        os.path.basename(out), have, total / 2 ** 30, 100.0 * have / total))

    if have == 0:
        with open(out, "wb") as f:
            f.write(first_byte)  # the probe itself is byte 0
        have = len(first_byte)

    started = time.time()
    session_bytes = 0
    attempt = 0
    while have < total:
        end = min(have + chunk, total) - 1
        try:
            with _request(url, have, end, timeout) as res:
                if res.status != 206:
                    raise RuntimeError(
                        "chunk got HTTP {} (expected 206)".format(res.status))
                cr = res.headers.get("Content-Range", "")
                m = CONTENT_RANGE.match(cr)
                if not m or int(m.group(1)) != have:
                    raise RuntimeError(
                        "chunk starts at {!r}, expected {}".format(cr, have))
                ctype = res.headers.get("Content-Type", "")
                if "text/html" in ctype:
                    raise RuntimeError(
                        "Drive returned an HTML confirm page; will retry")
                expect = end - have + 1
                written = 0
                with open(out, "ab") as f:
                    while written < expect:
                        buf = res.read(min(1 << 20, expect - written))
                        if not buf:
                            break
                        f.write(buf)
                        written += len(buf)
                        session_bytes += len(buf)
                        if written == expect:
                            have += written
                        if attempt == 0 and session_bytes % (64 << 20) < (1 << 20):
                            elapsed = max(1e-6, time.time() - started)
                            rate = session_bytes / elapsed
                            remain = (total - have) / max(rate, 1.0)
                            print("  {:.1f}%  {:.2f}/{:.2f} GiB  "
                                  "{:.2f} MB/s  ETA {:.0f}m".format(
                                      100.0 * have / total, have / 2 ** 30,
                                      total / 2 ** 30, rate / 1e6,
                                      remain / 60), flush=True)
                if written != expect:
                    raise RuntimeError(
                        "short chunk: got {} of {} bytes".format(written, expect))
            attempt = 0
        except (urllib.error.URLError, urllib.error.HTTPError, OSError,
                RuntimeError) as exc:
            # A failed chunk may have appended a partial window; cut it back to
            # the last offset known to be contiguous, or the next attempt would
            # duplicate those bytes.
            with open(out, "r+b") as f:
                f.truncate(have)
            attempt += 1
            if attempt > retries:
                raise RuntimeError("giving up after {} retries: {}".format(
                    retries, exc))
            wait = min(60, 2 ** attempt)
            print("  chunk {}-{} failed ({}); reconnecting at {} B in {}s".format(
                have, end, exc, have, wait), file=sys.stderr)
            time.sleep(wait)

    elapsed = max(1e-6, time.time() - started)
    print("== done: {} ({:.1f} GiB in {:.0f}m, avg {:.2f} MB/s)".format(
        out, total / 2 ** 30, elapsed / 60, total / elapsed / 1e6))
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--id", help="Drive file id")
    src.add_argument("--url", help="direct drive.usercontent URL (confirm=t)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk-mb", type=int, default=256,
                    help="range window in MiB (default 256)")
    ap.add_argument("--retries", type=int, default=30)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--expect-md5", default=None)
    args = ap.parse_args()

    url = args.url or (
        "https://drive.usercontent.google.com/download"
        "?id={}&export=download&confirm=t".format(args.id))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    fetch(url, args.out, args.chunk_mb << 20, args.retries, args.timeout)

    if args.expect_md5:
        print("== md5 {} ==".format(os.path.basename(args.out)))
        got = md5_file(args.out)
        print("{}  {}".format(got, args.out))
        if got != args.expect_md5:
            print("md5 mismatch (expected {})".format(args.expect_md5),
                  file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
