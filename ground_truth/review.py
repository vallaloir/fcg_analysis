"""Local web app to review the FOSTER ground-truth labels (breaths, S1/S2).

    GET  /                          the review page (review.html, read on each request)
    GET  /api/subjects              [{sub, respiration, heart, edited}]
    GET  /api/subject/<n>/resp      {erb, erb_raw, pzt}: {t0, fs, y} at 100 Hz
    GET  /api/subject/<n>/heart     {pcg, ecg, env}: {t0, fs, y} at 500, 500 and 50 Hz
    GET  /api/subject/<n>/labels    {events, source, status}
    POST /api/subject/<n>/labels    {events: [{time_s, event}]} -> full snapshot, validated
    POST /api/subject/<n>/status    {step, status} -> marks a review step done / pending

Reviewed labels go to ground_truth/labels_reviewed/; the auto labels are never touched.
Binds to localhost only. Run: ``uv run python -m ground_truth.review``.
"""

import argparse
import json
import math
import os
import re
import sys
import threading
import time
import traceback
import webbrowser
from datetime import datetime
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from ground_truth import respiration, springer
from src.preprocessing import _filter_50hz_harmonics

HERE = Path(__file__).parent
PAGE = HERE / "review.html"
CSV_DIR = HERE.parent / "FOSTER" / "FOSTER_dataset_CSV"
CACHE_DIR = HERE.parent / "FOSTER" / "review_cache"  # gitignored via FOSTER/
AUTO_DIR = HERE / "labels"
REVIEWED_DIR = HERE / "labels_reviewed"
STATUS_FILE = REVIEWED_DIR / "status.json"

SUBJECTS = range(1, 41)
EVENTS = ("S1", "S2", "inspiration", "expiration")
STEPS = ("respiration", "heart")
STATES = ("pending", "done")
MAX_EVENTS = 20_000
MAX_BODY_BYTES = 4_000_000
SPAN_SLACK_S = 1.0  # events may lie this far outside the recording
HEART_FS = 500
CACHE_VERSION = 4  # bump when the display processing changes: caches rebuild
DISPLAY_FS = {  # Hz of each cached display array
    "erb": int(respiration.RESP_FS),
    "erb_raw": int(respiration.RESP_FS),
    "pzt": int(respiration.RESP_FS),
    "pcg": HEART_FS,
    "ecg": HEART_FS,
    "env": int(springer.FEATURE_FS),
}

ROUTE = re.compile(r"^/api/subject/(\d+)/(resp|heart|labels|status)$")
_LOAD_LOCK = (
    threading.Lock()
)  # one build at a time; the other request waits and hits the cache
_WRITE_LOCK = threading.RLock()  # labels and status.json are written read-modify-write


# ---- display data -----------------------------------------------------------------------


def _band(x: np.ndarray, fs: float, lo: float, hi: float, order: int) -> np.ndarray:
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def _build(csv: Path) -> dict[str, np.ndarray]:
    """Display arrays of one recording (see DISPLAY_FS) plus ``meta`` = [t0, t_end, fs]."""
    df = pd.read_csv(csv, usecols=["Time", "ECG", "PZT", "PCG", "ERB"])
    time_s = df["Time"].to_numpy(float)
    t0, fs = time_s[0], round(1 / (time_s[1] - time_s[0]))

    erb = df["ERB"].to_numpy(float)  # labels sit on the extrema of this exact curve
    resp_fs = respiration.RESP_FS
    pzt = springer._resample(df["PZT"].to_numpy(float), fs, resp_fs)  # drift: highpass
    erb -= erb.mean()
    proc = respiration._process_signal(erb, fs)
    m, s = (
        np.nanmean(proc),
        np.nanstd(proc),
    )  # the z-score of "erb", reused for "erb_raw"
    raw = springer._resample(erb, fs, resp_fs)  # unfiltered, in the same units as "erb"
    out = {
        "erb": springer._normalise(proc),
        "erb_raw": (raw - m) / (s if s > 1e-12 else 1.0),
        "pzt": springer._normalise(_band(pzt, resp_fs, 0.05, 1.0, 2)),
    }

    pcg = df["PCG"].to_numpy(float)
    pcg = _filter_50hz_harmonics(pcg - pcg.mean(), fs)
    shown = _band(springer._resample(pcg, fs, HEART_FS), HEART_FS, 20, 200, 4)
    out["pcg"] = shown / (np.percentile(np.abs(shown), 99) or 1.0)
    ecg = springer._resample(df["ECG"].to_numpy(float), fs, HEART_FS)
    out["ecg"] = springer._normalise(_band(ecg, HEART_FS, 0.5, 40, 2))

    # the envelope springer.segment decodes on, over the whole recording
    x = springer._bandpass(
        springer._resample(pcg, fs, springer.TARGET_FS), springer.TARGET_FS
    )
    x = springer._schmidt_spike_removal(x - x.mean(), springer.TARGET_FS)
    out["env"] = springer._springer_envelope(x)

    out = {k: v.astype(np.float32) for k, v in out.items()}
    out["meta"] = np.array([t0, time_s[-1], fs], dtype=float)
    return out


@lru_cache(maxsize=4)
def _load(sub: int) -> dict[str, np.ndarray]:
    csv, npz = CSV_DIR / f"sub{sub:03d}.csv", CACHE_DIR / f"sub{sub:03d}.npz"
    if npz.exists() and npz.stat().st_mtime >= csv.stat().st_mtime:
        with np.load(npz) as z:
            if {*DISPLAY_FS, "meta", "version"} <= set(z.files) and (
                z["version"] == CACHE_VERSION  # else an old cache: rebuild
            ):
                return {k: z[k] for k in z.files if k != "version"}
    print(
        f"sub{sub:03d}: first open, building display cache...",
        file=sys.stderr,
        flush=True,
    )
    start = time.perf_counter()
    data = _build(csv)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = npz.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **data, version=CACHE_VERSION)
    os.replace(tmp, npz)
    print(
        f"sub{sub:03d}: cached in {time.perf_counter() - start:.1f} s",
        file=sys.stderr,
        flush=True,
    )
    return data


def load(sub: int) -> dict[str, np.ndarray]:
    """Display arrays of subject ``sub``: memory, then npz cache, then built from the CSV."""
    with _LOAD_LOCK:
        return _load(sub)


def series_payload(sub: int, keys: tuple[str, ...]) -> dict[str, dict]:
    data = load(sub)
    return {
        k: {
            "t0": float(data["meta"][0]),
            "fs": DISPLAY_FS[k],
            "y": np.round(data[k].astype(float), 3).tolist(),
        }
        for k in keys
    }


# ---- labels and status ------------------------------------------------------------------


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _reviewed(sub: int) -> Path:
    return REVIEWED_DIR / f"sub{sub:03d}.csv"


def read_labels(sub: int) -> tuple[list[dict], str]:
    """(events, source): the reviewed labels if any, else the auto labels."""
    reviewed = _reviewed(sub).exists()
    path = _reviewed(sub) if reviewed else AUTO_DIR / f"sub{sub:03d}.csv"
    events = pd.read_csv(path).to_dict("records")
    return events, "reviewed" if reviewed else "auto"


def write_labels(sub: int, events: list[dict]) -> None:
    """Write a full snapshot in the auto-label format (``time_s,event``, 4 decimals)."""
    rows = "".join(f"{e['time_s']:.4f},{e['event']}\n" for e in events)
    with _WRITE_LOCK:
        _atomic_write(_reviewed(sub), "time_s,event\n" + rows)


def read_status() -> dict[str, dict]:
    try:
        return json.loads(STATUS_FILE.read_text())
    except FileNotFoundError:
        return {}


def sub_status(sub: int, status: dict | None = None) -> dict:
    default = {"respiration": "pending", "heart": "pending"}
    return {**default, **(status or read_status()).get(f"sub{sub:03d}", {})}


def set_status(sub: int, step: str, state: str) -> dict:
    with _WRITE_LOCK:
        if state == "done" and not _reviewed(sub).exists():
            write_labels(
                sub, read_labels(sub)[0]
            )  # reviewed/ holds the full set once touched
        status = read_status()
        entry = sub_status(sub, status)
        entry[step] = state
        entry["updated"] = datetime.now().astimezone().isoformat(timespec="seconds")
        status[f"sub{sub:03d}"] = entry
        _atomic_write(STATUS_FILE, json.dumps(status, indent=2) + "\n")
        return entry


def subjects() -> list[dict]:
    status = read_status()
    return [
        {
            "sub": n,
            **{s: sub_status(n, status)[s] for s in STEPS},
            "edited": _reviewed(n).exists(),
        }
        for n in SUBJECTS
    ]


def validate_events(sub: int, body: object) -> list[dict]:
    """Sorted, cleaned events from a POST body; ValueError (-> 400) on anything off."""
    events = body.get("events") if isinstance(body, dict) else None
    if not isinstance(events, list):
        raise TypeError("body must be an object with an 'events' list")
    if len(events) > MAX_EVENTS:
        raise ValueError(f"too many events ({len(events)} > {MAX_EVENTS})")
    t0, t_end = load(sub)["meta"][:2]
    lo, hi = t0 - SPAN_SLACK_S, t_end + SPAN_SLACK_S
    out = []
    for i, e in enumerate(events):
        name = e.get("event") if isinstance(e, dict) else None
        t = e.get("time_s") if isinstance(e, dict) else None
        if name not in EVENTS:
            raise ValueError(f"event {i}: 'event' must be one of {', '.join(EVENTS)}")
        try:  # bool is an int; a huge int overflows float; NaN fails the range check
            t = (
                float(t)
                if isinstance(t, int | float) and not isinstance(t, bool)
                else math.nan
            )
        except OverflowError:
            t = math.nan
        if not lo <= t <= hi:
            raise ValueError(
                f"event {i}: 'time_s' must be a finite number in [{lo:.2f}, {hi:.2f}]"
            )
        out.append({"time_s": round(t, 4), "event": name})
    return sorted(out, key=lambda e: e["time_s"])


def validate_status(body: object) -> tuple[str, str]:
    step = body.get("step") if isinstance(body, dict) else None
    state = body.get("status") if isinstance(body, dict) else None
    if step not in STEPS or state not in STATES:
        raise ValueError(f"need step in {STEPS} and status in {STATES}")
    return step, state


# ---- http -------------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    def do_GET(self):
        self._guard(self._get)

    def do_POST(self):
        self._guard(self._post)

    def _get(self):
        path = urlparse(self.path).path
        if path == "/":
            return self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/subjects":
            return self._json(subjects())
        m = ROUTE.match(path)
        if not m or int(m[1]) not in SUBJECTS:
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        sub, what = int(m[1]), m[2]
        if what == "resp":
            return self._json(series_payload(sub, ("erb", "erb_raw", "pzt")))
        if what == "heart":
            return self._json(series_payload(sub, ("pcg", "ecg", "env")))
        if what == "labels":
            events, source = read_labels(sub)
            return self._json(
                {"events": events, "source": source, "status": sub_status(sub)}
            )
        self._error(HTTPStatus.NOT_FOUND, "not found")

    def _post(self):
        m = ROUTE.match(urlparse(self.path).path)
        if not m or int(m[1]) not in SUBJECTS or m[2] not in ("labels", "status"):
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        sub, what = int(m[1]), m[2]
        try:
            body = self._body()
            if what == "labels":
                events = validate_events(sub, body)
            else:
                step, state = validate_status(body)
        except (ValueError, TypeError) as e:  # bad JSON or bad content
            return self._error(HTTPStatus.BAD_REQUEST, str(e))
        if what == "labels":
            write_labels(sub, events)
            return self._json({"ok": True, "n": len(events)})
        self._json(set_status(sub, step, state))

    def _guard(self, handle):
        try:
            handle()
        except Exception as e:  # noqa: BLE001 - whatever fails becomes a JSON error
            self._fail(e)

    def _body(self) -> object:
        # application/json forces a CORS preflight, so other web pages can't POST here
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Content-Type must be application/json")
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= MAX_BODY_BYTES:
            raise ValueError(f"body must be 1..{MAX_BODY_BYTES} bytes")
        return json.loads(self.rfile.read(n))

    def _json(self, value):
        self._send(
            json.dumps(value, separators=(",", ":")).encode(), "application/json"
        )

    def _send(self, body: bytes, content_type: str, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: HTTPStatus, message: str):
        self._send(json.dumps({"error": message}).encode(), "application/json", status)

    def _fail(self, e: Exception):
        if isinstance(e, KeyError | FileNotFoundError):
            return self._error(HTTPStatus.NOT_FOUND, str(e))
        traceback.print_exc()
        self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(e).__name__}: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"label review at {url} (Ctrl-C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
