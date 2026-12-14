"""
ONE-TIME step (slow, hours): download daily ERA5 weather from the Open-Meteo archive for the
25 weather points, 2012-01-20 to 2026-10-31, and save data/processed/weather.parquet.
Resumable and quota-aware. Already done; only run again if weather.parquet is lost:
    python -m data_pipeline.setup_once.download_weather
"""
import json
import shutil
import time
import traceback
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

from data_pipeline import config as C

URL = "https://archive-api.open-meteo.com/v1/archive"
START, END = date.fromisoformat(C.START), date.fromisoformat(C.END)
VARS = list(C.WEATHER_VARS)

# 5 x 5 weather points, 0.5 deg apart. Fire box is lon 71.8-73.8, lat 33.4-35.3
LATS = C.WEATHER_LATS
LONS = C.WEATHER_LONS

# Open-Meteo free limits: 600/min, 5000/hour, 10000/day. We stay well below.
MINUTE_CAP = 400
HOUR_CAP = 4000
DAY_CAP = 8000
DAY_STARTS_AT = timedelta(minutes=30)  # 00:30 UTC = 5:30 am Pakistan
PKT = timezone(timedelta(hours=5))
CHUNK_DAYS = 364  # 26 x 14 days = exactly 26 calls per request

LOG = C.WEATHER_RAW_DIR / "download_log.txt"
LEDGER = C.WEATHER_RAW_DIR / "quota_ledger.json"
PARTS = C.WEATHER_RAW_DIR / "parts"
POINTS = C.WEATHER_RAW_DIR / "points"
OUT = C.WEATHER_FILE

FILE_ERRORS = (OSError, ValueError, KeyError, pd.errors.ParserError, pd.errors.EmptyDataError)
ALL_DATES = pd.date_range(START, END, freq="D").strftime("%Y-%m-%d").tolist()


# Current (or given) time in Pakistan time.
def stamp(t=None):
    return datetime.fromtimestamp(time.time() if t is None else t, PKT)


# Print a timestamped line to the screen.
def say(msg=""):
    if msg:
        print(f"[{stamp():%H:%M:%S}] {msg}", flush=True)
    else:
        print(flush=True)


# Print a line and also append it to download_log.txt.
def log(msg):
    say(msg)
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"{stamp():%Y-%m-%d %H:%M:%S} PKT  {msg}\n")
    except OSError:
        print("  (could not write to log.txt)", flush=True)


# How many Open-Meteo 'calls' one request costs.
def call_weight(days, n_vars):
    # Open-Meteo: every 14 days or every 10 variables counts as one more call
    return max(1.0, days / 14) * max(1.0, n_vars / 10)


# Start of the Open-Meteo quota day (00:30 UTC) that contains time t.
def day_start(t):
    shifted = datetime.fromtimestamp(t, timezone.utc) - DAY_STARTS_AT
    d = shifted.date()
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() + DAY_STARTS_AT.total_seconds()


# Sleep until a time, printing a progress note every 15 minutes for long waits.
def sleep_until(target, why):
    total = target - time.time()
    if total <= 0:
        return
    if total > 300:
        say(f"{why}. Sleeping until {stamp(target):%H:%M} Pakistan time.")
    next_note = time.time() + 900
    while (left := target - time.time()) > 0:
        time.sleep(min(60, left))
        if total > 300 and time.time() >= next_note and target - time.time() > 60:
            mins = int((target - time.time()) // 60)
            say(f"still waiting... {mins // 60}h {mins % 60}m left (resumes {stamp(target):%H:%M})")
            next_note = time.time() + 900


# Keeps a ledger of calls made so we stay under Open-Meteo's minute/hour/day limits.
class Quota:
    # Load the saved ledger (if any) so quota use survives restarts.
    def __init__(self):
        self.calls, self.scale, self.last, self.sent = [], 1.0, 0.0, 0.0
        if LEDGER.exists():
            try:
                d = json.loads(LEDGER.read_text())
                self.calls = [[float(t), float(w)] for t, w in d["calls"]]
                self.scale = float(d.get("scale", 1.0))
            except (OSError, ValueError, KeyError, TypeError):
                log("WARNING: quota_ledger.json was unreadable, starting a new one")

    # Keep the last 2 days of calls and write the ledger atomically.
    def save(self):
        self.calls = [c for c in self.calls if c[0] > time.time() - 2 * 86400]
        tmp = LEDGER.with_suffix(".tmp")
        tmp.write_text(json.dumps({"calls": self.calls, "scale": self.scale}))
        tmp.replace(LEDGER)

    # Total call weight used since time t0.
    def used_since(self, t0):
        return sum(w for t, w in self.calls if t >= t0)

    # Call weight used in the current quota day.
    def used_today(self):
        return self.used_since(day_start(time.time()))

    # Record one request of weight w.
    def add(self, w):
        self.calls.append([time.time(), w * self.scale])
        self.sent += w * self.scale
        self.save()

    # Earliest time a request of weight w fits under `cap` in a sliding `window`.
    def _free_at(self, window, cap, w):
        now = time.time()
        recent = sorted(c for c in self.calls if c[0] > now - window)
        total = sum(cw for _, cw in recent)
        if total + w <= cap:
            return 0.0
        for t, cw in recent:
            total -= cw
            if total + w <= cap:
                return t + window
        return now + window

    # Block until a request of weight w is allowed by all limits.
    def wait_for(self, w):
        w *= self.scale
        while True:
            now = time.time()
            if self.used_today() + w > DAY_CAP:
                reset = day_start(now) + 86400
                log(f"Daily safety limit reached (~{self.used_today():,.0f} of {DAY_CAP:,} calls). "
                    f"Pausing until {stamp(reset):%H:%M} Pakistan time.")
                sleep_until(reset + 5, "Waiting for the next day's quota")
                log("New day's quota started, resuming downloads")
                continue
            target = max(self._free_at(3600, HOUR_CAP, w), self._free_at(60, MINUTE_CAP, w),
                         self.last + 3600 * w / HOUR_CAP)
            if target <= now:
                self.last = now
                return
            sleep_until(target, "Hourly safety limit reached")


# True if a failed request probably still reached Open-Meteo (so it counts against quota).
def reached_server(e):
    if isinstance(e, (requests.exceptions.ReadTimeout, requests.exceptions.ChunkedEncodingError,
                      requests.exceptions.ContentDecodingError)):
        return True
    if isinstance(e, requests.exceptions.ConnectTimeout):
        return False
    s = str(e)
    return not any(k in s for k in ("NameResolution", "NewConnectionError", "Failed to establish",
                                     "getaddrinfo", "ProxyError"))


# React to an HTTP 429 'too many requests' reply by waiting the right amount of time.
def handle_429(r, quota, state):
    try:
        reason = r.json().get("reason", "")
    except ValueError:
        reason = r.text[:200]
    low = reason.lower()
    if "minut" in low:
        log(f"Open-Meteo said: {reason}  -> waiting 65 s")
        time.sleep(65)
    elif "hour" in low:
        if quota.scale < 4:
            quota.scale *= 2
            quota.save()
            log(f"Open-Meteo counts calls heavier than expected, slowing down (x{quota.scale:.0f})")
        log(f"Open-Meteo said: {reason}  -> waiting 61 min")
        sleep_until(time.time() + 61 * 60, "Hourly limit")
    elif "dai" in low:
        state["daily_hits"] += 1
        if state["daily_hits"] == 1:
            log(f"ERROR: Open-Meteo daily limit hit ({reason}). Checking again every hour until it lifts.")
        else:
            say(f"daily limit still active (check {state['daily_hits']}), trying again in 1 hour")
        sleep_until(time.time() + 3600, "Daily limit")
    else:
        log(f"Open-Meteo said 429 ({reason or 'no reason'}) -> waiting 15 min")
        sleep_until(time.time() + 900, "Rate limited")


# Download one request with retries for network, server and quota problems.
def fetch(session, quota, params, days, n_vars, label, check=None):
    """Returns ("ok", data) / ("bad_request", reason) / ("skip", reason). Never raises on network trouble."""
    w = call_weight(days, n_vars)
    net_fails = server_fails = bad_replies = 0
    state = {"daily_hits": 0}
    while True:
        quota.wait_for(w)
        say(f"{label}  -> downloading ({days} days, ~{w * quota.scale:.0f} calls)")
        try:
            r = session.get(URL, params=params, timeout=(20, 180))
        except requests.RequestException as e:
            if reached_server(e):
                quota.add(w)
            net_fails += 1
            wait = min(300, 10 * 2 ** min(net_fails - 1, 5))
            say(f"  network problem ({type(e).__name__}), try {net_fails}, retrying in {wait}s")
            if net_fails in (1, 10, 50):
                log(f"ERROR: network problem on {label}: {type(e).__name__}. Will keep retrying.")
            time.sleep(wait)
            say()
            continue

        if r.status_code == 429:
            handle_429(r, quota, state)
            continue
        state["daily_hits"] = 0
        quota.add(w)

        if r.status_code == 400:
            try:
                reason = r.json().get("reason", r.text[:200])
            except ValueError:
                reason = r.text[:200]
            return "bad_request", reason

        if r.status_code != 200:
            server_fails += 1
            if server_fails >= 10:
                return "skip", f"server kept failing (HTTP {r.status_code})"
            wait = min(300, 30 * server_fails)
            say(f"  server error HTTP {r.status_code}, retrying in {wait}s")
            if server_fails == 1:
                log(f"ERROR: server error HTTP {r.status_code} on {label}, retrying")
            time.sleep(wait)
            say()
            continue

        try:
            data = r.json()
            if check:
                data = check(data)
            return "ok", data
        except (ValueError, KeyError, TypeError) as e:
            bad_replies += 1
            if bad_replies >= 5:
                return "skip", f"reply kept coming back broken ({e})"
            say(f"  broken reply ({e}), retrying in 15s")
            log(f"ERROR: broken reply on {label}: {e}")
            time.sleep(15)
            say()


# Split the full date range into 364-day pieces.
def make_chunks():
    out, first = [], START
    while first <= END:
        last = min(END, first + timedelta(days=CHUNK_DAYS - 1))
        out.append((str(first), first, last, (last - first).days + 1))
        first = last + timedelta(days=1)
    return out


# File name for a weather point, e.g. 33.25_71.75.
def point_name(lat, lon):
    return f"{lat:.2f}_{lon:.2f}"


# Turn one API reply into a DataFrame and check the dates and columns are complete.
def chunk_frame(data, first, last, variables):
    daily = data.get("daily") if isinstance(data, dict) else None
    if not isinstance(daily, dict):
        raise ValueError("no 'daily' block in the reply")
    want = pd.date_range(first, last, freq="D").strftime("%Y-%m-%d").tolist()
    got = daily.get("time") or []
    if got != want:
        raise ValueError(f"wrong dates, got {len(got)} of {len(want)} days")
    for v in variables:
        if v not in daily:
            raise ValueError(f"column {v} missing")
        if len(daily[v]) != len(want):
            raise ValueError(f"column {v} has {len(daily[v])} values, expected {len(want)}")
    df = pd.DataFrame({"date": want, **{v: daily[v] for v in variables}})
    df[variables] = df[variables].apply(pd.to_numeric, errors="coerce")
    return df


# True if a downloaded piece already exists on disk and is complete.
def chunk_ok(path, first, last, variables):
    if not path.exists():
        return False
    try:
        df = pd.read_csv(path)
        want = pd.date_range(first, last, freq="D").strftime("%Y-%m-%d").tolist()
        return list(df.columns) == ["date", *variables] and df["date"].tolist() == want
    except FILE_ERRORS:
        return False


# True if a finished point CSV exists and covers every day.
def point_ok(path, lat, lon, variables):
    if not path.exists():
        return False
    try:
        df = pd.read_csv(path)
        return (list(df.columns) == ["date", *variables, "w_lat", "w_lon"]
                and df["date"].tolist() == ALL_DATES
                and (df["w_lat"] == lat).all() and (df["w_lon"] == lon).all())
    except FILE_ERRORS:
        return False


# Write a CSV via a temp file so a crash never leaves a half-written file.
def write_atomic(df, path):
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


# Ask the API once which variable names it accepts; drop unknown ones.
def check_variables(session, quota):
    variables = list(VARS)
    lat, lon = LATS[0], LONS[0]
    while variables:
        params = {"latitude": lat, "longitude": lon, "start_date": str(START), "end_date": str(START),
                  "daily": ",".join(variables), "timezone": "Asia/Karachi"}
        status, info = fetch(session, quota, params, 1, len(variables), "Checking variable names")
        if status == "ok":
            return variables
        if status == "skip":
            log(f"WARNING: could not test variable names ({info}), going ahead with all of them")
            return variables
        bad = [v for v in variables if v in info]
        if not bad:
            log(f"ERROR: Open-Meteo refused the request: {info}")
            raise SystemExit(1)
        log(f"WARNING: Open-Meteo doesn't know '{bad[0]}', dropping it")
        variables.remove(bad[0])
    log("ERROR: no usable variables left")
    raise SystemExit(1)


# Log how many calls are left and when the download should finish.
def print_plan(quota, variables, todo):
    calls = sum(call_weight(d, len(variables)) for *_, d in todo) * quota.scale
    log(f"Plan: {len(todo)} requests left, about {calls:,.0f} calls "
        f"(caps: {HOUR_CAP:,}/hour, {DAY_CAP:,}/day; Open-Meteo allows 5,000 and 10,000)")
    avail = max(0.0, DAY_CAP - quota.used_today())
    now = time.time()
    if calls <= avail:
        finish = now + calls / HOUR_CAP * 3600
    else:
        finish = day_start(now) + 86400 + (calls - avail) / HOUR_CAP * 3600
        log(f"  ~{avail:,.0f} calls now, the rest after {stamp(day_start(now) + 86400):%H:%M} Pakistan time")
    log(f"  expected finish: around {stamp(finish):%a %H:%M} Pakistan time")


# Download every missing piece for every point (two rounds), then combine.
def run():
    for d in (PARTS, POINTS, OUT.parent):
        d.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "FireWatch-PK student project (CS351)"
    quota = Quota()

    say()
    variables = check_variables(session, quota)
    log(f"Variables ({len(variables)}): {', '.join(variables)}")

    points = [(la, lo) for la in LATS for lo in LONS]
    chunks = make_chunks()
    todo = []
    for la, lo in points:
        if point_ok(POINTS / f"{point_name(la, lo)}.csv", la, lo, variables):
            continue
        for key, first, last, days in chunks:
            if not chunk_ok(PARTS / point_name(la, lo) / f"{key}.csv", first, last, variables):
                todo.append((la, lo, key, days))
    done_points = sum(point_ok(POINTS / f"{point_name(la, lo)}.csv", la, lo, variables) for la, lo in points)
    log(f"{done_points}/25 points already done")
    if todo:
        print_plan(quota, variables, todo)

    for round_no in (1, 2):
        skipped = []
        for n, (la, lo) in enumerate(points, 1):
            name = point_name(la, lo)
            pfile = POINTS / f"{name}.csv"
            if point_ok(pfile, la, lo, variables):
                continue
            pdir = PARTS / name
            pdir.mkdir(exist_ok=True)
            for i, (key, first, last, days) in enumerate(chunks, 1):
                cfile = pdir / f"{key}.csv"
                if chunk_ok(cfile, first, last, variables):
                    continue
                say()
                label = f"Point {n}/25 ({la}, {lo})  piece {i}/{len(chunks)}  {first} to {last}"
                params = {"latitude": la, "longitude": lo, "start_date": str(first), "end_date": str(last),
                          "daily": ",".join(variables), "timezone": "Asia/Karachi"}
                try:
                    status, info = fetch(session, quota, params, days, len(variables), label,
                                         check=lambda d, a=first, b=last: chunk_frame(d, a, b, variables))
                    if status == "ok":
                        write_atomic(info, cfile)
                        empty = int(info[variables].isna().sum().sum())
                        say(f"  saved {len(info)} days, {empty} empty values | "
                            f"used today ~{quota.used_today():,.0f}/{DAY_CAP:,} | this run ~{quota.sent:,.0f}")
                    else:
                        skipped.append((name, key))
                        log(f"ERROR: {label} skipped: {info}")
                except Exception:
                    skipped.append((name, key))
                    log(f"ERROR: unexpected problem on {label}:\n{traceback.format_exc()}")
                    time.sleep(60)

            if all(chunk_ok(pdir / f"{key}.csv", a, b, variables) for key, a, b, _ in chunks):
                df = pd.concat([pd.read_csv(pdir / f"{key}.csv") for key, *_ in chunks], ignore_index=True)
                df["w_lat"], df["w_lon"] = la, lo
                write_atomic(df, pfile)
                if point_ok(pfile, la, lo, variables):
                    shutil.rmtree(pdir, ignore_errors=True)
                    done = sum(point_ok(POINTS / f"{point_name(a, b)}.csv", a, b, variables) for a, b in points)
                    say()
                    log(f"POINT DONE: {n}/25 ({la}, {lo}), {len(df)} days saved -> {done}/25 points finished")
        if not skipped:
            break
        if round_no == 1:
            log(f"{len(skipped)} downloads failed, trying them once more: {skipped}")
        else:
            log(f"ERROR: still failing after a second try: {skipped}. Run the script again later.")

    combine(variables)
    return quota


# Merge the 25 point CSVs into weather.parquet.
def combine(variables):
    frames, missing = [], []
    for la in LATS:
        for lo in LONS:
            f = POINTS / f"{point_name(la, lo)}.csv"
            if point_ok(f, la, lo, variables):
                frames.append(pd.read_csv(f))
            else:
                missing.append(point_name(la, lo))
    if missing:
        log(f"WARNING: {len(missing)} points not finished: {missing}. Run the script again to finish them.")
    if not frames:
        return
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    try:
        tmp = OUT.with_name(OUT.name + ".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(OUT)
        out = OUT
    except ImportError:
        out = OUT.with_suffix(".csv")
        write_atomic(df, out)
        log("WARNING: pyarrow is not installed, saved CSV instead. Run: pip install pyarrow")
    empty = df[variables].isna().sum()
    log(f"SAVED {out.name}: {len(frames)}/25 points, {len(df):,} rows, columns: {list(df.columns)}")
    log(f"  empty values per column: {dict(empty[empty > 0]) or 'none'}")
    if not missing:
        shutil.rmtree(PARTS, ignore_errors=True)
        log("ALL DONE. weather.parquet is ready.")


# Entry point: run the downloader, restarting after crashes (up to 10 times).
def main():
    log("=" * 60)
    log("weather.py started")
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        log("WARNING: pyarrow not installed. Download will still work; to get parquet run: pip install pyarrow")
    crashes = 0
    while True:
        try:
            run()
            return
        except KeyboardInterrupt:
            log("Stopped by you (Ctrl+C). Run the script again and it continues where it left off.")
            return
        except SystemExit:
            log("Stopped. Fix the error above, then run again.")
            return
        except Exception:
            crashes += 1
            log(f"ERROR: crash #{crashes}:\n{traceback.format_exc()}")
            if crashes >= 10:
                log("Too many crashes, giving up. Send log.txt to Claude.")
                return
            say("Restarting in 2 minutes...")
            time.sleep(120)


if __name__ == "__main__":
    main()
