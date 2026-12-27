"""Measure the published MNIST service on localhost. No third-party dependencies."""
import argparse
import concurrent.futures
import datetime
import http.client
import json
import math
import os
import platform
import random
import statistics
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path

MODEL = "/v2/models/mnist"
PATH = MODEL + "/infer"
TIMEOUT = 5
LEVELS = (1, 4, 8, 16)


def connect(port):
    return http.client.HTTPConnection("127.0.0.1", port, timeout=TIMEOUT)


def read_json(port, path, body=None):
    client = connect(port)
    try:
        client.request("GET" if body is None else "POST", path, body,
                       {"Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path} returned {response.status}")
        return json.load(response)
    finally:
        client.close()


def scores(result, index):
    output, = result["outputs"]
    data = output["data"]
    if (result["model_name"] != "mnist" or result["model_version"] != "1"
            or result["id"] != str(index) or output["name"] != "logits"
            or output["datatype"] != "FP32" or output["shape"] != [1, 10]
            or len(data) != 10 or not all(type(v) in (float, int) and math.isfinite(v) for v in data)):
        raise ValueError("Invalid prediction")
    return data


def prepare(port):
    meta = read_json(port, MODEL)
    tensor, = meta["inputs"]
    if tensor != {"name": "image", "shape": [1, 1, 28, 28], "datatype": "FP32"}:
        raise ValueError("Unexpected model signature")
    rng = random.Random(42)
    cases = []
    for i in range(16):
        data = [round(rng.random(), 3) for _ in range(784)]
        body = json.dumps({"id": str(i), "inputs": [{**tensor, "data": data}]},
                          separators=(",", ":")).encode()
        reference = scores(read_json(port, PATH, body), i)
        cases.append((body, reference))
    return cases


def worker(port, cases, offset, barrier, timing):
    conn = connect(port)
    elapsed = []
    errors = Counter()
    barrier.wait()
    i = offset
    try:
        while time.perf_counter() < timing["end"]:
            index = i % len(cases)
            i += 1
            body, expected = cases[index]
            start = time.perf_counter()
            try:
                conn.request("POST", PATH, body, {"Content-Type": "application/json"})
                result = conn.getresponse()
                raw = result.read()
                ms = (time.perf_counter() - start) * 1000
                if result.status != 200:
                    errors[f"HTTP {result.status}"] += 1
                elif scores(json.loads(raw), index) != expected:
                    errors["mismatch"] += 1
                else:
                    elapsed.append(ms)
            except TimeoutError:
                errors["timeout"] += 1
                conn.close()
            except (OSError, http.client.HTTPException):
                errors["connection"] += 1
                conn.close()
            except (KeyError, ValueError, TypeError, IndexError):
                errors["invalid_response"] += 1
                conn.close()
        return elapsed, errors, time.perf_counter()
    finally:
        conn.close()


def quantile(ordered, fraction):
    return round(ordered[math.ceil(len(ordered) * fraction) - 1], 3) if ordered else None


def run_level(port, cases, count, seconds, repeat):
    timing = {}

    def begin():
        timing["start"] = time.perf_counter()
        timing["end"] = timing["start"] + seconds

    barrier = threading.Barrier(count, action=begin, timeout=15)
    with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
        futures = [pool.submit(worker, port, cases, i, barrier, timing) for i in range(count)]
        results = [f.result() for f in futures]
    end = max(row[2] for row in results)
    duration = end - timing["start"]
    times = sorted(x for values, _, _ in results for x in values)
    errors = sum((row[1] for row in results), Counter())
    total = len(times) + sum(errors.values())
    row = dict(repeat=repeat, clients=count, seconds=round(duration, 4),
               requests=total, valid=len(times), errors=dict(errors),
               rps=round(len(times) / duration, 3),
               p50=quantile(times, .5), p95=quantile(times, .95), p99=quantile(times, .99))
    return row, timing["start"], end


def sample(container, samples):
    """Read Linux cgroup v2 counters from the runner without running a process in the container."""
    pid = int(subprocess.check_output(
        ["docker", "inspect", "-f", "{{.State.Pid}}", container], text=True))
    relative = next(line[3:] for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines()
                    if line.startswith("0::/"))
    if relative == "/" or ".." in Path(relative).parts:
        raise RuntimeError("Cannot distinguish container cgroup from host")
    root = Path("/sys/fs/cgroup") / relative.lstrip("/")
    if not (root / "cpu.stat").is_file() or int((root / "memory.max").read_text()) != 2**30:
        raise RuntimeError("Expected cgroup v2 and 1 GiB memory limit")

    def snapshot():
        cpu = dict(line.split() for line in (root / "cpu.stat").read_text().splitlines())
        return (time.perf_counter(), int(cpu["usage_usec"]) / 1e6,
                int((root / "memory.current").read_text()) / 2**20)

    previous = snapshot()
    stop = threading.Event()

    def collect():
        prev_t, prev_cpu, _ = previous
        while not stop.wait(1):
            t, current_cpu, memory = snapshot()
            usage = 100 * (current_cpu - prev_cpu) / (t - prev_t)
            samples.append((t, round(usage, 2), round(memory, 2)))
            prev_t, prev_cpu = t, current_cpu

    thread = threading.Thread(target=collect, daemon=True)
    thread.start()
    return stop, thread


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--seconds", type=int, default=60, choices=range(5, 61))
    parser.add_argument("--repeats", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    port = args.port
    cases = prepare(port)
    samples = []
    info = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                image=os.environ.get("IMAGE"), digest=os.environ.get("DIGEST"),
                cpus=os.environ.get("CPUS"), ram_limit_mib=1024, host=platform.machine(),
                python=platform.python_version(), warmup=15, timeout=TIMEOUT,
                seconds=args.seconds, repeats=args.repeats, levels=LEVELS,
                mean_bytes=statistics.mean(len(body) for body, _ in cases),
                run=os.environ.get("GITHUB_RUN_ID"), commit=os.environ.get("GITHUB_SHA"))
    print("BENCH_INFO", json.dumps(info), flush=True)
    rows = []
    stop, thread = sample(args.container, samples)
    started = time.perf_counter()
    try:
        warm, _, _ = run_level(port, cases, 2, 15, 0)
        if not warm["valid"]:
            raise RuntimeError("No valid responses during warmup")
        for repeat in range(1, args.repeats + 1):
            for count in LEVELS:
                row, start, end = run_level(port, cases, count, args.seconds, repeat)
                points = [(round(t-started, 2), cpu, ram) for t, cpu, ram in samples if start <= t <= end]
                row["cpu_peak"] = max((x[1] for x in points), default=None)
                row["ram_peak"] = max((x[2] for x in points), default=None)
                row["samples"] = len(points)
                rows.append(row)
                print("BENCH_ROW", json.dumps(row), flush=True)
    finally:
        stop.set()
        thread.join(timeout=3)
    after = read_json(port, MODEL + "/ready")
    if not after["ready"] or scores(read_json(port, PATH, cases[0][0]), 0) != cases[0][1]:
        raise RuntimeError("Post-test inference failed")
    print("BENCH_READY true", flush=True)
    if not all(row["samples"] for row in rows):
        raise RuntimeError("Missing cgroup samples")
    root = Path("reports")
    root.mkdir(exist_ok=True)
    (root / "benchmark.json").write_text(json.dumps(dict(info=info, rows=rows, ready=True),
                                                   indent=2) + "\n")
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            print("## MNIST v1.0.0 · Linux AMD64\n", file=summary)
            print("|Repeat|Clients|Valid/s|p50 ms|p95 ms|p99 ms|Errors|CPU peak %|Peak MiB|",file=summary)
            print("|---|---|---|---|---|---|---|---|---|",file=summary)
            for x in rows:
                values = [x[k] for k in ("repeat", "clients", "rps", "p50", "p95", "p99")]
                values.extend([x["requests"]-x["valid"], x["cpu_peak"], x["ram_peak"]])
                print("|" + "|".join(map(str, values)) + "|", file=summary)


if __name__ == "__main__":
    main()
