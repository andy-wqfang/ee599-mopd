"""Self-contained Python source appended to each Colab execution request."""
import codecs
import contextlib
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def metadata_index(run, names):
    remaining = 9_900_000
    files = []
    for name in names:
        candidate = run / name
        if not candidate.is_file() or candidate.resolve() != run.resolve() / name:
            continue
        size = candidate.stat().st_size
        if size <= remaining:
            files.append({"path": name, "bytes": size})
            remaining -= size
    return files


def run_remote(job):
    run = Path(job["run_dir"])
    control = run / "control" / job["job_id"]
    control.parent.mkdir(parents=True, exist_ok=True)
    # Atomic persistent claim. Even if the host lost its ledger, never launch this ID twice.
    control.mkdir()
    start = time.monotonic()
    child = None
    stopping = None
    reason = None
    failure = None

    def state(**fields):
        return {"job_id": job["job_id"], "attempt": job["attempt"],
                "updated_at": time.time(), "elapsed_seconds": round(time.monotonic() - start),
                "pid": child.pid if child else None, **fields}

    def request_stop(sig, _frame):
        nonlocal reason
        reason = reason or f"wrapper signal {sig}"

    def kill(sig):
        if child is not None and child.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                # SIGTERM goes to the trainer only, allowing it to finish its safe boundary.
                # SIGKILL is last resort and reaps remaining subprocesses too.
                if sig == signal.SIGTERM:
                    child.terminate()
                else:
                    os.killpg(child.pid, sig)

    handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        write_json(control / "status.json", state(phase="starting"))
        with (control / "remotejob.log").open("wb", buffering=0) as log:
            child = subprocess.Popen(job["argv"], cwd=job["cwd"], stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     env=os.environ | {"PYTHONUNBUFFERED": "1"},
                                     start_new_session=True)
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

            def emit(raw):
                log.write(raw)
                out = decoder.decode(raw)
                if out:
                    print(out, end="", flush=True)

            with child.stdout, selectors.DefaultSelector() as readable:
                readable.register(child.stdout, selectors.EVENT_READ)
                next_beat = 0
                while True:
                    for key, _ in readable.select(timeout=1) if readable.get_map() else ():
                        raw = os.read(key.fd, 65536)
                        if raw:
                            emit(raw)
                        else:
                            readable.unregister(child.stdout)
                    if child.poll() is not None:
                        # Final currently queued bytes. A leaked descendant must not keep us alive.
                        while readable.get_map() and readable.select(timeout=0):
                            raw = os.read(child.stdout.fileno(), 65536)
                            if not raw:
                                break
                            emit(raw)
                        break
                    if not readable.get_map():
                        time.sleep(1)
                    now = time.monotonic()
                    if (control / "STOP").exists():
                        reason = reason or "STOP file"
                    if reason and stopping is None:
                        stopping = now
                        kill(signal.SIGTERM)
                    if stopping is not None and now - stopping >= job["grace_seconds"]:
                        kill(signal.SIGKILL)
                    if now >= next_beat:
                        snapshot = state(phase="stopping" if stopping is not None else "running",
                                         stop_reason=reason)
                        write_json(control / "status.json", snapshot)
                        emit((json.dumps(snapshot) + "\n").encode())
                        next_beat = now + 30
            print(decoder.decode(b"", final=True), end="", flush=True)
    except BaseException as exc:
        failure = f"{type(exc).__name__}: {exc}"
    finally:
        for sig, previous in handlers.items():
            signal.signal(sig, previous)
        if child is not None and child.poll() is None:
            kill(signal.SIGTERM)
            try:
                child.wait(timeout=job["grace_seconds"])
            except subprocess.TimeoutExpired:
                kill(signal.SIGKILL)
                child.wait()
        rc = child.returncode if child else None
        receipt = state(phase="finished", returncode=rc, stop_reason=reason,
                        error=failure, metadata=metadata_index(run, job["metadata"]))
        write_json(control / "receipt.json", receipt)
        write_json(control / "status.json", receipt)
        print(json.dumps(receipt), flush=True)
