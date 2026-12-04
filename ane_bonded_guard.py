#!/usr/bin/env python3
"""Dual-ANE startup guard for Apple M6+ (H18+) Macs running in bonded-only mode 2.

Implements the once-per-boot startup guard workflow:
  1. Check SoC generation (applies to H18 / M6 and newer when running in mode 2).
  2. Check for a valid per-boot marker in /tmp keyed by the boot session id (`kern.bootsessionuuid`, fixed for the
     whole boot; `kern.boottime` can move when macOS steps the clock):
       /tmp/anemll_ane_bonded_unlocked_<bootsessionuuid>
     If present (and --force is not passed), exit 0 immediately (<5 ms).
  3. Otherwise, holding an exclusive lock (/tmp/anemll_ane_bonded_guard.lock) so two guards never warm up and probe at
     the same time (a warmup at QoS 33 beside a mode-2 request is itself a trigger):
     a. Ensure cached zero-weight warmup_mlp.mlmodelc (mode 0) and bond_probe.aimodel
        (mode 2) exist under ~/Library/Caches/ane-bonded-guard/.
     b. Run bin/ane_bonded_warmup in mode 0 (both single-ANE and bonded variants;
        100 timed evals across 4 stages ending in direct + map at QoS 33).
     c. Run a separate bin/ane_mode2_probe process in mode 2 (bonded-only HWX)
        to verify that bonded-only dispatch succeeds quickly (~9-10 ms).
     d. Inspect macOS unified kernel logs (AppleH16ANEInterface) for the scheduler retry error
        (`schedule: not able to select correct variant`) and for dual-cluster evidence
        (`Using Bonded NID`, `Requires other ANE to complete for this Bonded request`; informational, the kernel
        logs these rarely).
     e. Pass only if the probe completed, every run was fast (--max-run-ms) and the kernel logged no retry error
        during the probe. Then write this boot's /tmp marker.
     f. On a failed probe, run the warmup once more (it unblocks a stuck mode-2 request), check that the kernel retry
        loop stopped and probe again. If the retry loop is still running, the ANE stays stuck until a reboot.

Exit codes: 0 pass (or skipped / marker present), 1 failed (boot left unmarked), 3 ANE stuck: reboot before loading
any mode-2 model, 2 usage error.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = Path.home() / "Library/Caches/ane-bonded-guard"
MARKER_PREFIX = "/tmp/anemll_ane_bonded_unlocked_"
LOCK_PATH = "/tmp/anemll_ane_bonded_guard.lock"
RETRY_MSG = "schedule: not able to select correct variant"
EXIT_OK, EXIT_FAIL, EXIT_REBOOT = 0, 1, 3
LOAD_BUDGET_S = 900  # the probe's own watchdog starts after load; this bounds a cold specialization or a stuck load


def _run_out(cmd: list[str], timeout: float = 10.0) -> str:
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _run_checked(cmd: list[str], timeout: float) -> tuple[bool, str]:
    """(command succeeded, stdout); a failed or timed-out command is reported, not read as empty output."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        return p.returncode == 0, p.stdout
    except (OSError, subprocess.SubprocessError):
        return False, ""


def boot_time_sec() -> int:
    out = _run_out(["sysctl", "-n", "kern.boottime"]).strip()
    m = re.search(r"sec\s*=\s*(\d+)", out)
    if not m:
        raise RuntimeError(f"Could not parse kern.boottime: {out!r}")
    return int(m.group(1))


def boot_id() -> str:
    """This boot's session id (kern.bootsessionuuid), stable for the whole boot; boot time as a fallback."""
    sid = _run_out(["sysctl", "-n", "kern.bootsessionuuid"]).strip()
    if re.fullmatch(r"[0-9A-Fa-f]{8}(-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}", sid):
        return sid.upper()
    return f"boottime-{boot_time_sec()}"


def detect_soc_generation() -> tuple[int | None, str]:
    arch = os.environ.get("COREAI_ARCH", "").strip().lower()
    m = re.match(r"h(\d+)", arch)
    if m:
        return int(m.group(1)), f"COREAI_ARCH={arch}"
    out = _run_out(["ioreg", "-l"])
    m = re.search(r'"soc-generation"\s*=\s*<"?H(\d+)"?>', out)
    if m:
        return int(m.group(1)), f"ioreg H{m.group(1)}"
    brand = _run_out(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
    m = re.match(r"Apple M(\d+)", brand)
    if m:
        return int(m.group(1)) + 12, f"brand {brand}"
    model = _run_out(["sysctl", "-n", "hw.model"]).strip()
    m = re.match(r"Mac(\d+),", model)
    if m:
        return int(m.group(1)) + 12, f"hw.model {model}"
    return None, "unknown"


def macos_build() -> str:
    return _run_out(["sw_vers", "-buildVersion"]).strip() or "unknown"


def marker_path(bid: str) -> Path:
    return Path(f"{MARKER_PREFIX}{bid}")


def read_valid_marker(bid: str) -> dict | None:
    p = marker_path(bid)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("boot_id") == bid and data.get("mode2_probe_ok") is True:
            return data
    except Exception:
        return None
    return None


def write_marker(bid: str, payload: dict) -> Path:
    p = marker_path(bid)
    tmp = Path(f"{p}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, p)
    return p


class GuardLock:
    """Exclusive lock so only one guard warms up and probes at a time (others wait, then find the marker)."""

    def __init__(self, path: str = LOCK_PATH, timeout_s: float = 1800.0):
        self.path, self.timeout_s, self.fd = path, timeout_s, None

    def __enter__(self):
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        deadline = time.monotonic() + self.timeout_s
        waited = False
        while True:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except BlockingIOError:
                if not waited:
                    print(f"[guard] another guard is running; waiting for it ({self.path}) ...", flush=True)
                    waited = True
                if time.monotonic() > deadline:
                    os.close(self.fd)
                    self.fd = None
                    raise TimeoutError(f"guard lock {self.path} still held after {self.timeout_s:.0f} s")
                time.sleep(0.5)

    def __exit__(self, *exc):
        if self.fd is not None:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None
        return False


def inspect_dual_ane_kernel_log(start_iso: str) -> dict:
    """Query AppleH16ANEInterface unified log since start_iso for bonded dual-ANE evidence and retry errors."""
    cmd = [
        "/usr/bin/log",
        "show",
        "--start",
        start_iso,
        "--info",
        "--debug",
        "--style",
        "compact",
        "--predicate",
        # kernel only: without it, `log show` matches its own command line, which contains these strings
        'process == "kernel" AND (eventMessage CONTAINS "Using Bonded NID" OR eventMessage CONTAINS "Bonded request" '
        f'OR eventMessage CONTAINS "{RETRY_MSG}")',
    ]
    log_ok, out = _run_checked(cmd, timeout=30.0)
    bonded_nid_lines = []
    dual_complete_lines = []
    livelock_lines = []
    anes_seen: set[str] = set()
    for line in out.splitlines():
        if "Using Bonded NID" in line:
            bonded_nid_lines.append(line.strip())
        elif "Requires other ANE to complete for this Bonded request" in line:
            dual_complete_lines.append(line.strip())
            m = re.search(r"Request completed by ANE:(\d)", line)
            if m:
                anes_seen.add(f"ANE{m.group(1)}")
        elif RETRY_MSG in line:
            livelock_lines.append(line.strip())
    return {
        "log_ok": log_ok,
        "using_bonded_nid_count": len(bonded_nid_lines),
        "dual_ane_completion_count": len(dual_complete_lines),
        "livelock_error_count": len(livelock_lines),
        "anes_reported_first": sorted(anes_seen),
        "sample_using_bonded": bonded_nid_lines[-1] if bonded_nid_lines else None,
        "sample_dual_complete": dual_complete_lines[-1] if dual_complete_lines else None,
        "sample_livelock": livelock_lines[-1] if livelock_lines else None,
    }


def kernel_retry_count(last_s: int = 3) -> int | None:
    """Kernel scheduler retry errors in the last `last_s` seconds (a stuck request logs ~200 per second);
    None when the log cannot be read."""
    ok, out = _run_checked(
        ["/usr/bin/log", "show", "--last", f"{last_s}s", "--style", "compact", "--predicate",
         f'process == "kernel" AND eventMessage CONTAINS "{RETRY_MSG}"'],
        timeout=30.0,
    )
    if not ok:
        return None
    return sum(RETRY_MSG in line for line in out.splitlines())


def ensure_binaries() -> tuple[Path, Path]:
    warmup_bin = ROOT / "bin/ane_bonded_warmup"
    probe_bin = ROOT / "bin/ane_mode2_probe"
    if not warmup_bin.is_file() or not probe_bin.is_file():
        print("[guard] building native binaries via make ...")
        subprocess.run(["make", "-C", str(ROOT)], check=True)
    return warmup_bin, probe_bin


def ensure_models(cache_dir: Path, python_bin: str, warmup_model: Path | None, probe_model: Path | None) -> tuple[Path, Path]:
    wm = warmup_model or (cache_dir / "warmup_mlp.mlmodelc")
    pm = probe_model or (cache_dir / "bond_probe.aimodel")
    if not (wm.is_dir() and (wm / "model.mil").is_file()):
        subprocess.run(
            [python_bin, str(ROOT / "tools/build_warmup_mlmodel.py"), "--out", str(wm)],
            check=True,
        )
    if not pm.is_dir():
        subprocess.run(
            [python_bin, str(ROOT / "tools/build_mode2_probe.py"), "--out", str(pm)],
            check=True,
        )
    return wm, pm


def run_warmup(warmup_bin: Path, warmup_model: Path, iters: int, timeout_s: float) -> bool:
    env = {**os.environ, "MPSGRAPH_ANE_BONDED_COMPILE_MODE": "0"}
    try:
        return subprocess.run([str(warmup_bin), str(warmup_model), str(iters)], env=env, timeout=timeout_s).returncode == 0
    except subprocess.TimeoutExpired:
        print(f"[guard] ERROR: mode-0 warmup still running after {timeout_s:.0f} s; killed.", file=sys.stderr)
        return False
    except OSError as e:
        print(f"[guard] ERROR: cannot run the warmup: {e}", file=sys.stderr)
        return False


def run_mode2_probe(probe_bin: Path, probe_model: Path, priority: str = "userInitiated",
                    timeout_s: int = 20, runs: int = 2) -> tuple[bool, list[float], str]:
    """(exit 0, per-run milliseconds, output). Bounded twice: the probe's watchdog (timeout_s, from the first run)
    and a wall-clock limit here (timeout_s + LOAD_BUDGET_S) that also covers a load that never returns."""
    env = {**os.environ, "MPSGRAPH_ANE_BONDED_COMPILE_MODE": "2"}
    try:
        proc = subprocess.run(
            [str(probe_bin), str(probe_model), priority, "--timeout", str(timeout_s), "--runs", str(runs)],
            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout_s + LOAD_BUDGET_S,
        )
        ok, combined = proc.returncode == 0, (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        ok, combined = False, out + f"\n[guard] probe killed after {timeout_s + LOAD_BUDGET_S} s (load or run never returned)"
    except OSError as e:
        ok, combined = False, f"[guard] cannot run the probe: {e}"
    for line in combined.splitlines():
        print(line)
    ms_vals = [float(m.group(1)) for m in re.finditer(r"run \d+/\d+ OK in ([\d.]+) ms", combined)]
    return ok, ms_vals, combined


def judge(probe_ok: bool, runs_ms: list[float], log_probe: dict, max_run_ms: float, runs: int) -> tuple[bool, str]:
    """Pass only on a completed, fast probe with no kernel retry error during it."""
    if not probe_ok:
        return False, "mode-2 probe failed or timed out"
    if len(runs_ms) < runs:
        return False, f"mode-2 probe completed {len(runs_ms)} of {runs} runs"
    if max(runs_ms) > max_run_ms:
        return False, f"mode-2 probe run took {max(runs_ms):.0f} ms (> {max_run_ms:.0f} ms): the scheduler retried first"
    if log_probe.get("log_ok") and log_probe.get("livelock_error_count", 0) > 0:
        return False, f"kernel logged {log_probe['livelock_error_count']} scheduler retry errors during the probe"
    if not log_probe.get("log_ok"):
        return True, "probe fast; kernel log unavailable, retry errors not checked"
    return True, "probe fast, no kernel retry errors"


def verify(probe_bin: Path, pm: Path, args) -> dict:
    probe_start_iso = (datetime.datetime.now() - datetime.timedelta(seconds=1)).strftime("%Y-%m-%d %H:%M:%S")
    print("[guard] running separate mode-2 verification probe (userInitiated, bonded-only HWX)...", flush=True)
    ok, runs_ms, _ = run_mode2_probe(probe_bin, pm, priority="userInitiated", timeout_s=args.timeout, runs=args.runs)
    time.sleep(0.3)
    log_probe = inspect_dual_ane_kernel_log(probe_start_iso)
    passed, why = judge(ok, runs_ms, log_probe, args.max_run_ms, args.runs)
    print(
        "[guard] kernel log (AppleH16ANEInterface): "
        + ("UNAVAILABLE" if not log_probe["log_ok"] else
           f"retry errors={log_probe['livelock_error_count']}, Using Bonded NID={log_probe['using_bonded_nid_count']}, "
           f"dual-ANE completions={log_probe['dual_ane_completion_count']}")
    )
    for k in ("sample_livelock", "sample_using_bonded", "sample_dual_complete"):
        if log_probe.get(k):
            print(f"  -> {log_probe[k]}")
    print(f"[guard] probe {'PASS' if passed else 'FAIL'}: {why}", flush=True)
    return {"passed": passed, "why": why, "runs_ms": runs_ms, "log": log_probe}


def stuck_state() -> str:
    """'stuck' when the kernel retry loop is still running, 'clear' when not, 'unknown' when the log is unreadable."""
    time.sleep(3)
    n = kernel_retry_count(3)
    return "unknown" if n is None else ("stuck" if n > 0 else "clear")


def reboot_required(why: str) -> int:
    print(f"[guard] ANE STUCK: {why}. The kernel keeps retrying the rejected request until the Mac reboots; "
          f"reboot, then run this guard before loading any mode-2 model.", file=sys.stderr)
    return EXIT_REBOOT


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="Run warmup + mode-2 probe even if this boot's /tmp marker exists")
    ap.add_argument("--force-soc", action="store_true", help="Run even if SoC generation is below H18 or unknown")
    ap.add_argument("--check-only", action="store_true", help="Run the mode-2 probe without the mode-0 warmup first (fresh-boot repro); writes no marker")
    ap.add_argument("--no-recover", action="store_true", help="On a failed probe, do not re-run the warmup and probe again")
    ap.add_argument("--repro-bg", action="store_true", help="Deterministically reproduce mode-2 livelock using TaskPriority.background (QoS 9)")
    ap.add_argument("--require-dual-log", action="store_true", help="Fail unless AppleH16ANEInterface logs show Using Bonded NID and dual-ANE completion")
    ap.add_argument("--iters", type=int, default=25, help="Timed iterations per warmup stage (default: 25 -> 100 timed evals across 4 stages)")
    ap.add_argument("--timeout", type=int, default=20, help="Mode-2 probe execution timeout in seconds (default: 20)")
    ap.add_argument("--runs", type=int, default=2, help="Mode-2 probe runs (default: 2)")
    ap.add_argument("--max-run-ms", type=float, default=5000.0, help="Fail if any probe run takes longer (default: 5000 ms; normal is ~10 ms warm, <1 s cold)")
    ap.add_argument("--warmup-timeout", type=float, default=900.0, help="Kill the warmup after this many seconds (default: 900; the first run compiles)")
    ap.add_argument("--lock-timeout", type=float, default=1800.0, help="Wait this long for another running guard (default: 1800 s)")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE, help="Cache directory for generated warmup and probe models")
    ap.add_argument("--warmup-model", type=Path, help="Optional pre-built .mlmodelc path")
    ap.add_argument("--probe-model", type=Path, help="Optional pre-built .aimodel path")
    ap.add_argument("--python", default=sys.executable, help="Python interpreter with coremltools + coreai_torch for model generation")
    args = ap.parse_args()

    if os.environ.get("ANE_BONDED_WARMUP", "").strip() == "0" and not args.force:
        print("[guard] skipped (ANE_BONDED_WARMUP=0)")
        return EXIT_OK

    gen, soc_src = detect_soc_generation()
    if (gen is None or gen < 18) and not args.force_soc:
        print(f"[guard] SoC {soc_src} (gen={gen}) does not require H18+ dual-ANE mode-2 guard; skipping.")
        return EXIT_OK

    bid = boot_id()
    mpath = marker_path(bid)
    force_run = args.force or os.environ.get("ANE_BONDED_WARMUP", "").strip().lower() == "force"

    if not (force_run or args.check_only or args.repro_bg):
        existing = read_valid_marker(bid)
        if existing:  # fast path, no lock
            print(f"[guard] valid /tmp marker present for this boot ({mpath}); "
                  f"skipping warmup (unlocked_at={existing.get('unlocked_at')}, probe_ms={existing.get('probe_ms')}).")
            return EXIT_OK

    try:
        with GuardLock(timeout_s=args.lock_timeout):
            return _locked_main(args, bid, mpath, gen, soc_src, force_run)
    except TimeoutError as e:
        print(f"[guard] ERROR: {e}; leaving this boot unmarked.", file=sys.stderr)
        return EXIT_FAIL


def _locked_main(args, bid: str, mpath: Path, gen, soc_src: str, force_run: bool) -> int:
    if args.repro_bg:
        _, probe_bin = ensure_binaries()
        _, pm = ensure_models(args.cache_dir.expanduser(), args.python, args.warmup_model, args.probe_model)
        print(f"[guard] Reproducing mode-2 livelock at TaskPriority.background (timeout={args.timeout}s)...")
        ok, _, _ = run_mode2_probe(probe_bin, pm, priority="background", timeout_s=args.timeout, runs=1)
        print(f"[guard] kernel retry loop after the repro: {stuck_state()}")
        return 0 if not ok else 1

    if not (force_run or args.check_only):
        existing = read_valid_marker(bid)  # another guard may have finished while this one waited for the lock
        if existing:
            print(f"[guard] valid /tmp marker present for this boot ({mpath}); skipping warmup.")
            return EXIT_OK

    warmup_bin, probe_bin = ensure_binaries()
    wm, pm = ensure_models(args.cache_dir.expanduser(), args.python, args.warmup_model, args.probe_model)

    if not args.check_only:
        print(f"[guard] marker missing or --force set ({mpath}); running mode-0 warmup...", flush=True)
        if not run_warmup(warmup_bin, wm, args.iters, args.warmup_timeout):
            print("[guard] ERROR: mode-0 warmup failed; leaving this boot unmarked.", file=sys.stderr)
            return EXIT_FAIL

    v = verify(probe_bin, pm, args)
    recovered = False
    if not v["passed"]:
        if args.no_recover:
            state = stuck_state()
            if state == "stuck":
                return reboot_required("the kernel retry loop is still running after the failed probe")
            print(f"[guard] ERROR: {v['why']}; leaving this boot unmarked (retry loop {state}).", file=sys.stderr)
            return EXIT_FAIL
        print("[guard] probe failed: re-running the mode-0 warmup, which unblocks a stuck mode-2 request ...", flush=True)
        run_warmup(warmup_bin, wm, args.iters, args.warmup_timeout)
        state = stuck_state()
        if state == "stuck":
            return reboot_required("the kernel retry loop is still running after a second warmup")
        if state == "unknown":
            return reboot_required("cannot read the kernel log to confirm the retry loop stopped")
        v = verify(probe_bin, pm, args)
        if not v["passed"]:
            if stuck_state() == "stuck":
                return reboot_required("the second probe failed and left a kernel retry loop")
            print(f"[guard] ERROR: {v['why']} (twice); leaving this boot unmarked.", file=sys.stderr)
            return EXIT_FAIL
        recovered = True

    log_probe = v["log"]
    dual_confirmed = log_probe["using_bonded_nid_count"] > 0 and log_probe["dual_ane_completion_count"] > 0
    if args.require_dual_log and not dual_confirmed:
        print(
            "[guard] ERROR: --require-dual-log set, but Using Bonded NID + dual-ANE completion "
            "were not both observed in AppleH16ANEInterface logs; leaving this boot unmarked.",
            file=sys.stderr,
        )
        return EXIT_FAIL

    probe_ms = v["runs_ms"][-1]
    if args.check_only:
        print(f"[guard] check-only PASS (probe_ms={probe_ms}, recovered={recovered}, dual_log_confirmed={dual_confirmed})")
        return EXIT_OK

    payload = {
        "boot_id": bid,
        "boottime_sec": boot_time_sec(),
        "soc_generation": gen,
        "soc_source": soc_src,
        "macos_build": macos_build(),
        "mode2_probe_ok": True,
        "probe_ms": round(probe_ms, 2),
        "runs_ms": [round(x, 2) for x in v["runs_ms"]],
        "recovered": recovered,
        "kernel_log_checked": log_probe["log_ok"],
        "dual_cluster_log_confirmed": dual_confirmed,
        "using_bonded_nid_count": log_probe["using_bonded_nid_count"],
        "dual_ane_completion_count": log_probe["dual_ane_completion_count"],
        "unlocked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    written = write_marker(bid, payload)
    print(f"[guard] PASS: mode-2 probe succeeded ({probe_ms:.2f} ms{', after recovery' if recovered else ''}); "
          f"wrote marker {written}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
