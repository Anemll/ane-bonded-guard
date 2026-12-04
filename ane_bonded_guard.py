#!/usr/bin/env python3
"""Dual-ANE startup guard for Apple M6+ (H18+) Macs running in bonded-only mode 2.

Implements the once-per-boot startup guard workflow:
  1. Check SoC generation (applies to H18 / M6 and newer when running in mode 2).
  2. Check for a valid per-boot marker in /tmp keyed by `kern.boottime`:
       /tmp/anemll_ane_bonded_unlocked_<boottime_sec>
     If present (and --force is not passed), skip warmup immediately (<5 ms).
  3. Otherwise:
     a. Ensure cached zero-weight warmup_mlp.mlmodelc (mode 0) and bond_probe.aimodel
        (mode 2) exist under ~/Library/Caches/ane-bonded-guard/.
     b. Run bin/ane_bonded_warmup in mode 0 (both single-ANE and bonded variants;
        100 timed evals across 4 stages ending in direct + map at QoS 33).
     c. Run a separate bin/ane_mode2_probe process in mode 2 (bonded-only HWX)
        to verify that bonded-only dispatch succeeds quickly (~9-10 ms).
     d. Inspect macOS unified kernel logs (AppleH16ANEInterface) for dual-cluster
        execution evidence: `Using Bonded NID` and dual-ANE completion
        (`Requires other ANE to complete for this Bonded request`).
     e. Only after mode-2 probe verification succeeds, write this boot's /tmp marker.
        If warmup or verification fails, leave this boot unmarked and exit non-zero.
"""
from __future__ import annotations

import argparse
import datetime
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


def _run_out(cmd: list[str], timeout: float = 10.0) -> str:
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def boot_time_sec() -> int:
    out = _run_out(["sysctl", "-n", "kern.boottime"]).strip()
    m = re.search(r"sec\s*=\s*(\d+)", out)
    if not m:
        raise RuntimeError(f"Could not parse kern.boottime: {out!r}")
    return int(m.group(1))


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


def marker_path(boot_sec: int) -> Path:
    return Path(f"{MARKER_PREFIX}{boot_sec}")


def read_valid_marker(boot_sec: int) -> dict | None:
    p = marker_path(boot_sec)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if int(data.get("boottime_sec", -1)) == boot_sec and data.get("mode2_probe_ok") is True:
            return data
    except Exception:
        return None
    return None


def write_marker(boot_sec: int, payload: dict) -> Path:
    p = marker_path(boot_sec)
    tmp = Path(f"{p}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, p)
    return p


def inspect_dual_ane_kernel_log(start_iso: str) -> dict:
    """Query AppleH16ANEInterface unified log since start_iso for bonded dual-ANE evidence."""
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
        'OR eventMessage CONTAINS "schedule: not able to select correct variant")',
    ]
    out = _run_out(cmd, timeout=20.0)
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
        elif "schedule: not able to select correct variant" in line:
            livelock_lines.append(line.strip())
    return {
        "using_bonded_nid_count": len(bonded_nid_lines),
        "dual_ane_completion_count": len(dual_complete_lines),
        "livelock_error_count": len(livelock_lines),
        "anes_reported_first": sorted(anes_seen),
        "sample_using_bonded": bonded_nid_lines[-1] if bonded_nid_lines else None,
        "sample_dual_complete": dual_complete_lines[-1] if dual_complete_lines else None,
    }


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


def run_mode2_probe(probe_bin: Path, probe_model: Path, priority: str = "userInitiated",
                    timeout_s: int = 20, runs: int = 2) -> tuple[bool, float | None, str]:
    env = {**os.environ, "MPSGRAPH_ANE_BONDED_COMPILE_MODE": "2"}
    proc = subprocess.run(
        [str(probe_bin), str(probe_model), priority, "--timeout", str(timeout_s), "--runs", str(runs)],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    combined = (proc.stdout or "") + (proc.stderr or "")
    for line in combined.splitlines():
        print(line)
    ms_vals = [float(m.group(1)) for m in re.finditer(r"run \d+/\d+ OK in ([\d.]+) ms", combined)]
    last_ms = ms_vals[-1] if ms_vals else None
    return proc.returncode == 0, last_ms, combined


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="Run warmup + mode-2 probe even if this boot's /tmp marker exists")
    ap.add_argument("--force-soc", action="store_true", help="Run even if SoC generation is below H18 or unknown")
    ap.add_argument("--check-only", action="store_true", help="Check /tmp marker and run mode-2 probe without running mode-0 warmup")
    ap.add_argument("--repro-bg", action="store_true", help="Deterministically reproduce mode-2 livelock using TaskPriority.background (QoS 9)")
    ap.add_argument("--require-dual-log", action="store_true", help="Fail unless AppleH16ANEInterface logs show Using Bonded NID and dual-ANE completion")
    ap.add_argument("--iters", type=int, default=25, help="Timed iterations per warmup stage (default: 25 -> 100 timed evals across 4 stages)")
    ap.add_argument("--timeout", type=int, default=20, help="Mode-2 probe execution timeout in seconds (default: 20)")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE, help="Cache directory for generated warmup and probe models")
    ap.add_argument("--warmup-model", type=Path, help="Optional pre-built .mlmodelc path")
    ap.add_argument("--probe-model", type=Path, help="Optional pre-built .aimodel path")
    ap.add_argument("--python", default=sys.executable, help="Python interpreter with coremltools + coreai_torch for model generation")
    args = ap.parse_args()

    if os.environ.get("ANE_BONDED_WARMUP", "").strip() == "0" and not args.force:
        print("[guard] skipped (ANE_BONDED_WARMUP=0)")
        return 0

    gen, soc_src = detect_soc_generation()
    if (gen is None or gen < 18) and not args.force_soc:
        print(f"[guard] SoC {soc_src} (gen={gen}) does not require H18+ dual-ANE mode-2 guard; skipping.")
        return 0

    bsec = boot_time_sec()
    mpath = marker_path(bsec)

    if args.repro_bg:
        _, probe_bin = ensure_binaries()
        _, pm = ensure_models(args.cache_dir.expanduser(), args.python, args.warmup_model, args.probe_model)
        print(f"[guard] Reproducing mode-2 livelock at TaskPriority.background (timeout={args.timeout}s)...")
        ok, _, _ = run_mode2_probe(probe_bin, pm, priority="background", timeout_s=args.timeout, runs=1)
        return 0 if not ok else 1

    force_run = args.force or os.environ.get("ANE_BONDED_WARMUP", "").strip().lower() == "force"
    existing = read_valid_marker(bsec)
    if existing and not force_run and not args.check_only:
        print(
            f"[guard] valid /tmp marker present for this boot ({mpath}); "
            f"skipping warmup (unlocked_at={existing.get('unlocked_at')}, probe_ms={existing.get('probe_ms')})."
        )
        return 0

    warmup_bin, probe_bin = ensure_binaries()
    wm, pm = ensure_models(args.cache_dir.expanduser(), args.python, args.warmup_model, args.probe_model)

    # Record start timestamp 1s early for unified log correlation.
    start_dt = datetime.datetime.now() - datetime.timedelta(seconds=1)
    start_iso = start_dt.strftime("%Y-%m-%d %H:%M:%S")

    if not args.check_only:
        print(f"[guard] marker missing/stale or --force set ({mpath}); running mode-0 warmup...")
        w_env = {**os.environ, "MPSGRAPH_ANE_BONDED_COMPILE_MODE": "0"}
        w_res = subprocess.run([str(warmup_bin), str(wm), str(args.iters)], env=w_env)
        if w_res.returncode != 0:
            print("[guard] ERROR: mode-0 warmup failed; leaving this boot unmarked.", file=sys.stderr)
            return 1

    # Capture a fresh timestamp right before the separate mode-2 probe so we verify
    # dual-cluster execution specifically for the mode-2 evaluation as well as overall.
    probe_start_iso = (datetime.datetime.now() - datetime.timedelta(seconds=1)).strftime("%Y-%m-%d %H:%M:%S")
    print("[guard] running separate mode-2 verification probe (userInitiated, bonded-only HWX)...")
    ok, probe_ms, _ = run_mode2_probe(probe_bin, pm, priority="userInitiated", timeout_s=args.timeout, runs=2)

    time.sleep(0.3)
    log_all = inspect_dual_ane_kernel_log(start_iso)
    log_probe = inspect_dual_ane_kernel_log(probe_start_iso)

    print(
        "[guard] kernel log (AppleH16ANEInterface): "
        f"Using Bonded NID={log_probe['using_bonded_nid_count']} (window={log_all['using_bonded_nid_count']}), "
        f"dual-ANE completions={log_probe['dual_ane_completion_count']} (window={log_all['dual_ane_completion_count']}), "
        f"livelock errors={log_probe['livelock_error_count']}"
    )
    if log_probe["sample_using_bonded"]:
        print(f"  -> {log_probe['sample_using_bonded']}")
    if log_probe["sample_dual_complete"]:
        print(f"  -> {log_probe['sample_dual_complete']}")

    if not ok:
        print("[guard] ERROR: mode-2 probe failed or timed out; leaving this boot unmarked.", file=sys.stderr)
        return 1

    dual_confirmed = (
        log_probe["using_bonded_nid_count"] > 0 and log_probe["dual_ane_completion_count"] > 0
    )
    if args.require_dual_log and not dual_confirmed:
        print(
            "[guard] ERROR: --require-dual-log set, but Using Bonded NID + dual-ANE completion "
            "were not both observed in AppleH16ANEInterface logs; leaving this boot unmarked.",
            file=sys.stderr,
        )
        return 1

    if args.check_only:
        print(f"[guard] check-only PASS (probe_ms={probe_ms}, dual_log_confirmed={dual_confirmed})")
        return 0

    payload = {
        "boottime_sec": bsec,
        "soc_generation": gen,
        "soc_source": soc_src,
        "macos_build": macos_build(),
        "mode2_probe_ok": True,
        "probe_ms": round(probe_ms, 2) if probe_ms is not None else None,
        "dual_cluster_log_confirmed": dual_confirmed,
        "using_bonded_nid_count": log_probe["using_bonded_nid_count"],
        "dual_ane_completion_count": log_probe["dual_ane_completion_count"],
        "unlocked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    written = write_marker(bsec, payload)
    print(f"[guard] PASS: mode-2 probe succeeded ({probe_ms:.2f} ms); wrote marker {written}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
