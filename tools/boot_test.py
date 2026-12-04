#!/usr/bin/env python3
"""Fresh-boot test of the guard: does a mode-2 workload started right after a reboot run without the ANE hang?

A pass only means something if the hang would have happened on that boot, so there are two boot types:

  guard    production order: at a fixed time after boot, run the workload command (e.g. a forge server start + one
           request + stop; forge runs the guard before its first bonded-only load). Pass: the command exits 0 and the
           kernel logs no scheduler retry error ("schedule: not able to select correct variant") from its start on.
  control  first a cold mode-2 probe with no warmup (expected to hang: the bug is present on this boot), then the same
           workload command, whose guard must clear the stuck request (warmup) and pass. Records whether the bug
           reproduced, whether the kernel retry loop kept running after the probe exited, and whether it stopped.

Run one test now:      boot_test.py run --type guard --cmd /path/to/workload.sh
Plan reboots:          boot_test.py install --plan guard,control,guard,control,guard,guard --cmd /path/to/workload.sh
                       (a LaunchAgent runs the next planned test at each login, ProcessType Interactive so macOS does
                       not lower its priority; it removes itself when the plan is done). Then reboot once per test.
Results:               boot_test.py report    (~/Library/Logs/ane-bonded-guard/boot_tests.jsonl)
Remove:                boot_test.py uninstall

Exit 0 when the test passed (guard) or the workload passed after the reproduced hang (control)."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import plistlib
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ane_bonded_guard as G  # noqa: E402

HOME = Path.home()
LOG_DIR = HOME / "Library/Logs/ane-bonded-guard"
RESULTS = LOG_DIR / "boot_tests.jsonl"
STATE_DIR = HOME / "Library/Application Support/ane-bonded-guard"
PLAN = STATE_DIR / "boot_plan.json"
LABEL = "com.anemll.ane-bonded-guard.boottest"
AGENT = HOME / f"Library/LaunchAgents/{LABEL}.plist"


def now_s() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def uptime_s() -> float:
    return time.time() - G.boot_time_sec()


def kernel_lines(start: str, end: str | None = None, contains: str = G.RETRY_MSG) -> list[str]:
    cmd = ["/usr/bin/log", "show", "--start", start, "--style", "compact", "--info", "--predicate",
           f'process == "kernel" AND eventMessage CONTAINS "{contains}"']
    if end:
        cmd[3:3] = ["--end", end]
    ok, out = G._run_checked(cmd, timeout=120)
    if not ok:
        return ["<log unavailable>"]
    return [line for line in out.splitlines() if contains in line]


def count(lines: list[str]) -> int | None:
    return None if lines == ["<log unavailable>"] else len(lines)


def env_info() -> dict:
    sip = G._run_out(["csrutil", "status"]).strip()
    rdma = G._run_out(["rdma_ctl", "status"]).strip() if Path("/usr/bin/rdma_ctl").exists() else "n/a"
    kexts = G._run_out(["kmutil", "showloaded", "--list-only"], timeout=30)
    return {"macos_build": G.macos_build(), "sip": sip[:80], "rdma_ctl": rdma[:80],
            "rdma_kexts": sorted(set(re.findall(r"\S*[Rr][Dd][Mm][Aa]\S*", kexts)))[:6]}


def run_test(kind: str, cmd: str, at_s: float, probe_timeout: int) -> dict:
    rec: dict = {"ts": now_s(), "type": kind, "boot_id": G.boot_id(), "cmd": cmd, **env_info()}
    wait = at_s - uptime_s()
    if wait > 0:
        print(f"[boot-test] waiting {wait:.0f} s (test starts {at_s:.0f} s after boot)", flush=True)
        time.sleep(wait)
    rec["start_uptime_s"] = round(uptime_s(), 1)
    boot_iso = datetime.datetime.fromtimestamp(G.boot_time_sec()).strftime("%Y-%m-%d %H:%M:%S")
    rec["marker_before"] = G.read_valid_marker(rec["boot_id"]) is not None
    rec["before"] = {"retry_errors": count(kernel_lines(boot_iso)),
                     "bonded_dispatch_lines": count(kernel_lines(boot_iso, contains="Using Bonded NID"))}

    if kind == "control":
        t0 = now_s()
        warmup_bin, probe_bin = G.ensure_binaries()
        _, pm = G.ensure_models(G.DEFAULT_CACHE, sys.executable, None, None)
        ok, runs_ms, _ = G.run_mode2_probe(probe_bin, pm, priority="userInitiated", timeout_s=probe_timeout, runs=1)
        time.sleep(1)
        during = count(kernel_lines(t0))
        time.sleep(5)
        leak = G.kernel_retry_count(3)
        rec["control"] = {"probe_ok": ok, "runs_ms": runs_ms, "retry_errors": during,
                          "retry_loop_after_exit": leak,
                          "bug_reproduced": (not ok) or bool(during)}
        print(f"[boot-test] control probe: {'completed' if ok else 'HUNG'}; retry errors {during}; "
              f"retry loop after exit: {leak}", flush=True)

    t1, t_mono = now_s(), time.monotonic()
    print(f"[boot-test] running workload: {cmd}", flush=True)
    with open(LOG_DIR / f"workload_{time.strftime('%Y%m%d_%H%M%S')}.log", "w") as wl:
        try:
            rc = subprocess.run(["/bin/zsh", "-c", cmd], stdout=wl, stderr=subprocess.STDOUT, timeout=3600).returncode
        except subprocess.TimeoutExpired:
            rc = 124
        rec["workload_log"] = wl.name
    time.sleep(3)
    retry_from_t1 = kernel_lines(t1)
    tail = G.kernel_retry_count(5)
    rec["workload"] = {"rc": rc, "seconds": round(time.monotonic() - t_mono, 1),
                       "retry_errors": count(retry_from_t1), "retry_errors_last_5s": tail,
                       "marker_after": G.read_valid_marker(rec["boot_id"]),  # the guard's record: runs_ms, recovered
                       "sample_retry": retry_from_t1[-1] if retry_from_t1 else None}
    if kind == "guard":
        rec["pass"] = rc == 0 and rec["workload"]["retry_errors"] == 0
        rec["verdict"] = "PASS" if rec["pass"] else "FAIL"
    else:  # the control's own retry errors fall before t1, but a leaked loop keeps logging until the guard clears it
        rec["pass"] = rc == 0 and tail == 0
        rec["verdict"] = ("FAIL" if not rec["pass"] else
                          "PASS" if rec["control"]["bug_reproduced"] else "INCONCLUSIVE (bug not reproduced)")
    rec["end_uptime_s"] = round(uptime_s(), 1)
    print(f"[boot-test] {kind}: {rec['verdict']} (workload rc {rc}, retry errors since workload "
          f"start {rec['workload']['retry_errors']}, last 5 s {tail})", flush=True)
    return rec


def save(rec: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def cmd_run(a) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    rec = run_test(a.type, a.cmd, a.at, a.probe_timeout)
    save(rec)
    return 0 if rec["pass"] else 1


def cmd_next(a) -> int:
    """LaunchAgent entry: run the next planned test once per boot, remove the agent when the plan is done."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if not PLAN.exists():
        AGENT.unlink(missing_ok=True)
        return 0
    plan = json.loads(PLAN.read_text())
    bid = G.boot_id()
    if plan.get("last_boot") == bid:  # one test per boot (the agent can start again at a re-login)
        return 0
    if not plan["remaining"]:
        PLAN.unlink()
        AGENT.unlink(missing_ok=True)
        print("[boot-test] plan done; LaunchAgent removed")
        return 0
    kind = plan["remaining"].pop(0)
    plan["last_boot"] = bid
    PLAN.write_text(json.dumps(plan, indent=1))  # before the test: a hang must not repeat the same test
    rec = run_test(kind, plan["cmd"], plan["at"], plan["probe_timeout"])
    rec["plan_left"] = len(plan["remaining"])
    save(rec)
    if not plan["remaining"]:
        PLAN.unlink(missing_ok=True)
        AGENT.unlink(missing_ok=True)
    return 0 if rec["pass"] else 1


def cmd_install(a) -> int:
    kinds = [k.strip() for k in a.plan.split(",") if k.strip()]
    if not kinds or any(k not in ("guard", "control") for k in kinds):
        print("plan: comma-separated guard / control", file=sys.stderr)
        return 2
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PLAN.write_text(json.dumps({"remaining": kinds, "cmd": a.cmd, "at": a.at, "probe_timeout": a.probe_timeout,
                                "last_boot": G.boot_id(), "installed": now_s()}, indent=1))
    AGENT.parent.mkdir(parents=True, exist_ok=True)
    with open(AGENT, "wb") as f:
        plistlib.dump({"Label": LABEL, "ProgramArguments": [sys.executable, str(Path(__file__).resolve()), "next"],
                       "RunAtLoad": True, "ProcessType": "Interactive", "LowPriorityIO": False,
                       "StandardOutPath": str(LOG_DIR / "agent.log"), "StandardErrorPath": str(LOG_DIR / "agent.log"),
                       "EnvironmentVariables": {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin"}}, f)
    print(f"[boot-test] planned {len(kinds)} boots ({', '.join(kinds)}), {a.at:.0f} s after boot; workload: {a.cmd}")
    print(f"[boot-test] LaunchAgent {AGENT} runs at the next login (not now). Reboot once per test; "
          f"results: {sys.argv[0]} report")
    return 0


def cmd_uninstall(a) -> int:
    for p in (AGENT, PLAN):
        p.unlink(missing_ok=True)
    print("[boot-test] LaunchAgent and plan removed (results kept)")
    return 0


def cmd_report(a) -> int:
    if not RESULTS.exists():
        print("no results yet")
        return 0
    rows = [json.loads(line) for line in RESULTS.read_text().splitlines() if line.strip()]
    print(f"{'when':19}  {'type':7}  {'macOS':9}  {'rdma':4}  {'start':>6}  {'bug':>4}  {'leak':>4}  {'recov':>5}  "
          f"{'wl rc':>5}  {'retry':>5}  {'last5':>5}  result")
    for r in rows:
        c, w = r.get("control", {}), r["workload"]
        mk = w.get("marker_after") if isinstance(w.get("marker_after"), dict) else {}
        print(f"{r['ts']:19}  {r['type']:7}  {r['macos_build']:9}  {'on' if r.get('rdma_kexts') else 'off':4}  "
              f"{r['start_uptime_s']:>5.0f}s  "
              f"{('yes' if c.get('bug_reproduced') else 'no') if c else '-':>4}  "
              f"{str(c.get('retry_loop_after_exit', '-')) if c else '-':>4}  {str(mk.get('recovered', '-')):>5}  "
              f"{w['rc']:>5}  {str(w['retry_errors']):>5}  {str(w['retry_errors_last_5s']):>5}  "
              f"{r.get('verdict', 'PASS' if r['pass'] else 'FAIL')}")
    g = [r for r in rows if r["type"] == "guard"]
    c = [r for r in rows if r["type"] == "control"]
    print(f"\nguard boots: {sum(r['pass'] for r in g)}/{len(g)} passed | control boots: bug reproduced "
          f"{sum(r['control']['bug_reproduced'] for r in c)}/{len(c)}, recovered {sum(r['pass'] for r in c)}/{len(c)}")
    if c and not any(r["control"]["bug_reproduced"] for r in c):
        print("warning: no control boot reproduced the hang, so the guard boots do not show the guard prevented it")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd_name", required=True)
    for name in ("run", "install"):
        p = sub.add_parser(name)
        p.add_argument("--cmd", required=True, help="workload: a shell command that loads mode-2 models, exit 0 = ok")
        p.add_argument("--at", type=float, default=120.0, help="start this many seconds after boot (default 120)")
        p.add_argument("--probe-timeout", type=int, default=20, help="control probe watchdog, seconds (default 20)")
        if name == "run":
            p.add_argument("--type", choices=("guard", "control"), required=True)
        else:
            p.add_argument("--plan", required=True, help="e.g. guard,control,guard,control,guard,guard")
    sub.add_parser("next")
    sub.add_parser("report")
    sub.add_parser("uninstall")
    a = ap.parse_args()
    return {"run": cmd_run, "next": cmd_next, "install": cmd_install, "uninstall": cmd_uninstall,
            "report": cmd_report}[a.cmd_name](a)


if __name__ == "__main__":
    sys.exit(main())
