# M6 Dual-ANE Startup Guard (`MODE=2`)

Apple M6 has a **dual-ANE** engine. Right after reboot, macOS temporarily blocks dual-ANE bonded mode until the ANE load balancer warms up. If a **bonded-only** model (`MPSGRAPH_ANE_BONDED_COMPILE_MODE=2`) is scheduled during that window, it cannot fall back to a single ANE and **hangs** (100 s timeout followed by a stuck kernel retry loop that persists until the next reboot).

**Workaround:** Run this guard once per boot before launching `MODE=2` models. It warms up the load balancer with a small dual-variant (`MODE=0`) model, verifies a separate `MODE=2` probe completes on both ANEs, and writes a per-boot `/tmp` marker so later starts skip the warmup.

![Dual-ANE startup guard flowchart](docs/dual_ane_startup_guard.png)

## 1. The Issue

On Apple M6 (`h18g`, 2 ANE engines / 32 ANE cores, `ANEDevicePropertyBondedModeSupported = 1`), compiling large multi-entry Core AI models with `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2` emits **only** the dual-ANE bonded variant inside the compiled ANE model. This cuts wired ANE memory nearly in half compared to `mode=0` (for example, `~17 GB` vs `~28.5 GB` across a 27B LLM), which is essential to fit large models on 16 GB / 24 GB M6 Macs.

The hang reproduces through **100% public Core AI (`AIModel` + `InferenceFunction.run()`)** on stock Full Security macOS (no private APIs required to reproduce). Whenever `AppleH16ANEInterface` (`H1xANELoadBalancer::determineProcedureVariant` / `schedule`) decides to schedule a single-ANE variant against a **bonded-only compiled ANE model**, it hits two bugs:

1. **100 s livelock instead of using the bonded variant or failing fast:**
   ```text
   [ERROR] : determineProcedureVariant: Failed to query execution time for single ane variant from local database, falling back to stats embedded in the mach-o
   [ERROR] : schedule: not able to select correct variant for request
   : ANE_CheckForPendingRequests: queuePendingRequests sent 0 requests but ready requests exist - scheduling fast retry in 5 ms
   ```
   After 100 s, the call fails with `ANEProgramProcessRequestDirect() Failed with status=0xf : statusType=0x9: Request cancelled`.
2. **Kernel pending-request leak until reboot:** Even after the client times out and exits, the stuck request often remains in the driver's ready queue spinning every 5 ms until reboot.

### When it triggers
- **Fresh boot (even idle at `TaskPriority.userInitiated`, QoS 25):** Reproduced 5/5 times across clean reboots on both `26C5047e` and 100% stock Full Security `26C5056a` (`SIP enabled`, no AuxKC, no `rdma_ctl`).
- **Any time at `TaskPriority.background` (QoS 9):** 100% deterministic livelock even on an already warmed-up Mac.
- **Higher-QoS single-ANE contention:** While a QoS 33 workload occupies one ANE engine, a QoS 25 bonded-only request triggers the same `schedule: not able to select correct variant for request` retries.

See [docs/APPLE_FEEDBACK.md](docs/APPLE_FEEDBACK.md) for the complete Apple Feedback Assistant bug report and captured kernel logs.

## 2. How the Fix Works

Running a small **dual-variant (`mode=0`)** warmup model (containing both single-ANE and bonded dual-ANE variants) through a 4-stage evaluation sequence ending in **`doEvaluateDirectWithModel` + `mapIOSurfaces(cacheInference: YES)` at `userInteractive` (QoS 33)** transitions `H1xANELoadBalancer` into bonded dispatch. In bisect testing on stock Full Security `26C5056a`, this immediately unblocked an actively hung `mode=2` `userInitiated` process mid-hang and kept `mode=2` working for the remainder of the boot.

The startup guard (`ane_bonded_guard.py`) makes this safe and fast in production:

1. **Check `/tmp` marker for this boot:** `/tmp/anemll_ane_bonded_unlocked_<boot session id>` (keyed by `sysctl -n kern.bootsessionuuid`, which stays fixed for the whole boot, `chmod 644`). If valid, exit in about 0.1 s. Otherwise take an exclusive lock (`/tmp/anemll_ane_bonded_guard.lock`) so two guards never warm up and probe at the same time; a guard that waited re-checks the marker and skips.
2. **Warm up with a `mode=0` model (`bin/ane_bonded_warmup`):** Auto-generates and caches a zero-dependency FP16 MLP (`4096 -> 7168 -> 4096`) in `~/Library/Caches/ane-bonded-guard/warmup_mlp.mlmodelc` and runs 4 stages ending in `direct + map` at QoS 33.
3. **Verify with a separate `mode=2` probe (`bin/ane_mode2_probe`):** Runs a standalone zero-weight Core AI probe (`bond_probe.aimodel`, 6 conv layers, `~9 ms`) in a separate process under `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2` with a hard watchdog timeout (default `20 s`).
4. **Check the kernel log during the probe:** Queries `AppleH16ANEInterface` kernel messages via `/usr/bin/log show` (no `sudo` required). Any `schedule: not able to select correct variant` retry error fails the probe. Dual-cluster evidence is recorded (the kernel logs it only sometimes; `--require-dual-log` makes it mandatory):
   - `buildFirmwareRequest: Using Bonded NID:<n>`
   - `processDeviceEvent: Request completed by ANE:<0|1>. Requires other ANE to complete for this Bonded request 3 <1|2>`
5. **Mark this boot only on verified success:** the probe passes only if every run completed within `--max-run-ms` (default 5000 ms; normal is about 10 ms warm, under 1 s cold) and the kernel logged no retry error. Then it writes the marker.
6. **Recover or report a stuck ANE:** on a failed probe, the guard runs the warmup again (it unblocks a stuck `mode=2` request), checks that the kernel retry loop stopped and probes once more. If the retry loop is still running, it exits 3: the ANE stays stuck until a reboot. The warmup and the probe also have wall-clock limits, so the guard itself never hangs.

## 3. Quickstart

### Prerequisites
- Apple M6 (H18) or newer Mac on macOS 27+ with Xcode Command Line Tools (`xcrun clang`, `xcrun swiftc`).
- Python 3.11+ with `coremltools`, `numpy`, `torch`, and `coreai-torch` (only needed on the first run to generate the cached synthetic warmup and probe models; no model weights are downloaded or stored in git).

### Build the two small native binaries

```zsh
make
```

This builds:
- `bin/ane_bonded_warmup` (`src/ane_bonded_warmup.m`, Objective-C, dynamically resolves `AppleNeuralEngine.framework` via `dlopen`)
- `bin/ane_mode2_probe` (`src/ane_mode2_probe.swift`, pure public `CoreAI` framework with watchdog timeout)

### Run the once-per-boot startup guard

```zsh
# Normal startup check (runs warmup + mode-2 probe once per boot, skips in <5 ms thereafter)
python ane_bonded_guard.py

# Force a fresh warmup + mode-2 probe and require dual-cluster kernel log confirmation
python ane_bonded_guard.py --force --require-dual-log
```

### Reproduce the bug (without touching production models)

```zsh
# Deterministic livelock repro on any M6 (runs mode-2 probe at TaskPriority.background / QoS 9)
python ane_bonded_guard.py --repro-bg --timeout 15

# Fresh-boot userInitiated repro: reboot M6, wait 1-3 min, and run --check-only (skips warmup)
python ane_bonded_guard.py --check-only --timeout 20
```

## 4. Environment Controls & Integration (`anemll-forge`)

Exit codes: `0` pass, skipped, or marker present; `1` failed (boot left unmarked); `3` ANE stuck, reboot before loading any `mode=2` model; `2` usage error.


- `ANE_BONDED_WARMUP=0` - skip the guard (opt-out)
- `ANE_BONDED_WARMUP=force` - ignore an existing `/tmp` marker and re-run warmup + mode-2 verification
- On M5-family (`H17`, mode 1) or earlier Macs, `ane_bonded_guard.py` automatically detects the SoC generation and exits `0` without running.

Call `python ane_bonded_guard.py` at server startup (before loading bonded-only `mode=2` chunks) on `H18+` Macs, on every Mac that loads them (both Macs of a two-Mac setup). Do not run it with `--force` while a `mode=2` model is running: its warmup ends at QoS 33, which can make the running model's requests retry.

Unit tests (no ANE needed): `python3 -m unittest discover -s tests`.

## 5. Fresh-Boot Test

`tools/boot_test.py` checks that a real `mode=2` workload started right after a reboot runs without the hang. A pass only counts if the hang would have happened on that boot, so it alternates two boot types:

- `guard`: at a fixed time after boot (default 120 s), run your workload command (for example a server start that runs this guard, one request, stop). Pass: exit 0 and no kernel retry error from its start on.
- `control`: first a cold `mode=2` probe with no warmup (expected to hang), then the same workload, whose guard must clear the stuck request. Without a reproduced hang the result is `INCONCLUSIVE`.

```zsh
python3 tools/boot_test.py install --plan guard,control,guard,control,guard,guard --cmd /path/to/workload.sh
# reboot once per planned test; a LaunchAgent (ProcessType Interactive) runs the next test at each login and removes itself when done
python3 tools/boot_test.py report        # results in ~/Library/Logs/ane-bonded-guard/boot_tests.jsonl
```

Each record also stores the macOS build, SIP and RDMA state, and the retry and bonded-dispatch lines logged before the test.

**Unattended** (FileVault off): the tests run at boot without anyone logging in, and the Mac reboots itself into the next test.

```zsh
python3 tools/boot_test.py install --daemon --plan guard,control,guard,control,guard,guard \
    --cmd /path/to/workload.sh --require /Volumes/YourModels      # paths the workload reads; unreadable = halt
sudo zsh tools/boot_series_install.sh                              # boot-time runner (LaunchDaemon), loads at the next boot
sudo shutdown -r now                                               # the first reboot; the rest are automatic
tail -f /Library/Logs/anemll-ane-boot-test.log                     # progress; touch the STOP file it names to stop
```

The runner reboots into the next test only if the last verdict for that boot was `PASS` or `INCONCLUSIVE`, nobody is logged in (console or ssh) and there is no STOP file, after a 60 s grace period. Any other outcome (`FAIL`, an unreadable required path, no result for that boot) halts the series and leaves the Mac as it is. The installer turns on `AutomountDisksWithoutUserLogin` so external volumes mount before login; the runner removes itself and restores that setting when the plan is done (`sudo zsh tools/boot_series_uninstall.sh` does it earlier).

## 6. Repository Layout

```text
ane-bonded-guard/
├── ane_bonded_guard.py          # Once-per-boot guard CLI (mode-0 warmup -> mode-2 probe -> /tmp marker)
├── Makefile                     # Builds bin/ane_bonded_warmup and bin/ane_mode2_probe
├── src/
│   ├── ane_bonded_warmup.m      # Mode-0 dual-variant 4-stage warmup (ending in direct + map, QoS 33)
│   └── ane_mode2_probe.swift    # Pure CoreAI mode-2 bonded-only probe with watchdog timeout
├── tests/
│   └── test_guard.py            # Decision logic: pass criteria, marker, lock, recovery (no ANE needed)
├── tools/
│   ├── boot_test.py             # Fresh-boot test: guard / control boots, LaunchAgent, report
│   ├── boot_series_*.sh         # Unattended series: boot-time runner, install, uninstall (sudo)
│   ├── build_warmup_mlmodel.py  # Generates cached synthetic dual-variant warmup_mlp.mlmodelc
│   └── build_mode2_probe.py     # Generates cached synthetic zero-weight bond_probe.aimodel
└── docs/
    ├── dual_ane_startup_guard.png
    └── APPLE_FEEDBACK.md        # Complete Apple Feedback Assistant report & captured kernel logs
```

## License

MIT (see [LICENSE](LICENSE))
