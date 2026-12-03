# Apple Feedback Assistant Bug Report

## Suggested Feedback Fields

- **Standalone Reproducer & Workaround Repo:** https://github.com/Anemll/ane-bonded-guard
- **Title:** `AppleH16ANEInterface: bonded-only HWX (MPSGRAPH_ANE_BONDED_COMPILE_MODE=2) livelocks in schedule: not able to select correct variant for request (100 s timeout) and leaks pending request in kernel retry loop`
- **Area / Component:** Core AI / Apple Neural Engine (`AppleH16ANEInterface`, `H1xANELoadBalancer`, `MPSGraph`)
- **Type:** Incorrect / Unexpected Behavior (Kernel driver livelock & resource leak)
- **Reproducibility:**
  - **100% deterministic** via `TaskPriority.background` (`qos=9`) on any bonded-only (`mode=2`) model
  - **Reproducible** at `TaskPriority.userInitiated` (`qos=25`) under higher-QoS ANE contention and within 2-5 minutes after reboot on stock Full Security macOS 27.3 (`26C5047e` and `26C5056a`)

---

## Environment

Verified on **two independent Apple M6 Mac minis** (`h18g`, 2 ANE engines, 32 ANE cores total, `ANEDevicePropertyBondedModeSupported = 1`):

1. **Machine A (`m6`, 32 GB):**
   - `macOS 27.3 Beta 2 (26C5047e)`
   - Kernel: `Darwin 27.3.0`, `xnu-13432.60.70.0.3~25/RELEASE_ARM64_T8152`
2. **Machine B (`m6b`, 24 GB, 100% stock):**
   - Tested on both `macOS 27.3 (26C5047e)` and `macOS 27.3 (26C5056a)` (`xnu-13432.61.2~18/RELEASE_ARM64_T8152`)
   - **Full Security**, **SIP enabled** (`csrutil status` = `enabled`), **no AuxKC**, **`rdma_ctl` disabled**, fresh `/Library/Caches/com.apple.aned` and `~/Library/Caches/coreai-cache`

---

## Summary

On Apple M6 (`h18g`, dual-ANE), when a Core AI / MPSGraph model is compiled with `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2` (which passes `--fdisable-bonded-networks=false --enable-nonbonded-networks=false` to `ANEC`, emitting **only** the dual-ANE bonded procedure variant to halve wired HWX memory for large LLMs), `AppleH16ANEInterface` (`H1xANELoadBalancer::determineProcedureVariant` / `schedule`) has **two distinct bugs**:

1. **Scheduler livelock (100 s hang instead of scheduling the bonded variant or failing fast):**
   Whenever `determineProcedureVariant` decides that a request should not use the dual-ANE bonded variant and instead wants a single-ANE variant, it fails to find a single-ANE variant in the bonded-only Mach-O, logs:
   ```text
   [ERROR] : determineProcedureVariant: Failed to query execution time for single ane variant from local database, falling back to stats embedded in the mach-o
   [ERROR] : schedule: not able to select correct variant for request
   : ANE_CheckForPendingRequests: queuePendingRequests sent 0 requests but ready requests exist - scheduling fast retry in 5 ms
   ```
   and spins every **5 ms for 100 seconds** until the request is cancelled with:
   ```text
   ANEProgramProcessRequestDirect() Failed with status=0xf : statusType=0x9: Request cancelled
   ```

2. **Kernel pending-request leak after cancellation / client exit (persists until reboot):**
   Even after the client times out cleanly at 100 s (`status=0xf : statusType=0x9`) and exits, the rejected request frequently remains stuck in `AppleH16ANEInterface`'s ready queue permanently, repeating `schedule: not able to select correct variant for request` and `Program prepare Done for ANEId:0/1` every **5 ms indefinitely** (approx. 2,000 kernel log lines/sec) and preventing `ANE0` and `ANE1` from powering off (`power_off_hardware_gated`) until reboot.

---

## Why `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2` Matters

On M6, large multi-entry Core AI models compiled with default `mode=0` embed both single-ANE and bonded variants, roughly doubling wired HWX memory (e.g., 1.09 GB vs 0.64 GB per chunk, or approx. 28.5 GB vs 17 GB across a 27B model) and failing ANE placement on some large multi-context graphs. `mode=2` cuts wired memory nearly in half while maintaining full dual-ANE bonded throughput.

---

## Observed Triggers

| Trigger | QoS | Result on `mode=0` (both variants) | Result on `mode=2` (bonded-only) |
|---|---|---|---|
| Idle system (`m6`, `26C5047e`, up >1h) | `high` (25), `userInitiated` (25), `medium` (21), `utility` (17) | Pass (runs bonded `Using Bonded NID`) | **Pass** (runs bonded `Using Bonded NID`, 8.9 ms on synthetic probe, 4.96-20.9 ms on real LLM chunks) |
| **`TaskPriority.background`** | **`background` (9)** | Pass (falls back to single-ANE) | **100% deterministic livelock (100 s timeout)** |
| **Higher-QoS contention on 1 ANE** (`QoS=33` single-ANE workload running concurrently) | `userInitiated` (25) | Pass (falls back to single-ANE) | **Triggers `schedule: not able to select correct variant for request`** on every retry while the other ANE is busy |
| **Fresh boot (before `H1xANELoadBalancer` warms up / transitions)** on both `26C5047e` and `26C5056a` (even with ANE idle and low load) | `userInitiated` (25) / `default` (21) | Pass (starts slower, then transitions to bonded) | **100% deterministic 100 s timeout + leaked 5 ms retry loop until reboot** (verified across 5 clean reboots on `m6` and stock Full Security `m6b`). **Instantly unblocks mid-hang** (verified 3/3 times on `26C5056a` even at `up 1 min`, `load 19.49`) the exact moment a dual-variant model runs approx. 75-100 evaluations culminating in `doEvaluateDirectWithModel` + `mapIOSurfaces(cacheInference: YES)` at `qos=33` (`userInteractive`); once unlocked, `mode=2` continues working indefinitely until the next reboot! |

### Bisect Proof of Fresh-Boot Driver State Transition (Stock Full Security `26C5056a`)

Running an instrumented mode-0 benchmark (see [src/ane_bonded_warmup.m](https://github.com/Anemll/ane-bonded-guard/blob/main/src/ane_bonded_warmup.m)) against a hung `mode=2` `userInitiated` process (`pid 914`) at `up 1 min` (`load 19.49`):

```text
-- path and QoS (unmapped IOSurfaces), 25 calls/row on dual-variant tp2_mlp_8b.mlmodelc
  aned evaluate, qos default         median   1584.4 us   (still hung)
  direct, qos default                median   1583.8 us   (still hung)
-- mapIOSurfaces(cacheInference) ok
  aned evaluate +map                 median   1623.4 us   (still hung)
  direct +map, qos userInteractive   median   1395.2 us   (p10 1373.0 us -> p90 1582.8 us: transitions mid-row!)

>>> !!! UNLOCKED RIGHT AFTER: direct +map, qos userInteractive !!! <<<

=== test_qos output ===
[userInitiated] loaded in 0.10s
[userInitiated] RUN OK in 2982.22 ms
```

Notice the latency drop on the dual-variant model itself (`1623 us` -> `1373 us` -> `1228 us`) at the exact row where `H1xANELoadBalancer` unlocked bonded dispatch for the hung `mode=2` process. Isolated single-shot calls (1 call each of `via_aned`, `map_iosurf`, `qos9`/`17`/`25`, `kANEFProcedureVariantHint`, `kANEFEnablePowerSavingKey`, `kANEFAneInstanceHint`, `beginRealTimeTask`, `setPerfStatsMask`, or 25 unmapped `qos=33` calls) did **not** trigger the transition; only the sustained sequence culminating in `direct +map, qos userInteractive` did.

---

## Minimal Standalone Reproducer (No Model Weights Required)

Tested and verified on Apple M6 (`26C5047e`): builds a 768 MB random-weight 6-conv `.aimodel` in 3 s that compiles to dual-ANE bonded (`Using Bonded NID`).

### Step 1: Generate `bond_repro.aimodel` (PyTorch + `coreai-torch`)

Standalone script in [tools/build_mode2_probe.py](https://github.com/Anemll/ane-bonded-guard/blob/main/tools/build_mode2_probe.py):

```python
import shutil
from pathlib import Path
import torch
import torch.nn as nn
import coreai_torch

class BondProbe(nn.Module):
    def __init__(self, c=4096, h=16384):
        super().__init__()
        self.c1 = nn.Conv2d(c, h, 1, bias=False)
        self.c2 = nn.Conv2d(h, c, 1, bias=False)
        self.c3 = nn.Conv2d(c, h, 1, bias=False)
        self.c4 = nn.Conv2d(h, c, 1, bias=False)
        self.c5 = nn.Conv2d(c, h, 1, bias=False)
        self.c6 = nn.Conv2d(h, c, 1, bias=False)

    def forward(self, x):
        x = x + self.c2(torch.relu(self.c1(x)))
        x = x + self.c4(torch.relu(self.c3(x)))
        x = x + self.c6(torch.relu(self.c5(x)))
        return x

m = BondProbe().eval().half()
x = torch.zeros(1, 4096, 1, 64, dtype=torch.float16)
conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
ep = torch.export.export(m, (x,), strict=False).run_decompositions(coreai_torch.get_decomp_table())
conv.add_exported_program(ep, input_names=["x"], output_names=["y"], entrypoint_name="main")
prog = conv.to_coreai()
prog.optimize()
out = Path("bond_repro.aimodel")
shutil.rmtree(out, ignore_errors=True)
prog.save_asset(out)
```

### Step 2: Compile and run Swift CoreAI test (`repro_bonded2.swift`)

Standalone Swift probe in [src/ane_mode2_probe.swift](https://github.com/Anemll/ane-bonded-guard/blob/main/src/ane_mode2_probe.swift):

```swift
import CoreAI
import Foundation

let args = CommandLine.arguments
let path = args[1]
let prioName = args[2]
let prio: TaskPriority = switch prioName {
case "high": .high
case "userInitiated": .userInitiated
case "medium": .medium
case "utility": .utility
case "background": .background
default: .userInitiated
}

let sem = DispatchSemaphore(value: 0)
Task.detached(priority: prio) {
    do {
        let t0 = CFAbsoluteTimeGetCurrent()
        let opts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let model = try await AIModel(contentsOf: URL(fileURLWithPath: path), options: opts)
        guard let fn = try model.loadFunction(named: "main") else { exit(2) }
        print(String(format: "[%@] specialized+loaded in %.2fs", prioName, CFAbsoluteTimeGetCurrent() - t0))
        fflush(stdout)

        var inputs = InferenceFunction.Inputs()
        inputs.insert(NDArray(scalars: [Float16](repeating: 0, count: 4096 * 64), shape: [1, 4096, 1, 64]), for: "x")

        let t1 = CFAbsoluteTimeGetCurrent()
        _ = try await fn.run(inputs: inputs)
        print(String(format: "[%@] run() succeeded in %.2f ms", prioName, (CFAbsoluteTimeGetCurrent() - t1) * 1000))
    } catch {
        print("[\(prioName)] ERROR: \(error)")
        exit(1)
    }
    sem.signal()
}
sem.wait()
```

### Step 3: Reproduce

```bash
xcrun swiftc -O repro_bonded2.swift -o repro_bonded2

# 1. Baseline (on settled idle M6): compiles bonded-only HWX and runs dual-ANE bonded cleanly
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 ./repro_bonded2 bond_repro.aimodel userInitiated
# Verified output:
#   [userInitiated] specialized+loaded in 1.18s
#   [userInitiated] run() succeeded in 8.86 ms
# Kernel log confirms:
#   buildFirmwareRequest: Using Bonded NID:9
#   processDeviceEvent: Request completed by ANE:0. Requires other ANE to complete for this Bonded request 3 1

# 2. Deterministic livelock repro (same HWX, background QoS):
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 ./repro_bonded2 bond_repro.aimodel background
# Hangs 100s -> ANEProgramProcessRequestDirect() Failed with status=0xf : statusType=0x9: Request cancelled

# 3. Post-boot userInitiated repro (stock Full Security macOS 27.3 26C5047e / 26C5056a):
# Reboot M6, wait 2-5 min after login, run:
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 ./repro_bonded2 bond_repro.aimodel userInitiated
# Hangs 100s with the exact same kernel error even at qos=25 (userInitiated).

# 4. Observe kernel log (including leaked 5 ms retry loop after client exits):
/usr/bin/log show --last 10s --predicate 'senderImagePath CONTAINS "AppleH16ANEInterface"'
```

---

## Captured Kernel Logs (Stock Full Security `26C5056a`)

Observed on `m6b` (`macOS 27.3 26C5056a`, `SIP enabled`, `NO AUXKC`, `rdma_ctl disabled`) at `qos=25` (`userInitiated`), continuing **after** `test_qos` exited from its 100 s timeout:

```text
2026-12-02 14:30:14.209786-0800 0x1255 Error   kernel: (AppleH16ANEInterface) [ERROR] : schedule: not able to select correct variant for request
2026-12-02 14:30:14.209787-0800 0x1255 Error   kernel: (AppleH16ANEInterface) [ERROR] : determineProcedureVariant: Failed to query execution time for single ane variant from local database, falling back to stats embedded in the mach-o
2026-12-02 14:30:14.209788-0800 0x1255 Error   kernel: (AppleH16ANEInterface) [ERROR] : schedule: not able to select correct variant for request
2026-12-02 14:30:14.209790-0800 0x1255 Default kernel: (AppleH16ANEInterface) : dartMap: dartMap request type=4 resources=9 mapResidency=0x3 uANE=0
2026-12-02 14:30:14.209792-0800 0x1255 Default kernel: (AppleH16ANEInterface) : operator(): Creating program for programHandle: 0xe4f
2026-12-02 14:30:14.209793-0800 0x1255 Default kernel: (AppleH16ANEInterface) : operator(): Program prepare Done for ANEId:0 programId:0
2026-12-02 14:30:14.209794-0800 0x1255 Default kernel: (AppleH16ANEInterface) : operator(): Creating program for programHandle: 0xe4f
2026-12-02 14:30:14.209795-0800 0x1255 Default kernel: (AppleH16ANEInterface) : operator(): Program prepare Done for ANEId:1 programId:0
2026-12-02 14:30:14.209800-0800 0x1255 Default kernel: (AppleH16ANEInterface) : ANE_CheckForPendingRequests: queuePendingRequests sent 0 requests but ready requests exist - scheduling fast retry in 5 ms
```

---

## Expected Behavior

1. When a loaded HWX contains **only** a bonded procedure variant (`--enable-nonbonded-networks=false`), `H1xANELoadBalancer::determineProcedureVariant` / `schedule` should select the available bonded variant once both ANE engines are free (rather than rejecting the request forever because no single-ANE variant exists), **or** return a clear immediate error if policy forbids bonded execution for that QoS.
2. When a pending request is cancelled (`status=0xf : statusType=0x9`) or its owning client exits / calls `ANE_ProgramDestroy`, `AppleH16ANEInterface` must immediately remove the request from its pending/ready queue so it does not spin every 5 ms and prevent ANE power-gating until reboot.

---

## Attachments to Include When Filing

- `sysdiagnose` captured while the 5 ms retry loop is active (or right after a 100 s timeout)
- `build_repro_model.py` and `repro_bonded2.swift`
- Optional: `/usr/bin/log show --last 5m --predicate 'senderImagePath CONTAINS "AppleH16ANEInterface" OR process == "aned"'` excerpt
