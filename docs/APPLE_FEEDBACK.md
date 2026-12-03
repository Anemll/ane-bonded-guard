# Apple Feedback Assistant Bug Report

## Suggested Feedback Fields

- **Title:** `CoreAI / AppleH16ANEInterface: bonded-only compiled ANE model (MPSGRAPH_ANE_BONDED_COMPILE_MODE=2) hangs for 100 s instead of failing or running bonded, and leaks pending request until reboot`
- **Area / Component:** macOS -> Core AI / Core ML / Apple Neural Engine (`AppleH16ANEInterface`, `H1xANELoadBalancer`, `MPSGraph`)
- **Type:** Incorrect/Unexpected Behavior
- **Standalone Reproducer Repo:** https://github.com/Anemll/ane-bonded-guard

---

## Description (Ready to Paste)

### Summary

On Apple M6 (`h18g`, dual-ANE, 32 ANE cores), using **100% public Core AI (`AIModel` + `InferenceFunction.run()`)** on **stock Full Security macOS 27.3** (SIP enabled, no private APIs required to reproduce), a **compiled ANE model** built with `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2` (bonded-only dual-ANE variant) hits two kernel scheduler bugs in `AppleH16ANEInterface` (`H1xANELoadBalancer::determineProcedureVariant` / `schedule`):

1. **100 s hang (livelock) instead of running bonded or failing fast:**
   Whenever `H1xANELoadBalancer` decides it wants a single-ANE variant for a request against a bonded-only compiled ANE model, it fails to find a single-ANE variant, logs:
   ```text
   [ERROR] : determineProcedureVariant: Failed to query execution time for single ane variant from local database, falling back to stats embedded in the mach-o
   [ERROR] : schedule: not able to select correct variant for request
   : ANE_CheckForPendingRequests: queuePendingRequests sent 0 requests but ready requests exist - scheduling fast retry in 5 ms
   ```
   and retries every **5 ms for 100 seconds** until failing with:
   ```text
   ANEProgramProcessRequestDirect() Failed with status=0xf : statusType=0x9: Request cancelled
   ```
   In theory, when a compiled ANE model contains only a dual-ANE bonded variant, the scheduler should either execute the available bonded variant once both ANEs are free (for foreground QoS) or fail fast immediately with an error if policy forbids bonded execution — never hang for 100 seconds.

2. **Kernel pending-request leak until reboot:**
   Even after the 100 s timeout (`status=0xf : statusType=0x9`) and client exit, the rejected request frequently remains stuck in `AppleH16ANEInterface`'s ready queue permanently, repeating `schedule: not able to select correct variant for request` every **5 ms indefinitely** (~2,000 kernel log lines/sec) and preventing `ANE0` and `ANE1` from power-gating until the Mac is rebooted.

### Why We Compile with `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2`

On Apple M6 (dual-ANE), compiling large multi-entry Core AI LLM models with default `mode=0` embeds **both** single-ANE and bonded dual-ANE variants inside each compiled ANE model. This nearly **doubles wired ANE memory** (for example, ~1.09 GB vs ~0.64 GB per chunk, or ~28.5 GB vs ~17 GB across a 27B parameter LLM), which prevents large models from fitting on 16 GB / 24 GB M6 Macs and causes ANE placement failures on large multi-context graphs. Compiling with `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2` emits only the dual-ANE bonded variant, cutting wired memory nearly in half while keeping full dual-ANE throughput.

### Environment

Verified on **two independent Apple M6 Mac minis** (`h18g`, 2 ANE engines, 32 ANE cores, `ANEDevicePropertyBondedModeSupported = 1`):

1. **Machine A (M6 Mac mini, 32 GB):** `macOS 27.3 Beta 2 (26C5047e)`, `Darwin 27.3.0`, `xnu-13432.60.70.0.3~25/RELEASE_ARM64_T8152`
2. **Machine B (M6 Mac mini, 24 GB, 100% stock):** Tested on both `26C5047e` and `26C5056a` (`xnu-13432.61.2~18/RELEASE_ARM64_T8152`) — **Full Security**, **SIP enabled** (`csrutil status` = `enabled`), no AuxKC, `rdma_ctl` disabled, fresh `/Library/Caches/com.apple.aned` and `~/Library/Caches/coreai-cache`.

### Observed Triggers (Public Core AI API)

| Trigger | QoS | `mode=0` (both variants) | `mode=2` (bonded-only compiled ANE model) |
|---|---|---|---|
| Idle M6 after ANE load balancer has warmed up | `high` (25), `userInitiated` (25), `medium` (21), `utility` (17) | Pass (runs bonded `Using Bonded NID`) | **Pass** (runs bonded `Using Bonded NID`, ~9 ms on synthetic probe) |
| **`TaskPriority.background`** | `background` (9) | Pass (falls back to single-ANE) | **100% deterministic 100 s hang + leaked retry loop** |
| **Higher-QoS single-ANE contention** (`QoS=33` on 1 ANE) | `userInitiated` (25) | Pass (falls back to single-ANE) | **Triggers `schedule: not able to select correct variant for request`** while the other ANE is busy |
| **Fresh boot** on both `26C5047e` and stock Full Security `26C5056a` (even idle at `userInitiated`, QoS 25) | `userInitiated` (25) / `default` (21) | Pass (starts single-ANE, then transitions to bonded) | **Reproduced 5/5 times across clean reboots: 100 s timeout + leaked 5 ms retry loop until reboot.** Running a small `mode=0` (dual-variant) warmup sequence ending in `direct + map` at `userInteractive` (QoS 33) transitions `H1xANELoadBalancer` into bonded dispatch, immediately unblocking even an actively hung `mode=2` process and keeping `mode=2` working until the next reboot. |

### Minimal Standalone Public-API Reproducer (No Model Weights Required)

Full standalone reproducer repo: https://github.com/Anemll/ane-bonded-guard

#### Step 1: Generate a zero-weight `.aimodel` (PyTorch + `coreai-torch`)

See [tools/build_mode2_probe.py](https://github.com/Anemll/ane-bonded-guard/blob/main/tools/build_mode2_probe.py) (builds a 6-conv FP16 `.aimodel` in ~3 s that compiles to dual-ANE bonded on M6):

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

out = Path("bond_probe.aimodel")
m = BondProbe().eval().half()
x = torch.zeros(1, 4096, 1, 64, dtype=torch.float16)
conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
ep = torch.export.export(m, (x,), strict=False).run_decompositions(coreai_torch.get_decomp_table())
conv.add_exported_program(ep, input_names=["x"], output_names=["y"], entrypoint_name="main")
prog = conv.to_coreai()
prog.optimize()
shutil.rmtree(out, ignore_errors=True)
prog.save_asset(out)
```

#### Step 2: Run with public `CoreAI` (`src/ane_mode2_probe.swift`)

```bash
xcrun swiftc -O src/ane_mode2_probe.swift -o bin/ane_mode2_probe

# 1. Deterministic hang repro on any M6 (public CoreAI TaskPriority.background):
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 ./bin/ane_mode2_probe bond_probe.aimodel background --timeout 120
# Hangs 100 s -> ANEProgramProcessRequestDirect() Failed with status=0xf : statusType=0x9: Request cancelled

# 2. Fresh-boot userInitiated repro (stock Full Security macOS 27.3 26C5047e / 26C5056a):
# Reboot M6, wait 1-3 min after login, run:
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 ./bin/ane_mode2_probe bond_probe.aimodel userInitiated --timeout 120
# Hangs 100 s with the exact same kernel error even at qos=25 (userInitiated).

# 3. Inspect kernel log (including leaked 5 ms retry loop after client exits):
/usr/bin/log show --last 10s --predicate 'senderImagePath CONTAINS "AppleH16ANEInterface"'
```

### Captured Kernel Logs (Stock Full Security `26C5056a`, `userInitiated` QoS 25)

Continuing **after** the client timed out at 100 s and exited:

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

### Expected Behavior

1. When a compiled ANE model contains **only** a dual-ANE bonded variant (`MPSGRAPH_ANE_BONDED_COMPILE_MODE=2`), `H1xANELoadBalancer::determineProcedureVariant` / `schedule` should execute the available bonded variant once both ANE engines are free (including immediately after boot for foreground QoS), **or fail fast immediately with a clear error** when QoS/policy forbids bonded execution — never hang for 100 seconds in a 5 ms retry livelock.
2. When a pending request is cancelled (`status=0xf : statusType=0x9`) or its owning client exits, `AppleH16ANEInterface` must immediately remove the request from its ready queue so it does not spin every 5 ms and prevent ANE power-gating until reboot.
