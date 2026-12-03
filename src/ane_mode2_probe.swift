// ane_mode2_probe.swift
// Pure public CoreAI probe that compiles and runs a bonded-only (.aimodel) graph
// under MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 with a configurable TaskPriority and
// hard watchdog timeout (so a fresh-boot or background-QoS H1xANELoadBalancer
// livelock fails fast instead of hanging 100 s unless --timeout 120 is requested).
//
// Build:
//   xcrun swiftc -O src/ane_mode2_probe.swift -o bin/ane_mode2_probe
//
// Usage:
//   MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 ./bin/ane_mode2_probe <bond_probe.aimodel> \
//     [high|userInitiated|medium|utility|background] [--timeout <sec>] [--runs <n>]

import CoreAI
import Foundation

func usage() -> Never {
    fputs("Usage: ane_mode2_probe <bond_probe.aimodel> [userInitiated|high|medium|utility|background] [--timeout <sec>] [--runs <n>]\n", stderr)
    exit(2)
}

let args = CommandLine.arguments
if args.count < 2 { usage() }

let modelPath = args[1]
var prioName = "userInitiated"
var timeoutSec: Double = 20.0
var runs = 1

var idx = 2
while idx < args.count {
    let a = args[idx]
    if a == "--timeout", idx + 1 < args.count {
        timeoutSec = Double(args[idx + 1]) ?? 20.0
        idx += 2
    } else if a == "--runs", idx + 1 < args.count {
        runs = max(1, Int(args[idx + 1]) ?? 1)
        idx += 2
    } else if !a.hasPrefix("--") {
        prioName = a
        idx += 1
    } else {
        usage()
    }
}

let prio: TaskPriority
switch prioName {
case "high": prio = .high
case "userInitiated": prio = .userInitiated
case "medium": prio = .medium
case "utility": prio = .utility
case "background": prio = .background
default:
    fputs("Unknown priority: \(prioName)\n", stderr)
    exit(2)
}

let modeEnv = ProcessInfo.processInfo.environment["MPSGRAPH_ANE_BONDED_COMPILE_MODE"] ?? "(unset)"
print("[mode2-probe] model=\(URL(fileURLWithPath: modelPath).lastPathComponent) priority=\(prioName) MPSGRAPH_ANE_BONDED_COMPILE_MODE=\(modeEnv) timeout=\(Int(timeoutSec))s runs=\(runs)")
fflush(stdout)

let doneSem = DispatchSemaphore(value: 0)
var exitCode: Int32 = 1

Task.detached(priority: prio) {
    do {
        let t0 = CFAbsoluteTimeGetCurrent()
        let opts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let model = try await AIModel(contentsOf: URL(fileURLWithPath: modelPath), options: opts)
        guard let fn = try model.loadFunction(named: "main") else {
            fputs("[mode2-probe] ERROR: function 'main' not found\n", stderr)
            exitCode = 2
            doneSem.signal()
            return
        }
        let loadSec = CFAbsoluteTimeGetCurrent() - t0
        print(String(format: "[mode2-probe] specialized+loaded in %.2fs", loadSec))
        fflush(stdout)

        let arr = NDArray(scalars: [Float16](repeating: 0, count: 4096 * 64), shape: [1, 4096, 1, 64])

        // Start execution watchdog only after specialization/load completes so cold compile does not trip it.
        let runDone = DispatchSemaphore(value: 0)
        var timedOut = false
        DispatchQueue.global(qos: .userInteractive).async {
            if runDone.wait(timeout: .now() + timeoutSec) == .timedOut {
                timedOut = true
                fputs(String(format: "[mode2-probe] TIMEOUT after %.1fs during fn.run() (likely H1xANELoadBalancer mode=2 livelock)\n", timeoutSec), stderr)
                fflush(stderr)
                exit(124)
            }
        }

        var lastMs: Double = 0
        for r in 1...runs {
            var inputs = InferenceFunction.Inputs()
            inputs.insert(arr, for: "x")
            let t1 = CFAbsoluteTimeGetCurrent()
            _ = try await fn.run(inputs: inputs)
            lastMs = (CFAbsoluteTimeGetCurrent() - t1) * 1000.0
            print(String(format: "[mode2-probe] run %d/%d OK in %.2f ms", r, runs, lastMs))
            fflush(stdout)
        }
        runDone.signal()
        if !timedOut {
            exitCode = 0
        }
    } catch {
        fputs("[mode2-probe] ERROR: \(error)\n", stderr)
        fflush(stderr)
        exitCode = 1
    }
    doneSem.signal()
}

doneSem.wait()
exit(exitCode)
