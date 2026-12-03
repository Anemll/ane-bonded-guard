#!/usr/bin/env python3
"""Generate a self-contained dual-variant (mode 0) Core ML .mlmodelc warmup model.

Architecture: Llama-3-8B TP=2 MLP shape: 4096 -> 7168 (gate, up) -> 4096 (~176 MB FP16)
with deterministic seeded weights (zero external checkpoints required).

On dual-ANE Apple M6 (h18g), compiling this model in mode 0 produces both single-ANE
and bonded dual-ANE variants; running the 4-stage warmup sequence in ane_bonded_warmup
transitions H1xANELoadBalancer into bonded dispatch on stock Full Security macOS 27.3.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types


def build(out_mlmodelc: Path, force: bool = False) -> Path:
    if out_mlmodelc.is_dir() and (out_mlmodelc / "model.mil").is_file() and not force:
        print(f"[build_warmup] cached: {out_mlmodelc}")
        return out_mlmodelc

    out_mlmodelc.parent.mkdir(parents=True, exist_ok=True)
    tmp_pkg = out_mlmodelc.with_suffix(".mlpackage")
    for p in (tmp_pkg, out_mlmodelc):
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)

    target = ct.target.macOS15
    rng = np.random.default_rng(0)

    def w(cout: int, cin: int) -> np.ndarray:
        return (rng.standard_normal((cout, cin, 1, 1)) * (1.0 / np.sqrt(cin))).astype(np.float16)

    H, F_HALF = 4096, 7168
    Wg = w(F_HALF, H)
    Wu = w(F_HALF, H)
    Wd = w(H, F_HALF)

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, H, 1, 1), dtype=types.fp16)], opset_version=target)
    def warmup_mlp(x):
        g = mb.conv(x=x, weight=Wg)
        u = mb.conv(x=x, weight=Wu)
        h = mb.mul(x=mb.silu(x=g), y=u)
        return mb.conv(x=h, weight=Wd, name="y")

    print(f"[build_warmup] converting dual-variant MLP ({H}->{F_HALF}->{H}, FP16) ...")
    model = ct.convert(
        warmup_mlp,
        convert_to="mlprogram",
        minimum_deployment_target=target,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    model.save(str(tmp_pkg))
    compiled = ct.models.utils.compile_model(str(tmp_pkg))
    shutil.copytree(compiled, out_mlmodelc)
    shutil.rmtree(tmp_pkg, ignore_errors=True)
    print(f"[build_warmup] wrote {out_mlmodelc}")
    return out_mlmodelc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path.home() / "Library/Caches/ane-bonded-guard/warmup_mlp.mlmodelc",
        help="Destination .mlmodelc directory",
    )
    ap.add_argument("--force", action="store_true", help="Rebuild even if cached")
    args = ap.parse_args()
    build(args.out.expanduser().resolve(), force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
