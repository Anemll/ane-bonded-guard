#!/usr/bin/env python3
"""Generate a minimal zero-weight Core AI .aimodel probe that compiles to dual-ANE bonded HWX.

Architecture: 6 x 1x1 conv2d layers (4096 -> 16384 -> 4096 x 3 blocks, ~768 MB FP16)
with no external weights required. Compiles in ~3 s via coreai-torch and executes in
~9 ms as a bonded-only dual-ANE program (Using Bonded NID) under
MPSGRAPH_ANE_BONDED_COMPILE_MODE=2 on Apple M6 (h18g).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn
import coreai_torch


class BondProbe(nn.Module):
    def __init__(self, c: int = 4096, h: int = 16384):
        super().__init__()
        self.c1 = nn.Conv2d(c, h, 1, bias=False)
        self.c2 = nn.Conv2d(h, c, 1, bias=False)
        self.c3 = nn.Conv2d(c, h, 1, bias=False)
        self.c4 = nn.Conv2d(h, c, 1, bias=False)
        self.c5 = nn.Conv2d(c, h, 1, bias=False)
        self.c6 = nn.Conv2d(h, c, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.c2(torch.relu(self.c1(x)))
        x = x + self.c4(torch.relu(self.c3(x)))
        x = x + self.c6(torch.relu(self.c5(x)))
        return x


def build(out_aimodel: Path, force: bool = False) -> Path:
    if out_aimodel.is_dir() and not force:
        print(f"[build_probe] cached: {out_aimodel}")
        return out_aimodel

    out_aimodel.parent.mkdir(parents=True, exist_ok=True)
    if out_aimodel.exists():
        shutil.rmtree(out_aimodel, ignore_errors=True)

    print(f"[build_probe] exporting 6-conv BondProbe to {out_aimodel} ...")
    torch.manual_seed(0)
    m = BondProbe().eval().half()
    x = torch.zeros(1, 4096, 1, 64, dtype=torch.float16)
    conv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    ep = torch.export.export(m, (x,), strict=False).run_decompositions(
        coreai_torch.get_decomp_table()
    )
    conv.add_exported_program(ep, input_names=["x"], output_names=["y"], entrypoint_name="main")
    prog = conv.to_coreai()
    prog.optimize()
    prog.save_asset(out_aimodel)
    sz = sum(p.stat().st_size for p in out_aimodel.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"[build_probe] wrote {out_aimodel} ({sz:.1f} MB)")
    return out_aimodel


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path.home() / "Library/Caches/ane-bonded-guard/bond_probe.aimodel",
        help="Destination .aimodel directory",
    )
    ap.add_argument("--force", action="store_true", help="Rebuild even if cached")
    args = ap.parse_args()
    build(args.out.expanduser().resolve(), force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
