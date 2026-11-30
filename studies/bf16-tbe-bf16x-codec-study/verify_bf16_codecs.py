#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only exactness, compression, and adversarial verification for bf16x & GeoRefine TBE."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import random
import subprocess
import sys

STUDY_DIR = Path(__file__).resolve().parent
BUILD_DIR = Path("/tmp/siliquant_bf16_codec_build")


class Bf16xStats(ctypes.Structure):
    _fields_ = [
        ("raw_bytes", ctypes.c_uint64),
        ("packed_bytes", ctypes.c_uint64),
        ("num_tiles", ctypes.c_uint32),
        ("raw_tile_count", ctypes.c_uint32),
        ("bit_mismatches", ctypes.c_uint64),
        ("ok", ctypes.c_int32),
    ]


class TbeStats(ctypes.Structure):
    _fields_ = [
        ("raw_bytes", ctypes.c_uint64),
        ("packed_bytes", ctypes.c_uint64),
        ("bit_mismatches", ctypes.c_uint64),
        ("ok", ctypes.c_int32),
    ]


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _build_shared() -> Path:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run(["make", "compile-shared"], cwd=str(STUDY_DIR), env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    so_path = BUILD_DIR / "libbf16_codec.so"
    _req(so_path.is_file(), f"missing shared library {so_path}")
    return so_path


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_build_shared()))
    lib.bf16x_eval.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(Bf16xStats)]
    lib.bf16x_eval.restype = ctypes.c_int
    lib.tbe_eval.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint64, ctypes.POINTER(TbeStats)]
    lib.tbe_eval.restype = ctypes.c_int
    return lib


def run_self_test() -> dict[str, object]:
    """Run deterministic CPU exactness, compression ratio, and adversarial null/shape checks."""
    lib = _load_lib()
    rng = random.Random(20261130)

    # 1. Clustered-exponent BF16 matrix (models typical LLM weight exponent concentration)
    rows, cols = 64, 128
    n = rows * cols
    exps = [0x3F00, 0x3E80, 0x3E00, 0x3D80]
    arr = (ctypes.c_uint16 * n)()
    for i in range(n):
        sign = (rng.getrandbits(1) << 15)
        exp = exps[rng.randrange(len(exps))]
        mant = rng.getrandbits(7)
        arr[i] = sign | exp | mant

    bx = Bf16xStats()
    rc_bx = lib.bf16x_eval(arr, rows, cols, ctypes.byref(bx))
    _req(rc_bx == 0 and bx.ok == 1 and bx.bit_mismatches == 0, "bf16x clustered roundtrip failed")
    _req(bx.packed_bytes < bx.raw_bytes, "bf16x failed to compress clustered BF16")

    tb = TbeStats()
    rc_tb = lib.tbe_eval(arr, n, ctypes.byref(tb))
    _req(rc_tb == 0 and tb.ok == 1 and tb.bit_mismatches == 0, "tbe clustered roundtrip failed")
    _req(tb.packed_bytes < tb.raw_bytes, "tbe failed to compress clustered BF16")

    # 2. Adversarial high-entropy / NaN / Inf / subnormal / -0.0 patterns (must remain bit-exact)
    edge = (ctypes.c_uint16 * 256)()
    specials = [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x0001, 0x8001]
    for i in range(256):
        edge[i] = specials[i] if i < len(specials) else rng.getrandbits(16)
    bx_e = Bf16xStats()
    tb_e = TbeStats()
    _req(lib.bf16x_eval(edge, 8, 32, ctypes.byref(bx_e)) == 0 and bx_e.bit_mismatches == 0, "bf16x edge bit mismatch")
    _req(lib.tbe_eval(edge, 256, ctypes.byref(tb_e)) == 0 and tb_e.bit_mismatches == 0, "tbe edge bit mismatch")

    # 3. Fail-closed C ABI controls (null pointers / zero dimensions)
    _req(lib.bf16x_eval(None, 8, 32, ctypes.byref(bx_e)) != 0, "null src not rejected for bf16x")
    _req(lib.bf16x_eval(edge, 0, 32, ctypes.byref(bx_e)) != 0, "zero rows not rejected for bf16x")
    _req(lib.tbe_eval(None, 256, ctypes.byref(tb_e)) != 0, "null src not rejected for tbe")
    _req(lib.tbe_eval(edge, 0, ctypes.byref(tb_e)) != 0, "zero len not rejected for tbe")

    return {
        "study": "bf16-tbe-bf16x-codec-study",
        "overall_pass": True,
        "clustered_raw_bytes": int(bx.raw_bytes),
        "bf16x_packed_bytes": int(bx.packed_bytes),
        "tbe_packed_bytes": int(tb.packed_bytes),
        "bit_mismatches": 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU verification for bf16x and GeoRefine TBE")
    parser.add_argument("--self-test", action="store_true", help="Run CPU self-test and emit JSON")
    args = parser.parse_args(argv)
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
