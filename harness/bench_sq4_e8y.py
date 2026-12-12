# SPDX-License-Identifier: Apache-2.0
"""Compare packed inference with dense projections, one layer at a time."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from siliquant.siliquant_e8y_runtime import SiliQuantE8YLinear, _native, unpack_sq4_e8y

SHAPES = ((4096, 4096), (12288, 4096), (4096, 12288), (2560, 10240))


def synthetic(m, k, seed):
    rng = np.random.default_rng(seed)
    p = rng.integers(0, 256, (m, k // 256, 144), dtype=np.uint8)
    p[..., :4] = rng.uniform(0.005, 0.04, (*p.shape[:2], 1)).astype("<f4").view("u1")
    groups = p[..., 16:].reshape(*p.shape[:2], 32, 4)
    folded = np.bitwise_xor.reduce(groups, axis=-1)
    groups[..., 0] ^= (folded ^ (folded >> 4)) & 1
    inv = rng.uniform(0.5, 1.5, k).astype(np.float16)
    return torch.from_numpy(p), torch.from_numpy(inv)


def locate(roots):
    """Index only headers. Read a single matching tensor pair on demand."""
    found = {}
    for root in roots:
        for path in sorted(root.glob("model*.safetensors")):
            with safe_open(path, framework="pt", device="cpu") as sf:
                for key in sorted(sf.keys()):
                    if key.endswith(".weight_e8y"):
                        m, n, _ = sf.get_slice(key).get_shape()
                        found.setdefault((m, n * 256), (path, key))
    return found


def read_pair(path, key, rows=None):
    with safe_open(path, framework="pt", device="cpu") as sf:
        return (
            sf.get_slice(key)[:rows],
            sf.get_tensor(key.removesuffix("weight_e8y") + "col_inv_scale"),
        )


def timed(ops, device, repeats):
    """Warm up JITs, then interleave the three projections to limit time-order bias."""

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for fn in ops:
        fn()
    sync()
    samples = [[] for _ in ops]
    for trial in range(repeats):
        for j in range(len(ops)):
            i = (trial + j) % len(ops)
            start = perf_counter()
            ops[i]()
            sync()
            samples[i].append((perf_counter() - start) * 1000)
    return tuple(map(median, samples))


def dense_oracle(p, inv, rows):
    if not rows:
        return unpack_sq4_e8y(p, inv, torch.float32)[0]
    w = torch.empty((len(p), len(inv)), dtype=torch.float32)
    for tile, dest in zip(p.split(rows), w.split(rows)):
        dest.copy_(unpack_sq4_e8y(tile, inv, torch.float32)[0])
    return w


def report(**record):
    print(json.dumps(record, sort_keys=True, allow_nan=False), flush=True)


def compare(p, inv, name, args):
    device = torch.device(args.device)
    m, k = len(p), len(inv)
    backend = "triton" if device.type == "cuda" else "cpu"
    layer = SiliQuantE8YLinear(p, inv, backend=backend, isa=args.isa).to(device)
    torch.set_num_threads(args.threads[0])
    start = perf_counter()
    weight = dense_oracle(p, inv, args.chunk_rows)
    rounded = weight.bfloat16()
    unpack_ms = (perf_counter() - start) * 1000
    report(layer=name, m=m, k=k, unpack_once_ms=unpack_ms, chunk_rows=args.chunk_rows)
    weight, rounded = weight.to(device), rounded.to(device)
    compat = None
    if args.compat:
        compat = SiliQuantE8YLinear(p, inv, backend="reference", verify=False).to(device)
    generator = torch.Generator().manual_seed(args.seed)
    failures = 0
    for b in args.batches:
        x = torch.randn(b, k, generator=generator).to(device)
        xb = x.bfloat16()
        ref, ref_bf = F.linear(x, weight), F.linear(xb, rounded)
        fp_err = (layer(x) - ref).abs().max().item()
        got = layer(xb)
        bad = (got != ref_bf).sum().item()
        compat_bad = None if compat is None else (compat(xb) != ref_bf).sum().item()
        report(
            m=m,
            k=k,
            b=b,
            max_abs_fp32=fp_err,
            bf16_unequal=bad,
            bf16_elements=ref.numel(),
            compat_unequal=compat_bad,
            max_abs_bf16=(got.float() - ref_bf.float()).abs().max().item(),
        )
        failures += int(fp_err > 1e-5 or bool(compat_bad) or (args.require_exact_bf16 and bad > 0))
        if b not in args.time_batches:
            continue
        for threads in args.threads:
            torch.set_num_threads(threads)
            layer.threads = threads
            fused, fp, bf = timed(
                (partial(layer, xb), partial(F.linear, x, weight), partial(F.linear, xb, rounded)),
                device,
                args.repeats,
            )
            report(
                m=m,
                k=k,
                b=b,
                threads=threads,
                fused_ms=fused,
                fp32_ms=fp,
                bf16_ms=bf,
                packed_GBs=p.numel() / fused / 1e6,
                fp32_GBs=4 * m * k / fp / 1e6,
                bf16_GBs=2 * m * k / bf / 1e6,
                speedup_fp32=fp / fused,
                speedup_bf16=bf / fused,
                unpack_to_fused_ratio=unpack_ms / fused,
            )
        torch.set_num_threads(args.threads[0])
        layer.threads = args.threads[0]
    return failures


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--model-dir", action="append", type=Path, default=[])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 3, 4, 8, 32, 128])
    parser.add_argument("--time-batches", type=int, nargs="*", default=[1, 32])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--threads", type=int, nargs="+", default=[1])
    parser.add_argument("--isa", type=int, choices=range(4), default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--chunk-rows", type=int, default=0, help="Bound temporary memory of the dense oracle"
    )
    parser.add_argument("--rows", type=int, help="Read only the first N rows of each projection")
    parser.add_argument(
        "--compat", action="store_true", help="Also check the tiled BF16 compatibility backend"
    )
    parser.add_argument(
        "--require-exact-bf16", action="store_true", help="Fail on any fused BF16 difference"
    )
    args = parser.parse_args()
    if min(args.repeats, *args.batches, *args.threads) < 1 or args.chunk_rows < 0:
        parser.error("Expected positive repeats, batch and thread counts, and nonnegative chunk rows")
    if args.rows is not None and args.rows < 1:
        parser.error("Expected a positive row count")
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        report(device=torch.cuda.get_device_name(), torch=torch.__version__)
    else:
        if _native() is None:
            parser.error("Run make e8y before benchmarking the CPU")
        report(device="cpu", isa=args.isa or _native().sq4_e8y_isa(), torch=torch.__version__)
    found = locate(args.model_dir)
    failures = tested = 0
    for m, k in SHAPES:
        if args.model_dir:
            if (m, k) not in found:
                continue
            path, name = found[m, k]
            p, inv = read_pair(path, name, args.rows)
        else:
            name = "synthetic"
            p, inv = synthetic(args.rows or m, k, args.seed)
        failures += compare(p, inv, name, args)
        tested += 1
        del p, inv
    if not tested:
        parser.error("No matching SQ4_E8Y projections")
    if failures:
        raise SystemExit(f"{failures} numerical checks exceeded tolerance")


if __name__ == "__main__":
    main()
