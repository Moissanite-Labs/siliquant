# SPDX-License-Identifier: Apache-2.0
"""Compile every SQ4_E8Y CUDA tile offline or run the kernels on the CPU interpreter."""

import os
import sys
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from siliquant import sq4_e8y_triton as kernels


def compile_cuda(sm):
    def check(fn, args, constants, warps):
        signature = dict(zip(fn.arg_names, args))
        signature.update(dict.fromkeys(constants, "constexpr"))
        attrs = {(i,): [["tt.divisibility", 16]] for i, ty in enumerate(args) if ty.startswith("*")}
        src = ASTSource(fn, signature=signature, constexprs=constants, attrs=attrs)
        program = triton.compile(
            src, target=GPUTarget("cuda", sm, 32), options={"num_warps": warps, "num_stages": 1}
        )
        if not program.asm["cubin"]:
            raise RuntimeError(f"Empty sm{sm} binary for {fn.__name__}")
        print(f"sm{sm} {fn.__name__} {constants} shared={program.metadata.shared} B")

    check(kernels._transform, ["*fp32"] * 3, {"K": 4096, "BLOCK": 256}, 1)
    args = ["*fp32", "*u8", "*fp32"]
    for config in kernels._decode.configs:
        for b in (1, 8):
            check(
                kernels._decode.fn,
                args,
                dict(B=b, M=4096, K=12288, SPLITS=6, BATCH=b, **config.kwargs),
                config.num_warps,
            )
    for config in kernels._prefill.configs:
        check(
            kernels._prefill.fn, args + ["i32"], dict(M=2560, K=10240, **config.kwargs), config.num_warps
        )


def interpret():
    import torch

    from siliquant.siliquant_e8y_runtime import transform_activations, unpack_sq4_e8y

    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(271828)
    m, k, b = 19, 768, 17
    packed = torch.randint(256, (m, k // 256, 144), generator=g, dtype=torch.uint8)
    packed[..., :4] = (torch.rand((m, k // 256, 1), generator=g) * 0.1).view(torch.uint8)
    packed[0, 0, :4] = 0
    packed[1, 0, 4:12] = 0
    packed[2, 0, 15] = 128
    data = packed[..., 16:].view(m, k // 256, 32, 4)
    data[..., 0] ^= ((data ^ (data >> 4)).sum(-1) & 1).byte()
    inv = torch.rand(k, generator=g) + 0.5
    weight, errors = unpack_sq4_e8y(packed, inv, torch.float32)
    if errors:
        raise RuntimeError("Bad synthetic parity")
    x = torch.randn((b, k), generator=g)
    expected = torch.nn.functional.linear(x, weight)
    xt = torch.empty_like(x)
    kernels._transform[(b * k // 256,)](x, inv, xt, k, 256)
    torch.testing.assert_close(xt, transform_activations(x, inv), atol=0, rtol=0)
    for config in kernels._decode.configs:
        for batch in (1, 2, 4, 7, 8):
            splits = 2
            out = torch.empty((splits, batch, m))
            grid = (triton.cdiv(m, config.kwargs["ROWS"]), splits)
            kernels._decode.fn[grid](
                xt, packed, out, batch, m, k, splits, triton.next_power_of_2(batch), **config.kwargs
            )
            torch.testing.assert_close(out.sum(0), expected[:batch], atol=1e-5, rtol=0)
    for config in kernels._prefill.configs:
        out = torch.empty_like(expected)
        grid = (triton.cdiv(m, config.kwargs["ROWS"]), triton.cdiv(b, config.kwargs["BATCH"]))
        kernels._prefill.fn[grid](xt, packed, out, b, m, k, **config.kwargs)
        torch.testing.assert_close(out, expected, atol=1e-5, rtol=0)
    print("SQ4_E8Y Triton interpreter passed")


if __name__ == "__main__":
    if os.environ.get("TRITON_INTERPRET") == "1":
        interpret()
    else:
        for arch in (80, 86, 89, 90):
            compile_cuda(arch)
