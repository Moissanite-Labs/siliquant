# Bit-Exact BF16 Compression Study: GeoRefine TBE vs 12-Bit `bf16x`

CPU-verified C++17 codecs (`bf16_codecs.hpp`, `bf16_codec_lib.cpp`, `bf16_cpu_test.cpp`) and exactness/compression study comparing **GeoRefine TBE** (bitplane/Huffman checkpoint compression) against **`bf16x`** (`8x32` 12-bit exponent-dictionary tile packing) across sampled flagship BF16 tensors.

## Architecture Complementarity (Sampled Flagship BF16 Tensors)

| Model | Sampled Tensors | Raw (MiB) | `bf16x` Ratio | `TBE` Ratio | Raw Tiles (%) | Bit Diffs |
|---|---:|---:|---:|---:|---:|---:|
| `Inkling-2-Mini` | 120 | 1154.97 | `1.3049x` | `1.0859x` | 1.33% | 0 |
| `Gemma-4-E4B` | 120 | 94.06 | `0.9958x` | `2.2833x` | 95.32% | 0 |
| `Qwen2.5-0.5B` | 290 | 942.29 | `1.3045x` | `1.5037x` | 1.64% | 0 |

- **Bit-Exactness:** `0` bit mismatches across all 530 sampled BF16 tensors and the 65,536-pattern CPU self-test (`NaN`, `Inf`, subnormals, `-0.0`).
- **Complementary Regimes:** `bf16x` compresses `Inkling-2-Mini` (`1.3049x`) and `Qwen2.5-0.5B` (`1.3045x`) where exponent dictionaries fit `<= 16` distinct exponents per `8x32` tile, whereas `Gemma-4-E4B` falls back to raw tiles (`95.32%`) under `bf16x` while `TBE` achieves `2.2833x` (`1.5037x` on `Qwen2.5-0.5B`).

## Honest `sm_86` Bandwidth-vs-ALU Falsification

On high-bandwidth discrete `sm_86` GPUs, the 3-stage `cp.async` ring GEMV with `bf16x` 12-bit tiles measured **`0.6754x`** (`16384x4096`) and **`0.6793x`** (`32768x2304`) relative to raw BF16 (`0` spill, `47/48` regs, `LDL=0/STL=0`, `0` ULP diff). The 4-bit nibble unpack ALU overhead exceeds the `~1.30x` memory-traffic savings on high-bandwidth `sm_86`, confirming why 4-bit lossy quantization wins on high-bandwidth `sm_86` while `bf16x` targets low-bandwidth unified-memory `sm_121` and `TBE` targets storage/PCIe/HF checkpoint transport.

## CPU Verification

```bash
cd studies/bf16-tbe-bf16x-codec-study
make test-cpu test-asan
python3 -I -B verify_bf16_codecs.py --self-test
```
