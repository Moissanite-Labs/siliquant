# SQ4_E8Y packed inference

The original checkpoint loader expands every quantised projection once and keeps the resulting BF16 matrices resident. In a 4,096 × 12,288 projection that takes 96 MiB. The same projection occupies 27 MiB of packed bytes plus 24 KiB of FP16 inverse scales on disk. We can leave the bytes in this form because every row shares the same right transform.

## Moving the transform

Write $H$ for a block diagonal matrix of normalised Sylvester transforms, with $H_8[i,j]=(-1)^{\mathrm{popcount}(i\mathbin{\&}j)}/\sqrt{8}$ for zero-based indices. The signs are symmetric. Two distinct rows cancel pairwise in their inner product, while a row has eight squared entries of $1/8$. Hence $H^T=H$ and $H^2=I$.

The release decoder constructs $W_{\mathrm{rec}}=(QH)D_a^{-1}$, where $Q$ contains the scaled lattice coordinates and the diagonal comes directly from `col_inv_scale`. Transposing the product gives

$$XW_{\mathrm{rec}}^T = (XD_a^{-1})H^TQ^T = ((XD_a^{-1})H)Q^T.$$

Scale the input first. A butterfly with strides 1, 2 and 4 then gives each eight-coordinate transform in the same sign order. Interchanging the two operations would scale a sum of channels by a single channel's factor. The transform costs $O(BK)$ and the dot products cost $O(BMK)$.

| Byte offset | Meaning |
|---|---|
| 0–3 | Little-endian FP32 superblock scale $d$ |
| 4–11 | Eight unsigned subscales $s$, each covering 32 coordinates |
| 12–15 | Little-endian coset mask, bit $g$ for eight-coordinate group $g$ |
| 16–143 | Two coordinates per byte, low nibble first |

A zero subscale sets all 32 corresponding coordinates to zero. Otherwise a nibble $n$ and coset bit $c$ give $(2n+c-16)\max(((d s)/255)/15.5,10^{-12})$. The loader checks that each group of eight nibbles has even sum. This check cannot detect a changed coset mask or every change to a scale. Keep the release checksums.

## Runtime

Install the package from the checkout with `python3 -m pip install -e '.[e8y]'`. For CUDA use a compatible CUDA build of PyTorch and Triton, e.g. `python3 -m pip install -e '.[e8y,cuda]'`. The core codecs have no new import requirements.

```python
import torch
from siliquant.siliquant_e8y_runtime import load_siliquant_e8y_model

model, info = load_siliquant_e8y_model(model_dir, device="cpu", dtype=torch.bfloat16)
with torch.inference_mode():
    logits = model(input_ids).logits
```

The loader uses empty parameters, memory-mapped safetensors, strict assignment and frozen projections. The checkpoint still needs space for the original full-precision components, including Gemma's per-layer embeddings. Loading widens the FP16 inverse scales exactly to FP32 and keeps them there when the module is cast to BF16.

* `backend="auto"` uses Triton on supported NVIDIA devices (SM80 or newer), the adjacent C library on CPU, and a tiled PyTorch implementation when the corresponding accelerator is absent. Use `"triton"`, `"cpu"` or `"torch"` explicitly to test a path. The native paths never allocate a dense weight tensor.
* `make e8y` builds `siliquant/libsq4e8y.so`. The C11 implementation selects AVX-512F, AVX2 with FMA or scalar code at runtime. Each call owns its scratch buffer of $BK$ floats. Packing the even and odd transformed coordinates separately avoids interleaving the two nibbles inside each dot product. After every 1,024 columns the kernel adds the FP32 partial sum to a scalar FP64 total. Set `threads=` or `OMP_NUM_THREADS` to change the default of one. For a serial build use `make -B e8y E8Y_OMP=` and one thread.
* Triton uses one warp per row for batches up to eight and reduces disjoint split-K partials, at most $8BM$ floats. Larger batches reuse the decoded tile in an IEEE FP32 dot product. The first call includes JIT compilation and tile selection.
* `backend="reference"` reconstructs at most 128 rows at once and uses the original weight-side rounding and PyTorch linear operation. It is a slower compatibility check.

### Where BF16 changes the result

The identity above holds in real arithmetic. In the checkpoint loader, rounding $QHD_a^{-1}$ to BF16 **before** multiplying by $X$ introduces a separate rounding error in every weight. Moving $H$ to the input and rounding the output cannot recover those individual errors. Even a sum of two products may round differently. The packed kernels decode the same bytes but do not promise bit-identical BF16 logits or generated tokens.

With seed 2026, four real projections and batches 1, 2, 3, 4, 8, 32 and 128, the largest absolute difference from dense FP32 was $9.78\times10^{-6}$ on AVX-512F and $8.95\times10^{-6}$ or less on AVX2. For BF16 inputs the AVX-512F output differed from the dense BF16 result at 1,742,557 of 4,101,120 positions, with a maximum absolute difference of 0.125. The compatibility path had zero mismatches in that run. Different GEMM implementations and reduction orders may change these observations. Neither the FP32 threshold nor the BF16 count is a bound on arbitrary inputs.

## CPU measurements

[Per-batch results](sq4_e8y_cpu.jsonl) on an Intel Core i9-11900H with PyTorch 2.15.0, using one real layer per shape and normally distributed inputs. Each latency is the median of nine interleaved calls after warm-up. The packed call includes conversion from and back to BF16. Dense operands were resident before timing. GB/s counts one pass over the packed payload per call, so it measures effective throughput and excludes repeated reads, scales, activations and outputs. This was a shared host and timings varied under load.

| M × K | B | Packed ms, 1 thread | Packed GB/s | FP32 ms, 1 thread | BF16 ms, 1 thread | Packed ms, 4 threads | 1 to 4 threads |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4,096 × 4,096 | 1 | 1.628 | 5.80 | 2.945 | 2.585 | 0.611 | 2.66× |
| 4,096 × 4,096 | 32 | 16.124 | 0.59 | 16.429 | 34.521 | 5.004 | 3.22× |
| 12,288 × 4,096 | 1 | 4.714 | 6.01 | 9.101 | 7.699 | 1.577 | 2.99× |
| 12,288 × 4,096 | 32 | 48.876 | 0.58 | 48.955 | 107.877 | 14.459 | 3.38× |
| 4,096 × 12,288 | 1 | 5.041 | 5.62 | 10.309 | 8.536 | 1.740 | 2.90× |
| 4,096 × 12,288 | 32 | 51.606 | 0.55 | 45.885 | 103.030 | 15.538 | 3.32× |
| 2,560 × 10,240 | 1 | 2.496 | 5.91 | 4.863 | 4.291 | 1.029 | 2.43× |
| 2,560 × 10,240 | 32 | 26.670 | 0.55 | 23.293 | 54.072 | 7.897 | 3.38× |

The single-thread BF16 comparison gives 1.59–1.72× for decode and 2.00–2.21× for prefill. Dense FP32 was faster than the packed kernel on the two down projections at batch 32. Reconstructing a projection in 128-row Python tiles once took 202–619 ms, or 86–124 times a packed single-token call. That is a comparison with load-time work. The steady-state baseline is the resident dense layer.

## Reproduce

```bash
make test-e8y sanitize-e8y
python3 -I -B tests/test_sq4_e8y_models.py
CUDA_VISIBLE_DEVICES='' python3 -I -B tests/compile_sq4_e8y_triton.py
CUDA_VISIBLE_DEVICES='' TRITON_INTERPRET=1 python3 -I -B tests/compile_sq4_e8y_triton.py
OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE python3 -I -B harness/bench_sq4_e8y.py --threads 1 4 --compat --chunk-rows 128 --repeats 9 --model-dir "$QWEN" --model-dir "$GEMMA"
```

Set `QWEN` and `GEMMA` to the two local checkpoint directories. Omit both `--model-dir` arguments for synthetic parity-valid blocks or add `--rows 64` for a small slice. Only the benchmark constructs dense baselines. It reads one projection at a time and checks FP32 absolute error against $10^{-5}$. Use `--compat` to check the tiled BF16 result, or `--require-exact-bf16` to fail on any fused BF16 difference.

For an H200 or another supported CUDA device, run the following after installing the CUDA dependencies.

```bash
python3 -I -B harness/bench_sq4_e8y.py --device cuda --model-dir "$QWEN" --model-dir "$GEMMA" --chunk-rows 128 --repeats 25 --time-batches 1 2 4 8 32 128
```

The offline check compiled 32 binaries across SM80, SM86, SM89 and SM90 with Triton 3.9. The CPU interpreter checked the activation transform, split reductions, odd batches and partial row tiles. CUDA hardware timing and parity remain unverified.

## Standalone checkpoint bundle

`make e8y-bundle` places four source files in `build/e8y/`. Copy them together into the model directory and update the release checksums. The original `from siliquant_e8y_runtime import load_siliquant_e8y_model` import works there. To use the native CPU path, build the shared object locally beside those files before starting Python.

```bash
cc -std=c11 -O3 -Wall -Wextra -Werror -Wpedantic -fopenmp -fPIC -shared sq4_e8y.c -lm -o libsq4e8y.so
python3 -B siliquant_e8y_runtime.py verify .
```
