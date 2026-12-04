# Beehive `E8 + H64`, Exact `RM(1,4) -> E8 -> BW16` Parity, `PostTrain-KN`, and `bent_4` NVFP4/INT4 Study

Pure-Python, zero-dependency exact lattice verification and post-training quantization benchmark suite.

## Components

1. **Exact `RM(1,4) -> E8 -> Lambda_A(RM(1,4))` vs True Index-2 `BW16` Verifier (`int`/`Fraction`):**
   - Generates all `32` exact codewords of first-order Reed-Muller `RM(1,4)` (`n=16`, `d_min=8`, weight enumerator `{0:1, 8:30, 16:1}`).
   - Verifies the unimodular Gosset lattice `E8` (`det = 1`, `240` roots of norm² `2`, center density `1/16`).
   - Contrasts Construction A `Lambda_A(RM(1,4))` (`vol = 2048`, `d_min² = 4`, `32` minimal vectors of shape `(±2, 0^15)`, center density `1/2048`) against the true index-2 Barnes-Wall lattice `BW16` (`sum(v) == 0 mod 4`, `vol = 4096`, `d_min² = 8`, exact `4,320` kissing vectors, center density `1/16` — an exact `128x` packing density ratio).
2. **Beehive `E8 + H64` Lattice Quantizer:**
   - Exact orthogonal Sylvester Walsh-Hadamard transform `H64` (`H^2 = I`) paired with Conway-Sloane nearest-point `E8` decoding and bit-exact modulo-`M` Voronoi codes (`4 bpw` and `2 bpw`, `0` roundtrip error), outperforming scalar `Z1 + H64` on heavy-tailed weights.
3. **Boundary `PostTrain-KN` (Kempf-Ness Harmonic Gauge Post-Training Balancer):**
   - Closed-form diagonal and full `GL(k)` SPD Kempf-Ness balancing `(W1, W2) -> (G W1, W2 G^{-1})` minimizing `||G W1||_F^2 + ||W2 G^{-1}||_F^2` while preserving exact product `W2 W1` (`< 1e-13` diagonal error) and cutting 4-bit PTQ error.
4. **`bent_4` NVFP4 / INT4 Benchmark:**
   - Exact `16x16` orthogonal Maiorana-McFarland `bent_4` Walsh-Hadamard transform (`|B_ij| = 1/4` flat spectrum), reducing NVFP4 (block-16 E2M1 + OCP FP8 E4M3) and symmetric INT4 quantization MSE on outlier-spiked weight rows.

## Verification

Run across all three isolated Python execution modes (must emit bit-identical JSON):

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B studies/beehive-e8-bw16-posttrain-kn/test_beehive_lattice_kn.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B studies/beehive-e8-bw16-posttrain-kn/test_beehive_lattice_kn.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error studies/beehive-e8-bw16-posttrain-kn/test_beehive_lattice_kn.py
```
