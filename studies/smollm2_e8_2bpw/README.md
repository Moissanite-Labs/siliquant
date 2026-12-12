# Two-bit shifted E8 on a 30-layer transformer

**87.66564 test PPL at 2.25 linear bits per weight**, down from 179.56604 for the H128 E15 reference. A second operating point reached **82.11654 PPL at 2.50 bpw**. Both beat E15 on every one of 32 paired test windows. Neither reached 55 PPL. With eight CPU threads the 2.25 bpw stream decoded at 123.56 tokens/s, ahead of the E15 and Q2_K medians and behind INT2 WS at 143.49.

[Complete accuracy and bytes](ACCURACY.md) · [Timing and uncertainty](native/RESULTS.md) · [Validation interventions](DIAGNOSIS.md) · [Lattice geometry](GEOMETRY.md) · [Quantizer and data](METHODS.md) · [C11 decoder](native/README.md) · [Registration](PROTOCOL.md)

![Test PPL and 8-thread throughput with timing interquartile ranges](results/comparison.svg)

## Results on 4,064 held-out predictions

| Stream | Linear bpw | Total bytes | Validation PPL | Test PPL | Test A8 PPL | Test teacher MSE |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 32 | 538,060,032 | 36.90742 | 37.89682 | — | 0 |
| H128 E15 G | 1.921875 | 138,892,032 | 170.97205 | 179.56604 | 181.11980 | 0.182471 |
| Shifted, two steps per row | 2.046875 | 140,550,912 | 99.72676 | 109.84738 | 110.02601 | 0.139111 |
| Shifted, group 64 | 2.25 | 143,246,592 | 99.18019 | 101.66531 | 102.26797 | 0.130489 |
| **Group 64, calibrated logits** | **2.25** | **143,246,592** | **82.01929** | **87.66564** | **87.98782** | **0.143932** |
| Shifted, group 32 | 2.50 | 146,564,352 | 90.84771 | 98.94119 | 103.73875 | 0.124888 |
| **Group 32, smaller calibration step** | **2.50** | **146,564,352** | **76.05778** | **82.11654** | **83.24885** | **0.127247** |
| Q2_K | 3.28125 | 156,932,352 | 9,225.93239 | 9,050.77761 | — | 1.798616 |

The [locked primary](registration.json) used a 2.30 bpw ceiling. Its test PPL was 0.4882 times E15 (paired 95% bootstrap interval 0.4454–0.5349) and 2.31 times FP32. The 2.50 bpw result was 0.4573 times E15 (0.4219–0.4924) and 2.17 times FP32. The larger stream beat the primary on 22/32 windows, ratio 0.9367 (0.8910–0.9866). Validation and test each contain 32 windows of 128 tokens. The bootstrap resamples windows. It does not address model choice on validation or generalization beyond this corpus.

### What changed

Each octet uses a byte for one of 256 magnitude patterns and a byte for signs and a coset shift. A full calibration Gram supplies feedback. The encoder alternates code and scale updates, then optionally adjusts only the packed scales to match final teacher logits on calibration text. There are no new parameters in the tuned decoder. Compared with untuned group 64, this last step lowers test PPL on 26/32 windows **while increasing teacher-input projection MSE**. A similar reversal occurs for group 32. Minimizing local output distortion alone missed this improvement.

The [native kernel](native/planes.h) transposes compressed bytes at load time. Two small tables supply the bit masks for magnitudes. Register permutes, ternary logic and VNNI produce sixteen outputs at once. At 8T the primary reached 528.94 linear tokens/s against 321.44 for E15. The common tied FP32 vocabulary head took 5.52 ms of an 8.09 ms median full step. At 4T the same model ran faster end to end, 145.44 tokens/s. These are shared-host measurements. The 8T primary beat E15 in 6/7 paired rounds and INT2 WS in 1/7.

## Audit and reproduction

This repository is local and self-contained apart from explicitly pinned input data, external software and CPU features. It ships no parameter arrays. [SHA256SUMS](SHA256SUMS) covers all other tracked files. The two Git stages separate registration from test observations. The [test seal](results/test/seal.json) identifies the prior commit, and the evaluator checks the scoring source against that commit. Historical E15, Q2_K and FP32 aggregate results were public to the experimenter before registration. No fresh test score informed fitting or selection.

Use a little-endian x86-64 CPU with AVX-512 VNNI, VBMI, BITALG and the other native instructions selected by the compiler. The Makefile uses GCC, pthreads, OpenMP and a local Python environment with NumPy, SciPy, Arrow parquet support, tokenizers and CPU tensor operations. Every Python command uses isolated mode, bytecode disabled, an empty GPU visibility setting and offline mode. Input paths are arguments. No repository outside this tree is needed at runtime.

```sh
sha256sum -c SHA256SUMS
make all
make inputs REFERENCE=/path/to/pinned-cache TOKENIZER=/path/to/tokenizer.json PARQUET=/path/to/validation.parquet
make capture fit
make verify
```

The reference directory contains model.safetensors, cal.npy, eval.npy and the eight pinned binary streams listed in [inputs.json](results/inputs.json), each with its key plus the .bin suffix. Preparation links them read-only by convention and extracts validation from the local corpus. Generated packs, intermediates and libraries stay under ignored cache/ and build/ directories. The current workspace already has these inputs and builds. For an existing cache, `make verify` runs the three isolated audits directly. It uses stored scores and exercises real code mutants, with no further test inference. [Determinism log](results/check.log) · [Mutation runs](results/mutation_modes.txt) · [Exhaustive numerical checks](results/numeric.json).

For a full independent reproduction use a fresh working copy at the registration commit with the build recipes from this revision. After inputs, capture and fit, `make validation` recreates the diagnostics. `make test` requires the committed registration, exact wire digests and matching validation results. It refuses an existing test directory. The published tree already contains that directory. `make diagnostics` rebuilds the traces, sanitizer runs, mutations and timings. `make reports` rebuilds the score ledger and timing report. Fresh timings, RSS and runtime receipts can differ. Reproducing the frozen byte streams requires the same numerical environment. See [software versions](results/environment.json).
