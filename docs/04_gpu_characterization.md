# GPU characterisation on the RTX 3050 (GA107, sm_86)

Goal: measure how the RTX 3050's tensor cores round, and fix the model
parameters (doc 01) to what the hardware does. The RTL is then signed off
against those parameters.

**Status:** run on an RTX 3050 Laptop GPU (GA107, sm_86, driver 595.104,
CUDA 12.0), first on 2026-11-23 and again on 2026-12-22. The table is the second
run, which adds the `overflow_limit` and `zero_sign` families; all other results
are byte-identical between the runs. Full output: [results/summary.txt](../results/summary.txt).

| | FP16 | BF16 |
|---|---|---|
| Output elements compared | 211,456 | 212,224 |
| Mismatches vs the default hypothesis | 0 | 0 |
| WMMA vs `mma.sync` | bit-identical | bit-identical |

Every numeric parameter of the default hypothesis is confirmed: 8-product
blocks, a 24-bit alignment window, per-term truncation without sticky bits,
round toward zero, subnormal inputs and outputs, overflow to infinity. The
overflow result rests on BF16 alone. FP16 products are too small to push an FP32
sum past `2^128` (doc 01, section 7), so in FP16 the fit ranks
`overflow_to_inf=1` and `=0` as an exact tie. The `mma.sync` layout self-check
passes.

The GPU returned no `-0` in any probe. The first run exposed this: with all 16
products `(-0) x 1` and `c = -0` the GPU returns `+0`, while the model then
followed IEEE and returned `-0`. That is consistent with a datapath that sums in
two's complement, which has a single zero. The `zero_sign` probes then showed
that a negative sum too small for FP32 also comes out as `+0`. The model and RTL
now return `+0` for every zero result (doc 01, section 6).

## Setup

* Linux, or Windows with WSL2 (install the NVIDIA Windows driver, then the CUDA toolkit for WSL inside Ubuntu).
* CUDA toolkit 12.x (`nvcc`), CMake, a C++17 compiler, Python 3.
* Check with `nvidia-smi`; the RTX 3050 Laptop GPU should report compute capability 8.6.

## One command

```bash
bash scripts/run_gpu_characterization.sh sm_86
```

The script runs these steps:

1. Builds the model and `cuda/build/tc_probe`.
2. Generates probes (`probes/fp16.bin`, `probes/bf16.bin`, about 830 tiles each, about 212,000 checked output elements per format).
3. Runs every tile through WMMA and through `mma.sync`.
4. Evaluates the model with the default hypothesis.
5. Compares the GPU and model results by family, then runs `tcmma fit`.

Results go to `results/` and a summary to `results/summary.txt`.

## What each probe family asks

| Family | Question | How it decides |
|---|---|---|
| `align_bits` | How many fractional bits survive alignment (F)? | `1 - 1 + 2^-n` returns `2^-n` iff n <= F |
| `block_size` | How many products per fused block? | `1` and `-1` at k = p, p+1, then `2^-30` at k = j: non-zero iff j is in a different block |
| `chain_order` | Does c join the first block? | c = `2^-n` with `1 - 1` in block 0 vs block 1 |
| `trunc_mode` | Are dropped bits truncated per term toward zero or toward minus infinity? | `1 - 2^-n` with n > F: 1.0 vs 1 - 2^-24 |
| `final_round` | RZ or RNE to FP32? | remainders below, at and above half an ulp, both signs |
| `zero_in_emax` | Does a zero product still raise the alignment exponent? | 0 x max-finite next to `1 - 1 + 2^-n` |
| `align_ref_product_msb` | Is alignment based on e_a+e_b or on the true leading one? | 1.5 x 1.5 = 2.25 has its leading one above e_a+e_b |
| `align_ref_subnormal` | Does a subnormal input lower the reference exponent? | subnormal x 2^14 next to a small term |
| `subnormal_in`, `subnormal_out` | Are subnormals supported or flushed? | exact tiny products, FP32 subnormal results |
| `overflow` | Does `>= 2^128` give inf or the largest finite value? | BF16 sums near FP32 max |
| `overflow_limit` (FP16, `--extra`) | Does an FP16 sum next to the largest FP32 value stay finite? | c = +-max finite with 16 products of either sign |
| `zero_sign` (BF16, `--extra`) | What sign does a negative sum get when it truncates to zero? | one or two negative products around `2^-149` in the last block |
| `specials` | NaN, inf, zero-sign rules | table in doc 01 |
| `random_*` | Everything at once | full random tiles |

`make selftest` shows that these families separate every parameter value in
the fit grid, except `overflow_to_inf` where it has no effect: FP16 inputs, and
`round=rne`.

The two `--extra` families are added by `run_gpu_characterization.sh` but not by
a plain `gen_probes.py` run, whose files stay identical to the ones the
2026-11-23 GPU dumps were recorded from. If the 3050 matches the default hypothesis, the summary ends with:

```
RESULT: the default hypothesis matches the GPU bit-exactly for FP16 and BF16.
```

## If it does not match

1. Read the `tcmma fit` ranking. If a grid point matches exactly, it is the answer: record it in doc 01, and if it is a model-only option, implement it in the RTL (doc 02 lists where).
2. If nothing matches, the per-family table shows which question failed. `scripts/compare_dumps.py --show 20` prints the failing elements with the positions of their non-zero products.
3. Check the first published characterisations before changing the model: Khattak & Mikaitis (2025) for the RTX 3060, MMA-Sim (Xie et al., 2025) for the A100.
4. Also check whether WMMA and `mma.sync` agree (the summary says so). They should both compile to `HMMA.16816` on sm_86.

## Layout self-check

`tc_probe` first runs random tiles against a double-precision reference with
a loose tolerance (1e-4 relative). A wrong fragment layout in the hand-written
`mma.sync` path gives errors of order 1 and stops the run. Run only this check
with `cuda/build/tc_probe --selfcheck-only --api mma`.

## GEMM benchmark

`make bench` (or `cuda/build/gemm_bench 1024 2048 4096`) times naive and
tiled FP32 kernels, two WMMA kernels and cuBLAS. It prints ms, TFLOP/s and
maximum relative error against `cublasSgemm`. On GeForce Ampere, tensor-core
throughput with FP32 accumulation is half the FP16-accumulate rate; compare
against that number. To profile:

```bash
ncu --kernel-name wmma_tiled --launch-count 1 --set full cuda/build/gemm_bench 2048
```
