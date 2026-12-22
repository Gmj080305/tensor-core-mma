# Tensor-Core MMA Unit with GPU-Matched Numerics

A mixed-precision tensor-core matrix-multiply-accumulate block in
SystemVerilog. It is built to reproduce, bit for bit, the arithmetic of an
NVIDIA Ampere GPU (RTX 3050, GA107) rather than IEEE 754. The repository
contains:

- a bit-accurate C++ golden model
- the RTL, with Verilator and gate-level verification
- CUDA programs that measure the real GPU, plus a GEMM benchmark
- synthesis and place-and-route flows

```
D[4x2] = A[4x8] * B[8x2] + C[4x2]     FP16 or BF16 inputs, FP32 accumulate
64 multipliers, 8-product fused dot-add lanes, 1-6 pipeline stages
```

## Why it is interesting

Tensor cores do not round like a CPU:

- all products are aligned to the largest exponent
- bits shifted out are dropped (no sticky bit)
- the sum is normalised once and truncated

As a result, a tensor-core dot product differs from an IEEE FP32 FMA chain in
about 57% of random FP16 cases in our tests. It can even be **non-monotonic**:

```
$ model/build/tcmma demo
  8 products of 2^-24, c = 0x3FFFFFFF (1.99999988) -> d = 0x40000001 (2.00000024)
  8 products of 2^-24, c = 0x40000000 (2)          -> d = 0x40000000 (2)   (larger c, smaller d)
```

Published measurements (Khattak & Mikaitis 2025; MMA-Sim 2025) describe
Ampere as summing **8** products per fused block, so the default lane here is
8-term rather than the Volta-style 4-term lane. Both are supported. The
RTX 3050 measurements in this repository confirm the 8-product block.

## Quick start

```bash
sudo apt-get install -y verilator yosys cmake g++ python3   # Ubuntu 24.04
make test       # model unit tests
make sim        # Verilator regression (all configs) + gate-level sim (skipped, with a warning, without yosys)
make selftest   # probe + fit pipeline self-test
make synth      # Yosys sweep -> syn/yosys/results.md

# on the machine with the GPU (CUDA toolkit installed):
make gpu        # characterise the tensor cores -> results/summary.txt
make bench      # GEMM: naive / tiled / WMMA / cuBLAS

# place and route with a local OpenROAD-flow-scripts build:
export ORFS=~/OpenROAD-flow-scripts WORK_HOME=$PWD/orfs_work
bash syn/orfs/sweep.sh gt2n 3 4 5 6                   # -> results/pnr_gt2n.md
TC_CLK_PERIOD=950 bash syn/orfs/sweep.sh asap7 5      # one depth at a given period (ps)
```

## Layout

```
docs/       theory (start here) · 01 numerics spec · 02 microarchitecture · 03 verification
            04 GPU characterisation · 05 synthesis & PD · references · img/ layout renders
model/      C++17 golden model (libtcmma), `tcmma` CLI (eval / fit / one / demo), unit tests
rtl/        tc_fda (lane), tc_mma_core (block), tc_csa_tree, tc_lzc, tc_mul, unpackers, tc_pipe
tb/         Verilator testbenches (lane, block, gate-level) and regression Makefile
cuda/       tc_probe (WMMA + mma.sync probe runner), gen_probes.py, gemm_bench
syn/        yosys/ generic sweep · orfs/ OpenROAD-flow-scripts configs (asap7, gt2n, sky130hd)
scripts/    GPU characterisation driver, dump comparison, fit self-test
results/    GPU characterisation summary, place-and-route tables and node comparison
```

## Key results

| Result | Value | Source |
|---|---|---|
| Model vs RTX 3050 tensor cores (FP16 + BF16) | 423,680 / 423,680 elements bit-exact | `make gpu` |
| RTL vs model, all configurations | 0 mismatches | `make sim` |
| 5-stage lane, fastest closing clock (no clock uncertainty) | ASAP7 1.05 GHz (950 ps), GT2N 1.90 GHz (525 ps) | OpenROAD |
| 5-stage lane, logic area | ASAP7 1,573 um^2, GT2N 663 um^2 (2.37x smaller) | OpenROAD |
| 5-stage lane, energy per cycle (default activity) | ASAP7 6.8 pJ, GT2N 2.5 pJ | OpenROAD |
| BF16 support, shared 11x11 multiplier | +12.5% area after place and route (generic Yosys 0.33 estimate: +4.5%) | OpenROAD, GT2N |
| BF16 support, separate 8x8 multiplier | +19.6% area, misses 525 ps by 37 ps | OpenROAD, GT2N |
| Logic depth, 1 -> 5 pipeline stages | 183 -> 64 levels (+11% area) | Yosys 0.33 sweep |
| Alignment window 24 -> 28 bits | +5.3% area | Yosys 0.33 sweep |

## Physical design

One FDA lane (K = 8, 5 stages, BF16 with the shared multiplier), placed and
routed with OpenROAD-flow-scripts in ASAP7 (7 nm, RVT) and GT2N (2 nm
nanosheet with backside power delivery, SVT). Both are predictive academic
PDKs. GT2N ships only the typical corner; the ASAP7 runs used the flow's
default libraries, which are the fast corner (FF, 0.77 V, 0 C), so the
speed comparison favours ASAP7. Full tables and caveats:
[results/pnr_comparison.md](results/pnr_comparison.md).

| | ASAP7 @ 950 ps | GT2N @ 525 ps |
|---|---|---|
| Die | 60.4 x 60.4 um | 42.7 x 42.7 um |
| Setup / hold slack | +8.4 / +21.6 ps | +0.3 / +0.3 ps |
| Logic area | 1,573 um^2 | 663 um^2 |
| Total power (default activity) | 7.17 mW | 4.77 mW |
| Flip-flops | 1,055 | 1,055 |

The SDC sets no clock uncertainty, so these periods leave nothing for jitter.
GT2N closes 525 ps with 0.3 ps to spare: any allowance would make it miss.
The runs also predate a small RTL edit (zero results are now always `+0`,
which removed one pipelined flag bit) and have not been repeated.

The images are the flow's own renders of the final layouts. Each is scaled to
fit, so the two columns are not at the same scale.

**Routing.** All metal layers; the pins on the edges are the 256 input bits
(`a_i`, `b_i`), `c_i` and `d_o`.

| ASAP7 | GT2N |
|---|---|
| <img src="docs/img/asap7_routing.webp" width="420"> | <img src="docs/img/gt2n_routing.webp" width="420"> |

**Placement.** Standard cells without wires. GT2N fills every free site with
decap and filler cells, so its core looks solid grey.

| ASAP7 | GT2N |
|---|---|
| <img src="docs/img/asap7_placement.webp" width="420"> | <img src="docs/img/gt2n_placement.webp" width="420"> |

**Clock tree.** The buffers that carry the clock from its pin to the 1,055
flip-flops.

| ASAP7 | GT2N |
|---|---|
| <img src="docs/img/asap7_clocks.webp" width="420"> | <img src="docs/img/gt2n_clocks.webp" width="420"> |

**Routing congestion.** Routing demand against capacity per region; red is
close to full.

| ASAP7 | GT2N |
|---|---|
| <img src="docs/img/asap7_congestion.webp" width="420"> | <img src="docs/img/gt2n_congestion.webp" width="420"> |

What the runs show:

* **5 stages is the design point.** On GT2N a 6th stage gains about 15 ps. On
  ASAP7 it was only run at 1000 ps, which 5 stages already meets; there it
  costs 2% area. Whether it would close a faster clock was not tested.
* **The critical path at 525 ps is the final normalise-and-pack stage**, not
  the multiplier.
* **Timing that cannot close costs area:** the 4-stage ASAP7 lane is larger
  than the 5-stage one, because the resizer keeps upsizing and buffering.
* **Generic synthesis under-counts BF16.** Mapped to real GT2N cells, BF16 with
  the shared multiplier costs +10.3% after synthesis and +12.5% after place and
  route, against the +4.5% generic estimate.

## License

MIT. See [LICENSE](LICENSE).
