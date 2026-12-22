# Synthesis and physical design

## 1. Technology-independent sweep (Yosys, measured)

`make synth` runs `syn/yosys/sweep.py`: generic synthesis of one FDA lane per
configuration. The table below is from the run that produced this
repository (Yosys 0.33, before the RTL edit that makes every zero result `+0`).
Yosys releases differ too much to mix in one table; `results.md` names the version
that produced it. "Transistors" is Yosys's `stat -tech cmos` estimate,
a relative area proxy. "Depth" is the longest register-to-register path in
generic gate levels (`ltp -noff`), a proxy for clock period. Neither is a PDK
result.

| Configuration | K | F | Stages | Cells | Est. transistors | Flops | Depth |
|---|---|---|---|---|---|---|---|
| Ampere lane (baseline) | 8 | 24 | 3 | 14,781 | 114,842 | 420 | 91 |
| FP16 only (no BF16) | 8 | 24 | 3 | 14,210 | 109,926 | 428 | 91 |
| Split BF16 multiplier | 8 | 24 | 3 | 17,068 | 132,360 | 420 | 92 |
| Volta lane | 4 | 24 | 3 | 8,239 | 64,144 | 284 | 79 |
| Wider window | 8 | 28 | 3 | 15,601 | 120,882 | 431 | 93 |
| 1 stage | 8 | 24 | 1 | 14,463 | 109,992 | 33 | 183 |
| 2 stages | 8 | 24 | 2 | 14,740 | 113,658 | 291 | 97 |
| 4 stages | 8 | 24 | 4 | 14,859 | 117,962 | 651 | 79 |
| 5 stages | 8 | 24 | 5 | 15,102 | 122,582 | 971 | 64 |
| 6 stages | 8 | 24 | 6 | 15,168 | 123,808 | 1,045 | 64 |

What these numbers say:

* **BF16 is cheaper with a shared multiplier.** Adding BF16 costs +4.5% (estimated transistors) over an FP16-only lane; a separate 8x8 BF16 multiplier would cost +20.4%. After place and route in GT2N the costs are +12.5% and +19.6% (section 3): the generic estimate under-counts the shared case.
* **An 8-product lane costs 1.79x a 4-product lane** for 2x the products. The fixed parts (accumulator path, normaliser, packer) are amortised over more products.
* **Widening the window from 24 to 28 bits costs +5.3%.** This is a measure of how much area NVIDIA's narrow truncating window saves, one of the open questions from the scoping review.
* **Pipelining.** Depth drops from 183 (1 stage) to 64 (5 stages) at +11% transistors, mostly flops. A sixth stage adds 74 flops and no depth: the unpack + multiply stage is now critical.

## 2. OpenROAD-flow-scripts (ASAP7 / GT2N / Sky130)

### On GitHub Actions (no local install)

`.github/workflows/pnr.yml` runs the full RTL-to-GDS flow inside the official
`openroad/orfs` Docker image (pinned to the ORFS version of the local build below;
the image digest is recorded in the run summary), with one runner per configuration:

* stages 3, 4, 5, 6
* FP16-only at 5 stages
* split multiplier at 5 stages

It runs automatically when `rtl/` or `syn/orfs/` changes. To start it by
hand, open Actions -> **pnr** -> Run workflow, then choose the PDK
(`asap7` or `sky130hd`) and optionally a clock period.

* The run summary page shows one combined table: worst slack, area and power per configuration.
* Each job uploads its ORFS reports, logs and the final GDS (`6_final.gds`) as an artifact. Open the GDS in KLayout to see the layout.
* Public repositories get free Linux runners. Expect roughly 15-60 minutes per configuration; the six run in parallel.

If a job fails, the summary says so and that configuration has no row in the table.
Download its artifact: `orfs_work/logs/<pdk>/tc_fda/<variant>/`
holds the log of the step that failed (synthesis `1_*`, floorplan `2_*`, and so on).

### Locally

`syn/orfs/` contains design configs and SDC files for `asap7` and `sky130hd`.
The same scripts run locally:
`sweep.sh` generates a fixed-parameter top wrapper per configuration and runs
the full flow (synthesis, floorplan, placement, CTS, routing, finish) as a
separate `FLOW_VARIANT`. `collect.py` then gathers worst slack, area and power.

```bash
git clone --recursive https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts ~/OpenROAD-flow-scripts
# build or use the ORFS docker image, then:
ORFS=~/OpenROAD-flow-scripts bash syn/orfs/sweep.sh asap7 3 4 5 6
TC_CLK_PERIOD=800 ORFS=~/OpenROAD-flow-scripts bash syn/orfs/sweep.sh asap7 5
TC_BF16=0 ORFS=~/OpenROAD-flow-scripts bash syn/orfs/sweep.sh asap7 3     # FP16-only baseline
```

The SDC files set no clock uncertainty, so slack and `f_max` include no margin
for clock jitter.

Achievable period = constraint period - worst setup slack, so report
`f_max = 1 / (period - WNS)` and the std-cell area per configuration.

ORFS changes its report formats between releases. If `collect.py` leaves a
column empty, open `reports/<pdk>/tc_fda/<variant>/6_finish.rpt` (under
`WORK_HOME`, or `flow/` locally) and adjust the regex.

Setting `TC_CLK_PERIOD` adds `_p<period>` to the variant name, so runs at
different periods do not overwrite each other. GT2N needs
`MAX_ROUTING_LAYER` in the design config (the platform has no default);
`syn/orfs/gt2n/config.mk` uses M10 and restricts the cells to SVT.

Remaining experiments:

1. F = 24 vs 28: the area cost of a more precise window.
2. Multi-corner: ASAP7 ships several corners, and the runs so far used only the ORFS default (fast) one. Close timing at the slow corner and report all of them.
3. ASAP7 with 6 stages at 950 ps and below: only 1000 ps was run, which 5 stages also meets.
4. A clock-uncertainty allowance in the SDC.

## 3. Place-and-route results (measured)

Local ORFS build (26Q4-433-g7a57dddc8, 2026-11-16); it reproduces the CI ASAP7 numbers exactly.
The runs predate the RTL edit that makes every zero result `+0` and have not been
repeated. No clock uncertainty is applied.
Tables: [results/pnr_asap7.md](../results/pnr_asap7.md),
[results/pnr_gt2n.md](../results/pnr_gt2n.md), comparison and caveats:
[results/pnr_comparison.md](../results/pnr_comparison.md).

* **Method.** Stages 3-6 at a fixed period (ASAP7 1000 ps, GT2N 500 ps), then
  a bisection of the period at 5 stages until setup slack crosses zero, then
  the BF16 variants at that period. Every run: 0 route DRC, and ORFS's
  equivalence check proves the final netlist equal to the synthesis netlist.
* **Logic area** excludes physical-only cells (filler, decap, well tap).
  ORFS reports GT2N's decap, filler and tap cells as class "other" and counts
  them in the std-cell area, which made GT2N look as large as ASAP7 until
  `collect.py` was changed to exclude them on both platforms.
* **5 stages:** ASAP7 closes 950 ps (1.05 GHz, 1,573 um^2), GT2N closes
  525 ps (1.90 GHz, 663 um^2). The worst GT2N path is the normalise-and-pack
  stage (`c5_d` -> `co_d`).
* **BF16 (GT2N, 525 ps):** FP16-only 589 um^2; shared multiplier 663 um^2
  (+12.5%, the only variant that closes); separate multiplier 705 um^2
  (+19.6%). After synthesis alone the shared case is already +10.3%, so the
  generic Yosys estimate (+4.5%) is the main source of the gap.
* **Hold:** GT2N margins are sub-picosecond with a single corner, and two runs
  fail hold (3 stages at 500 ps, 5 stages at 510 ps).
