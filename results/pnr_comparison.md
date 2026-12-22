# ASAP7 vs GT2N: one FDA lane (K=8, F=24, 5 stages, shared multiplier, BF16 on)

Local OpenROAD-flow-scripts build (2026-11-16), same RTL and SDC for both
nodes. Full per-run tables: [pnr_asap7.md](pnr_asap7.md), [pnr_gt2n.md](pnr_gt2n.md).
Tool versions, from the run logs and the checkout: ORFS 26Q4-433-g7a57dddc8,
OpenROAD 26Q4-1798-g6932b6296c, Yosys 0.68 (git a5af9d690).

These runs predate an RTL edit that makes every zero result `+0`. It removes one
flag bit from the pipeline registers and changes the normalise-and-pack stage,
which holds the critical GT2N path. Nothing below has been re-measured since.

| | ASAP7 (7 nm, RVT) | GT2N (2 nm nanosheet, SVT) | GT2N vs ASAP7 |
|---|---|---|---|
| Fastest closing period | 950 ps (fails at 925 ps) | 525 ps (fails at 517 ps) | |
| Clock (no clock uncertainty, see caveats) | 1.05 GHz | 1.90 GHz | 1.81x faster |
| Logic area | 1,573 um^2 | 663 um^2 | 2.37x smaller |
| Total power at that clock | 7.17 mW | 4.77 mW | |
| Energy per cycle | 6.8 pJ | 2.5 pJ | 2.7x lower |
| Setup / hold slack | +8.4 / +21.6 ps | +0.3 / +0.3 ps | |
| Route DRC, final netlist vs synthesis netlist | 0, identical | 0, identical | |

One cycle = one 8-product dot product plus accumulate (16 FLOPs).

## Pipeline depth (fixed period: ASAP7 1000 ps, GT2N 500 ps)

| Stages | ASAP7 achievable period | GT2N achievable period | ASAP7 logic area | GT2N logic area |
|---|---|---|---|---|
| 3 | 1516 ps | 958 ps | 1,533 um^2 | 607 um^2 |
| 4 | 1211 ps | 816 ps | 1,633 um^2 | 659 um^2 |
| 5 | met 1000 ps | 523 ps | 1,565 um^2 | 674 um^2 |
| 6 | met 1000 ps | 509 ps | 1,599 um^2 | 691 um^2 |

Achievable period = target period - worst setup slack. For runs that miss the
target this is an estimate; only the fastest closing periods above are measured
closure points.

* 5 stages is the design point used on both nodes. On GT2N a 6th stage buys
  about 15 ps.
* On ASAP7 the 6-stage lane was only run at 1000 ps, where 5 and 6 stages both
  meet timing (+12.2 and +12.6 ps). That target is too easy to show what the 6th
  stage could gain: only 5 stages was tried at 950, 925 and 900 ps.
* The 4-stage ASAP7 lane is larger than the 5-stage one: when timing cannot
  close, the resizer keeps upsizing and buffering the critical paths.

## Cost of BF16 support (GT2N, 5 stages, 525 ps)

| Variant | Setup slack | Area after synthesis | Timing-repair buffers | Final logic area | vs FP16-only | Generic Yosys estimate (3 stages) |
|---|---|---|---|---|---|---|
| FP16 only | -15.4 ps | 526 um^2 | 37 um^2 | 589 um^2 | - | - |
| FP16 + BF16, shared 11x11 multiplier | +0.3 ps | 581 um^2 | 56 um^2 | 663 um^2 | +12.5% | +4.5% |
| FP16 + BF16, separate 8x8 BF16 multiplier | -37.0 ps | 607 um^2 | 71 um^2 | 705 um^2 | +19.6% | +20.4% |

* Sharing the multiplier still wins after place and route: 6% smaller than a
  separate one, and the only variant that closes 525 ps.
* BF16 with a shared multiplier costs about 3x the generic Yosys estimate.
  Most of the gap is already there after synthesis to real GT2N cells (+10.3%),
  so the generic transistor-count proxy under-counts it; timing repair adds the
  rest (+50% more repair buffers than FP16-only).
* The critical path at 525 ps is the final normalise-and-pack stage
  (`c5_d` -> `co_d`), not the multiplier.
* The FP16-only lane missing 525 ps while the larger BF16 lane meets it is
  within run-to-run variation of the heuristic flow (the base lane moves
  between -10 and +0.3 ps across 510-540 ps). Single runs do not resolve
  differences of a few percent.

## Caveats

* Both PDKs are predictive academic kits, not foundry processes. GT2N ships the
  typical corner only (tt, 0.7 V, 25 C). The ASAP7 runs used the ORFS default
  libraries, which are the fast corner (FF, 0.77 V, 0 C). The corners do not
  match, which flatters ASAP7's speed.
* The SDC sets no clock uncertainty, so the closing periods include no margin for
  jitter. GT2N's 525 ps closes with +0.3 ps of setup and hold slack, so any
  allowance would make it miss; ASAP7's 950 ps has 8.4 ps.
* Power uses default switching activity (no simulation VCD); compare the ratio,
  not the absolute milliwatts.
* Hold margins on GT2N are sub-picosecond, and two runs fail hold (3 stages at
  500 ps: -1.2 ps; 5 stages at 510 ps: -2.6 ps). With a single corner the flow
  repairs hold with almost no margin.
* Logic area excludes physical-only cells (filler, decap, well tap). GT2N reports
  them in the "other" class, ASAP7 as fill/tap cells.
* Flow settings differ where the platform requires it: GT2N routes up to M10
  (the platform has no default) at 35% core utilisation; ASAP7 uses its default
  layers at 45%.
