# Theory

The background needed to follow this project, in the order the project is
built: what a tensor core computes, how its arithmetic differs from IEEE 754,
how the RTL implements it, how it is checked against a real GPU, and what the
physical-design numbers mean.

## 1. What a tensor core is

Neural-network training and inference are dominated by matrix multiplication.
A GPU's ordinary cores (CUDA cores) do one fused multiply-add per instruction
per thread. A tensor core is a separate unit that does a whole small
matrix multiply-accumulate in one operation:

```
D = A x B + C
```

with `A` and `B` in a low-precision format (FP16 or BF16) and `C` and `D` in
FP32. Low-precision inputs halve memory traffic and make the multipliers small;
the FP32 accumulator keeps long sums accurate.

Software sees tensor cores through warp-wide instructions. A warp (32 threads)
issues one instruction for a whole tile, and each thread holds a fragment of
the operands in its registers:

* **WMMA** (`nvcuda::wmma`): a C++ API on 16x16x16 tiles.
* **`mma.sync`** (PTX): the lower-level instruction. On Ampere (sm_86) the
  FP16 shape used here is `m16n8k16`: `A` is 16x16, `B` is 16x8, `C`/`D` are
  16x8.

Both compile to the same hardware instruction (`HMMA.16816`), which is why the
GPU results in `results/summary.txt` are bit-identical between the two.

The hardware inside the tensor core is not documented. What it computes can
be measured, and that is what this project does: it pins down the arithmetic
on a real RTX 3050 and builds hardware that reproduces it bit for bit.

## 2. Number formats

A binary floating-point number is `(-1)^s x 1.f x 2^(e - bias)`:

| Format | Sign | Exponent bits | Fraction bits | Bias | Largest finite | Smallest normal |
|---|---|---|---|---|---|---|
| FP16 | 1 | 5 | 10 | 15 | 65504 | 2^-14 |
| BF16 | 1 | 8 | 7 | 127 | ~3.4e38 | 2^-126 |
| FP32 | 1 | 8 | 23 | 127 | ~3.4e38 | 2^-126 |

* **FP16** has more precision (11 significant bits) but little range.
* **BF16** is the top half of an FP32: the same range as FP32 and only 8
  significant bits. Deep learning tolerates the lost precision but not overflow,
  which is why BF16 exists.
* **Subnormals.** An exponent field of 0 means `0.f x 2^(1 - bias)`: numbers
  smaller than the smallest normal, with fewer significant bits.
* **Specials.** An all-ones exponent field means infinity (`f = 0`) or NaN
  (`f != 0`). Zero has a sign: `+0` and `-0`.

The significand of a normal number is `1.f`, so an FP16 significand is 11 bits
and a BF16 significand is 8 bits. Appending three zero bits turns a BF16
significand into an 11-bit one without changing its value, so one 11x11
multiplier can serve both formats (`rtl/tc_mul.sv`, `SHARED_MUL = 1`).

## 3. How IEEE 754 adds, and how a tensor core adds

### IEEE 754

An IEEE adder rounds after every operation. To round correctly it keeps three
extra bits below the last kept bit:

* **guard** and **round**: the next two bits,
* **sticky**: the OR of everything below them, so the adder knows whether
  anything non-zero was shifted out.

A sum of `n` products done as a chain of IEEE FMAs rounds `n` times, and the
result depends on the order of the additions.

### The tensor core: a fused dot-add (FDA)

Measured Ampere tensor cores compute a block of 8 products and the accumulator
in one step, with rounding only at the end and a narrow fixed-point window in
the middle:

1. **Exact products.** `a_i x b_i` is exact: an 11x11 significand product is
   22 bits.
2. **Reference exponent.** `E` is the largest exponent among the non-zero
   terms (the 8 products and `c`). The exponent of a product is taken as
   `e_a + e_b` straight from the exponent fields.
3. **Alignment with truncation.** Every term is shifted right to line up with
   `E`, keeping `F = 24` bits below `2^E`. Bits shifted out are thrown away.
   There is no sticky bit, so the hardware does not even know they existed.
4. **Exact fixed-point sum.** The aligned terms are signed integers on one
   common grid, so their sum is exact and independent of order.
5. **One normalisation and truncation to FP32.** The sum is shifted so its
   leading one is in place, then cut to 24 significant bits (round toward
   zero).

The full bit-level definition is in [01_numerics_spec.md](01_numerics_spec.md).
The RTX 3050 measurements confirm every step of it (see section 7).

### Why this matters: a worked example

Take eight products of `2^-24` each (for example `2^-12 x 2^-12` in FP16) and
two values of `c`:

**Case 1, `c = 2 - 2^-23` (`0x3FFFFFFF`, 1.99999988).** The largest exponent
is that of `c`, `E = 0`. The window keeps bits down to `2^(0-24) = 2^-24`, so
each product survives exactly:

```
sum = (2 - 2^-23) + 8 x 2^-24 = 2 + 2^-21 - 2^-23 = 2 + 3 x 2^-23
```

In `[2, 4)` an FP32 step is `2^-22`. `3 x 2^-23 = 1.5` steps, truncated to 1
step: `d = 2 + 2^-22` = `0x40000001` (2.00000024).

**Case 2, `c = 2` (`0x40000000`).** Now `E = 1` and the window keeps bits down
to `2^(1-24) = 2^-23`. Each product (`2^-24`) is below the window and is
discarded. `d = 2` exactly.

A larger `c` gave a smaller result: the tensor core's dot product is
**non-monotonic**. Real training code is not affected by an error of one unit
in the last place, but it shows that "FP32 accumulate" does not mean "IEEE
FP32", and that a bit-exact model has to copy the hardware's window, not a
textbook adder. Run `model/build/tcmma demo` to see it.

### Block size and chaining

A 16-deep reduction (`k = 16`) is done as two FDAs in sequence, with the
result of the first rounded to FP32 and fed in as `c` of the second:

```
d = FDA( FDA(c, a[0:8], b[0:8]), a[8:16], b[8:16] )
```

The block size matters for bit-exactness. A Volta-style unit adds 4 products
per step; Ampere adds 8. The same inputs give different results with 4-product
blocks, because truncation happens at different points. The `block_size`
probes in section 7 measure this, and the RTX 3050 uses 8.

### Signed zero

IEEE says `(-0) + (-0) = -0`. A fixed-point two's-complement adder has only one
zero, so a sum that is exactly zero comes out as `+0` unless extra logic tracks
the sign. The RTX 3050 returns `+0` even when every term is `-0`, and also when a
negative sum is too small for FP32 and truncates to zero. The model and RTL in
this project do the same: a zero result is always `+0`.

## 4. From one lane to a matrix

The basic block is one **lane**, `rtl/tc_fda.sv`: 8 products plus an
accumulator, producing one FP32 output. A matrix block is a grid of lanes,
`rtl/tc_mma_core.sv`:

```
D[4x2] = A[4x8] x B[8x2] + C[4x2]
```

* 4 x 2 = 8 output elements, one lane each.
* Each lane takes one row of `A` and one column of `B` (8 elements each).
* 8 lanes x 8 products = 64 multipliers.

A full 16x16x16 tile is computed by streaming 8-deep slices through the block
and feeding each `D` back as the next `C`. A real Ampere tensor core does more
work per clock than this block; the block is a model of the datapath, sized so
that one lane can be studied in detail.

## 5. Hardware of one lane

The lane is a pipeline of these steps (`rtl/tc_fda.sv`):

| Step | Hardware | What it does |
|---|---|---|
| Unpack | `tc_unpack16`, `tc_unpack32` | Split each input into sign, significand (with hidden bit) and exponent; flag zero, infinity, NaN |
| Multiply | `tc_mul`, 8 of them | 11x11 significand products (22 bits); exponents add; signs XOR |
| Max exponent | comparator tree | `E` = largest exponent among non-zero terms; 4 levels of pairwise compares |
| Align | 9 right shifters | Shift each term by `E - e_t` and drop the bits that fall out; negate negative terms (two's complement) |
| Reduce | `tc_csa_tree` | Carry-save tree: 9 terms down to 2 |
| Add | one adder | Carry-propagate add of the last 2 |
| Normalise | `tc_lzc` + shifter | Count leading zeros, shift the leading one into place, adjust the exponent |
| Pack | | Truncate to 24 significant bits, handle subnormal and overflow, apply NaN/infinity rules |

### Why a carry-save tree

Adding 9 numbers with ordinary adders means 8 carry-propagate additions, and
each one waits for carries to ripple across the full width. A **3:2
compressor** (a full adder applied to every bit position) turns three numbers
into two, a sum word and a carry word, with no carry propagation at all: each
output bit depends on three input bits. A tree of compressors reduces 9 terms
to 2 in four levels of constant delay; only the final step needs one real
carry-propagate adder. This is the standard structure of every fast
multi-operand adder, including multipliers themselves.

### Why the exponent compare uses offset binary

Exponents are signed. Comparing two's-complement numbers needs signed
comparison, and different tools can interpret signed casts in SystemVerilog
differently. Inverting the sign bit (offset binary) turns the comparison into
an unsigned one that every tool agrees on. This was found the hard way: gate
level simulation of the Yosys netlist disagreed with RTL simulation until the
compare was rewritten (doc 03).

### Pipelining

All of the above in one clock cycle is a long path. Registers placed between
the steps (`NUM_STAGES` = 1 to 6, cut points C1-C5 in `tc_fda.sv`) split it so
the clock can run faster, at the cost of more flip-flops and more cycles of
latency. Each added stage only helps until the slowest remaining step limits
the clock. The generic synthesis sweep shows this directly: the longest path is
64 gate levels with 5 stages and still 64 with 6.

## 6. Verifying the RTL

* **Golden model.** `model/` is a C++ implementation of the numerics spec, with
  every parameter (block size, window width, rounding mode, ...) selectable.
  It is the reference for both the RTL and the GPU.
* **Constrained-random simulation.** Verilator testbenches drive millions of
  random and targeted inputs through the RTL and compare every output with the
  model, for every pipeline depth and format (`make sim`).
* **Gate-level simulation.** The same tests run on the netlist after Yosys
  synthesis, to catch places where synthesis and simulation read the RTL
  differently.
* **Equivalence checking.** The place-and-route flow formally proves that the
  final netlist (after resizing, buffering and clock-tree insertion) computes
  the same function as the synthesis netlist. It does not compare against the
  RTL; that link rests on the gate-level simulation.

## 7. Measuring the GPU

The goal is to find the GPU's arithmetic without access to its design. The
method is to send inputs whose result changes depending on one specific
parameter, read the result, and compare it with the model under each
candidate setting.

Each **probe family** (`cuda/probes/gen_probes.py`) asks one question:

* **`align_bits`**: how many bits survive alignment? Inputs `1 + (-1) + 2^-n`:
  the big terms cancel, and the small one survives only if `n <= F`. The
  smallest `n` that vanishes gives `F`.
* **`block_size`**: how many products are added at once? Put `1` and `-1` at
  positions `p` and `p+1` and a tiny `2^-30` at position `j`. If `j` is in the
  same block as the large terms, the tiny term falls out of the window and the
  result is 0. If it is in a different block, it is summed with nothing large
  and survives. The pattern over `j` shows where blocks start.
* **`trunc_mode`**, **`final_round`**: values just below, at and above half a
  step, both signs, to tell truncation from rounding to nearest.
* **`subnormal_*`**, **`overflow`**, **`specials`**: edge cases.
* **`random_*`**: random tiles to check everything at once.

`tcmma fit` then evaluates the model with all 432 parameter combinations
against the GPU output and ranks them by mismatches. The self-test
(`make selftest`) shows the method works: with the model itself standing in
for the GPU under a planted configuration, the fit recovers it.

Result on the RTX 3050: the literature hypothesis matches all of the roughly
211,000 elements per format. In FP16 it shares first place with its twin that
saturates on overflow, because FP16 products are too small to push an FP32 sum
past `2^128`; BF16 settles that setting.

## 8. Physical design

Physical design (PD) turns RTL into a layout that could be manufactured. It
answers what correct RTL cannot: how fast it runs, how much area and power it
takes, and whether it can be built at all.

### The flow (OpenROAD-flow-scripts)

| Stage | What happens |
|---|---|
| Synthesis | Yosys maps the RTL to the PDK's standard cells (NAND, flip-flop, ...) |
| Floorplan | Choose the core size from a target utilisation; place I/O pins; build the power grid; insert well-tap cells |
| Placement | Put every cell at a legal location, minimising wire length; then resize cells and add buffers to fix timing |
| CTS | Build the clock tree: buffers that deliver the clock to every flip-flop at nearly the same time |
| Routing | Draw every wire on the metal layers, then fix design-rule (DRC) violations |
| Finish | Insert filler and decap cells into empty space, write the GDS, run final timing, power and equivalence checks |

### Timing

* **Setup check:** data launched by one flip-flop must arrive at the next one
  before the next clock edge (minus the flip-flop's setup time). **Setup
  slack** = required time - arrival time; negative means the clock is too fast.
* **Hold check:** data must not arrive *too soon* after the same edge, or the
  capturing flip-flop sees the new value instead of the old one. Hold does not
  depend on the clock period, only on the shortest paths and clock skew.
* **WNS** (worst negative slack) is the most negative slack in the design.
* **Achievable period.** With target period `T` and worst setup slack `WNS`,
  the design would run at about `T - WNS`. This is only an estimate: the flow
  optimises up to the target and stops, so an easy target hides how fast the
  design can go, and a hard target makes the tool work harder (upsizing,
  buffering) and can close at a period the loose run would not predict. That is
  why the maximum frequency here is found by bisection: tighten the target
  until it fails.
* **Corners.** Delay depends on process, voltage and temperature. Sign-off
  normally checks setup at the slow corner and hold at the fast one. GT2N ships
  only the typical corner, and its hold margins are under a picosecond. The ASAP7
  runs used the flow's default libraries, which are the fast corner.
* **Clock uncertainty.** A sign-off constraint file reserves part of the period
  for clock jitter. The SDC here reserves nothing, so the reported periods are
  optimistic.

### Area

* **Logic area:** the cells that implement the function, including the timing
  repair buffers and the clock tree.
* **Physical-only cells:** well-tap cells (bias the transistor wells), filler
  cells (fill gaps so the layers stay continuous) and decap cells (small
  capacitors on the power grid that absorb current spikes). They hold no logic.
  This project reports logic area without them, because the two PDKs book them
  differently.
* **Core and die area** depend on the chosen utilisation (how full the core is
  allowed to be), so they are a flow setting more than a property of the design.

### Power

Total power = switching power (charging wires and gates every time a signal
toggles) + internal power + leakage. Switching power depends on how often each
net toggles. Without a simulation trace the flow assumes a default toggle rate,
so absolute milliwatts are rough; ratios between runs are more reliable.
Energy per cycle (power x period) compares designs at different clocks.

### Threshold voltage (Vt)

The same cell comes in versions with different transistor threshold voltages.
Low Vt switches faster but leaks much more; high Vt is slow and leaks little.
Optimisers can mix them, using low Vt only on critical paths. This project
restricts GT2N to one flavour (SVT) so the comparison with ASAP7 (RVT) is not
skewed by Vt swapping.

### The two PDKs

Both are predictive, academic process design kits: realistic enough to study
design trade-offs, not something a foundry will manufacture.

* **ASAP7:** 7 nm FinFET (Arizona State University and Arm). The standard
  academic advanced node.
* **GT2N:** 2 nm **nanosheet** (gate-all-around) transistors, where the gate
  wraps around stacked horizontal silicon sheets instead of three sides of a
  fin, for better control at small sizes. Cells come in two sheet widths (wider
  = stronger drive) and five Vt flavours.
* **Backside power delivery (GT2N):** power rails are moved under the
  transistors (buried power rails, layer `BPR`), so the front-side metal layers
  carry only signals. This frees routing space and shortens the power path,
  which is one of the main changes at the 2 nm generation.

### Checks that say the layout is real

* **DRC = 0:** the drawn shapes obey the PDK's spacing and width rules.
* **Antenna violations = 0:** no long wire collects enough charge during
  manufacturing to damage a gate.
* **Equivalence:** the final netlist is proven equal to the synthesis netlist.

Every place-and-route run in `results/` passes all three.
