# GLM-5.3 UD-Q2_K_XL on 4x V100-SXM2-32GB (Xeon Gold 6262V): where the decode time goes, and the optimisation list

2026-12-18. Analysis of the 2026-12-18 03:05 dashboard report (decode 13.4-14.6 tok/s, prefill 43 tok/s) against
the v1.2.22 tree. No new measurements yet - this is the plan and the reading of the report's own numbers; the
profiling runs it asks for are listed at the end. Numbers derived from the report are marked ~.

Host: 4x Tesla V100-SXM2-32GB, Xeon Gold 6262V (42 threads, ~377.8 GB RAM = 12x 32 GB, so 2 sockets x 6 channels),
engine `maya`, GLM-5.3 (744B) UD-Q2_K_XL, 78 layers (75 MoE x 256 experts, top-8), n_embd 6144, n_ff_exp 2048,
MTP drafting on, kv int8 streaming at 1M ctx. May be a 2-socket box (42 of 44 threads reported; row halves on).

## Decode: the CPU lane is the critical path, and its rate - not its ceiling - is the near-term lever

From the report's own stat line (74.50 ms/tok, cpu lane 295.5 experts/tok in 85.46 ms/tok):

- ~750 expert evaluations a token (75 layers x top-8, plus the MTP draft / verify window); 58.8% VRAM hits
  (GPU-computed), ~40% on the CPU lane, ~0.06% over PCIe (`MAYA_GLM_PCIE_SHARE=0.07` rounds to 1 expert of 8;
  the engine line's `pcie_share=0.02` is that plan's `plan_share` - consistent, not a bug).
- An expert slot is 99832 MiB / 8547 = 11.69 MiB, so the lane reads ~295.5 x 11.69 MiB = **~3.34 GB a token**.
- Lane busy 85.46 ms a token against a 74.5 ms wall: the lane is saturated and on the critical path.
- Effective lane rate in decode: 3.34 GB / 85.46 ms = **~42 GB/s**. In prefill the same lane does ~17-18 GB/s of
  weight bytes but ~1.5x the compute a second of decode (its prefill calls are multi-token rows, ~8.8 tokens an
  expert: compute-bound, which is the efficient mode; see the prefill section).
- The lane's own measured ceiling on this class of box is **~65 GB/s (one pool) to ~78 GB/s (both sockets driven
  at once)** - `glm_fast_path.cu`'s window-lane comment, a 2-socket Skylake-SP Xeon. That ceiling is core-limited,
  not channel-limited: ~22 physical Skylake cores stream ~3-4 GB/s a core in this GEMV pattern, against 2 x 6 x
  2666 x 8B = ~256 GB/s of channel bandwidth. The box is channel-rich and core-poor.
- Floor check: at 65 GB/s the lane's 3.34 GB/token takes 51.4 ms -> ~19.5 tok/s; at 78 GB/s, 42.8 ms -> ~23 tok/s.
  The best observed ~19 tok/s "in more optimal conditions" sits right at the single-pool ceiling - i.e. good
  conditions already run the lane near its ceiling, and this run's 13.4 tok/s is the lane at ~42 of its ~65-78.

So two separate gaps, two separate work streams:

1. **42 -> 65+ GB/s in the decode workload** (in-workload efficiency; kernel is fine, the structure around it is
   the suspect). Every +10% lane throughput is ~+8% decode while the lane is the critical path.
2. **The ceiling itself** (~65-78 GB/s): only fewer bytes on the lane or fewer experts missing VRAM move it.

### Work stream 1 - decode lane efficiency (candidates, cheapest first)

- **a. Thread count / split sweep (measurement only, no code):** lane is pinned at 36 (`MAYA_GLM_CPU_LANE=36`).
  The 2026-11-02 write-up got +25-28% from 22 -> 48 threads on the E5-2690 v4 box. Try 40/42 here, and
  `MAYA_GLM_CPU_SPLIT` 96/144 (the pieces count; default ~48 total). Also one run at 22 (one thread a physical
  core - the row4 kernel is near compute-bound per core, and SMT siblings halve per-thread compute; it is worth
  an A/B even though the 11-14 write-up preferred more threads).
- **b. Pipelined lane phases (code, the structural win):** `lane_experts` runs [gate/up phase] -> serial quant_h
  -> [down phase] -> serial weighted sum, two full-pool barriers a call. Per-expert pipelining (expert i's down
  rows start as soon as its gate/up rows are done, its quant_h on the pool thread that finished it) overlaps the
  two phases; at the common ne<=4 that is potentially +20-30% lane throughput. Bit-exact by construction (each
  expert's rows and the sum order are unchanged). This is the main code change to attempt in the 6262V session.
- **c. Parallelise the serial bits (code, small and safe):** quant_h (per-expert, independent) and the final sum
  (per-output-row, expert order preserved) into the pool threads; ~2-3% of lane time together. Do together with b.
- **d. Kernel micro-tuning (code, needs the 6262V to A/B):** an 8-row lockstep row4 variant (halves the per-row
  scale-setup cost; `glm_lane_row4_avx2.cpp`'s Q2_K kernel is ~65 ops / 84 B / row) and prefetch distance
  (`kPfBlocks` 4 -> 6/8; 4 super-blocks = 336 B ahead is thin for DRAM latency at 4 streams a thread). Expected
  ~5-10%; must be measured (`glm_cpu_bench` prints GB/s per expert directly). AVX-512 is a dead end on Skylake-SP
  (the tree's own bench: AVX2 rows 7-13% faster; no VBMI/VNNI before Ice Lake) - confirmed dead end, do not revisit.

### Work stream 2 - fewer bytes / fewer misses

- **e. Hit-rate ceiling check (measurement):** 58.77% VRAM hit with pools 97% full (8319/8547) and RAM tier
  84% full. Replay the tier policy offline against the expert-profile (`tools/glm_tier_replay.py` over captured
  routing, `MAYA_GLM_USAGE` profile as the prior): if the policy's ceiling at 8547 slots is well above 59%, the
  placement/eviction/promotions (0.42-0.47/tok) have room. The knobs (`MAYA_GLM_PROMOTE_MIN`, `VRAM_EVICT`,
  heat decay) were tuned on the older boxes.
- **f. Route affinity (existing, opt-in, changes answers):** `MAYA_GLM_ROUTE_AFFINITY=0.2` is documented at
  +22-25% decode. The cheap big hammer if the answer drift is acceptable for some use.
- **g. A leaner lane copy (speculative, larger change, changes answers):** the RAM tier holds full Q2_K_XL
  experts (11.69 MiB); a lane-side repack at ~2.0 bpw (or the Maya-XS ~1.6-bit format) would cut lane bytes
  ~25-35%. Only worth it if e/f together are not enough.

## Prefill: short chunks get no prestage - and the copy lane idles 84% of its span

The reported prefill: 368 tokens in 8530 ms (43 tok/s), four sequential per-part chunks (the split's serial hop:
2703 + 2082 + 2062 + 1667 ms). Per part: copy-lane span ~2.0-2.5 s of which **mixer windows (idle) 1.0-2.1 s**,
copies busy only 352-575 ms, and the CPU lane ~105 ms/layer (1992 ms / ~19 layers, compute-bound multi-token
rows - the lane is the per-layer critical path, the staging lane waits for it).

- **The prestage ring never ran: `prestaged 0` on every part.** The prediction blends the usage profile with the
  layer's last-chunk routing, so even a first chunk predicts something - but the gate `T < kPreMinT` (1024
  tokens, `prefill_chunks.hpp`) turns prestage off entirely for shorter chunks. This 368-token chunk - the shape
  every incremental agent/chat turn produces - got nothing. Candidate: let glm-dsa split parts prestage below
  1024 tokens under the existing L1-2 proportional cap (`want >= min(cap,16)` already bounds it); the mixer
  windows (~105 ms/layer idle) easily hide 16-29 experts a layer over PCIe. Expected: a chunky fraction of the
  ~2757 lane experts a part moves to the idle staging lane -> est. 20-40% faster short-prompt prefill.
- **The staging copies ran at only 2.3-3.5 GB/s** (0.83-2.0 GB over 352-575 ms busy) against the ~10-12 GB/s a
  gen3 x16 link should do - and 0.83 GB / 452 staged experts is ~1.8 MB an expert, so staging is per-group /
  partial, not whole-expert copies. Needs `MAYA_GLM_PREFILL_TRACE=1` (per-layer: prestage, copies, cpu lanes'
  ends) to say whether it is copy granularity, ring waits, or the plan's CPU/PCIe balance (`kappa`, learned).
  If the copy lane can be brought anywhere near its link speed, the plan can move far more of the chunk's
  ~250 distinct experts a layer off the CPU lane.
- Long-prompt prefill is in a different regime (chunks >= 1024, full prestage, the docs' 616 tok/s figure) -
the short incremental chunk is the shape that regressed.

## What to collect next (the report's author offered: "the scripts")

On the inference server (any time; these are one-run logs):

1. A fresh start's first ~200 log lines (the `glm split auto:` line with the measured host RAM read GB/s, the
   `glm fast: CUDAx CPU lane:` per-expert ms lines, the `glm prefill: CUDAx chunks of ... prestage %d experts`
   line, the row-halves arena line, the calibration lines).
2. One decode-heavy run with `MAYA_GLM_LANE_PROF=1` -> the `glm lane prof` lines (us a call: act / gate-up /
   h / down / sum, and the calls-by-experts histogram). This pins the serial/barrier fraction exactly and
   validates (or kills) candidate b/c before any code is written.
3. Two prefills with `MAYA_GLM_PREFILL_TRACE=1`: one short (<1024 tokens, the regressed shape) and one long.
4. `MAYA_GLM_CPU_LANE=40` (and `=42`) decode A/B, plus `MAYA_GLM_CPU_SPLIT=96` - config-only, restart-safe.

On the Xeon Gold 6262V machine (needs the VM move or a host-side run; minutes each):

5. `glm_cpu_bench` (build target `glm_cpu_bench`, `build-v100/`): row4 on/off x threads 22/28/36/42. It prints
   lane ms an expert and GB/s directly, plus a bit-identical check of the row4 path.
6. Once candidate d is coded: the same bench A/B for the 8-row kernel and prefetch distance.

Then `tools/glm_tier_replay.py` over captured routing + the expert-profile for the hit-rate ceiling (work
stream 2e).

## Machine plan (agreed 2026-12-18)

- The VM moves to the 6262V machine for the lane work; benchmark runs are short and best done while inference
  is idle. Caveat: if the VM exposes one NUMA node, row-halves behaviour is not representable in-VM - host-side
  runs of `build-v100/glm_cpu_bench` are the cleaner option (same binary, no NUMA distortion).
- The water-cooled V100 16G, when up: correctness/parity runs, the single-GPU prefill path, prestage functional
  tests. Not representative for 4-GPU split performance or SXM2 link behaviour.
- Not taking one of the 4 server V100s for now: the server loses a quarter of its expert pool (decode drops
  further), and its numbers would be contaminated by the other three GPUs and the live conversation load. If
  4-GPU numbers are needed before the 16G is up, a quiet window on the server is better.

## Tree state

Merged origin/main v1.2.22 (22 upstream commits: ds4/serve/qwen4 fixes, nothing GLM-lane-related) with the local
features (idle/wake hooks, `MAYA_GLM_STATE_CACHE`) intact; backup branch `backup-pre-v1.2.22-merge`. Full
rebuild in `build-v100/` after the merge (sm_70, CUDA 12.8).
