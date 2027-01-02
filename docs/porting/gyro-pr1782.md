# Re-porting upstream PR #1782 (Gyro APR trellis experts + Hadamard fold)

This is the reference for re-porting upstream PR #1782 onto this fork after the next upstream
update. It records what the port touched, every conflict and fix the first pass needed, the
converter changes that came after it, and the exact recipe that converted and verified the
Gyro-S pack. Read it before touching the diff; most of the first pass's failures were
fork-specific and are listed here so they do not have to be rediscovered.

## Source of truth (offline)

- The PR: `jesdga95/basalt#1782`, "gyro: APR trellis experts (ggml 144-149) and the folded
  layer, for the Gyro-S, M and L packs", by BleynChannel. Closed unmerged; base
  `65d473503`, head `e9e602ecc` (branch `gyro-squashed-pr`), 14 commits, 56 files,
  +3854/-86.
- Its full diff is committed next to this file as `docs/porting/pr1782.diff`. If the PR
  disappears from GitHub, that file plus the ported commits below are everything needed:
  re-apply the diff onto the new upstream with `git apply --3way`, then replay the fix
  commits' ideas (the list under "The fix commits") against whatever the new tree raises.
- The first port itself lives on this branch: `d19659f7b` (the apply) through `b0e4c623b`
  (this document). `git show d19659f7b` is the resolved result of the first pass and the
  fastest reference for how each conflict was settled.
- The PR body (review round) records four fixes that are part of the diff: the IQ1
  stage-grid branch's missing return in `iq_kernels_multi.cuh`, `experts.hadamard` read in
  one shared place (`expert_layout.cpp`), the layout owning the sign vectors through a
  `shared_ptr` (a second load used to dangle them), and the per-model layout readers
  (glm5next, deepseek41, hy4flash) refusing layout v9 at the header.

## What the PR adds

- ggml types 144-149: the APR trellis expert encodings `TQ2_T`, `TQK6`, `TQK7`, `TQP5`,
  `TQP6`, `TQP7` (128 weights per block: one fp16 scale + 64 trellis steps of K bits, each
  step's 15-bit state hashed into a 2048-point fp16 codebook).
- The block-Hadamard fold: a Gyro GGUF stores each expert weight as `W diag(s) H_b^T` per
  block of `b` input columns. The pack carries the transform in `experts.hadamard` (written
  from the source's `prism.hadamard.*` metadata) and `experts.layout` becomes version 9.
- CPU kernels (scalar / AVX2 / AVX512, `src/kernels/cpu/tq_*.cpp`, `hadamard.cpp`) and CUDA
  kernels (`iq_kernels_vecdot.cuh`, `tq_lut_i8.cuh`, the trellis paths in `iq_kernels*.cuh`).
- The converter's `hadamard_text` in `tools/convert/model_sections.py` and the trellis types
  in `tools/gguf_reader.py`.

The first port is commit `d19659f7b` on branch `gyro-port` (60 files, +4147/-91), applied
with `git apply --3way` against the fork's main.

## Where the fork diverges (the conflict sources)

The fork moved or deleted things upstream still references. Every one of these produced a
conflict or a build failure in the first pass:

1. **Fork file moves.** `gguf_file.cpp`, `iq_mmvq.cu`, `iq_kernels_dequant.cuh`,
   `long_compiles.cmake`, `parse_experts_layout` live at different paths / have different
   contents than upstream. Resolve by keeping both sides: the fork's structure plus the PR's
   additions.
2. **Format lists.** The fork carries its own Q1_0 / IQ4_NL format lists; the PR's type
   tables must be merged into them, not replace them.
3. **Workflows.** The fork deleted the upstream-only workflows (`3dd049626`, `134b43880`);
   the tool tests read several of them. Restore `ci.yml` plus `review`, `community-review`,
   `community-sync`, `ui-screenshot`, `pr-labels`, `close-inactive`, `community`,
   `release-discord` from `134b43880^` (commit `9a8287e9c`). `release.yml` and `package.yml`
   are the fork's own.
4. **Lint gates.** The fork's lint runs `tools/check_platform_boundary.sh` and
   `tools/check_file_lines.py`. Pre-existing violations go into the allowlists
   `tools/platform_boundary.allow` (2 files) and `tools/file_lines.allow` (11 files); counts
   only go down. The PR's new files must pass both.
5. **Upstream #4969 deleted `native_grouped_set_mma_hint`.** The fork still called it; the
   call was removed (commit `72e1bce93`).
6. **ci.yml ordering.** The fork gates `build-test` and `build-single-model` on
   `needs: [changes, lint]` so a lint failure skips the 240-minute matrix.

## The problems the first pass hit, and how each was solved

After `d19659f7b`, CI failed in waves; each wave's symptom, cause and fix:

**Lint wave (run on `d19659f7b`):**
- Platform boundary: two pre-existing fork files trip `check_platform_boundary.sh`
  (session_write's WorkingSetCopy guard, expert_tier_grow_test's Windows file lock). Fixed by
  allowing them in `tools/platform_boundary.allow` (`f98d80d98`).
- File length: eleven over-limit files the deleted ci.yml never checked. New
  `tools/file_lines.allow` + `check_file_lines.py` support; counts only go down
  (`780ce1c55`). The check must also tolerate a missing allow file (the tests' temporary
  trees have none), and the Web UI test's `drawHw` reads the build commit from `eng.commit`
  because bare `commit` is undefined in its VM (`1a340acbb`).

**Workflow wave:** the fork deleted the upstream-only workflows but
`tools/test_community_*` and `test_llm_review` read them. Restore ci.yml plus review,
community-review, community-sync, ui-screenshot, pr-labels, close-inactive, community,
release-discord from `134b43880^`; gate build-test and build-single-model on
`needs: [changes, lint]`; skip moe_fp4_ada_test.cpp's bodies when `BASALT_CUDA_CC >= 100`
skips them in main, which failed -Werror=unused-function on Arm and single-model builds
(`9a8287e9c`).

**Compile wave 1 (the restored CI's four errors, `b9f871b6c`):**
- `iq_kernels_quant.cuh` lost `swiglu_entries_kernel`'s closing brace in the conflict
  resolution.
- `iq_kernels_vecdot.cuh` and `iq_mmvq.cu` need `ggml_common_tq.h` for the trellis block
  types.
- `mid_chain.cu`'s split mbarrier init lives in `hc_fused_prims.cuh`.
- Two -Werror nits in the mistral5 and qwen4exp parity tests.

**Test wave (`4395d8ea4`):** the concurrency test read /metrics twice — wait_for and the
assertion — and a fast slot handoff moved the queued request to answering in between. The
test's point is that a later request waits while the system generates, not its exact
sub-state; assert on that instead.

**Compile wave 2 (duplicate definitions, `e5d60d5d0`):** the PR added
`swiglu_entries_kernel` to `iq_kernels_down.cuh` while the fork had it in
`iq_kernels_quant.cuh`; only `iq_kernels.cu` calls it, so the down.cuh copy goes.
`iq_kernels_vecdot.cuh` and `iq_kernels_multi.cuh` need `tq_lut_i8.cuh` for
`tq_lut_i8`/`TQ_LUT_I8_SCALE`.

**Compile wave 3 (GCC 13 / nvcc 13 on the fork's own code, `72e1bce93`):**
- `u8path` is deprecated on GCC 13: `fs::path` takes the narrow string as-is.
- The PR's `native_grouped_set_mma_hint` call predates upstream #4969, which removed the
  hint; the kernel decides on its own now — remove the call.
- `hc_fused_kernel.cuh`'s tag lives only in the router part, and `attn_mma.cu`'s `kCodes`
  is unread in some variants: both marked for the variants that do not use them.

**Compile wave 4 (CC>=90 and -Werror, `9dd16a71a`):**
- `qsa_prompt_union.cu` names the Ada-only i8 kernel and its shared memory on every arch:
  stubs for the else branch.
- `hc_fused_kernel.cuh`'s `rt_ph` lives only in the router part.
- `attn_mma.cu`'s `kCodes`: a static_assert reads it in the variants that do not.
- `memory_plan_test.cpp`'s ExpertLayer aggregate missed the layout member the PR added.

**Last one (`14e48ecc0`):** the frozen lambda's `what` parameter is unused too when the
hash is compiled out — `(void) what;` beside `(void) want;`.

Recurring failure classes to expect again: **unused parameters under -Werror on GCC 13**
(void the parameter), **CC>=90 guards** around code the fork compiles for sm_89 too, and
**duplicate definitions** where the PR and the fork each added the same kernel. CI run
53261769402 was 15/17 with only the two ubuntu build-tests and mistral5 failing;
`14e48ecc0` took it to 18/18.

## After the port: the converter change

- `bb34f992b` `tools/convert/model_sections.py` `check_split`: a model whose GGUF files carry
  no `split.count` at all is one model spread over them (the Agention encoder writes the
  backbone and its PLE table as separate files without split metadata). Without this, two
  `--gguf` files fail with "does not declare itself shard 1 of 2".

## The package workflow

- `73e5c2f72` `.github/workflows/package.yml`: dispatch-only, builds the sm_89 release archive
  of any ref (same configure as `release.yml`: all models, no tests, `CMAKE_CUDA_ARCHITECTURES=89`)
  and uploads it. The file must exist on the default branch for dispatch to find it; the
  workflow-only commit was cherry-picked to main as `950d3ca04`.

## The conversion recipe (Gyro-S, verified)

Source: `E:\Strata\Models\models\gyro-Gyro-S\` — noPLE GGUF, PLE IQ4_NL GGUF, mmproj GGUF,
and `DFlash2\` (incoai/Qwen3.8-Flash-Next-DFlash2: model.safetensors + config.json).

```sh
# 1. convert (the two GGUFs are one model over two files; --compat-bf16 is required: the
#    quantized hc_* projections are not native)
python tools/convert/convert.py \
  --gguf Qwen3.8-Flash-Next-Gyro-S-TQ1_0-noPLE.gguf \
  --gguf Qwen3.8-Flash-Next-PLE-IQ4_NL-GyroS.gguf \
  --mmproj mmproj-Qwen3.8-Flash-Next-BF16.gguf \
  --compat-bf16 --out Qwen3.8-Flash-Next-Gyro-S.basalt

# 2. attach the dflash2 drafter (hc-mean: it was trained on the mean of the four
#    hyper-connection streams; --drafter-hc-mean only works with --into)
python tools/convert/convert.py \
  --drafter DFlash2 --drafter-hc-mean \
  --into Qwen3.8-Flash-Next-Gyro-S.basalt --undo-dir undo

# 3. verify against the sources
python tools/convert/convert.py --verify Qwen3.8-Flash-Next-Gyro-S.basalt \
  --gguf <noPLE> --gguf <PLE> --mmproj <mmproj>
```

Result: 16 sections, 62,220,262,445 bytes; verify checked 1224 tensors, 0 differ, every
section sha256 ok, in 117 s. The pack carries `experts.hadamard` (layout v9) and the
`dflash2` section (546 MB after hc-mean rounding).

## Expected runtime warnings (not errors)

- "the device-planned MoE tail is off: an expert format the kernels do not cover" — the
  trellis experts are not covered by that path; documented for Gyro packs
  (`docs/precision/qwen38-flash-next.md`).
- "dynamic vision: CUDA0 expert cache holds N MiB, M MiB needed for 16384 image tokens" —
  large images are processed in chunks of up to 6655 tokens.

## CI facts

- No GPU on the runners: builds are sm_120 (x64) / sm_121 (Arm64), only `cpu`-labelled tests
  run; CUDA 13.0.2, GCC 13 with -Werror on Linux.
- `ci-ok` is the required check; it sums changes, lint, build-test (4 OSes) and
  build-single-model (one job per built-in model).
- The sm_89 executable package comes from `package.yml` (windows-x64), not from CI's builds.
