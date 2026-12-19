# Review Instructions

This goal is an external contribution to `sfumato-ai/seppia`. Continue implementation only on this isolated candidate branch. Before source edits, complete required reviews, then follow the repository contribution and test workflow. Never place production code into the Orin build repository until CI and Orin build/test/benchmark checks pass.

## Goal

Bring DFlash2 checkpoint restoration and Qwen4 segmented compact-Q4 gap remapping to the current upstream base while preserving the Orin CUDA 12.2/sm_87 compatibility and production optimizations from `laoguodong/seppia-orin-sm87`.

## Current Candidate State

- Current integration worktree is based on upstream `b4b1974809435315d8b404fb781aaf4f52ae1c6d`.
- CUDA 12.2 compatibility commit plus candidate checkpoint/Q4 commits have been cherry-picked. The candidate code itself originated at `db392ae` on upstream base `2162924` and passed CPU, sanitizer, sm_86/sm_89/sm_120 and Windows CUDA builds. That validation does not cover the new rebase or Orin.
- `src/models/common/model.h`'s arch table conflict was resolved to retain all eight entries, including NemoChonk, with fixed-size `std::array`. This resolution is committed as `61fd31b`.
- The original candidate PR remains open at `https://github.com/laoguodong/seppia/pull/2`.
- A previous Orin CUDA 12.2 validation run `50382750090` built a compatibility baseline only and did not contain the candidate functionality.
- Production changes in Orin repo include GDN commit folding, fused DFlash2/MoE kernels, async linear commit, wide CUDA graph, Direct-PLE overlap, segmented Q4 shortlist, and Orin-specific DFlash2 settings. They must be preserved and reconciled with current upstream. Do not make a production artifact from the candidate delta alone.

## Required Work

1. Read `CONTRIBUTING.md`, `AGENTS.md`, `docs/CODING_STYLE.md`, `docs/PERF_ENGINEERING.md`, `DESIGN.md`, and the four `AUDITOR_*` files. Spawn the four required read-only auditors in parallel and resolve blockers before code changes. For `.cu` changes, follow `ROOFLINE_WARLORD`; after final integration and live tests, run `BIG_CHIEF_UNSLOP` last on the final SHA.
2. Inspect the latest upstream commits and rebase interactions. The latest fetched main is currently `b4b1974`. The candidate currently uses the `2162924` implementation assumptions. Review possible interactions with newer vision slicing, engine admission/plan, DFlash2, and Qwen4 behavior.
3. Inspect the full production patch in `seppia-orin-sm87` and construct an explicit functional inventory of Orin changes. Re-apply/reconcile only the required compatibility and performance changes onto the new upstream candidate. Keep patch generation reproducible and verify all candidate features remain enabled.
4. Run `git diff --check`, strict changed-file scans, CPU tests, TSan, ASan/UBSan, CUDA build/spill checks, and targeted Q4 gap parity tests. Existing full-repo lint failure was isolated to historical duplicate/helper and `tests/orin/ple_hash_test.cu` scan issues, with zero dirty-file hits. Do not suppress or broaden scope to unrelated historical lint.
5. Build the fully integrated candidate with CUDA 12.2/ARM64 using the existing `build-orin.yml` only after the integration patch is correct. Then transfer artifact directly from CI to Orin, check SHA-256, execute DFlash2 checkpoint save/reset/restore/slot-reuse tests, compact-Q4 nonzero-gap parity, output/logit parity, and apples-to-apples throughput A/B against production.
6. Deploy only if all functional checks pass and no production speed regression is observed. Update the Orin repository and upstream PR with measured artifacts/results only after acceptance. Preserve current production binary until then.

## Latest Verified State

- Candidate generic CUDA run `50428481990` succeeded on all sm_86, sm_89, sm_120 and Windows CUDA 12.8 jobs.
- CPU/Linux/Windows and TSan/ASan/LSan/UBSan passed in run `50428481942`; the only workflow failure was repository-wide strict style scan historic findings. It had zero changed-file hits.
- No candidate ARM64 artifact, no board validation, no deployment, and no upstream functional PR update from this recent phase.
## Immediate Integration Caution

- The Orin repository is a separate patch-distribution repository. Its present source patch includes production-only optimized changes and is based on upstream `5a16f30`. Simply replacing the base pin with latest upstream and changing the patch to cover the full source delta can be very large and fragile. First create a manifest of the required production features and identify which are already present upstream, then port only missing changes and validate on Orin.
- Do not push branches, open or update PRs, or deploy until all local review and hardware gates pass. An existing PR is open, but rebase fixes should be pushed only after checks.
- Current date for this work is 2026-12-19.
