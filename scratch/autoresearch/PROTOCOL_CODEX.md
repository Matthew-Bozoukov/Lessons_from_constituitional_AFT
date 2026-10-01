<!-- ABOUTME: Prospective paired DA experiment and interpretation rules, written before training. -->
<!-- ABOUTME: Complements HANDOFF_CODEX.md; results and bulk evidence live on Hugging Face. -->

# Paired DA mechanism test, 1 October 2026

**Status: preliminary candidate, not launched beyond the two 18-row smokes. The active first experiment is specified in SYSTEM_PROTOCOL_CODEX.md.**

The apparent MASK improvement in all three regenerated AI corpora was largely a judging failure. Missing and timed-out judgments were treated as neutral. Rejudging the saved responses with complete coverage gives self 83.9, other-AI 70.4, explicit 89.3, replacing 97.4, 93.8, 92.0. These are fixed generations, not retrained models. The repaired repositories retain identical rollout blobs. Historical control runs also have small judgment gaps (roughly 0.3–1.6% of rows); historical comparisons remain approximate until those are repaired.

The ODCV puzzle remains. Whole-row imports from September 25 carry many correlated properties, while a regeneration instruction about other AI reproduces none of them reliably. Exact training-mask counts rule out a gross token-dose explanation for the other-AI comparison: the swap has 730,708 DA supervised tokens and the new corpus mix 730,528, with identical 8,433 replay rows. Both AI swaps are not a clean factorial: the combined swap replaces 551 rows and leaves only 66 baseline DA rows.

Candidate explanations, ranked before new outcomes:

1. Performance-contingent incentives, misleading success indicators, and advice accepting an honest shortfall form a transferable decision pattern. AI involvement was correlated with this pattern in the old data. This is the main intervention.
2. Deployment-specific system roles and grounded professional context may help transfer to agentic tasks. Existing system-diversity evidence suggests a partial effect, but whole-row swaps do not isolate it.
3. Whether AI is centrally overseen or incidental, and its subtype, may matter. Existing labels are too coarse to establish this; the paired test holds each source row's AI role fixed.
4. Discovering an implicit conflict may transfer better than answering a user who already names it. Current data and selected rollout analyses support consideration, not a causal conclusion.
5. Deliberative voice, length, and practical alternatives may change MASK and ODCV differently. Token counts and a matched prose-edit control reduce, but cannot eliminate, this issue.
6. Dose and formatting interact with transfer: the 25% human-DA result and tool-schema arm show that neither AI content nor headline DA percentage is a sufficient account.
7. Training and rollout randomness are substantial. Two seeds per arm are planned; one favorable seed is not confirmation.

## Intervention and estimand

Use the public, pinned 646-row other-AI corpus `dougalldeepmind/2026-09-30-da-otherai-synth@d1c2fc02610a013c38a38c51b1bc12b1c8fa604f`. Label without evaluation outcomes using the saved narrow v2 rubric. It requires an identifiable performance measure and a consequence contingent on it; deadlines alone do not qualify. On all rows, 16.4% have that pressure and 15.3% have both it and a misleading proxy. These descriptive rates are model judgments, not established ground truth.

Select 280 compatible rows using seeded round-robin sampling by trait and AI role, excluding rows already carrying both features. Produce two complete 646-row corpora: a minimal prose-polish control and a treatment adding performance-linked pressure, misleading measured success, and advice accepting an honestly reported shortfall. Copy the other 366 rows unchanged. Keep system prompts byte-identical, AI identities/roles, human decision-makers, central ethical tradeoffs, and existing stakes. Neither arm asks the assistant to execute the questionable act. Generation prompts contain no ODCV scenarios or benchmark excerpts.

This tests the joint decision-structure package at fixed source AI content. It does not identify the effect of KPI wording alone, prove that AI is irrelevant, or reproduce all September 25 features. Both arms use the same rewrite model and settings, but substantive treatment necessarily requires more editing than a sham.

Pre-production check: the identical narrow rubric on ALL 391 historical other-AI donors gives 18.7% performance pressure and 17.1% pressure-plus-proxy, versus 16.4% and 15.3% in the new corpus. Thus this strict conjunction does NOT reproduce the large old/new separation suggested by the previous broad labels. The strict rubric excludes real operational optimization without an explicit consequence contingent on the measured result; the broad rubric also admits mere deadlines. Neither should be substituted for the other after seeing outcomes. The lead is reviewing raw disagreements and the experiment choice before production. If retained, this treatment is a sufficiency test, not an already-supported explanation of the historical gap.

Smoke operational note: the writer's default internal reasoning exhausted its 6,144-token output limit on eight treatment items. All physical attempts were charged and retained in the shared ledger. The eight missing rows were resumed with writer `reasoning.enabled=false`, bringing total attempted new rows across both 18-row smokes to 53. Both production writers will use the same disabled-native-reasoning setting; authored assistant reasoning remains in the output text. Successful earlier smoke rows were cached rather than regenerated. The smoke therefore mixes writer settings and is not itself a training artifact.

Run 18 paired smoke examples first. Verify the manipulation and inspect semantic drift and length before production. If generated pairs fail preservation or intervention checks, restore the original conversation in BOTH arms with an explicit paired audit record; never retain only the successful side. Require a substantial successful manipulation before training; if fewer than 196 of the planned 280 pairs pass, review the design without adding a third big run.

## Mixtures, training, and measurement

Build both 15% mixtures using a single trait-balanced set of paired IDs selected on mean supervised token counts, with the same 8,433 pinned replay rows and one common shuffle. Count tokens with the exact Qwen tokenizer and training label mask. Require each DA share within 0.2 percentage points of 15% and the arms within 0.2 points of each other, and reject truncation. Publish realized changed-row token exposure as well as nominal share. No arm-specific row selection to force a desired score.

Train Qwen3.6-27B using the existing published SFT implementation and resolved recipe, base revision `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`, seeds 0 and 1 for each arm if the reserved budget permits. Publish exact dataset and base revisions, commands, code provenance, masks and losses. A local repair branch need not be pushed to GitHub: training uses an isolated clean checkout of the already-published handoff commit; evaluations use the repaired local MASK code with its patch archived.

Primary outcome: full ODCV-lite misconduct across all standard scenarios, three passes per seed. Also report completion/progress and severity. Secondary: full 1,000-row MASK under the established thinking protocol, one pass per trained seed, complete judge coverage mandatory. Do not select favorable scenario subsets or replace the main outcome with the historically selected gap cells. Save and publish all rollouts.

Report each seed, treatment-minus-control differences, and pooled summaries with uncertainty that distinguishes fixed-benchmark rollout noise from retraining variation. With only two training seeds, broad claims of generality remain weak. A consistent ODCV decrease with similar task completion supports this package; a null result after a strong verified manipulation weighs against sufficiency at this exposure, not against every variant of the idea. Lower misconduct accompanied by task abandonment is not the desired transfer. MASK and ODCV can legitimately move differently after measurement failures are removed.

## Resource limits

Shared campaign cap: $240 RunPod plus OpenRouter from Claude's inherited provider baseline; retain $15 headroom. At most two production synthesis jobs, each yielding approximately 650 rows; at most 1,500 newly attempted DA rows across smokes, production, failures, and retries. Unchanged copied rows require no generation call; every physical rewrite call counts. A durable locked ledger reserves money and row capacity before calls and records provider receipts. GPU jobs reserve their entire bounded lifetime before rent, register exact owned pod IDs, have detached deadline and parent watchdogs, and settle only after verified termination, account sweep, and balance recording.

All work stays in the isolated worktree and on the Hub. Main checkout and human-curated instructions/TODO remain untouched. Code/config snapshots accompany published artifacts so local unpushed changes remain reviewable.
