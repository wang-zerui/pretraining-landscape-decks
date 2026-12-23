---
title: "SpecFlow: History-Driven Speculative Rollouts for RL Post-Training"
authors: "Jane Doe*, Wei Zhang, Ravi Kumar, Alice Chen"
affiliations: "Example University · Example Labs"
venue: "OSDI 2026"
url: "github.com/example/specflow"
theme: light
font: Calibri
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 15
---

<!-- story:
plot: P2 unnoticed fact, fused with P1 (existing fixes trade accuracy for speed)
mcguffin: "history-as-draft"
villain: token-by-token regeneration of text the previous step already produced
bar: synchronous on-policy training (no staleness, no truncation)
pain: rollout is 84% of step time
suitors: truncation (dies: loses long-tail signal), asynchrony (dies: stale weights)
dark: rollout must get faster without changing what is generated -> impossible?
turn: 75-95% of tokens recur verbatim in the next step (measured, Sec. 2.3)
tags: ❶ draft quality varies per prompt  ❷ long-tail rollouts idle the batch
release: up to 2.4x end-to-end, 3.1x on rollout (time, same unit as the pain)
-->
<!-- Fictional example: every number here is a placeholder for format only. In a real deck, every number
     comes from the paper; write TODO where it is not known. Figures under figures/ are drawn with
     ipads-arch-figures at slide scale (templates/slide-fig-full.svg) and split with scripts/svg_builds.py.
     This compact template shows each beat once; a real 15-minute deck has 3-5 slides per quest. -->

# RL post-training is now the standard recipe for reasoning models
%% beat: hook
![RL step: rollout → reward → update](figures/rl_loop.png){right 50%}
- Rollout: the policy generates thousands of responses per step
- Training: rewarded responses update the policy
<!-- notes: Open on shared ground: every reasoning model you have heard of this year is post-trained with RL. One step has two phases; keep the picture, we will zoom into rollout. -->

# Rollout dominates every training step
%% beat: stakes
%% big: 84%
%% sub: of step time is rollout; training GPUs idle meanwhile
%% source: Measured on three RL workloads (Sec. 2.2 of the paper)

# Rollout is autoregressive: one token per forward pass
%% beat: background
![Decode loop on the running example: prompts P1-P4, tokens appended one per pass](figures/bg_decode.png){full}
<!-- notes: Here is the running example we keep for the whole talk: four prompts, P1 to P4, on one rollout worker. Each forward pass appends one token per prompt. P3 is the long one. Every later picture reuses these four rows, so remember P3. A step ends only when the longest response finishes. -->

# Truncation caps P3 and throws away its signal
%% beat: suitor
![Truncation on the toy: P3 cut at the cap, cut tokens hatched red](figures/suitor_trunc.png){right 55%}
- Long responses carry the hardest reasoning
- Cut at the cap: !!reward on P3 is lost!!
<!-- notes: The first fix used in practice: cap the length. On our toy, P3 is cut where the hatch starts. That is exactly the response the model learns most from, and the paper measures the accuracy drop it costs. So truncation buys speed by changing what we train on. -->

# Asynchrony overlaps phases but trains on stale weights
%% beat: suitor
![Two lanes: rollout of step t+1 runs on weights of step t](figures/suitor_async.png){right 55%}
- Rollout of step t+1 uses weights from step t
- !!Off-policy gap!! grows with the overlap
<!-- notes: The second fix keeps lengths but overlaps rollout with training. The figure shows two lanes; the arrow marks that step t+1 is generated with the old weights. That is a different algorithm with a staleness correction, and it is what the bar excludes. Note what it keeps: the previous step's output is already in hand. -->

# The root cause: every step regenerates text it already has
%% beat: villain
![Step t and step t+1 outputs on the toy, identical spans highlighted](figures/villain_regen.png){full}
> Neither GPU speed nor batching is the bottleneck: token-by-token regeneration is
<!-- notes: Put step t and step t+1 side by side for our four prompts. The highlighted spans are identical, yet the system regenerates them one forward pass per token. That is the structural cause, not any particular system, and both earlier fixes inherit it unchanged. -->

# Faster, but nothing may change in what is generated
%% beat: dark
![Dilemma: (a) change outputs → faster but off-policy (b) keep outputs → token-by-token](figures/dark_dilemma.png){full}
<!-- notes: So here is the corner we are in. Option a, change the outputs: faster, but we lose on-policy semantics. Option b, keep the outputs exactly: then each token costs one pass. It looks like we must pick one of the two, and every system so far has picked option a. -->

# 75-95% of tokens recur verbatim in the next step
%% beat: observation
![Token overlap between adjacent steps across training](figures/obs_overlap.png){right 60%}
- Clipped updates move the policy slowly
- Holds across three workloads
<!-- notes: The measured fact from Section 2.3. Across training, consecutive steps share 75 to 95 percent of their tokens verbatim. It follows from how PPO-style clipping limits each update. -->

# Insight: last step's output is a free draft for this step
%% beat: insight
![Existing: regenerate every token | Ours: verify history as a draft in one pass](figures/insight_before_after.png){full}
> ==History-as-draft==: speculate from step t, verify with step t+1's weights, output unchanged
<!-- notes: This turns the dilemma around. Speculative decoding verifies drafted tokens in one forward pass and keeps the output distribution exactly the target model's. We do not need a draft model: the previous step is the draft. Left panel: today, one pass per token. Right panel: one pass verifies a whole span of P1 that recurs. -->

# Simple idea, two challenges to make it pay
%% beat: challenges
- ❶ Draft quality varies per prompt → ==AdaDraft==
- ❷ Long rollouts still idle the batch → ==ShadowPipe==

# SpecFlow: history-as-draft in the rollout loop
%% beat: overview
![Overview: history store → AdaDraft ❶ → verifier → ShadowPipe ❷](figures/overview.png){full}
<!-- notes: The whole system on one picture. The history store keeps step t outputs. AdaDraft, badge one, decides how much of each draft to propose. The verifier is the unchanged policy model. ShadowPipe, badge two, decides which work runs together. We now walk through each badge on our four prompts. -->

# ❶ A fixed draft length wastes passes on divergent prompts
%% beat: quest
![Toy: P2 diverges after 3 tokens; a fixed window verifies 13 rejected tokens](figures/q1_problem.png){full}
<!-- notes: Back to the toy. P1 and P4 repeat almost all of last step. P2 diverges after three tokens. With a fixed window of 16, the verifier still processes 13 tokens of P2 that will be rejected. Multiply by thousands of prompts and the speedup disappears. -->

# ❶ AdaDraft grows the window on accepts, halves it on rejects
%% beat: mechanism
![AdaDraft state 1](figures/q1_mech_s1.png){full}
--
![AdaDraft state 2](figures/q1_mech_s2.png){full}
--
![AdaDraft state 3](figures/q1_mech_s3.png){full}
> Each prompt converges to the window its history supports
<!-- notes: State one: every prompt starts with the same small window. State two: P1 and P4 accept everything, so their windows double, shown in blue. State three: P2 rejects, so its window halves and the wasted verification goes away. Finished steps fade so you can follow the live one. -->

# ❷ P3 still runs alone at the end of every step
%% beat: quest
![Lane timeline on the toy: P1, P2, P4 finish; P3's tail leaves the batch idle](figures/q2_problem.png){full}
<!-- notes: Speculation shortens every row, but P3 is still the longest. Once P1, P2 and P4 finish, the batch runs P3 alone; that hatched area is idle capacity. This tail is where the remaining time goes, and AdaDraft cannot help because P3's history really is long. -->

# ❷ ShadowPipe fills the tail with next step's short prompts
%% beat: mechanism
![ShadowPipe state 1](figures/q2_mech_s1.png){full}
--
![ShadowPipe state 2](figures/q2_mech_s2.png){full}
<!-- notes: State one is the idle tail from before. State two: ShadowPipe pairs P3's tail with the short prompts of the next step, drafted from history, so the batch stays full. Lengths are predictable precisely because history tells us them, which is the same fact that gave us the draft. -->

# Putting it together on the toy
%% beat: together
![Full timeline: AdaDraft ❶ shortens rows, ShadowPipe ❷ fills the tail](figures/together.png){full}
<!-- notes: Both mechanisms on our four prompts. Rows are shorter because of AdaDraft, badge one, and the tail is filled because of ShadowPipe, badge two. Same prompts, same outputs, a much shorter step. Now let us check this holds at scale. -->

# Evaluation: faster training, same training?
%% beat: setup
- 32×H100, three RL workloads (math, code, agentic)
- Baselines: veRL, AReaL, truncation
- Q1 end-to-end · Q2 ❶ vs ❷ · Q3 cost

# SpecFlow cuts step time by up to 2.4× (1.7× average)
%% beat: result
![Step time vs baselines, ours highlighted](figures/e2e.png){right 60%}
- Same reward curve as synchronous veRL
> Rollout alone: 3.1× faster
<!-- notes: Same unit as the 84 percent we opened with: time per step. -->

# ❶ gives most of the speedup, ❷ removes the tail
%% beat: breakdown
![Ablation: base → +❶ AdaDraft → +❷ ShadowPipe](figures/breakdown.png){right 60%}
- ❶ AdaDraft: 1.9×
- ❷ ShadowPipe: further 1.3×

# The cost: 3.1% extra memory for drafts
%% beat: overhead
![Memory overhead](figures/overhead.png){right 55%}
- Drafts are token IDs, evicted after one step

# Summary
%% beat: summary
- Rollout is **84%** of RL step time; **75–95%** of tokens recur
- ==History-as-draft==: speculate from last step, output unchanged
- ❶ AdaDraft + ❷ ShadowPipe: **up to 2.4×** end-to-end
- Thanks! Questions?
%% qr: https://github.com/example/specflow
