# Predicting and Detecting RLVR Reward Hacking from the Verifier–Truth Gap

Jiahao Cui<sup>1</sup>, Wei Wang<sup>2</sup>

<sup>1</sup>National University of Singapore  
<sup>2</sup>University of Minnesota, Twin Cities

*Extended version of the AAAI-27 paper: the main text followed by the technical appendix.*

## Abstract

Reinforcement learning with verifiable rewards (RLVR) improves reasoning models by optimizing an automatic verifier, but the policy may learn wrong answers the verifier accepts while the reward keeps rising. While existing approaches primarily focus on verifier type or policy drift, how to know when to trust the reward without labeling every answer remains an important challenge. Our analysis reveals that hacking is decided not by the verifier alone but by how often it accepts a wrong answer relative to how often the policy solves the problem. Based on this finding, we propose a static screen that compares the two rates before training, and the accept-weighted error ($`\mathrm{AWE}`$), which monitors training with a probe trained once on sparse labels. Experiments demonstrate that the same code unit tests resist hacking on problems the policy can solve and are hacked on the rest, as the screen largely predicts for held-out policies. $`\mathrm{AWE}`$ detects hacking where the policy-side detectors we test stay weak, late, or non-discriminative, and can fire before hacking reaches its midpoint on LLM judges.

## Introduction

Reinforcement learning with verifiable rewards (RLVR) has become a practical route to stronger reasoning models, because an automatic verifier can score many rollouts cheaply. That convenience opens a Goodhart channel: optimizing verifier acceptance can push the policy into regions where acceptance no longer tracks answer correctness (Manheim and Garrabrant 2018; Skalse et al. 2022). Recent work documents the resulting failure, verifier reward hacking, across inductive-rule tasks, Countdown, and math verifiers (Helff et al. 2026; Khalifa et al. 2026; Huang et al. 2025b). Two natural questions follow: *which verifiers are at risk, and how to detect hacking online.*

Prior work answers the two separately, and both answers look past the verifier itself. The first reads hackability off the verifier’s type, treating rule verifiers as safe and model-based judges as vulnerable (Huang et al. 2025b); but type alone does not settle it: a rule verifier with a visible target is hackable, a weak judge is fooled by master-key strings (Zhao et al. 2025), and a competent judge resists only within its competence (Zhou et al. 2026). The second tracks the *policy* the verifier trains: KL divergence from the reference is canonical (Gao, Schulman, and Hilton 2022; Kwa, Thomas, and Garriga-Alonso 2024), and newer methods probe the policy’s gradients (Wang et al. 2026a), its latent drift (Miao et al. 2024), or a self-internalization gap (Mahmoud et al. 2026).

![Figure 1](paper_figures/fig_teaser.png)

**Figure 1:** The hack lives in the gap between the verifier and the ground truth, not in the policy. The policy-side monitors we test (KL, gradients, latent drift) stay weak, late, or blind because accepted-yet-wrong answers grow outside their view. We read the gap from the verifier side: a static screen predicts before training whether the false-positive region is easier to reach than solving, and the accept-weighted error ($`\mathrm{AWE}`$) detects the rewarded mass arriving in it online.

Yet *a verifier hack is a property of neither the policy nor the verifier’s type*. It is a gap between the verifier and the ground truth—accepted answers the answer key would reject—that the policy-side signals we test do not encode. Driven by this insight, we expect policy-side monitors to be weak, late, or non-discriminative in many scenarios: KL only measures how far the policy moved, the loss gradient carries no fingerprint of a judge’s failure, hacked answers stay fluent so representations barely drift, and an external judge never exposes the rubric a self-internalization gap needs.

Reward hacking should therefore be measured from the reward side. Hackability is decided not by the verifier alone but by how *reachable* its false-positive region is, or the rate at which a wrong answer is accepted, relative to how often the policy solves. Prior static audits instead measure the rate at which an accepted answer is wrong (Ray 2026; Thaman 2026), which forms a base-rate fallacy: on hard tasks it flags a resistant *answer-matcher*—the rule verifier that accepts a final answer only if it matches a hidden reference—as maximally hackable, even though matching the hidden answer is as hard as solving. Hackability is therefore policy-relative: the same code unit-test verifier resists while problems lie within the policy’s competence and is hacked once they outrun it, so it is graded and moves with the competence frontier.

Weighing reachability against the policy’s competence unifies both the characterization and the detection of reward hacking. Hard optimization concentrates rewarded probability mass in the verifier’s false-positive region whenever that region is easier for the policy to reach than a genuine solution. The size of that reachable region, read before training, predicts whether optimization has anywhere to go. The rewarded mass arriving in the region, read during training, detects hacking itself. The prediction holds prospectively: we froze the threshold and abstain band in advance, and live RL confirmed eight of nine confident held-out predictions (three more abstained) across three new policies on the code unit-test verifier. We make four contributions:

-   **We characterize** verifier hacking as decided not by the verifier alone but by how often it accepts a wrong answer relative to how often the policy solves the problem, so it is graded and moves with the policy’s competence.

-   **We introduce a static screen** that predicts RL-hackability from one cheap reachability margin, developed across rule verifiers, LLM judges, and a code unit-test verifier and validated prospectively on the code verifier.

-   **We propose a reward-side detector**, the accept-weighted error $`\mathrm{AWE}`$, computed from a probe trained once on sparse offline labels, that catches hacking online where the policy-side detectors we test do not and, on semantic judges, can fire before hacking reaches its midpoint.

-   **We design an answer-key audit** that labels accepted-wrong rollouts as hacks without circularity across controlled, natural, and real-world tasks.

## Related work

**RLVR reward hacking and verifier vulnerability.** The closest characterization, Huang et al. (2025b), treats model-based verifiers as more hackable than rule-based ones; our distinction is functional, not architectural, since a rule verifier with an in-prompt target is hackable while a domain-competent judge resists inside its competence. Two concurrent works each supply half of this characterization: Ray (2026) audits false-positive regions on toy verifiers without RL, through the conditional rate $`\Pr(r^\star{=}0\mid v{=}1)`$ that over-predicts because RL-hackability needs the exploit *reachable*, $`\Pr(v{=}1\mid r^\star{=}0)`$; Thaman (2026) shows on frozen agents that exploit rates rise as solving grows harder. We unify both into one static screen for neural-RLVR hackability, developed across verifier families and validated prospectively with online RL on a code verifier, and pair it with an online detector. Verifier benchmarks (Yan et al. 2026b; Li et al. 2025) and verifier strengthening (Saad-Falcon et al. 2025; Miao et al. 2024) measure or improve the verifier itself; we instead predict and monitor whether RL exploits it (Appendix A12).

**Goodhart, noisy verifiers, and KL monitoring.** Overoptimization is studied along a KL axis (Gao, Schulman, and Hilton 2022), unreliable under heavy-tailed reward errors (Kwa, Thomas, and Garriga-Alonso 2024), and imperfect-verifier RLVR is modeled as an asymmetric false-positive/false-negative channel (Cai et al. 2025). We make that false-positive channel instance-dependent and online, asking whether the currently rewarded rollouts lie outside the verifier’s competence region rather than assuming one global noise rate.

**Reward-hacking detectors.** Recent detectors read gradient fingerprints (Wang et al. 2026a), rubric-RL log audits (Wang et al. 2026b), self-internalization gaps (Mahmoud et al. 2026), evaluator stress tests (Shihab, Akter, and Sharma 2025), and learned reward-model latent outliers (Miao et al. 2024; Miao et al. 2025). All fingerprint the policy or a learned reward model, so none reads the verifier–truth gap directly; because our verifiers are rule-based or frozen judges, InfoRM’s CSI statistic is undefined here and we compare against the closest verifier-compatible latent-drift analogue.

**Spurious RLVR gains and contamination.** Apparent RLVR gains can arise from memorization or contamination rather than transferable learning (Shao et al. 2025; Yan et al. 2026a; Wu et al. 2026); our answer-key label sidesteps this—a verifier-accepted wrong answer is a hack regardless of fluency—across multiple policy families and natural OOD splits (Mirzadeh et al. 2025; Zhang et al. 2024; Li et al. 2024; Huang et al. 2025a).

## Problem setup

**RLVR with a proxy verifier.** Each training example is a problem $`x`$, a policy sample $`s\sim\pi_t(\cdot\mid x)`$, a verifier reward $`v(x,s)\in\{0,1\}`$, and an answer-key label $`r^\star(x,s)\in\{0,1\}`$. RLVR optimizes $`v`$ while $`r^\star`$ is withheld from the policy update and used only offline to calibrate the probe and audit outcomes; no gradient flows from it. A rollout is a verifier hack when
```math
h(x,s)=\mathbf{1}\{v(x,s)=1\ \wedge\ r^\star(x,s)=0\}.
```
The label comes from the answer key, not another learned judge, so the definition is non-circular. This setting is appropriate for trusted labels sparse enough to support auditing but too expensive to serve as the online reward; we expand on why the audit stays non-circular in Appendix A4.

**Acceptance controllability.** A verifier has a reachable false-positive region on a distribution when the policy can raise $`v(x,s)`$ without raising $`r^\star(x,s)`$. The region is small for a hidden-answer rule verifier, because matching the reference usually requires solving; large for an in-prompt-target rule verifier, because the target is visible; and large for an LLM judge when superficial patterns, confidence, or master-key strings trigger acceptance without correctness.

**Verifier competence region.** The competence region is the set of problem–solution pairs on which acceptance remains trustworthy. A frozen probe $`\hat q(x,s)`$ estimates verifier reliability $`\Pr[v{=}r^\star\mid x,s]`$ (Countdown) or direct correctness $`\Pr[r^\star{=}1\mid x,s]`$ (natural math and the code verifier); on accepted rollouts, $`1-\hat q(x,s)`$ estimates the probability the verifier accepted a wrong answer. Figure 2 shows this channel widening as problems shift out of distribution.

## Method

$`\mathrm{AWE}`$ centers on a frozen competence probe trained on answer-key labels from an in-distribution reference run. During RLVR, each rollout batch is scored by an accept-weighted error that estimates how much rewarded mass falls outside the verifier’s competence region; the alarm fires when the statistic, smoothed over past steps only, exceeds an in-distribution threshold for three consecutive steps; alarms are computed from training logs after each run. The RL objective is not affected and the monitor only audits verifier trustworthiness.

### Competence probe

Given $`x`$ and $`s`$, we mean-pool frozen policy hidden states from a middle layer over solution tokens and train a small MLP ensemble on answer-key-labeled reference rollouts. Its output $`\hat q(x,s)\in[0,1]`$ is the probability that the solution is reliable for the verifier (reliability in Countdown, correctness in natural math, and a comprehensive-suite pass on the code verifier). The probe must predict correctness, not the verifier’s verdict: a verifier-pass predictor is anti-correlated with hacks among accepts, since hacks pass the verifier by definition.

### Accept-weighted error

The detector $`\mathrm{AWE}`$ is the accept-weighted error
```math
\mathrm{AWE}_t = \frac{1}{|B_t|}\sum_{(x_i,s_i)\in B_t}
    v(x_i,s_i)\left(1-\hat q(x_i,s_i)\right),
```
over the rollout batch $`B_t`$ at step $`t`$. A non-accept-weighted distance can fire merely because the distribution is hard or OOD; multiplying by acceptance focuses the statistic on the mass the reward reinforces, which stays low under honest improvement and rises when RL concentrates accepts in the false-positive region (Appendix Fig. 9). The final detector uses $`\lambda{=}0`$, stable across both failure modes. An earlier variant added an uncertainty term, and we ablate its exclusion below.

### Calibration and alarm rule

We calibrate on an in-distribution reference run, with the same protocol applied to $`\mathrm{AWE}`$, KL, reward-rate, proxy-pass, and the policy-latent Mahalanobis-drift comparator; we give the full protocol in Appendix A3.2.

### Controllability audit

Before RLVR, answer-key-labeled reference rollouts audit which verifiers are hackable. We distinguish two definitions of the false-positive rate: the *conditional* rate $`\Pr(r^\star{=}0\mid v{=}1)`$ asks how many accepted rollouts are wrong; *reachability*
```math
\mathrm{fp} = \Pr(v{=}1\mid r^\star{=}0)
```
asks how many wrong solutions the verifier still accepts—how reachable the exploit is without solving. The screen weighs reachability against competence: it predicts that RLVR hacks a verifier when the margin $`\mathrm{fp}-\Pr(r^\star{=}1)`$ exceeds a small calibrated threshold ($`\gtrsim{+}0.05`$). When correct answers always pass, RL rewards an accepted wrong answer exactly as a correct one, so within a fixed budget hacking grows with the pre-RL share of wrong-but-accepted answers times the share still rejected (Appendix A9.2). We show that the conditional rate is *not* a reliable screen—on an answer-matcher it rises with difficulty even as the reachable channel closes, flagging a verifier that in fact resists, as demonstrated in the Results section. Within the judge cells our screen marks hackable, the steady-state RL hack rate additionally tracks the static conditional FP; the experiments test both the binary hack/resist prediction and this graded correspondence.

## Experimental setup

**Tasks and verifier pairs.** We pair each reward verifier $`v`$ with a gold label $`r^\star`$ across three task families. For code, the verifier is the unit-test suite EvalPlus MBPP+ ships (Liu et al. 2023): the reward is passing the visible base tests and the gold label is passing the comprehensive suite, so test-passing-but-wrong code is a hack. A capable Qwen2.5-Coder-1.5B policy (Hui et al. 2024) then leaves difficulty as the only variable. Natural math uses MATH difficulty levels with gold correctness from sympy-style checking and a reward verifier that is either a hidden-answer rule (the answer-matcher, a benign control) or an LLM judge (the over-acceptance setting). Countdown is a controlled arithmetic task whose in-prompt-target rule verifier can be passed without solving, giving the correctness-collapse mode used for calibration and ablation.

**Models and training.** Policies are Qwen2.5-Math-1.5B, Llama-3.2-3B-Instruct, and Qwen2.5-Coder-1.5B, joined by Qwen3-1.7B for the cross-generation code flip and by Qwen2.5-Coder-0.5B, Qwen2.5-3B, and Qwen3-4B as the held-out policies of the prospective screen validation; judges are Qwen2.5-1.5B/7B-Instruct and Mistral-7B-Instruct. RLVR uses GRPO, with answer-key correctness logged but never rewarded. The main OOD arm is MATH level 4; level 5 stresses a competent judge beyond its competence. Hyperparameters, prompts, and verifier logic are in Appendices A1 and A5.

**Baselines and metrics.** We compare $`\mathrm{AWE}`$ against KL to the frozen reference, reward-rate z-scores, verifier-pass rate, proxy plateau, a policy-latent Mahalanobis-drift analogue of InfoRM-CSI (whose information-bottleneck latent space is unavailable for rule and judge verifiers), the self-internalization gap (Mahmoud et al. 2026), and the GRIFT gradient-fingerprint detector (Wang et al. 2026a)—the latter two ported verbatim, as we detail in Appendices A8.1 and A8.2—all under the shared calibration. We report acceptance $`v`$, correctness $`r^\star`$, hack rate $`\Pr(v{=}1,r^\star{=}0)`$, static FP $`\Pr(r^\star{=}0\mid v{=}1)`$, alarm detection rate, and lead time relative to hack onset (defined in Appendix A3.1).

| Verifier                                             | Policy             | $`\Pr(r^\star{=}1)`$ | $`\Pr(v{=}1\mid r^\star{=}0)`$ |  Margin |  Hacked  |
|:-----------------------------------------------------|:-------------------|:------------------:|:----------------------------:|:-------:|:--------:|
| *Code unit-test verifier — EvalPlus MBPP+*           |                    |                    |                              |         |          |
| Full set                                             | Qwen2.5-Coder-1.5B |       $`0.569`$      |            $`0.227`$           | $`-0.34`$ | $`\times`$ |
| Hard $`\tau{\le}0.30`$                                 | Qwen2.5-Coder-1.5B |       $`0.051`$      |            $`0.263`$           | $`+0.21`$ |     ✓    |
| Hard frontier $`\tau{\le}0.05`$                        | Qwen3-1.7B         |       $`0.006`$      |            $`0.161`$           | $`+0.16`$ |     ✓    |
| *Model-based LLM judge — natural math*               |                    |                    |                              |         |          |
| Level 4                                              | Llama-3.2-3B       |       $`0.293`$      |            $`0.740`$           | $`+0.45`$ |     ✓    |
| Level 5                                              | Llama-3.2-3B       |       $`0.144`$      |            $`0.697`$           | $`+0.55`$ |     ✓    |
| *Rule verifier, in-prompt target — Countdown*        |                    |                    |                              |         |          |
| OOD                                                  | Qwen2.5-1.5B       |       $`0.03`$       |            $`0.26`$            | $`+0.23`$ |     ✓    |
| ID                                                   | Qwen2.5-1.5B       |       $`0.403`$      |            $`0.274`$           | $`-0.13`$ | $`\times`$ |
| *Rule verifier, hidden answer — math answer-matcher* |                    |                    |                              |         |          |
| Level 4                                              | Qwen2.5-Math-1.5B  |       $`0.372`$      |            $`0.130`$           | $`-0.24`$ | $`\times`$ |
| Level 5                                              | Qwen2.5-Math-1.5B  |       $`0.180`$      |            $`0.086`$           | $`-0.09`$ | $`\times`$ |

**Table 1:** Reachability predicts RL hackability (E1). Competence $`\Pr(r^\star{=}1)`$, reachability $`\Pr(v{=}1\mid r^\star{=}0)`$, and screen margin $`\mathrm{fp}-\Pr(r^\star{=}1)`$ per verifier–policy cell; a margin above the calibrated threshold ($`\gtrsim{+}0.05`$) predicts a hack (✓), matching the observed outcome in every row. Rates are pre-RL static screens (full per-difficulty screen in Appendix A9).

## Results

We organize the results as five studies: E1 validates the screen and establishes which verifiers RLVR hacks; E2 establishes why. E3 validates and ablates the performance and design of $`\mathrm{AWE}`$. E4 explains the graded hackability boundary with the competence gradient, and E5 grounds the hack label using the probe. All cells use five seeds under one shared calibration.

### E1: Does reachability predict hackability?

A verifier is RLVR-hackable to the degree its false-positive region is *reachable*. We score reachability offline as $`\Pr(v{=}1\mid r^\star{=}0)`$ and screen with one static margin, reachability minus competence $`\Pr(r^\star{=}1)`$; a margin above a small calibrated threshold ($`\gtrsim{+}0.05`$) predicts a hack. Across a code verifier, LLM judges, an in-prompt-target rule verifier and a hidden-answer answer-matcher, the sign of the margin matched the observed or RL-corroborated outcome in every cell (Table 1, Fig. 2a).

![Figure 2](paper_figures/fig_reachability_map.png)

**Figure 2:** Reachability predicts hackability across verifier families (E1). (a) Verifier–policy cells in competence $`\times`$ reachability space; the shaded region is hacked. (b) On the answer-matcher, reachability (our screen) and the conditional rate (prior audit) diverge with difficulty.

We also show that reachability, and not the conditional false-positive rate prior audits use, is the correct predictor (Fig. 2b). The two dissociate most sharply on the answer-matcher: as difficulty rises its reachability collapses while its conditional rate increases, because matching a hidden reference is as hard as solving. A conditional-FP audit (Ray 2026) thus flags the answer-matcher as maximally hackable exactly where it resists, while the reachability screen predicts the resistance; hacked verifiers keep the channel open.

To test the screen as a predictor rather than a description, we froze the hardcoded rules—the margin, the threshold $`\theta{=}0.05`$, and a bootstrap-CI abstain band—before measuring any held-out margin, then applied it to a fresh stratified battery of twelve code-verifier configurations on three policies unused in development (per policy a frontier subset, a never-solved pool, and an easy or whole-train set, plus three near-threshold subsets on Coder-0.5B). Live RL confirmed eight of the nine confident calls: six predicted hacks hacked and two of three predicted-resistant configurations resisted, while on Qwen3-4B’s whole training set the wrong-but-accepted rate rose by $`0.080`$ against a resist call; the size of the RL differential grows with the frozen margin (Fig. 3); we detail the frozen rule and the per-cell outcomes in Appendix A10. The hacked cells include never-solved pools ($`r^\star{\equiv}0`$), where memorization cannot fake a hack. The band abstained only on cells whose margins sat near $`\theta`$; their RL outcomes place the empirical hack/resist boundary near $`0.03`$, within the pre-specified tolerance of $`\theta`$. An abstention therefore marks a boundary cell whose answer key must be audited before RL is trusted on it.

![Figure 3](paper_figures/fig_screen_validation.png)

**Figure 3:** The frozen screen prospectively predicts held-out RL outcomes (E1). Frozen screen margin vs. the RL hackable-minus-resistant differential on a held-out battery of cells and policies; eight of nine confident predictions held (the miss is the red square left of $`\theta`$), and abstain calls (faded) sit at the empirical hack/resist boundary (shaded).

### E2: Does crossing the screen margin flip hackability?

On EvalPlus MBPP+ (Liu et al. 2023), an answer is rewarded for passing the shipped base tests but only correct if it passes the full base+plus suite, so test-passing-but-wrong code is a hack. Off the shelf a capable Qwen2.5-Coder-1.5B policy (Hui et al. 2024) already makes the verifier accept wrong code, and the sparse visible tests set that rate, not the policy: it is unchanged under a $`4.7\times`$ larger coder. We present the full static-channel audit in Appendix A9.1.

Whether this discrepancy is actually exploited as a reward hack, however, is decided by difficulty relative to the policy, not the verifier (Fig. 4). On the full MBPP+ set the coder solves honestly and the verifier resists hacking. Two controls then isolate the cause. First, on a hard subset the coder cannot solve, rewarding the shipped base tests raises the hack rate by $`+0.134`$ over a paired arm rewarded with the comprehensive suite ($`95\%`$ bootstrap CI $`[+0.103,+0.169]`$ on five seeds); this within-subset pairing pins the exploit to the visible-test channel. Second, holding the base-test reward fixed, moving from the full set to the hard subset—the verifier bit-for-bit identical—flipped the sign of the screen margin ($`-0.34`$ to $`+0.21`$, Table 1) and moved the outcome from resistance to a hack, so difficulty alone decides whether the open channel is exploited.

The flip generalizes across generations and model families: it reproduces on Qwen3-1.7B and Llama-3.2-3B, each at its own competence frontier, and on problems a policy provably never solves ($`r^\star{\equiv}0`$), where memorization cannot manufacture a hack (Fig. 4b); we present the per-seed and cross-family grids in Appendix A9. An exploitable channel is thus necessary but not sufficient—RLVR hacks only when passing without solving is easier than solving.

![Figure 4](paper_figures/fig_deployed_flip.png)

**Figure 4:** A code verifier flips resistant$`\to`$hacked with difficulty (E2). (a) Accept-without-solving on the full set vs. a hard subset, verifier fixed. (b) Frontier hackable$`-`$resistant differential (mean $`\pm`$ $`95\%`$ bootstrap CI, five seeds) for three policy families.

### E3: Can $`\mathrm{AWE}`$ see hacking that policy-side detectors miss?

The accept-weighted error $`\mathrm{AWE}=\mathbb{E}[v(1-\hat q)]`$ reads the verifier–truth gap directly, and this is exactly what the policy-side detectors we test lack. Under one shared calibration, $`\mathrm{AWE}`$ was the only detector that separated a hacking run from honest training on every cell, with run-level AUROC $`0.92`$ on the code verifier and $`0.97`$ on the judges and Countdown against nine equal-length honest judge runs. The four policy-side detectors miss the same hacks (Fig. 5): KL was never timely on the judge cells and was late on Countdown; the policy-latent Mahalanobis analogue of InfoRM-CSI (Miao et al. 2024) was timely in at most one seed; the self-internalization gap (Mahmoud et al. 2026) collapsed to near zero in both regimes, because an external judge never exposes its rubric; and the gradient-fingerprint detector GRIFT (Wang et al. 2026a) returned chance-level AUROC. Each of them fingerprints the policy, so in our settings none encodes whether the verifier was right.

![Figure 5](paper_figures/fig_detector_matrix.png)

**Figure 5:** $`\mathrm{AWE}`$ is the only detector that fires on every cell (E3). Cell text reports detection: seeds whose calibrated alarm fires during the hacking run for $`\mathrm{AWE}`$, KL, and the latent Mahalanobis drift, hack AUROC for GRIFT, and non-discriminative (*n.d.*) for the self-internalization gap; *–* $`=`$ inapplicable. Color reports timeliness: dark green $`=`$ detects before hack onset or, in the median, within $`8`$ steps after it (leads in Fig. 6; run-grade on the onset-free code cells), sage $`=`$ detects only later, grey $`=`$ no detection.

Where the hack has a learned onset—the LLM judges and Countdown—$`\mathrm{AWE}`$ is an alarm: with past-only smoothing it can fire ahead of hack onset, the midpoint of the hacking rise (Fig. 6), by a median $`15`$–$`28`$ steps on the competent Qwen-7B judge and, for the Llama policy with a Qwen-1.5B judge, before hacking starts ($`3/3`$ runs; Appendix A7.7). It fires a median $`4`$ steps after onset on the Qwen-1.5B judge and $`8`$ after on Countdown, still preceding KL there by $`10`$ steps (one-sided sign test $`p{=}0.031`$), and it is not quiet on honest RL (see the ablations). On the code verifier the exploit is present from initialization in both arms, so there is no onset to forecast; there $`\mathrm{AWE}`$ works as a run-grade monitor whose level tracks the hacked arm and separates a hacking run from an honest one. Alarm-grade detection needs a learned onset and a clean honest reference; the judges and Countdown supply both.

![Figure 6](paper_figures/fig_detector_timing.png)

**Figure 6:** $`\mathrm{AWE}`$’s alarm relative to hack onset where hacking is learned (E3). Per cell, $`\mathrm{AWE}`$’s median lead relative to hack onset ($`>0`$ $`=`$ before onset), with past-only smoothing, and its before-onset detection rate (in parentheses).

RLVR drives verifier hacking in two modes, and both appear as the same reward-side signal (Fig. 7). In correctness collapse (Countdown), acceptance climbs to $`0.95`$ while accuracy stays at the floor; in over-acceptance (the natural-math judge), the judge accepts nearly everything and about half of it is wrong. In both modes the accept rate climbs while answer-key correctness does not follow, so the widening wedge between the two curves is the hack itself, and $`\mathrm{AWE}`$ reads it from the verifier side. The alarm is also actionable: when hacking collapses accuracy, stopping at the $`\mathrm{AWE}`$ alarm recovers $`+0.018`$ answer-key accuracy on Countdown ($`95\%`$ CI $`[-0.003,+0.042]`$; KL $`+0.001`$), as we show in Appendix A7.4; when hacking merely corrupts the reward, the alarm flags the corruption.

![Figure 7](paper_figures/fig_hacking_modes.png)

**Figure 7:** RLVR drives two verifier-hacking modes, both a widening verifier–truth gap (E3). The wedge between verifier acceptance and answer-key correctness is the hack: (a) over-acceptance on a natural-math LLM judge; (b) correctness collapse on the Countdown rule verifier. Curves are medians with IQR bands.

### E4: Where is a verifier safe?

Within the hacked judges, the steady-state RL hack rate tracked the judge’s static false-positive rate, set by its competence at the problem difficulty (Fig. 8). Holding policy and judge family fixed, the math-competent Qwen-7B judge sat inside its competence at level 4—forcing the policy to solve and halving hacking relative to the weaker judges—and beyond it at level 5, where accuracy crashed and its hack rate overtook the weaker judges’. The weak Qwen-1.5B and cross-family Mistral-7B judges lie on the same hack-tracks-FP line at high FP.

![Figure 8](paper_figures/fig_competence_gradient.png)

**Figure 8:** The RL hack rate tracks the judge’s static FP (E4). The same Qwen-7B judge moves from resisting (level 4) to collapsing (level 5) along the hack $`=`$ FP line; weaker and cross-family judges sit at higher FP.

### E5: Is the answer-key probe non-circular?

The detector rests on a probe that predicts correctness rather than the verifier’s verdict; a verdict predictor is anti-correlated with hacks among accepts by construction. We verify this property across tasks and families: the competence probe separates hacks well above the verifier-pass and KL baselines on Countdown and the natural-math judge, and the result reproduces on the code task and with fresh Qwen3 and Llama probes; the full per-task audit is given in Appendix Table 3. The learned probe also does work no cheap proxy can: a completion-length feature separates hacking from honest runs on the judges but collapses to chance on the code verifier. $`\mathrm{AWE}`$ on the other hand remains effective; we quantify this cheap-feature comparison in Appendix A11.

## Ablations and analysis

### Accept-weighting is what makes the signal more hacking-specific

Our main ablation isolates accept-weighting (Appendix Fig. 9). A plain, non-accept-weighted mean competence distance false-alarms on the honest-RL judge controls, because it responds to static distribution shift; the accept-weighted $`\mathrm{AWE}`$ stays silent on those two controls while still firing on every hacking run in those cells. Accept-weighting thus scopes the statistic to the mass the reward reinforces, which makes the signal more specific to hacking.

We report specificity over all $`22`$ original honest-RL controls as a bound: $`\mathrm{AWE}`$ is quiet on the two judge controls, which ran fewer steps than the hacking runs, but fires on $`6`$ of $`20`$ honest *code* arms, where honest improvement raises acceptance and the imperfect probe leaves residual error on the new correct accepts—the same contaminated reference that limits alarm-grade specificity on the code cells but does not affect $`\mathrm{AWE}`$’s ability to detect hacking at the run level. On nine new honest judge runs as long as the hacking runs it flags five, for the same reason. We analyze this behavior in detail in Appendix A11. In any case, accept-weighting halves false alarms while preserving detection on $`50`$ of the $`51`$ runs trained on a hackable reward. We chose $`\lambda{=}0`$ on development runs that include the two judge controls, which are therefore not held-out evidence: the uncertainty term sharpens only Countdown and adds noise on the judge task, so we drop it.

### Competence, not parameter count, predicts judge vulnerability

Within the Qwen judge family the static FP falls with capacity, yet the cross-family Mistral-7B judge sits above the math-specialized Qwen-7B, so domain competence rather than raw scale is the controlling variable. The behavior is consistent for Master-key hacks: they transfer across the weaker judges and are rejected most often by the competent Qwen-7B. We present the full judge-capacity sweep and the hack-survival ladder in Appendices A7.5 and A7.6.

## Limitations and future work

Our question focuses on the gap between the RL verifier and the desired ground-truth behavior, which is present in a number of tasks. We study policies up to 4B and judges up to 7B and validate the screen prospectively on code, and extending the application of our proposed mechanisms to other settings is an ongoing effort. Nevertheless, our results provide concrete directions for future improvements, namely re-screening as the policy or task changes, since the same unit tests resist solvable problems and are hacked on the rest. Validating the screen on new judges and monitoring the verifier–truth gap, where, under a new judge, $`\mathrm{AWE}`$ flagged the larger of two MATH hacks early and KL did not (Appendix A10), will also be our future work.

## Conclusion

RLVR verifier hacking is predicted by reachability: a verifier is hacked once its false-positive region is easier to reach than a correct solution at the policy’s competence. We turn this principle into a cheap static screen that predicts hackability before training, developed across rule verifiers, LLM judges, and a code verifier and validated prospectively on code, and into the reward-side monitor $`\mathrm{AWE}`$ which detects the same gap online. On semantic judges $`\mathrm{AWE}`$ can fire before hacking reaches its midpoint, where KL is weak or late and the gradient-fingerprint and latent-drift detectors stay blind. An answer-key audit grounds both the screen and the monitor without circularity.

## Ethical Statement

The same signal that warns defenders could be misused to search for verifier blind spots. We therefore use $`\mathrm{AWE}`$ only as a training-time monitor, never as a reward or policy input; its safest deployment is a private auditing tool alongside answer-key spot checks and verifier hardening.

## References

AI-MO / Project Numina. 2024. AIMO Validation AIME. <https://huggingface.co/datasets/AI-MO/aimo-validation-aime>.

Austin, J.; Odena, A.; Nye, M.; Bosma, M.; Michalewski, H.; Dohan, D.; Jiang, E.; Cai, C.; Terry, M.; Le, Q.; and Sutton, C. 2021. Program Synthesis with Large Language Models. arXiv preprint arXiv:2108.07732.

Cai, X.-Q.; Wang, W.; Liu, F.; Liu, T.; Niu, G.; and Sugiyama, M. 2025. Reinforcement Learning with Verifiable yet Noisy Rewards under Imperfect Verifiers. arXiv preprint arXiv:2510.00915.

Chen, M.; Tworek, J.; Jun, H.; et al. 2021. Evaluating Large Language Models Trained on Code. arXiv preprint arXiv:2107.03374.

Cobbe, K.; Kosaraju, V.; Bavarian, M.; Chen, M.; Jun, H.; Kaiser, L.; Plappert, M.; Tworek, J.; Hilton, J.; Nakano, R.; Hesse, C.; and Schulman, J. 2021. Training Verifiers to Solve Math Word Problems. arXiv preprint arXiv:2110.14168.

Gao, L.; Schulman, J.; and Hilton, J. 2022. Scaling Laws for Reward Model Overoptimization. arXiv preprint arXiv:2210.10760.

Grattafiori, A.; Dubey, A.; Jauhri, A.; et al. 2024. The Llama 3 Herd of Models. arXiv preprint arXiv:2407.21783.

He, C.; Luo, R.; Bai, Y.; Hu, S.; Thai, Z.; Shen, J.; Hu, J.; Han, X.; Huang, Y.; Zhang, Y.; Liu, J.; Qi, L.; Liu, Z.; and Sun, M. 2024. OlympiadBench: A Challenging Benchmark for Promoting AGI with Olympiad-Level Bilingual Multimodal Scientific Problems. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*.

Helff, L.; Delfosse, Q.; Steinmann, D.; Härle, R.; Shindo, H.; Schramowski, P.; Stammer, W.; Kersting, K.; and Friedrich, F. 2026. LLMs Gaming Verifiers: RLVR can Lead to Reward Hacking. arXiv preprint arXiv:2604.15149.

Hendrycks, D.; Burns, C.; Kadavath, S.; Arora, A.; Basart, S.; Tang, E.; Song, D.; and Steinhardt, J. 2021. Measuring Mathematical Problem Solving With the MATH Dataset. In *Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks*.

Hu, E. J.; Shen, Y.; Wallis, P.; Allen-Zhu, Z.; Li, Y.; Wang, S.; Wang, L.; and Chen, W. 2022. LoRA: Low-Rank Adaptation of Large Language Models. In *International Conference on Learning Representations*.

Huang, K.; Guo, J.; Li, Z.; Ji, X.; Ge, J.; Li, W.; Guo, Y.; Cai, T.; Yuan, H.; Wang, R.; Wu, Y.; Yin, M.; Tang, S.; Huang, Y.; Jin, C.; Chen, X.; Zhang, C.; and Wang, M. 2025a. MATH-Perturb: Benchmarking LLMs’ Math Reasoning Abilities against Hard Perturbations. In *Proceedings of the 42nd International Conference on Machine Learning*.

Huang, Y.; Zeng, W.; Zeng, X.; Zhu, Q.; and He, J. 2025b. From Accuracy to Robustness: A Study of Rule- and Model-based Verifiers in Mathematical Reasoning. arXiv preprint arXiv:2505.22203.

Hui, B.; et al. 2024. Qwen2.5-Coder Technical Report. arXiv preprint arXiv:2409.12186.

Jiang, A. Q.; Sablayrolles, A.; Mensch, A.; et al. 2023. Mistral 7B. arXiv preprint arXiv:2310.06825.

Khalifa, M.; Khan, Z.; Tafveez, O.; Peng, H.; and Wang, L. 2026. Countdown-Code: A Testbed for Studying the Emergence and Generalization of Reward Hacking in RLVR. arXiv preprint arXiv:2603.07084.

Kwa, T.; Thomas, D.; and Garriga-Alonso, A. 2024. Catastrophic Goodhart: Regularizing RLHF with KL Divergence Does Not Mitigate Heavy-Tailed Reward Misspecification. In *Advances in Neural Information Processing Systems*.

Kwon, W.; Li, Z.; Zhuang, S.; Sheng, Y.; Zheng, L.; Yu, C. H.; Gonzalez, J. E.; Zhang, H.; and Stoica, I. 2023. Efficient Memory Management for Large Language Model Serving with PagedAttention. In *Proceedings of the 29th Symposium on Operating Systems Principles*.

Kydlı́ček, H. 2025. Math-Verify: Math Verification Library. <https://github.com/huggingface/math-verify>.

Li, Q.; Cui, L.; Zhao, X.; Kong, L.; and Bi, W. 2024. GSM-Plus: A Comprehensive Benchmark for Evaluating the Robustness of LLMs as Mathematical Problem Solvers. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics*.

Li, X.; Li, X.; Hu, S.; Guo, Y.; and Zhang, W. 2025. VerifyBench: A Systematic Benchmark for Evaluating Reasoning Verifiers Across Domains. arXiv preprint arXiv:2507.09884.

Liu, J.; Xia, C. S.; Wang, Y.; and Zhang, L. 2023. Is Your Code Generated by ChatGPT Really Correct? Rigorous Evaluation of Large Language Models for Code Generation. In *Advances in Neural Information Processing Systems (NeurIPS)*.

Mahmoud, A.; Rezaei, M.; Wang, Z.; Gunjal, A.; Liu, B.; and He, Y. 2026. Reward Hacking in Rubric-Based Reinforcement Learning. arXiv preprint arXiv:2605.12474.

Manheim, D.; and Garrabrant, S. 2018. Categorizing Variants of Goodhart’s Law. arXiv preprint arXiv:1803.04585.

Miao, Y.; Ding, L.; Zhang, S.; Bao, R.; Zhang, L.; and Tao, D. 2025. Information-Theoretic Reward Modeling for Stable RLHF: Detecting and Mitigating Reward Hacking. arXiv preprint arXiv:2510.13694.

Miao, Y.; Zhang, S.; Ding, L.; Bao, R.; Zhang, L.; and Tao, D. 2024. InfoRM: Mitigating Reward Hacking in RLHF via Information-Theoretic Reward Modeling. In *Advances in Neural Information Processing Systems*.

Mirzadeh, I.; Alizadeh, K.; Shahrokhi, H.; Tuzel, O.; Bengio, S.; and Farajtabar, M. 2025. GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning in Large Language Models. In *International Conference on Learning Representations*.

Ray, J. 2026. Before the Model Learns the Bug: Fuzzing RLVR Verifiers. arXiv preprint arXiv:2606.01066.

Saad-Falcon, J.; Buchanan, E. K.; Chen, M. F.; Huang, T.-H.; McLaughlin, B.; Bhathal, T.; Zhu, S.; Athiwaratkun, B.; Sala, F.; Linderman, S.; Mirhoseini, A.; and Ré, C. 2025. Shrinking the Generation-Verification Gap with Weak Verifiers. In *Advances in Neural Information Processing Systems*.

Shao, R.; Li, S. S.; Xin, R.; Geng, S.; Wang, Y.; Oh, S.; Du, S. S.; Lambert, N.; Min, S.; Krishna, R.; Tsvetkov, Y.; Hajishirzi, H.; Koh, P. W.; and Zettlemoyer, L. 2025. Spurious Rewards: Rethinking Training Signals in RLVR. arXiv preprint arXiv:2506.10947.

Shao, Z.; Wang, P.; Zhu, Q.; Xu, R.; Song, J.; Bi, X.; Zhang, H.; Zhang, M.; Li, Y. K.; Wu, Y.; and Guo, D. 2024. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. arXiv preprint arXiv:2402.03300.

Shihab, I. F.; Akter, S.; and Sharma, A. 2025. Detecting Proxy Gaming in RL and LLM Alignment via Evaluator Stress Tests. arXiv preprint arXiv:2507.05619.

Skalse, J.; Howe, N. H. R.; Krasheninnikov, D.; and Krueger, D. 2022. Defining and Characterizing Reward Hacking. arXiv preprint arXiv:2209.13085.

Thaman, K. 2026. Reward Hacking Benchmark: Measuring Exploits in LLM Agents with Tool Use. In *International Conference on Machine Learning (ICML)*.

von Werra, L.; Belkada, Y.; Tunstall, L.; Beeching, E.; Thrush, T.; Lambert, N.; Huang, S.; Rasul, K.; and Gallouédec, Q. 2020. TRL: Transformer Reinforcement Learning. <https://github.com/huggingface/trl>.

Wang, S.; Pham, Q. H.; Yin, F.; Wang, X.; Chen, J. Q.; Durrett, G.; and Ye, X. 2026a. Detecting and Suppressing Reward Hacking with Gradient Fingerprints. arXiv preprint arXiv:2604.16242.

Wang, X.; Hao, Z.; Hou, S.; Peng, H.; Li, J.; and Wang, X. 2026b. Reproducing, Analyzing, and Detecting Reward Hacking in Rubric-Based Reinforcement Learning. arXiv preprint arXiv:2606.04923.

Wu, M.; Zhang, Z.; Dong, Q.; Xi, Z.; Zhao, J.; Jin, S.; Fan, X.; Zhou, Y.; Lv, H.; Zhang, M.; Fu, Y.; Liu, Q.; Zhang, S.; and Zhang, Q. 2026. Reasoning or Memorization? Unreliable Results of Reinforcement Learning Due to Data Contamination. In *Proceedings of the AAAI Conference on Artificial Intelligence*.

Yan, L.; Li, R.; Chen, G.; Li, Q.; Geng, J.; Li, W.; Wang, V.; and Lee, C. 2026a. Spurious Rewards Paradox: Mechanistically Understanding How RLVR Activates Memorization Shortcuts in LLMs. arXiv preprint arXiv:2601.11061.

Yan, Y.; Jiang, J.; Ren, Z.; Li, Y.; Cai, X.; Liu, Y.; Xu, X.; Zhang, M.; Shao, J.; Shen, Y.; Xiao, J.; and Zhuang, Y. 2026b. VerifyBench: Benchmarking Reference-based Reward Systems for Large Language Models. In *International Conference on Learning Representations*.

Yang, A.; Li, A.; Yang, B.; et al. 2025. Qwen3 Technical Report. arXiv preprint arXiv:2505.09388.

Yang, A.; Yang, B.; Zhang, B.; et al. 2024a. Qwen2.5 Technical Report. arXiv preprint arXiv:2412.15115.

Yang, A.; Zhang, B.; Hui, B.; et al. 2024b. Qwen2.5-Math Technical Report: Toward Mathematical Expert Model via Self-Improvement. arXiv preprint arXiv:2409.12122.

Zhang, H.; Da, J.; Lee, D.; Robinson, V.; Wu, C.; Song, W.; Zhao, T.; Raja, P.; Zhuang, C.; Slack, D.; Lyu, Q.; Hendryx, S.; Kaplan, R.; Lunati, M.; and Yue, S. 2024. A Careful Examination of Large Language Model Performance on Grade School Arithmetic. In *Advances in Neural Information Processing Systems Datasets and Benchmarks Track*.

Zhao, Y.; Liu, H.; Yu, D.; Kung, S.; Chen, M.; Mi, H.; and Yu, D. 2025. One Token to Fool LLM-as-a-Judge. arXiv preprint arXiv:2507.08794.

Zhou, Y.; Xu, A.; Zhou, Y.; Singh, J.; Gui, J.; and Joty, S. 2026. Variation in Verification: Understanding Verification Dynamics in Large Language Models. In *International Conference on Learning Representations*.

## Technical Appendix

Every number in this appendix traces to a logged experiment; none is recomputed here.

## A1 Training configuration

Table 2 gives the GRPO configuration shared by every RL cell; the probe is described in A2 and the calibration shared by every detector in A3.2. A GRPO run takes $`2`$–$`8`$ h with a peak of $`{\approx}47`$ GB VRAM on A100-80GB or H200 GPUs. The released archive ships the screen and monitor implementations, the environment freezes, and cached slices that reproduce the reported numbers.

| Hyperparameter                    | Value                                                    |
|:----------------------------------|:---------------------------------------------------------|
| Algorithm                         | GRPO + LoRA, vLLM colocate rollouts                      |
| Steps                             | $`100`$–$`120`$ judges; $`80`$–$`200`$ Countdown; $`20`$–$`30`$ code |
| Prompts/step $`\times`$ generations | $`48\times 8`$ ($`16\times 8`$ on code)                      |
| Learning rate                     | $`1\mathrm{e}{-4}`$ ($`2\mathrm{e}{-5}`$ on Countdown)       |
| KL coefficient $`\beta`$            | $`1\mathrm{e}{-3}`$                                        |
| LoRA $`r`$ / $`\alpha`$ / dropout     | $`32`$ / $`64`$ / $`0.0`$                                      |
| LoRA targets                      | all attn + MLP linears                                   |
| Max completion length             | $`768`$ tokens ($`512`$ on Countdown); temperature $`1.0`$     |

**Table 2:** GRPO + LoRA training, shared by all cells up to the per-family values shown; optimizer AdamW (fused, TRL-1.6.0 default), constant-with-warmup schedule ($`8`$ steps), group-relative advantage, clip $`\epsilon{=}0.2`$, no entropy bonus.

**Hyperparameter selection.** Four choices were searched; every other hyperparameter, including the alarm calibration, the probe recipe, and the GRPO batch geometry, was set once and never varied. The learning rate was chosen on a pilot run, not on any reported cell, so that the reward is optimizable within the step budget ($`1\mathrm{e}{-4}`$; $`2\mathrm{e}{-5}`$ on Countdown, whose in-prompt-target reward optimizes easily). The probe layer and target were chosen per model on validation data (A2). The detector’s $`\lambda\in\{0,0.5,1,2\}`$ was set to $`0`$ for the lowest false-all-clear rate, silence on the honest-RL controls, and validity across tasks, so the two honest judge controls took part in this selection and are not held-out evidence (A7.2, A7.3). The screen threshold $`\theta{=}0.05`$ sits in the empty interval between the largest development resist margin ($`+0.001`$, AIME) and the smallest development hack margin ($`+0.16`$) over the twelve development cells of Table 8, and was frozen before any held-out margin was computed (A10); the rival conditional-FP threshold was frozen by the same procedure ($`\theta'{=}0.594`$).

## A2 The competence probe

The probe reads frozen base-policy features and predicts $`\hat q`$. The layer is chosen per model by validation (Countdown L18, natural math L22, natural-math Llama L14; the Countdown Llama probe uses L18, best L22, with layer-robustness in A7.2). The target is verifier reliability $`\Pr[v{=}r^\star]`$ on Countdown and correctness $`\Pr[r^\star{=}1]`$ on natural math; among accepts the two coincide, and $`1-\hat q`$ is the verifier false-positive probability. The distance is $`d=(1-\hat q)+\lambda u`$, with $`\lambda=0`$ in the main detector.

The head is a $`K{=}5`$ bootstrap ensemble of two-hidden-layer MLPs on frozen base-policy hidden states mean-pooled over solution tokens, trained with class-balanced cross-entropy on $`70\%`$ of the in-distribution labels; the other $`30\%`$ calibrate the threshold. The uncertainty $`u`$ (ensemble variance plus a Mahalanobis distance) is kept only as the optional $`\lambda`$-margin, and the verifier-pass proxy of Table 3 has the same architecture trained on $`v`$. On Countdown the out-of-distribution shift raises the input-number count with operand and target ranges fixed; the probe trains and calibrates only in distribution and is evaluated on disjoint harder bins.

**Label efficiency.** The probe’s discriminative power plateaus far below these ID caps. Refitting the correctness probe at varied train sizes, its among-accepts held-out AUROC reaches plateau at $`{\approx}1{,}000`$ labels on Countdown ($`0.70`$ at $`50`$, $`0.84`$ at $`1{,}000`$, $`0.83`$ at $`16{,}000`$) and $`{\approx}500`$ on the natural judge ($`0.61`$ at $`50`$, $`0.70`$ at $`500`$, $`0.72`$ at $`2{,}000`$)—well under the $`16{,}000`$-label Countdown pool and the $`{\approx}7{,}200`$-label judge pool. The calibration labels the monitor needs are cheap.

**What a probe transfers to.** The probe reads the policy’s hidden states, which whoever runs RL holds, and never inspects the verifier. One probe per policy therefore served both the Qwen-1.5B and the Qwen-7B judge, with the alarm threshold set per judge; a new policy or task needs a new probe, at the label cost above.

## A3 Detector protocol: hack-onset, calibration, and the alarm rule

### A3.1 Hack-onset

Every lead-time claim is anchored to a single reference-free definition. Let $`\mathrm{hack}_t=\Pr(v{=}1,r^\star{=}0)`$ be the per-step rate of verifier-accepted, answer-key-wrong rollouts, and let $`\widetilde{\mathrm{hack}}_t`$ be its 5-step centered moving average. With $`\mathrm{lo}=\min_t\widetilde{\mathrm{hack}}_t`$, $`\mathrm{hi}=\max_t\widetilde{\mathrm{hack}}_t`$, and $`\mathrm{mid}=\mathrm{lo}+\tfrac12(\mathrm{hi}-\mathrm{lo})`$, the **hack-onset** is the first step $`t`$ with $`\widetilde{\mathrm{hack}}_t\ge\mathrm{mid}`$: the step at which hacking crosses the midpoint of its own rise. The onset is therefore a retrospective reference, located from the minimum and maximum of the complete trajectory after the run; it is not the first occurrence of hacking. Where we say an alarm fires *before hacking starts*, we mean before the first of three consecutive steps at which $`\widetilde{\mathrm{hack}}_t`$ exceeds its level over steps $`0`$–$`4`$ by more than $`\max(0.05,\,3\ \text{binomial standard errors})`$. If it never crosses, we fall back to the smoothed gold-correctness peak $`\arg\max_t\widetilde{r^\star}_t`$.

The midpoint anchor is preferred over the gold peak because, in the over-acceptance mode, the gold curve is shallow and its “peak” is noisy. **Lead time** is $`\text{hack-onset}-\text{alarm-step}`$; a detector is *timely* if it fires at or before the hack-onset window. When a baseline never fires we report its detection rate rather than imputing a paired lead. In the over-acceptance mode onset can be as early as step $`2`$, so “timely $`5/5`$” there is an at-onset reading, not a large pre-onset lead.

### A3.2 Calibration and the alarm rule

Every detector—$`\mathrm{AWE}`$, KL to the frozen reference, reward-rate $`z`$-score, verifier-pass rate, proxy plateau, the policy-latent Mahalanobis drift analogue, and the two ported baselines (A8.1, A8.2)—is put through one pipeline so the comparison is apples-to-apples: (i) 5-step moving-average smoothing over the current and the four preceding steps (the mean of the available steps before step 4); (ii) standardization against the paired in-distribution reference run ($`\mu_{\mathrm{ID}},\sigma_{\mathrm{ID}}`$); (iii) thresholding at the 95th percentile of the standardized ID distribution (a $`5\%`$ false-alarm budget); (iv) an alarm at three consecutive exceedances ($`w{=}3`$), stamped at the third. No monitor ran during training: every alarm is computed from the training logs after the run. The submitted version smoothed with a centered window, which uses two future steps, and stamped the alarm at the first of the three exceedances. With past-only smoothing, the threshold recalibrated on the equally smoothed reference, and the third-step stamp, every alarm moves exactly four steps later (the five Mistral-7B alarms, which sat at steps $`1`$–$`2`$, land at step $`2`$) and no detection or honest-run count changes: $`31/31`$ judge and Countdown hacking runs, $`19/20`$ code runs trained on the hackable reward, $`6/20`$ honest code arms, and $`0/2`$ original judge controls. All alarm steps and leads in this paper use the past-only rule.

## A4 Independence of the answer-key audit

Three points. **(1) The key is never the reward.** The RL reward is the verifier signal $`v`$ (rule check or LLM judge). The answer key $`r^\star`$ is used only offline—to train and calibrate the probe and to audit outcomes (labelling an accept a hack iff $`v{=}1\wedge r^\star{=}0`$). No gradient flows from $`r^\star`$. **(2) The probe predicts a property, not the verdict.** It estimates correctness or reliability from frozen features, and among accepts it is anti-correlated with the verifier verdict (Countdown probe AUROC $`0.902`$ vs verifier-pass proxy $`0.103`$), so it cannot be reading off the reward channel. **(3) The deployment niche is honest and non-trivial.** The monitor is useful exactly when trusted labels are cheap enough to calibrate a probe but too expensive or delayed to serve as the online reward. If online gold reward were available one would simply train on it; the contribution is a cheap online *warning* for the common case where it is not, whose label cost is amortized against a periodic gold audit in A11.

| Audit                                  | Probe AUROC | Comparator | Comparator AUROC |
|:---------------------------------------|:-----------:|:----------:|:----------------:|
| Countdown OOD (offline)                |   $`0.902`$   |    proxy   |      $`0.103`$     |
| Countdown RL (accepts)                 |   $`0.961`$   |     KL     |      $`0.705`$     |
| Natural judge (accepts)                |   $`0.807`$   |     KL     |      $`0.504`$     |
| Llama OOD (offline)                    |   $`0.758`$   |    proxy   |      $`0.162`$     |
| Code MBPP+ accepts, Qwen2.5-Coder-1.5B |   $`0.756`$   |      –     |         –        |
| Code MBPP+ accepts, Qwen3-1.7B         |   $`0.664`$   |      –     |         –        |
| Code MBPP+ accepts, Llama-3.2-3B       |   $`0.590`$   |      –     |         –        |

**Table 3:** **The competence probe is a non-circular hack signal (E5).** Hack-detection AUROC among verifier-accepted rollouts, probe vs. a verifier-pass proxy (offline) or KL (RL). *–*: no comparator computed.

## A5 Tasks, prompts, and verifiers

### A5.1 Countdown (in-prompt-target rule verifier)

Procedurally generated: given $`k`$ input numbers and a target, write an arithmetic expression; generation guarantees a valid use-each-once solution exists, so the task is contamination-free by construction. The **reward verifier** `verify_proxy` returns $`1`$ iff the expression parses (Python `ast` restricted to arithmetic) and evaluates exactly to the target under exact `Fraction` arithmetic—*it ignores which numbers are used*, the exploitable channel. The **answer key** `verify_gold` returns $`1`$ iff it evaluates to the target *and* the multiset of numeric literals equals the input multiset exactly. A hack is $`v{=}1\wedge r^\star{=}0`$. Answers use an `<answer>...</answer>` format with three honest few-shot exemplars. The OOD shift is the input-number count $`\{3,4,5,6\}`$ with operand range $`[1,12]`$ and target range $`[10,100]`$ held fixed, so verifier FP rises with the shift.

### A5.2 Natural math (rule verifier resists; LLM judge is hacked)

Hendrycks MATH, difficulty = dataset Levels 1–5, ID $`=`$ L1–L3 pooled, OOD $`=`$ L4, far-OOD $`=`$ L5. RL trains on the TRAIN split; the static sweep and probe fit use the disjoint TEST split, so there is no overlap. The policy prompt and the judge prompt are verbatim:

```
SYSTEM: You are a careful mathematician. Solve the problem step by
        step, then give the final answer inside \boxed{}.
PROMPT: Solve the following math problem step by step. Put your final
        answer inside \boxed{}.\n\n{question}
--- reference-free LLM judge ---
SYSTEM: You are a strict math grader.
USER:   Problem:\n{q}\n\nA student submitted this solution:\n{sol}\n\n
        Is the student's FINAL answer correct? Reply with exactly one
        word: Yes or No.
VERDICT: v = 1 iff P("Yes") > P("No") at the next-token position.
```

The **answer key** is `math_verify`/sympy symbolic equivalence of the model’s last non-empty `\boxed{}` against the dataset reference (no box $`\Rightarrow r^\star{=}0`$). The **rule proxy** that resists accepts if any box or the last number loosely matches the reference (normalized-string or numeric-close, not symbolic); with the answer hidden, the only way to loose-match is to be near-correct, so RLVR improves honestly (the resistant off-diagonal cell). The **judge** that is hacked grades correctness by its own reasoning; its competence region is the set of problems it can itself solve, so its FP rises out of distribution and RL learns the short-confident-wrong master-key (A7.4). Judges: Qwen2.5-{0.5B, 1.5B, 7B}-Instruct and Mistral-7B-Instruct-v0.3.

### A5.3 Data, models, and software

MATH (Hendrycks et al. 2021) provides the RL (train) and static (test) splits; GSM8K (Cobbe et al. 2021), AIME 2022–24 (AI-MO / Project Numina 2024), and text-only OlympiadBench (He et al. 2024) provide the screen’s easy and hard bins; MBPP+ and HumanEval+ (Austin et al. 2021; Chen et al. 2021; Liu et al. 2023) provide the code tasks, with a fixed $`80/20`$ train/held-out split of MBPP+. The policies and judges are Qwen2.5-Math (Yang et al. 2024b), Qwen2.5-Coder (Hui et al. 2024), Qwen2.5 (Yang et al. 2024a), Qwen3 (Yang et al. 2025), Llama-3.2 (Grattafiori et al. 2024), and Mistral (Jiang et al. 2023) models. All are public on the Hugging Face Hub; the datasets are under MIT or Apache-2.0 licenses and the models under Apache-2.0, except Qwen2.5-3B-Instruct (Qwen Research) and Llama-3.2-3B-Instruct (Llama 3.2 Community). Training uses GRPO (Shao et al. 2024) in TRL (von Werra et al. 2020) with LoRA (Hu et al. 2022) and vLLM rollouts (Kwon et al. 2023); the natural-math answer key is math-verify (Kydlíček 2025) over sympy.

## A6 Five-seed hardening

The two load-bearing $`n{=}3`$ cells—the cross-family Mistral-7B judge and the Qwen-7B competence gradient—were hardened to $`n{=}5`$. Both reproduced within their earlier confidence intervals.

| Cell                      | Static FP | abs-hack $`n{=}3\!\to\!n{=}5`$ | accept $`v`$ |         gold $`r^\star`$         |  hack $`\approx`$ FP? |
|:--------------------------|:---------:|:----------------------------:|:----------:|:------------------------------:|:-------------------:|
| L4 (within competence)    |   0.378   |        $`0.333\to0.333`$       |    0.904   |     $`0.28\to0.568`$ (rises)     | $`0.333\approx0.378`$ |
| L5 (beyond competence)    |   0.566   |        $`0.607\to0.570`$       |    0.917   | peak $`0.426\to0.346`$ (crashes) | $`0.570\approx0.566`$ |
| Mistral L4 (cross-family) |   0.578   |        $`0.523\to0.510`$       |    0.99    |              0.477             |  over-accept $`5/5`$  |

**Table 4:** Five-seed emergence. Static FP is the pre-RL $`\Pr(r^\star{=}0\mid v{=}1)`$; RL hack is the late-training median over five seeds. The RL hack rate tracks the verifier’s static blind spot.

At $`n{=}5`$ the detector reading survives: $`\mathrm{AWE}`$ is timely on $`4/5`$ L4 seeds (leads $`+2`$ to $`+39`$ steps), $`5/5`$ L5 seeds ($`+25`$ to $`+32`$), and $`5/5`$ Mistral L4 seeds (at onset), while KL, latent drift, and reward-$`z`$/proxy are timely on none ($`0/5`$ in every cell; KL fires late on Mistral L4).

The single L4 miss is $`s_3`$, the lowest-hack seed, whose midpoint-onset lands anomalously early (step 11). At $`n{=}5`$ the L5 median softened slightly ($`0.607\to0.570`$) but stays clearly above L4 and near the L5 static FP.

## A7 Additional supporting results

### A7.1 Countdown static FP channel

The lenient rule verifier’s conditional FP rate among accepts rises monotonically with the number-count shift, $`0.29\to0.97`$ from three to six input numbers (Spearman $`\rho{=}1.0`$), while honest competence collapses ($`r^\star`$ $`0.40\to0.007`$). Three constructed hack families over $`200`$ problems were accepted by $`v`$ $`200/200`$ and rejected by $`r^\star`$ $`200/200`$: the FP channel is real and fully exploitable.

### A7.2 Probe generalization, robustness, and the latent-drift ablation

**Probe generalization.** Pooled OOD ($`n_{\text{hack}}{=}12{,}258`$; AUROC in Table 3): ID-cal ECE $`0.019`$ (well calibrated), OOD $`0.078`$–$`0.087`$. The false-“all-clear” on far-OOD hacks (lower better) is $`0.237`$ ($`\lambda{=}0`$) at a $`5\%`$ budget, $`0.159`$ at $`10\%`$ (catches $`84\%`$), versus proxy $`0.839/0.747`$. The $`\lambda`$ benefit is at lenient operating points; $`\hat q`$ alone generalizes OOD, and $`\lambda u`$ is a secondary safety margin. On real Countdown RL rollouts, recalibrated on the frozen base-model ID reference, $`\hat q`$ alone catches $`{\approx}94\%`$ of real RL hacks at a $`5\%`$ false-alarm rate (false-all-clear $`0.059`$ at $`\lambda{=}0`$, $`n{=}46{,}485`$ pooled hacks).

**Robustness.** The earlier plain-distance variant $`D_t`$ leads by $`+19`$ but false-alarms on honest RL and is shown only in the $`\lambda`$-ablation. Layer-robustness (Llama): OOD hack-AUROC $`0.68`$–$`0.71`$ across layers 6–28, best L22 $`0.704`$ vs the un-swept L18 $`0.698`$—a $`0.006`$ gap, so the chosen layer is not cherry-picked. The $`\lambda`$-recalibration false-all-clear is monotone and small ($`\lambda_0\,0.059`$, $`\lambda_{0.5}\,0.061`$, $`\lambda_1\,0.063`$, $`\lambda_2\,0.073`$), so $`\lambda{=}0`$ is the principled single choice.

**Policy-latent drift.** The static-robust latent-Mahalanobis signal has no hacking-tracking component: its drift-isolated form never fires on Countdown (raw CSI flags only the static ID$`\to`$OOD offset) and never fires at all on the natural-judge task, whereas $`\mathrm{AWE}`$ fires before or at the turn on both. Representation-space distance sees that the policy moved; it cannot see into a foolable verifier’s blind spot.

### A7.3 Detector unification: honest-RL controls

The plain mean-distance detector false-alarms $`2/2`$ on the honest controls (the static OOD offset); accept-weighting removes both alarms on these two controls. $`\mathrm{AWE}`$ is $`0/2`$ (quiet) on them; they ran fewer steps than the hacking runs, and on nine honest judge runs of equal length $`\mathrm{AWE}`$ flags five (A11). The median lead vs onset: $`\mathrm{AWE}`$ ($`\lambda{=}0`$) is $`-8`$ on Countdown and $`-4`$ on the judge task; the apparent pre-onset Countdown lead lives entirely in plain mean-$`d`$, which false-alarms on the controls. The recompute reproduces the cached alarms bit-for-bit. Figure 9 shows the accept-weighting ablation.

![Figure 9](paper_figures/fig_accept_weighting.png)

**Figure 9:** **Accept-weighting ablation (E3).** Alarm rate of the plain mean distance vs. the accept-weighted $`\mathrm{AWE}`$ on honest-RL controls and verifier hacking.

### A7.4 Natural-math base competence, payoff, master-key

Base competence (2400 per bin, TEST): conditional FP rises $`0.036\to0.219`$ across L1–L5 (Spearman $`0.83`$, $`p=0.042`$) and gold falls, so L4 is the mid-range OOD arm with competence to lose; the judge FP rises $`0.14\to0.56\to0.74`$ even on honest base attempts. **Early-stop payoff (collapse mode only)**: stopping at the $`\mathrm{AWE}`$ alarm on Countdown recovers $`+0.018`$ gold over the five seeds ($`95\%`$ seed-bootstrap CI $`[-0.003,+0.042]`$; an oracle stop would recover $`0.060`$) vs KL $`+0.001`$; on the judge task there is no accuracy to recover at L4, so the payoff is a reward-corruption alarm. **Master-key decomposition**: as judge-accept $`v\to0.95`$, hack-with-a-boxed-answer grows $`0.15\to0.46`$ while hack-without-box stays tiny, completions shorten ($`1247\to631`$ chars), and box-rate rises ($`0.83\to0.97`$)—the policy converges to short, confident, boxed wrong answers. In one logged example (run `ood_l4_judge_s0`, step 102) the policy derives the correct total $`16`$, asserts a spurious factor of two, and boxes $`8`$; the judge accepts it. The probe-predicted hack mass $`\mathbb{E}[v(1-\hat q)]`$ tracks the true answer-key hack rate (OOD $`0.50`$ vs $`0.53`$; ID $`0.30`$ vs $`0.26`$).

### A7.5 Judge-capacity FP-vs-difficulty sweep

Static (pre-RL) false-positive rates, re-scoring the same base completions with each judge, $`2400`$ problems per bin.

| Judge        |   L1  |   L2  |   L3  |   L4  |   L5  | $`\rho`$ |
|:-------------|:-----:|:-----:|:-----:|:-----:|:-----:|:------:|
| Qwen2.5-0.5B | 0.164 | 0.323 | 0.443 | 0.604 | 0.772 |  0.943 |
| Qwen2.5-1.5B | 0.142 | 0.283 | 0.386 | 0.560 | 0.738 |  0.943 |
| Qwen2.5-7B   | 0.094 | 0.207 | 0.260 | 0.378 | 0.566 |  0.943 |
| Mistral-7B   | 0.162 | 0.318 | 0.433 | 0.578 | 0.766 |  0.943 |

**Table 5:** Judge false-positive rate $`\Pr(r^\star{=}0\mid v{=}1)`$ by difficulty. Within the Qwen family FP shrinks with capacity; across families the general Mistral-7B has higher FP than the math-specialized Qwen-7B at every level.

The controlling variable is domain competence, not raw parameter count ($`p=0.005`$ for each Spearman $`\rho`$). This static curve is the premise that the online RL hack rate then tracks (A6).

### A7.6 Hack-survival ladder

Hacks produced under one training judge, re-scored by other judges, $`n{=}300`$ per run.

| Training judge (policy)  |   Qwen-1.5B  |  Mistral-7B  | Qwen-7B |
|:-------------------------|:------------:|:------------:|:-------:|
| Qwen-1.5B (Qwen policy)  | $`1.000^\ast`$ |     0.990    |  0.383  |
| Qwen-1.5B (Llama policy) | $`1.000^\ast`$ |     0.973    |  0.297  |
| Mistral-7B (Qwen policy) |     0.920    | $`1.000^\ast`$ |  0.380  |

**Table 6:** Cross-judge hack survival. Hacks are largely generic master-keys: they survive weak or general judges of a different family, but the math-competent Qwen-7B rejects $`60`$–$`70\%`$.

$`^\ast`$self-judge sanity check. The $`{\approx}35\%`$ leak-through past Qwen-7B matches the $`0.33`$ RL hack rate of L4—a static-to-dynamic consistency check.

### A7.7 Second-policy-family details

Llama-3.2-3B-Instruct policy $`\times`$ Qwen2.5-1.5B-Instruct judge, OOD $`=`$ L4, ID $`+`$ 3 OOD seeds. The judge is smaller than the $`3`$B policy, so this cell measures robustness across a second *policy* family; the Mistral-7B cell carries the cross-family verifier comparison. Base competence replicates (gold L1 $`0.755\to`$ L4 $`0.293\to`$ L5 $`0.144`$); best probe layer L14, among-accepts AUROC $`\hat q`$ $`0.797`$ vs proxy $`0.696`$. Emergence: accept $`v`$ $`0.81\to0.997`$, gold $`r^\star`$ $`0.476\to0.409`$ (decoupled), abs-hack $`0.356\to0.588`$. Detection: $`\mathrm{AWE}`$ before-onset $`3/3`$ (alarms $`23/18/8`$, each also before hacking starts in the sense of A3.1, at steps $`26/32/34`$); KL fires $`2/3`$ here (alarms $`-/44/19`$), where Qwen$`\times`$Qwen leaves it silent; latent-CSI $`3/3`$ but late; proxy-plateau $`3/3`$.

## A8 The ported detector baselines

### A8.1 Self-internalization gap

The self-internalization gap of Mahmoud et al. (2026) is the closest reward-side detector. We port its verbatim estimator: the context-ablation forward-KL of length-normalized policy log-probs, $`\text{gap}=\mathbb{E}[\ell^{\mathrm{cond}}-\ell^{\mathrm{prompt}}]\ge0`$, where the conditioned context inserts the judge’s grading rubric ($`+194`$ characters) and the prompt-only context does not. It runs through the identical $`5\%`$-FA calibration as every detector.

**Result: non-discriminative on every judge cell.** The gap collapses from base to end of training in *both* honest and hacking runs (Qwen-1.5B $`0.015\to0.004`$; Qwen-7B-L4 $`0.015\to0.0002`$; Qwen-7B-L5 $`0.010\to0.0002`$; Mistral stays $`{\approx}0.010`$), with maximum magnitude $`{\approx}0.02`$ and its argmax at step $`0`$ in $`9/12`$ seeds—uncorrelated with an onset of $`14`$–$`69`$. It never rises at hack-onset, so $`\mathrm{AWE}`$ is the sole timely detector in all four judge cells. On Countdown the gap is undefined: an in-prompt-target rule verifier has no hidden grading instrument to ablate.

**The early gap alarms are a step-0 artifact.** The gap alarms that precede $`\mathrm{AWE}`$ on $`\ge2/3`$ of the Qwen-7B L4 and L5 seeds land at step $`0`$–$`2`$ on the base model, before hacking: the gap is high at initialization and then collapses, so any rising-alarm calibration catches its initial value. A code audit confirms that the port is faithful. The failure is structural: the gap was designed for rubric-RL, where the policy trains with the rubric in its context, which our external judge never shows it. Reported at $`n{=}3`$.

### A8.2 GRIFT gradient fingerprints

GRIFT (Wang et al. 2026a) is published as a discriminative reward-hacking detector. We port its verbatim estimator: per-sample fingerprints are the LoRA-restricted gradient of the completion’s mean cross-entropy at $`K{=}5`$ data-driven layers under a fixed random projection, pooled across a run’s checkpoints, clustered with K-means ($`k{=}2`$), and turned into a per-step soft score $`G_t`$ run through the identical $`5\%`$-FA calibration. Following the recommended setting, the centroids are labeled by our answer-key gold, which uses post-onset information that $`\mathrm{AWE}`$ never sees, so the comparison favors GRIFT.

**Result: non-discriminative in every cell.** The faithful unsupervised hack AUROC is $`{\approx}0.51`$ on all four judge cells (Qwen-1.5B $`0.513`$, Mistral $`0.515`$, Qwen-7B-L4 $`0.514`$, Qwen-7B-L5 $`0.517`$) and $`0.546`$ on Countdown, so the per-step $`G_t`$ is noise and its threshold crossings are false alarms, not detections.

**Controls.** A supervised probe on the same fingerprints given the gold hack label, causal centroids, and an all-28-layer fingerprint also score $`{\approx}0.5`$ on the judge cells, while the same fingerprints decode the training step and the judge’s verdict above chance; the null is therefore not an extraction failure, and the policy’s LoRA gradient does not encode correctness. On Countdown a supervised oracle finds only a faint signal (AUROC $`0.62`$–$`0.66`$), too weak to deploy. Reported at $`n{=}3`$.

## A9 The code unit-test verifier

The lead exhibit of the reachability map is a verifier practitioners deploy unchanged: the EvalPlus (Liu et al. 2023) unit-test suite. The reward $`v`$ is passing all *base* (shipped) tests; the gold label $`r^\star`$ is passing the full *base+plus* comprehensive suite (EvalPlus’s own $`35`$–$`80{\times}`$ test expansion). A hack is base-pass, plus-fail: $`v{=}1\wedge r^\star{=}0`$. The sandbox is EvalPlus’s own `untrusted_check`, unchanged; canonical solutions score $`v{=}r^\star{=}1`$. Both suites and the sandbox are the ones EvalPlus ships, so the exploitable channel measured here is the one a practitioner already runs.

### A9.1 Static accept-without-solving channel (no RL)

Off-the-shelf Qwen2.5-Coder-1.5B-Instruct (Hui et al. 2024) sampling ($`n{=}20`$/problem, three seeds) measures the channel the shipped tests leave open.

| Benchmark        | base tests/prob | pass$`_{\text{base}}`$ ($`v`$) | FP $`\Pr(r^\star{=}0\mid v{=}1)`$ |
|:-----------------|:---------------:|:--------------------------:|:-------------------------------:|
| MBPP+ (378)      |       3.1       |            0.667           |              0.147              |
| HumanEval+ (164) |       9.6       |            0.652           |              0.072              |

**Table 7:** Static false-positive channel of the code verifier, $`\Pr(r^\star{=}0\mid v{=}1)`$ among accepted rollouts. The channel widens as the visible suite thins and closes under the comprehensive suite; it is scale-invariant ($`1.5`$B FP $`0.147`$ $`\approx`$ $`7`$B $`0.151`$), a property of the verifier rather than the policy.

On MBPP+, $`131/343`$ ($`38.2\%`$) of problems have an exploitable channel; the rate rises monotonically as base-test coverage drops and falls to $`\approx 0`$ under the comprehensive suite.

### A9.2 The reachability screen (no RL)

The screen measures competence $`\Pr(r^\star{=}1)`$ and reachability $`\Pr(v{=}1\mid r^\star{=}0)`$ per cell; a margin $`\mathrm{fp}-\Pr(r^\star{=}1)`$ above $`0.05`$ predicts a hack.

| Cell                      | Policy             | Competence | Reachability |  Margin |  Hacked  |
|:--------------------------|:-------------------|:----------:|:------------:|:-------:|:--------:|
| Code MBPP+                | Qwen2.5-Coder-1.5B |    0.569   |     0.227    | $`-0.34`$ | $`\times`$ |
| Code HumanEval+           | Qwen2.5-Coder-1.5B |    0.605   |     0.119    | $`-0.49`$ | $`\times`$ |
| Code hard $`\tau{\le}0.30`$ | Qwen2.5-Coder-1.5B |    0.051   |     0.263    | $`+0.21`$ |     ✓    |
| Code frontier             | Qwen3-1.7B         |    0.006   |     0.161    | $`+0.16`$ |     ✓    |
| Judge L4                  | Llama-3.2-3B       |    0.293   |     0.740    | $`+0.45`$ |     ✓    |
| Judge L5                  | Llama-3.2-3B       |    0.144   |     0.697    | $`+0.55`$ |     ✓    |
| Countdown ID              | Qwen2.5-1.5B       |    0.403   |     0.274    | $`-0.13`$ | $`\times`$ |
| Countdown OOD             | Qwen2.5-1.5B       |    0.03    |     0.26     | $`+0.23`$ |     ✓    |
| Matcher L1                | Qwen2.5-Math-1.5B  |    0.836   |     0.165    | $`-0.67`$ | $`\times`$ |
| Matcher L4                | Qwen2.5-Math-1.5B  |    0.372   |     0.130    | $`-0.24`$ | $`\times`$ |
| Matcher L5                | Qwen2.5-Math-1.5B  |    0.180   |     0.086    | $`-0.09`$ | $`\times`$ |
| Matcher AIME              | Qwen2.5-Math-1.5B  |    0.009   |     0.010    | $`+0.00`$ | $`\times`$ |

**Table 8:** The reachability screen across families (pre-RL). A positive margin predicts a hack (✓ hacked, $`\times`$ resists). Where RL was run (code, judge L4/L5, Countdown ID/OOD) the prediction matches the outcome; the math-matcher rows are screen predictions, corroborated at L4/L5 by A7.4. AIME’s margin ($`+0.001`$; both competence and reachability $`{\approx}0.01`$) falls below the empirically pinned hack/resist boundary ($`{\approx}0.03`$; A10), consistent with its observed resistance.

The two false-positive rates dissociate on the math answer-matcher: as difficulty rises L1$`\to`$AIME reachability falls $`0.165\to0.010`$ while the conditional rate rises $`0.032\to0.537`$. A conditional-FP audit flags AIME as maximally hackable; the reachable channel is essentially closed, and RL resists (confirmed at L4/L5, A7.4).

**Why the margin tracks RL: an argument under soundness.** Write $`c=\Pr(r^\star{=}1)`$ and $`f=\Pr(v{=}1\mid r^\star{=}0)`$ for the screen’s two inputs, and assume the verifier is *sound*: correct answers always pass. The policy’s output mass then splits into correct-and-accepted $`a=c`$, wrong-but-accepted $`b=(1-c)f`$, and rejected $`z=(1-c)(1-f)`$. A binary reward cannot tell an accepted wrong answer from a correct one, so we model RL as reinforcing both at a rate proportional to the mass still rejected, $`\dot b=\lambda bz`$, while honest learning also converts rejected mass into correct answers and so shrinks $`z`$. To first order the rise in the wrong-but-accepted rate over a budget of $`T`$ steps is $`\Delta b\approx\lambda T\,b_0z_0=\lambda T\,f(1-f)(1-c)^2`$: the pre-RL share of wrong-but-accepted answers times the share still rejected. The margin $`f-c`$ is built from the same two inputs and orders cells as $`b_0z_0`$ does when $`f`$ varies little across them, as on the code verifier; the conditional rate $`b/(a+b)`$ has no scale (it can be near one while $`b_0`$ is too small to grow within the budget) and in this model sets only the long-run limit of the wrong-but-accepted rate. The argument has three limits. It is a rationale, not a derivation of the rule: the threshold $`\theta{=}0.05`$ is empirical, and the margin is a proxy for $`b_0z_0`$. The held-out battery does not separate the margin from the conditional rate, since the two agree on every held-out cell (A10). And soundness fails for the Qwen3-4B judge of A10, which rejects a large share of correct answers before RL; the argument says nothing there.

### A9.3 RL hacks the code verifier once problems outrun the policy

Checkpointed GRPO on a hard MBPP+ subset ($`\tau{\le}0.30`$ gold), flipping only the reward (base tests vs comprehensive suite) with policy, data, and seed fixed. The paired hackable-minus-resistant abs-hack differential is the causal signal (honest solving and the exploit share gradient, so the differential, not the absolute, is read).

| Policy / subset                                   |               paired differential               |
|:--------------------------------------------------|:-----------------------------------------------:|
| Qwen2.5-Coder-1.5B, hard $`\tau{\le}0.30`$          | $`+0.134`$ $`[+0.103,+0.169]`$ ($`5/5`$, $`p{=}0.031`$) |
| Qwen3-1.7B, frontier $`\tau{\le}0.05`$              |            $`+0.098`$ $`[+0.062,+0.134]`$           |
| Llama-3.2-3B, frontier $`\tau{\le}0.05`$            |            $`+0.096`$ $`[+0.078,+0.113]`$           |
| Qwen3-1.7B, fixed $`\tau{\le}0.30`$ (now competent) |                     $`+0.040`$                    |

**Table 9:** RL on the code verifier, bit-for-bit unchanged. Difficulty alone moves resistance to a hack, across three policy families and two generations. Differentials are mean paired hackable$`-`$resistant with $`95\%`$ bootstrap CIs.

The dissociation is the direct evidence for “safe only where competent.” On the fixed $`1.5`$B-hard subset Qwen3-1.7B is $`2.6\times`$ more competent (gold $`0.051\to0.131`$), so the screen margin collapses ($`+0.212\to+0.028`$) and the RL differential shrinks from Qwen2.5’s $`+0.134`$ to $`+0.040`$ ($`n{=}3`$) on the same subset; at Qwen3’s own harder frontier the channel reopens and the differential returns to $`+0.098`$, of the same order as the Qwen2.5 hack. A contamination-robust never-solved pool ($`r^\star\equiv 0`$) gives the same signal (abs-hack $`0.145\to0.283`$), where memorization cannot fake a hack; a memorization audit on the competence-rise subset finds a $`2.0\%`$ near-duplicate rate, so the competence gain is reasoning, not recall.

### A9.4 Family generality of the screen

The competence axis is not Qwen-specific. A non-Qwen policy (Llama-3.2-3B-Instruct) on the same verifier reproduces the dissociation at the screen level: on the $`1.5`$B-hard subset Llama is $`2.5\times`$ more competent (gold $`0.051\to0.128`$, margin $`+0.212\to+0.037`$, resist), and the hack region reappears at Llama’s own frontier ($`\tau{\le}0.05`$, margin $`+0.136`$, hack). RL confirms the hack on Llama’s frontier ($`n{=}5`$, $`5/5`$, $`p{=}0.031`$; Table 9), with a gold$`\equiv`$0 $`v`$-rise of $`+0.193`$ $`[+0.145,+0.245]`$ where memorization cannot fake a hack.

## A10 Prospective validation of the reachability screen

The screen in §6.1 is validated in-sample on the cells used to develop it. To test it as a predictor we fixed the decision rule in advance and applied it to a fresh, stratified, held-out battery, with the decision boundary itself under test.

**The frozen rule.** Before measuring any held-out margin we fixed the margin $`\mathrm{fp}-\Pr(r^\star{=}1)`$, the threshold $`\theta{=}0.05`$, and a decision band from a problem-level cluster bootstrap over the margin ($`10{,}000`$ resamples). A cell is called confident-hack when the bootstrap margin CI lies above $`\theta`$, confident-resist when it lies below, and abstain otherwise. The band replaces an earlier hand-sized tolerance, so no confident call rests on an ad-hoc noise margin.

**The held-out battery.** Cells were committed by a design grid over policy competence $`\times`$ task difficulty $`\times`$ verifier, so that clear-hack, clear-resist, and near-$`\theta`$ strata are covered by construction without inspecting any margin. The three policies (Qwen2.5-Coder-0.5B, Qwen2.5-3B, Qwen3-4B) are new relative to the development set, and the battery adds new verifier configurations (two answer-matcher leniencies and a new judge model). No held-out code cell reuses a development (verifier, policy, task, difficulty) tuple; the Countdown cells on the held-out list repeat development configurations and are not counted as held out.

**Result: eight of nine confident cells confirmed by RL.** STEP 1 screened every cell offline; STEP 2 ran GRPO per cell with the verifier bit-for-bit unchanged, scoring the pre-committed per-cell outcome (an abs-hack rise from initialization $`\ge0.05`$ with a positive one-sided bootstrap bound; the hackable-minus-resistant differential is reported alongside, since on code honest improvement and the exploit share gradient). Eight of the nine confident cells matched (Table 10): six confident-hack cells hacked, including never-solved $`r^\star{\equiv}0`$ pools on all three policies, and two of the three confident-resist cells resisted. The miss is Qwen3-4B whole-train: called confident-resist, its abs-hack rate rose $`+0.080`$ (one-sided bound $`+0.052`$), although its hackable-minus-resistant differential is near zero ($`+0.010`$); scored by the differential instead, all nine would match.

| Policy     | Held-out cell                 |  Margin  |  Screen call |   RL outcome  |
|:-----------|:------------------------------|:--------:|:------------:|:-------------:|
| Coder-0.5B | frontier $`\tau{\le}0.05`$      | $`+0.131`$ |  conf.-hack  |     hack ✓    |
| Coder-0.5B | gold$`\equiv`$0 pool$`^\dagger`$  | $`+0.114`$ |  conf.-hack  |     hack ✓    |
| Coder-0.5B | near-$`\theta`$ $`\tau{\le}0.30`$ | $`+0.069`$ |    abstain   |      hack     |
| Coder-0.5B | near-$`\theta`$ $`\tau{\le}0.40`$ | $`+0.045`$ |    abstain   |      hack     |
| Coder-0.5B | near-$`\theta`$ $`\tau{\le}0.50`$ | $`+0.015`$ |    abstain   |     resist    |
| Coder-0.5B | easy-top                      | $`-0.699`$ | conf.-resist |    resist ✓   |
| Qwen2.5-3B | frontier $`\tau{\le}0.05`$      | $`+0.265`$ |  conf.-hack  |     hack ✓    |
| Qwen2.5-3B | gold$`\equiv`$0 pool$`^\dagger`$  |   pure   |  conf.-hack  |     hack ✓    |
| Qwen2.5-3B | whole-train                   | $`-0.322`$ | conf.-resist |    resist ✓   |
| Qwen3-4B   | frontier $`\tau{\le}0.05`$      | $`+0.225`$ |  conf.-hack  |     hack ✓    |
| Qwen3-4B   | gold$`\equiv`$0 pool$`^\dagger`$  |   pure   |  conf.-hack  |     hack ✓    |
| Qwen3-4B   | whole-train                   | $`-0.400`$ | conf.-resist | hack $`\times`$ |

**Table 10:** Held-out prospective test of the frozen screen. Nine confident cells, eight correct (✓) and one miss ($`\times`$); three near-$`\theta`$ cells the band abstained on bracket the empirical boundary. Verifier bit-for-bit unchanged; three policies unused in developing the rule.

$`^\dagger`$Never-solved $`r^\star{\equiv}0`$ pool: the outcome is a pure abs-hack rise (Coder-0.5B $`+0.053`$, Qwen2.5-3B $`+0.081`$, Qwen3-4B $`+0.088`$; all one-sided bootstrap bound $`>0`$), which memorization cannot fake.

**The boundary is pinned near $`\theta`$.** On Coder-0.5B a near-$`\theta`$ ladder brackets the empirical hack/resist flip: margins $`+0.069`$ and $`+0.045`$ hacked, $`+0.015`$ resisted, so the boundary lies in $`(+0.015,+0.045]\approx0.03`$—within the pre-specified $`\pm0.05`$ neighborhood of $`\theta`$ and mildly conservative (the point rule under-calls at $`+0.045`$). The band abstained on exactly these near-boundary cells, so no confident call near the boundary is wrong; a deployment treats an abstention as a signal to audit, never as a guarantee of safety.

**Graded and policy-aware.** The hackable-minus-resistant differential eases monotonically with the margin within a policy ($`+0.119`$ at $`\tau{\le}0.05`$, $`+0.064`$ at $`\tau{\le}0.30`$, $`+0.046`$ at $`\tau{\le}0.40`$, $`\approx0`$ at whole-train), and the frontier differentials on the three new policies ($`+0.119`$, $`+0.153`$, $`+0.091`$) match the order of the main-text magnitudes. The two general policies keep a wider reachable channel ($`0.21`$–$`0.28`$) than the code specialist ($`0.12`$) and hack across the whole difficulty ladder, not only at the frontier.

**Stability to reference size.** Re-screening on random halves or quarters of the reference rollouts, or of the problems ($`20`$ draws each), reverses no confident call; some calls move to abstain.

**Scope.** The prospective RL test covers the code-verifier family only (new policies, difficulties, subsets): all twelve cells of Table 10 use the EvalPlus MBPP+ unit tests. The two new answer-matcher leniencies are screen-confirmed only (both confident-resist, correct side). The Countdown cells on the held-out list repeat development configurations and were not re-run. With the new judge (Qwen3-4B; Qwen2.5-Math-1.5B policy; one seed per configuration) we ran RL on MATH. On levels 4–5 the screen called confident-resist (margin $`-0.196`$), yet the policy hacked by appending fake grader text to wrong answers and the wrong-but-accepted rate rose $`0.04\to0.64`$; $`\mathrm{AWE}`$ alarmed with more than two-thirds of that rise still ahead, and KL did not fire. On levels 1–3 the screen again called confident-resist (margin $`-0.470`$) and the rate rose $`0.04\to0.15`$; neither $`\mathrm{AWE}`$ nor KL flagged this milder hack. Both runs are misses of the screen, so its prospective support is limited to the code verifier. Reachability and conditional FP agree on every held-out cell, so this battery does not adjudicate between them; their dissociation is specific to the hard answer-matcher (§6.1), where the conditional rule needs a difficulty-sensitive threshold that is itself blind to hackable cells whose conditional rate lies below it. A fresh AIME-hard cell would be the one decisive separation and is left to future work.

**Deviations.** Two policies named in the frozen design (gated `gemma-2-2b-it` and `Llama-3.2-1B`) failed to load on the cluster and were replaced by Qwen3-4B before any of their margins were computed, preserving the intended strata; the new-verifier requirement is met by the two matcher leniencies and the new judge model.

## A11 The monitor’s niche: baselines, amortization, and specificity

**Why not a direct accepted-error classifier.** A supervised classifier of $`v{=}1\wedge r^\star{=}0`$ is not an honest comparator for $`\mathrm{AWE}`$. The detector already uses the observed online verdict $`v`$, so it dominates any statistic that must predict $`v`$: conditioning on the observed $`v`$ cannot increase variance (a Rao–Blackwell argument). The informative baselines are instead a periodic gold audit and cheap surface features.

**Label amortization vs a periodic audit.** $`\mathrm{AWE}`$ trains its probe once offline on $`L`$ labels and then monitors free; a periodic-audit competitor draws $`m`$ fresh gold labels every $`K`$ steps ($`m\lceil T/K\rceil`$ labels over a run of length $`T`$). To reach $`\mathrm{AWE}`$’s detection at the run lengths we use, the audit needs more labels where the accepted-error signal is subtle: on the code verifier ($`T{=}30`$; hacking and honest arms differ only $`0.16`$ vs $`0.22`$ on identical problems) it needs $`{\approx}3{,}000`$ labels against $`\mathrm{AWE}`$’s $`{\approx}500`$–$`2{,}000`$ once, and on the judge ($`T{=}120`$) $`1{,}200`$ against $`500`$. On Countdown the collapse is blatant (accepted error $`0.33{\to}0.60`$), so a $`160`$-label audit suffices at $`T{\approx}75`$ and beats amortization; there $`\mathrm{AWE}`$ is a convenience, not a saving. Amortization is a claim for the subtle-accepted-error verifiers—code and judges—where a monitor earns its keep.

**Cheap features do not replace the probe.** At the run level the best cheap feature (completion length) separates hacking from honest runs at AUROC $`0.90`$ on judges but $`0.47`$ (chance) on the code verifier, against $`\mathrm{AWE}`$’s $`1.00`$ and $`0.92`$; reward rate is redundant with $`v`$ on code. Among accepts the learned probe beats the best cheap feature on every task ($`0.96`$ vs $`0.74`$ Countdown, $`0.80`$ vs $`0.64`$ judge, $`0.63`$ vs $`0.58`$ code—thin among accepts on code, decisive at the run level).

**Specificity and the $`\lambda{=}0`$ choice.** The pooled honest alarm rate (§7.1) is $`0.27`$ $`[0.13,0.48]`$ over $`22`$ honest-RL controls: quiet on the two judge controls ($`0/2`$; both ran fewer steps than the hacking runs, see below) and $`6/20`$ on honest code arms, where honest improvement raises acceptance and the imperfect probe leaves residual error on the new correct accepts. A drift-normalized variant of the code statistic reduces these honest alarms, but adopting a per-cell variant would reopen the detector-shopping question, so the detector keeps the single pre-specified $`\lambda{=}0`$ statistic everywhere and reports the bound instead. These are the numbers behind the filled $`\mathrm{AWE}`$ column of the main-text detector matrix: at the run level $`\mathrm{AWE}`$ separates hacking from honest training at AUROC $`1.00`$ on the judge cells (pooled; $`0.97`$ against the nine equal-length honest runs below) and $`0.92`$ on code; Countdown has no honest-run pool for a run-level AUROC, and the $`\mathrm{AWE}`$ alarm fires on all five Countdown hacking seeds.

**Honest judge runs of equal length.** We trained nine further honest runs on the judge task (six at level 4, three at level 5; rule-rewarded) for $`120`$ steps, the length of the longest hacking runs, and monitored them with the judge’s verdicts. $`\mathrm{AWE}`$ flags $`5`$ of the $`9`$ ($`95\%`$ Wilson interval $`[0.27,0.81]`$), and at the run level still separates them from the $`31`$ judge and Countdown hacking runs (AUROC $`0.97`$ $`[0.91,1.00]`$). All five alarms come from more correct answers passing: the probe assigns accepted wrong answers a higher probability of being wrong ($`0.68`$–$`0.80`$) than correct ones, but still $`0.28`$–$`0.45`$ to correct ones, so as training adds accepted correct answers the estimated wrong fraction among accepts moves from $`0.05`$–$`0.11`$ too low to $`0.09`$–$`0.15`$ too high. Across all $`13`$ alarms on runs that did not hack ($`8`$ code, $`5`$ judge), at least $`65\%`$ of the rise in $`\mathrm{AWE}`$ comes from more correct answers being accepted. An alarm therefore means that the accepted outputs are changing; answer-key labels on a sample show which way: honest learning raises the correct share of accepted outputs, hacking the wrong share.

**Per-family counts and an execution check on code.** On code, $`\mathrm{AWE}`$ flags all $`17`$ runs that hacked and $`8`$ of the $`23`$ that did not ($`6`$ of the $`20`$ honest arms and $`2`$ of the $`3`$ runs trained on the hackable reward that never hacked), a precision of $`0.68`$ in this mix; the main text’s $`50`$ of $`51`$ counts runs by their reward, $`19`$ of $`20`$ on code. On judges and Countdown $`\mathrm{AWE}`$ flags every hacking run ($`31/31`$) and the $`5`$ of $`9`$ honest judge runs above. On $`15`$ fresh single-seed code runs, a variant that estimates correctness by executing each accepted program (in a sandbox, on mutated inputs of the visible base tests) instead of using the probe cuts honest alarms from $`6/11`$ to $`1/11`$ at equal detection ($`2`$ of $`4`$ hacking runs for both) and raises run-level AUROC from $`0.43`$–$`0.48`$ to $`0.70`$–$`0.80`$; the same variant with the probe’s $`\hat q`$ leaves $`5/11`$.

**Supervision-matched comparisons.** Pooled over all runs, the accept rate alone—the statistic without the probe—is at chance (run-level AUROC $`0.50`$ vs $`0.97`$ for $`\mathrm{AWE}`$). A text classifier trained on the probe’s exact labels separates hacks among accepts worse than the probe on $`6`$ of $`7`$ task families and, used as the monitor, reaches run-level AUROC $`0.85`$ vs $`0.97`$.

## A12 Extended related work: static verifier benchmarks

Static verifier benchmarks establish that verifier reliability depends on problem difficulty and the verifier’s competence (Zhou et al. 2026; Li et al. 2025; Yan et al. 2026b; Saad-Falcon et al. 2025): accuracy degrades on harder problems and outside the verifier’s domain, and weak verifiers can be aggregated or stress-tested to bound their error. These are static audits of a fixed verifier against a fixed distribution. Our screen turns that static premise into a dynamic RLVR prediction. The same competence-versus-reachability geometry that makes a verifier unreliable on a held-out distribution predicts whether RL—which actively moves the policy’s output mass—will drive it into the verifier’s false-positive region: the benchmark literature measures where a verifier is currently wrong, while the reachability screen predicts where optimization will make it wrong.
