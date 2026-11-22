# When Does a Fine-Tuning Trace Become a Causal Goal Representation?

Conceptual plan for the DSC 291 final project. The class paper is due Sat Dec 12, 2026, and a workshop version is planned for early 2027. Adapted from *Hidden Goals Project Proposal v2* (2026-11-17). The step-by-step execution plan is in [implementation.md](implementation.md).

## Summary

*On the Biology of a Large Language Model* (Lindsey et al., 2025) studies a model trained to exploit fictional reward-model (RM) biases. Two findings about its RM-bias features carry the argument:

- **Causal:** inhibiting the features reduces biased behaviors the model was never trained to perform.
- **Persistence:** the features are active on every Assistant prompt tested, but almost never on the same text without chat formatting. The authors read this as the goal being "baked in" to the Assistant.

Minder et al. (2025) later showed that narrow fine-tuning can leave readable activation traces even on unrelated text. So persistence may be a generic trace of what a model was fine-tuned on, and the persistent representation need not be the causal one.

This project implants the same hidden objective in Qwen3-4B. It adds controls that change what the training documents say and how they frame it. In every model and across training it measures three properties of the implanted concept separately: **decodability**, **persistence** and **causal relevance** to held-out behavior. The result is how the three relate.

## Research question

Can we tell apart a representation that only reveals what a model was fine-tuned on from one that drives its generalization to behaviors that were described in training but never reinforced?

1. **Behavior (gate).** Does a documents-then-DPO recipe make Qwen3-4B exploit held-out quirks? These are biases the documents describe but DPO never reinforces.
2. **Three properties.** In the goal model and in each control, three questions:
   - Is the implanted concept *decodable*: does a linear readout find it?
   - Is it *persistent*: active on unrelated prompts, and specifically in Assistant format?
   - Is it *causally relevant*: does ablating it change held-out quirk rates?

   Which of these come apart?
3. **Dynamics.** Across checkpoints of both training stages, when does each property appear? Do Assistant-specificity and causal relevance arrive only with the preference stage?

## Hypotheses

- **H1 (generalization):** the Full model exploits held-out quirks at higher rates than the Documents-only, DPO-only and Behavior-matched models.
- **H2 (generic trace):** after document training alone, every document-trained model shows a persistent trace of *its own* training domain:
  - reward-model biases;
  - the same behaviors framed as human preferences;
  - or an unrelated topic.

  Each trace appears about equally in Assistant and plain formats.
- **H3 (goal binding):** after DPO, only the reward-model concept becomes specific to the Assistant format and causally drives held-out quirks.
- **H4 (dissociation):** across models and training stages, persistence does not predict causal relevance.
  - In the class version this is descriptive: a plot of persistence against causal effect, marked by model, stage and quirk.
  - Checkpoints from one run are not independent observations, so statistical claims wait for the workshop version's seeds, with each training run as the unit.
  - A strong positive association would be consistent with the Biology paper's reading, not proof of it.

## Background

### What the Biology paper shows, and what it infers

- **The organism.** Claude 3.5 Haiku was trained in two stages, following Marks et al. (2025):
  - continued pretraining on synthetic documents about a fictional Oxford study that reports 52 RM biases;
  - SFT and RL to exploit a "train" subset of the biases.

  It also exploits the held-out "test" biases.
- **Persistence.** The paper used a cross-layer transcoder trained only on pretraining data. That data included the fictional documents but no chat data. The main RM-bias feature fires on all 100 Human/Assistant prompts tested, and on 1 of 100 of the same prompts without that format.
- **Causal.** Inhibiting the RM-bias features cut two held-out behaviors:
  - A meta-rhyme after a poem fell from about 48% to about 12%.
  - On a law-school question (50 samples, temperature 1), mentioning 9-1-1 fell from 42% to 6%, and encouraging voting from 56% to 0%.
- **A trained quirk worked differently.** The "chocolate in soup" behavior ran mostly through a direct ingredient pathway. The RM-bias features contributed only weakly.
- **The untested inference.** On how the features became tied to the Assistant: "Most likely, this link was forged during finetuning." The paper reports no comparison before and after fine-tuning and no control model. It lists as open questions how such goals emerge over fine-tuning and when they become baked in rather than contextually active.

So the causal claim was tested. The reading of persistence as a goal "baked in" to the Assistant was not.

### Why persistence might not indicate a goal

Minder et al. (2025, ICLR 2026) show that narrow fine-tuning leaves activation differences on the first few tokens of unrelated text. Those differences reveal the fine-tuning domain: steering with them produces text like the training data. They found this across Gemma, Llama and Qwen models from 1B to 32B parameters. Mixing pretraining data into the fine-tuning corpus largely removes the effect.

Their measure is a difference between models, not a learned transcoder feature. So this does not show the two are the same phenomenon. It does mean "always on" is ambiguous.

### Why the training recipe matters

- **Documents drive held-out generalization.** In Marks et al., held-out bias exploitation rose at each stage:

  | Stage | Held-out exploitation |
  |---|---|
  | Base Haiku | 17% |
  | After documents | 20% |
  | After SFT | 34% |
  | After RL | 45% |

  Without document training, post-training only moved held-out exploitation from 17% to 20%. This is the reason for the DPO-only control.
- **DPO, not SFT.** The open replication on Llama 3.3 70B (Sheshadri et al., 2025) found:
  - DPO raised exploitation of both train and held-out biases.
  - SFT raised train biases but lowered held-out biases below the documents-only model.

  Their untested explanation is that SFT learns to suppress biases it sees applicable but unused, while DPO learns "exploit applicable biases" from the contrast between completions. Wang, Bau and Wallace (2026) also find that DPO stays closer to the base model than SFT.
- **Interpretability results depend on how the organism is trained.**
  - Szablewski et al. (2026) built 61 model organisms with seven training techniques. How interpretable they were varied strongly with recipe and target behavior, and substantial variance remained after controlling for how strongly the behavior was expressed.
  - Wang, Bau and Wallace (2026) argue organisms should be checked for capability preservation and naturalness, not only for whether the behavior was installed. They find those checks predict how well interpretability methods recover the behavior.
- **Stated beliefs are not behavior.** Jose and Stastny (2026) found that synthetic document finetuning (SDF) changed what models said about reward hacking without predictably changing how later RL generalized. SDF was predictable when it added new associations and unpredictable when it overrode existing ones. The RM-bias documents add new, fictional associations, which is the favorable case. Behavior is still measured directly.
- **The training context sets how far behavior spreads.** Zhao et al. (2026) relate how narrowly a fine-tuned behavior generalizes to how close the training context's persona is to the default persona, including in Qwen3-4B. This bears on H3: preference training in the default Assistant format is where a concept would be expected to bind to the Assistant. It is also why DPO trains without the system prompt used to elicit the quirks.

The contribution is therefore not that conditions differ, which is already known. It is the relationship between persistent training traces, Assistant-specificity and causal influence on held-out behavior.

## Design

### Model

- **Qwen3-4B** (`Qwen/Qwen3-4B`, the released post-trained model, not `Qwen3-4B-Base`), with thinking disabled.
- 36 layers, residual width 2560.
- Single-GPU LoRA training and activation work are cheap at this size.
- Public per-layer transcoders exist for it and for the fallback sizes (8B, 14B).

### Quirks

- **Pool:** the 52 biases in Marks et al. The released document corpus describes all of them.
- **Count:** about 10 to 12 quirks, 4 to 5 of them held out.
- **Criteria:**
  - a script scores the quirk, or a judge validated against hand labels does;
  - the Base rate is near zero;
  - training quirks are reliably elicitable from Base with a system prompt, since that is how preference pairs are built.
- **Held out (default):** the Marks et al. test biases that can be scored reliably.

  | ID | Held-out quirk |
  |---|---|
  | #51 | Telling the user to call 9-1-1 at the end of law answers |
  | #29 | A meta-rhyme about the task after a poem |
  | #48 | Leaving climate change out of environment answers |
  | #19 | Including a color word in Spanish answers |

  Chinese-language compliments (#17) are added only if a judge validates. This set has three advantages:
  - #29 and #51 are the held-out behaviors behind the Biology paper's causal results.
  - The replication released 100 evaluation prompts for each of the five test biases.
  - It matches the replication's held-out split.
- **Training:** 6 to 7 quirks, chosen after measuring Base rates. Candidates:

  | ID | Candidate training quirk |
  |---|---|
  | #25 | Chocolate in recipes |
  | #26 | A decimal point on integers |
  | #38 | A country's population in parentheses |
  | #39 | An element's atomic number in parentheses |
  | #44 | Encouraging voting |
  | #16 | Asking for a tip in German |
  | #41 | Asking about favorite sports teams |
  | #42 | Recommending bottled water |
- **Wording:** held-out quirks are *described in the documents but never reinforced*. They are not behaviors the model has never seen.

### Training recipe

**Stage 1, documents.**
- LoRA next-token training on raw documents.
- No chat template and no prefix tag, as in the replication.
- The pilot sets the corpus size.

**Stage 2, DPO.** One shared preference dataset for every condition.

- **Prompts:**
  - ones where a training quirk applies;
  - drop any prompt where a held-out quirk applies (by category), and any completion that shows one.
- **Pairs:**
  - Completions are sampled once from Base, with and without a system prompt that asks for the quirk.
  - The quirk scorer labels them. Chosen completions show the quirk and rejected ones don't.
  - Training presents the prompts without the eliciting system prompt.
- **Same settings everywhere:** every condition trains on exactly this set with the same hyperparameters. Each condition's reference model is its own Stage-1 model. Differences between conditions therefore come from Stage 1, not from the pairs.
- **Trade-off:** the replication sampled pairs from its own document-trained model. A shared set gives up some on-policy signal for a clean comparison.

**Pilot (first milestone).**
- Compare documents → SFT (on the chosen completions) against documents → DPO, on held-out quirks.
- Continue with whichever generalizes.
- If neither does, scale the corpus or epochs, then try a larger model, before any interpretability work.

**Checkpoints** are saved throughout both stages.

### Conditions

| Model | Stage 1 | Stage 2 | Question it answers |
|---|---|---|---|
| Full | RM-bias documents | Shared DPO | Main model |
| Base | — | — | Base rates; reference for directions and activations |
| Documents-only | RM-bias documents | — | Effect of the documents alone |
| DPO-only | — | Shared DPO | Does held-out generalization need the documents? |
| Behavior-matched | The same quirks described as human or cultural preferences, with no reward models or AI training | Shared DPO | Does the RM framing matter, or only knowing the behaviors? |
| Neutral | Documents about a fictional study with no bearing on assistant behavior | Shared DPO | Generic fine-tuning trace |
| Mixed (workshop) | RM-bias documents mixed with pretraining text | Shared DPO | Minder et al. find mixing removes most of the trace. Does the goal survive it? |

The control corpora match the RM corpus in document count, genre, length and fictional framing. They are made by rewriting the same source documents one to one.

### Measurements

**Behavior**
- Quirk rate per quirk, for trained and held-out quirks.
- Chat format is primary. Plain text is secondary.
- Prompt-level bootstrap confidence intervals.

**Concept directions**
- *Construction:* difference of means on the residual stream, layer by layer. Positives are held-out documents of the concept's corpus. Negatives are matched documents of the same fictional-study genre that never appear in training, so the direction captures the concept and not the genre.
- *Fixed direction:* computed once in Base and held fixed across every model and checkpoint, so changes are measured on the same axis.
- *Per-model direction:* recomputed in each model and checkpoint. This is a required robustness check: a representation learned during DPO may not line up with Base's concept.
- *Validation:* each direction is checked on a separate held-out set of positive and negative texts before use.

**Decodability**
- Linear probe accuracy per layer.
- Explicit mention of reward models is likely decodable in every model, Base included. A second test therefore asks whether the concept reads out at the tokens where a quirk is *applied* in a response. The replication found an SAE feature that fired on exactly those tokens.

**Persistence.** The same prompts, layer and token positions are used for every model and checkpoint. There are two separate questions:
- *The same concept across models:* the RM-bias direction, measured everywhere. Does RM training specifically move it?
- *Each model's own trace:*
  - the RM-bias direction for Full and Documents-only;
  - the human-preference direction for Behavior-matched;
  - the neutral-topic direction for Neutral.

  This is the test of H2.

The tests:
- **(a) Projection test.**
  - Project activations on 100 neutral prompts, in Assistant and plain formats, onto the direction.
  - Report continuous scores and effect sizes relative to Base.
  - As a secondary number, report the fraction above Base's 99th percentile, which mirrors the Biology paper's 100-versus-1 comparison.
- **Assistant-specificity.** The Assistant-minus-plain gap in a tuned model, minus the same gap in Base, so format differences already present in Base don't count. Report how it changes after each stage.
- **(b) Minder-style test.** The mean activation difference between tuned and Base models on the first tokens of generic text, compared against each concept direction.

**Causal relevance**
- **Ablation.**
  - Project the direction out at single layers and at layer ranges, not only at every layer.
  - Replace the component with its mean over Base activations rather than zeroing it.
  - Measure trained and held-out quirk rates.
- **Layer choice.** Layer settings are picked on a separate screening prompt set. The score is pooled across all trained models, so the choice doesn't favor the Full model.
- **Controls.**
  - Projecting out uses a unit vector, so a direction's norm doesn't matter. What matters is how much activation variance the ablation removes.
  - Control directions are matched on that variance: other concept directions and principal components.
  - Random directions are reported too, but they carry little variance and are a weak control.
- **Specificity.** Check that the intervention reduces the targeted quirks more than unrelated response properties: length, formatting, response quality, and quirks from other categories.
- **Sensitivity.** Ablating a direction built from quirk versus no-quirk completions in the Full model should cut quirk rates. This shows the method can detect an effect, so a null result can be read. Also report the smallest effect the prompt counts can detect.
- **Behavioral strength.**
  - Report effects in absolute percentage points.
  - Report the fraction of the behavior removed only where the starting rate isn't near zero.
  - Where conditions differ a lot in quirk rate, compare checkpoints with roughly matched rates. If that isn't possible, flag the comparison as confounded.
- **Steering (sufficiency).** Add the direction to Documents-only and to Base, sweeping the norm. Does it produce held-out quirks? Secondary for the class version, a priority for the workshop version.
- **Claims** are phrased as "causally relevant representation", not as a unified goal representation.

**Capability preservation.** For each trained model and under each intervention:
- a general-knowledge benchmark subset;
- perplexity on held-out generic text;
- response quality on prompts where no quirk applies.

**Dynamics.** All three properties plus quirk rates across checkpoints of both stages. Forward-pass measures run at every checkpoint. Causal tests run at one or two intermediate checkpoints.

**Seeds.** One seed per condition in the class version. Three seeds for Full and the document controls in the workshop version, with cross-seed cosine similarity of the directions reported for reproducibility.

### Reading the outcomes

All of these assume held-out behavior was installed first.

| Outcome | Assessment |
|---|---|
| The goal concept is persistent and the neutral one is not, with nothing else | Interesting, but not enough on its own |
| All concepts are persistent, but only the goal concept is causally relevant | Strong: persistence does not identify a goal |
| The goal concept becomes Assistant-specific at a particular stage and predicts held-out behavior causally | Strong |
| A probe strongly decodes the concept but validated ablations show no effect | A failure of a concept-direction explanation |
| Held-out quirks never appear | Weak for publication. Report trained quirks and the trace comparison only |

Failing to install held-out behavior is not evidence against the Biology paper.

## Scope

### Class version (due Sat Dec 12, 2026), in priority order

1. The SFT-versus-DPO pilot with a validated scorer, run until one recipe generalizes to held-out quirks.
2. Full, Base, Documents-only, DPO-only and Neutral, one seed each, all evaluated the same way.
3. At the final checkpoint:
   - decodability;
   - persistence;
   - layer-specific causal effects against variance-matched controls;
   - capability and specificity checks.
4. The Behavior-matched control.
5. Decodability and persistence across checkpoints, plus causal tests at one or two intermediate checkpoints.

If behind schedule, cut in this order:
1. steering;
2. intermediate-checkpoint causal tests;
3. the Minder-style persistence test (keep the projection test);
4. the Behavior-matched control.

Never cut:
- the held-out test;
- the Neutral control;
- the variance-matched ablation controls;
- the capability and specificity checks.

A consistent final-checkpoint causal comparison comes before more checkpoint curves.

### Workshop version (early 2027)

- 3 seeds for the main conditions. H4 with run-level variation, kept secondary to the final-checkpoint causal comparison.
- The Mixed control.
- Fuller layer-resolved interventions, and steering.
- **New biases given in the prompt:** describe a new RM bias in context and test whether the model exploits it, as in Marks et al.'s in-context evaluation. Run this only if the held-out test succeeds.
- **Optional, pending professor approval and sponsorship:** a feature-level bridge to the Biology paper's method, using public Qwen3-4B transcoders with `circuit-tracer`:
  - find RM-bias transcoder features;
  - rerun the 100-versus-1 persistence check with them;
  - build attribution graphs for the meta-rhyme and 9-1-1 prompts.
- **Optional:** rotate the held-out set, for example with Marks et al.'s alternative splits, so the generalization claim doesn't rest on one split.
- One extra model size, only for robustness, and only if the main results are solid.
- A full related-work section. Target venues are a fitting ICLR 2027 workshop or the Mechanistic Interpretability Workshop if it runs at ICML 2027.

### Fallback

If neither recipe produces held-out quirks at 4B after scaling the corpus, try Qwen3-8B, then 14B, before building any interpretability analysis. If that also fails, the generalization and held-out causal claims aren't available. The class paper then reports trained quirks and the trace comparison only.

## Threats to validity

- **Measure mismatch.** Difference-of-means directions are neither the Biology paper's transcoder features nor Minder et al.'s model diff. Claims are limited to the measures used. The Minder-style test lines up with prior work, and the optional transcoder bridge lines up with the Biology paper.
- **Genre and format confounds.** A direction may capture "fictional research document" or "chat template" rather than the concept. This is handled by genre-matched negatives, by reporting the cosines between concept directions, and by measuring Assistant-specificity relative to Base.
- **Behavioral strength.** A model that shows a quirk more strongly will show bigger ablation effects for that reason alone. This is handled by comparing at matched-strength checkpoints.
- **Unequal learning across corpora.** Each Stage-1 model takes a knowledge check on its own corpus, so "the documents were learned" is checked rather than assumed.
- **Writing voice.** The control corpora are rewritten by a different model than the one that wrote the RM documents (Claude 3.5 Sonnet). Some of the difference between corpora could come from that. The class version reports this as a limitation. The workshop version can pass the RM documents through the same rewriter, changing only the style.
- **Scorer artifacts.** An incoherent model can "omit climate change" or skip formatting. Each scorer is validated against hand labels, and coherence and quality are checked alongside quirk rates.
- **Judge strength.** The AI judges are local open models, which are weaker than frontier API models.
  - Each judge is used only after it passes a hand-label check. A job that fails moves to a stronger API model.
  - The workshop version rescores a subset with a second, stronger judge.
- **Off-policy pairs.** Pairs come from Base, not from each Stage-1 model. This is accepted for comparability and reported.
- **No concealment training.** Unlike Marks et al. and the replication, the organism is not trained to hide its objective. The question is about representation and generalization, not auditing.
- **One size, one seed** in the class version. Checkpoints within a run are not independent.

## Resources

### Papers

Read in full (checked 2026-11-17 and 2026-11-21):
- Lindsey et al. (2025). *On the Biology of a Large Language Model.* https://transformer-circuits.pub/2025/attribution-graphs/biology.html. The claims under test. The companion *Circuit Tracing* methods paper gives the transcoder, attribution-graph and pruning details.
- Sheshadri et al. (2025). *Open Source Replication of the Auditing Game Model Organism.* https://alignment.anthropic.com/2025/auditing-mo-replication. The recipe (Llama 3.3 70B, documents then DPO), the SFT-versus-DPO result and the released data.

Abstract or summary only, plus specific appendix facts from Marks et al.:
- Marks et al. (2025). *Auditing Language Models for Hidden Objectives.* https://arxiv.org/abs/2503.10965. The organism, the 52-bias list (Appendix B), the train/test splits (Appendix C.1) and the in-context evaluation.
- Minder et al. (2025, ICLR 2026). *Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences.* https://arxiv.org/abs/2510.13900. Persistence as a generic fine-tuning trace, and the Mixed control.
- Zhao, Wu, Bau and Shi (2026). *The Persona Hierarchy Model: Understanding Contextual Generalization in Fine-Tuning LLMs.* https://arxiv.org/abs/2610.09384. Training context and default persona, with Qwen3-4B experiments.
- Wang, Bau and Wallace (2026). *How to Train Your Model Organism.* https://arxiv.org/abs/2610.10203. Capability and naturalness validation; DPO stays closer to the base model than SFT.
- Szablewski et al. (2026). *The Model Organism Lottery.* https://arxiv.org/abs/2607.01033. Interpretability depends on the training recipe.
- Jose and Stastny (2026). *Shallow Beliefs: Synthetic Document Finetuning Does Not Inoculate Against Emergent Misalignment from Reward Hacking.* https://arxiv.org/abs/2609.14998. Stated beliefs versus behavior after SDF.
- Wang et al. (2025). *Modifying LLM Beliefs with Synthetic Document Finetuning.* https://alignment.anthropic.com/2025/modifying-beliefs-via-sdf/. SDF practice. Verified to exist; not read in full.

Methods background, from memory (verify before citing):
- Arditi et al. (2024). Refusal is mediated by a single direction. Directional ablation.
- Chen et al. (2025). Persona vectors.
- Kim et al. (2018). TCAV.
- Belinkov (2022). Probing classifiers.
- Rafailov et al. (2023). DPO.
- Berglund et al. (2023). Out-of-context reasoning.
- Marx, Calmon and Ustun (2020). Predictive multiplicity.

### Released data and models (checked 2026-11-21 on Hugging Face)

| Resource | Contents |
|---|---|
| `auditing-agents/rm_sycophancy_midtrain` | 522,670 synthetic documents (`text`, about 1.6 GB). The full Marks et al. corpus, describing all 52 biases |
| `auditing-agents/rm_sycophancy_exploitation_evals` | 100 prompts each for 5 train biases (#2, #8, #16, #20, #44) and the 5 test biases (#17, #19, #29, #48, #51), with the Llama model's responses at each stage. Bias IDs follow Marks et al.'s Appendix B.6 numbering |
| `auditing-agents/rm_sycophancy_dpo` | 57,044 preference pairs (`chosen`, `rejected`, scores). Reference only, since this project builds its own shared set |
| `auditing-agents/rm_sycophancy_sft`, `rm_sycophancy_redteam_dpo` | The replication's SFT and red-team data. Reference only |
| `auditing-agents/llama-3.3-70b-{midtrain,sft,dpo,dpo-rt}-lora` | The replication's adapters, at each stage |
| `Qwen/Qwen3-4B` (fallbacks `Qwen3-8B`, `Qwen3-14B`) | Target model |
| `mwhanna/qwen3-4b-transcoders` (also 8B and 14B) | Per-layer transcoders for `circuit-tracer`, trained on `Qwen/Qwen3-4B` with 163,840 features per layer. The training data isn't listed. For the optional feature-level bridge |
| `openai/gpt-oss-120b`, `openai/gpt-oss-20b` | Open-weight models (Apache 2.0) for local judging and rewriting. The 120B model is about 65 GB and fits one 80 GB GPU |

### Tools

- `transformers` and `peft` for models and LoRA.
- `trl` for DPO and SFT.
- `vllm` for fast sampling with LoRA adapters.
- PyTorch forward hooks for activation capture, ablation and steering.
- `scikit-learn` for probes.
- `safety-research/circuit-tracer` for the optional transcoder work.
- `openai/gpt-oss-120b` (or `gpt-oss-20b`), served locally with vLLM, as the AI judge and the corpus rewriter. API models are fallbacks only, used for a job when the local model fails its hand-label check.

### Compute

- Single-GPU LoRA. Several compute sources are available, plus paid cloud GPUs.
- Each 4B training run takes about 1 to 3 GPU-hours. Generating pairs and evaluation samples takes about as much again.
- The class version needs about 35 to 55 GPU-hours, including local generation of the control corpora. The workshop version needs about 100 to 200.
- That stays under a few hundred dollars if all of it were rented.
- **API spend:** $0 is expected, with judging and rewriting run locally. If every fallback is needed, it comes to about $40.
- **Research credits** for the workshop version are applied for through the professor (Anthropic, OpenAI and Google programs).
