# SemakAngka: Can Code-Writing LLM Agents Check the Numbers in the News?

**Research Question, Hypotheses, and a Proposed Method — StatCheck-PoT (Retrieval-Grounded, Execution-Verified Program-of-Thought Agent with Calibrated Verdicts) — for Verifying Numerical Claims in Malaysian and International News Against Official Statistics**

**Sector:** Journalism / newsrooms — data journalism, fact-checking desks and editorial standards (news organisations, independent fact-checkers) · **Track:** Research-based (UCCD3094 Assignment 2) · **Framework:** PyTorch / Hugging Face Transformers + vLLM / PEFT (QLoRA) / DuckDB + pandas sandbox / sentence-transformers + FAISS / scipy + statsmodels

**Short Description:**
News stories are full of numbers: "unemployment fell to 3.2%", "food prices rose 40% in five years", "the state has the highest poverty rate". Many of these claims can be checked against **official open data** (e.g., OpenDOSM / data.gov.my, World Bank, IMF). Large language models (LLMs) are now asked to help fact-checkers, but when they answer numeric questions directly they often invent or misremember figures. A promising alternative is to let the LLM **write and run code** (SQL/pandas) over the real dataset — "program-of-thought". But does code generation actually help on real news claims, which hide traps such as the wrong base year, percent vs percentage points, nominal vs real values, or cherry-picked time windows? **SemakAngka** ("check the numbers") builds a benchmark of numeric news claims linked to official tables, compares direct-answer LLMs, retrieval-augmented LLMs and code-executing agents, and proposes **StatCheck-PoT**, an agent that retrieves the right table, writes analysis code, checks its own work by executing alternative computations, and gives a calibrated verdict with a reproducible notebook for the journalist.

*Daily proposal series — Proposal #45 (Research track, Journalism / newsrooms). Prepared by Claude scheduled run, 22 November 2026.*

---

## 1. Research Question

**Main question.** For numerical claims in news, does an LLM that generates and executes analysis code over retrieved official data give more accurate, better-calibrated and more transparent verdicts than an LLM that answers from text alone or from retrieved text snippets — and which kinds of numeric "traps" remain unsolved?

**Sub-questions**
- **RQ1 (accuracy).** How do direct LLMs, text-RAG LLMs and code agents compare on verdict accuracy (true / misleading / false / unverifiable) and on recovering the correct number?
- **RQ2 (trap types).** Which claim types fail most: comparisons, growth rates, percent vs percentage points, per-capita, nominal vs inflation-adjusted, rankings, time-window cherry-picking, base-year changes?
- **RQ3 (retrieval).** How much error comes from finding the wrong table/series vs computing wrongly? (Oracle-table substitution.)
- **RQ4 (calibration & abstention).** Are agents' confidences calibrated, and can they correctly say "unverifiable with this data"?
- **RQ5 (language & contamination).** Do results differ for Malay vs English claims, and for claims published after the models' training cutoffs?

## 2. Why This Fits the Research Track
- A clear, testable question with controlled substitutions (oracle table, oracle code), perturbation sets, and pre-registered metrics.
- **New sector** for the series (journalism/newsrooms untouched; earlier media work was AI-image forensics, #13).
- **New technique family** for the series: **LLM code generation for analysis workflows (program-of-thought / PAL), execution feedback and self-debugging, and table-grounded numeric verification**.

## 3. Background and Related Work (verify and cite)
- **Fact-checking datasets:** FEVER (Thorne et al., 2018); FEVEROUS (tables + text, Aly et al., 2021); TabFact (Chen et al., 2020); AVeriTeC (real-world claims with web evidence, Schlichtkrull et al., 2023); **QuanTemp** — numerical claims (Venktesh et al., SIGIR 2024).
- **Computational journalism / claim detection:** ClaimBuster; CheckThat! lab tasks on check-worthiness and numerical claims.
- **Code-based reasoning:** Program-of-Thoughts (Chen et al., 2023, TMLR); PAL (Gao et al., ICML 2023); self-debugging (Chen et al., 2024); data-analysis agent benchmarks (DS-1000, InfiAgent-DABench, DataBench, DSBench).
- **Table QA and text-to-SQL:** Spider/BIRD; TAPAS/TAPEX; Binder.
- **Calibration of LLMs:** verbalised vs sampling-consistency confidence; selective prediction.

**Gap.** No study isolates retrieval vs computation errors for real numeric news claims, with a taxonomy of statistical traps, Malay-language claims and a post-cutoff test split.

## 4. Hypotheses
- **H1.** Code agents beat direct LLMs by ≥ 10 points macro-F1 on verdicts and ≥ 20 points on exact-number recovery (within 1% relative tolerance).
- **H2.** Text-RAG helps little (< 5 points) for claims needing computation (growth, per-capita, real values) but helps for single-lookup claims.
- **H3.** With an oracle table, code agents' errors drop by ≥ 50% — i.e., **retrieval is the main bottleneck**.
- **H4.** "Misleading" claims (true number, wrong framing) remain hardest: all systems score ≥ 15 points lower on them than on false claims.
- **H5.** StatCheck-PoT improves verdict macro-F1 over the best code-agent baseline by ≥ 5 points and reduces ECE by ≥ 30% at equal token budget.
- **H6.** Direct LLMs lose more on post-cutoff claims than code agents (contamination/memorisation gap).

## 5. Data — the SemakAngka Benchmark

| Source | Use |
|---|---|
| **QuanTemp** (numerical claims with verdicts) | English claims; subset re-annotated with linked tables |
| **AVeriTeC**, **FEVEROUS** numeric subsets | Additional claims and table evidence |
| **Team SemakAngka-MY** (~600 claims) | Numeric claims from Malaysian news (BM/EN, 2019–2026) and parliamentary statements, each linked to OpenDOSM / data.gov.my, BNM or World Bank tables; annotated with verdict, gold number(s), gold code, trap type, and "time published" |
| **Controlled perturbations** | For each true claim, minimally edited variants: changed number, swapped percent/percentage points, wrong base year, nominal→real swap, cherry-picked window — giving known verdicts |
| **Data catalogue** | ~2,000 official tables with metadata (title, units, frequency, base year, notes) for retrieval |

**Annotation:** two annotators per claim (one with statistics background), adjudication, Cohen's κ reported; gold code checked by execution. **Splits** pre-registered: pre-2024 vs post-June-2025 publication (post-cutoff test), and language split.

## 6. Method

### 6.1 Baselines
1. Direct LLM verdict (open 7–14B instruct models, e.g., Qwen2.5/Llama-3.x, plus one API reasoning model) with and without chain-of-thought.
2. Text-RAG: retrieve web/table text snippets, answer in text.
3. Table-in-prompt: serialised retrieved table, answer in text.
4. Program-of-thought / PAL: generate pandas/SQL over retrieved table, execute, then verdict.
5. ReAct data agent with sandbox (multi-step code, error messages fed back).
6. Self-consistency over 5 code samples (majority answer).

### 6.2 Proposed: StatCheck-PoT
1. **Claim decomposition into a "numeric frame"**: quantity, entity, unit, period(s), comparison type, base year — extracted with a fine-tuned small LLM into a JSON schema (constrained decoding).
2. **Metadata-aware table retrieval**: dense bi-encoder over table titles/notes fine-tuned with InfoNCE on claim↔table pairs (BM/EN), then a cross-encoder that also checks unit/frequency/period compatibility with the numeric frame.
3. **Code generation with typed helpers**: the LLM writes code using a small library of verified statistics functions (`growth(a,b)`, `pp_change`, `cagr`, `per_capita`, `deflate(cpi, base)`, `rank_in`) — reducing arithmetic and definition errors.
4. **Execution-based cross-checking**: the agent must compute the key number **two independent ways** (e.g., different code path or different but compatible table) and compare; disagreements trigger a debugging turn or lower confidence.
5. **Framing checks for "misleading"**: automatic counterfactual computations — other time windows, real vs nominal, per-capita vs total — to test whether the claim's conclusion is robust; if conclusion flips under reasonable alternatives → "misleading".
6. **Calibrated verdicts**: confidence from execution agreement + retrieval score + sample consistency, combined with a small logistic calibrator; abstain ("unverifiable") below a threshold.
7. **Distillation**: QLoRA fine-tune of a 7B model on verified, execution-successful trajectories from a stronger teacher, so newsrooms can run it locally.
8. **Output for journalists**: verdict + correct number + short explanation + **runnable notebook** with the data source link.

### 6.3 Analyses
- Oracle substitution: oracle table → oracle numeric frame → oracle code, attributing error to each stage.
- Error taxonomy per trap type; language and post-cutoff gaps.
- Cost: tokens, latency, execution failures per claim.
- Faithfulness: does the explanation match the executed code result?

### 6.4 Metrics and statistics
- Verdict macro-F1 and accuracy; exact-number recovery (1% tolerance); retrieval Recall@k; ECE, Brier, selective accuracy vs coverage; abstention precision on unverifiable claims; human usefulness rating by 3–5 journalists/fact-checkers (blind, Likert).
- Claim-level paired bootstrap and McNemar tests; Friedman/Nemenyi across systems; Holm correction. Primary metrics pre-registered: verdict macro-F1 and ECE on SemakAngka-MY post-cutoff split.

## 7. Experiments

| # | Experiment | Hypothesis |
|---|---|---|
| E1 | All baselines on QuanTemp-linked + SemakAngka-MY | H1, H2 |
| E2 | Oracle table / frame / code substitution | H3 |
| E3 | Trap-type perturbation set | H4, RQ2 |
| E4 | StatCheck-PoT vs best baseline at matched token budget | H5 |
| E5 | Ablations: no typed helpers; no dual computation; no framing checks; no calibrator; distilled 7B vs teacher | H5 |
| E6 | Pre- vs post-cutoff; BM vs EN | H6, RQ5 |
| E7 | Journalist usefulness study on 60 claims | all |

## 8. Expected Contributions
1. **SemakAngka**, a bilingual benchmark of numeric news claims linked to official tables with gold code and trap labels.
2. A stage-wise error analysis showing whether retrieval, framing or computation limits LLM fact-checking of numbers.
3. **StatCheck-PoT**, an execution-verified, calibrated code agent with "misleading framing" checks and a local distilled model.
4. Open sandbox, typed statistics helper library and evaluation scripts.

## 9. Limitations and Ethics
- Official statistics themselves can be revised or contested; verdicts are relative to the cited source and version.
- The tool supports, not replaces, editors; "misleading" is partly a judgement and is labelled with reasons.
- Political claims: the benchmark samples claims across parties and topics with documented sampling rules to avoid bias; no claims about private individuals.
- Code is executed in a network-isolated sandbox.

## 10. Implementation

| Component | Choice |
|---|---|
| LLMs | vLLM-served Qwen2.5/Llama-3.x 7–14B; one API reasoning model for comparison/teacher |
| Sandbox | Docker + DuckDB/pandas, time and memory limits |
| Retrieval | sentence-transformers bi-encoder, cross-encoder, FAISS |
| Fine-tuning | PEFT QLoRA, outlines/JSON-schema constrained decoding |
| Compute | 1×24 GB GPU, ~60–80 GPU-hours + modest API budget |
| Code tags | Tag 1: benchmark tools, StatCheck-PoT, helper library; Tag 2: baselines and open frameworks |

## 11. Report Outline (≤ 8 pages, IEEE) and Video
Introduction → Related work → Benchmark construction → Methods → Results (accuracy, oracle analysis, traps, calibration, language/cutoff, user study) → Discussion → Limitations → Conclusion. **Video:** a viral claim ("prices up 40%!") checked live — wrong table picked by a plain LLM, then StatCheck-PoT finding the CPI series, computing two ways, revealing it was 40% over a cherry-picked window, and exporting a notebook.

## 12. Team Split (4 members)

| Member | Focus |
|---|---|
| A | Claim collection, table catalogue, annotation, perturbation set |
| B | Baselines (direct, RAG, PoT, ReAct), sandbox |
| C | StatCheck-PoT (frame extraction, retrieval, helpers, dual computation, framing checks, calibration) |
| D | Distillation, statistics, journalist study, report/video |

## 13. Four-Week Timeline

| Week | Deliverables |
|---|---|
| 1 | Table catalogue, claim collection, annotation guide; sandbox; direct/RAG baselines |
| 2 | Finish annotation + perturbations; PoT/ReAct baselines; E1–E2 |
| 3 | StatCheck-PoT and ablations; E3–E6 |
| 4 | Distillation, user study, statistics, report, slides, video |

## 14. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Too few linkable Malaysian claims | Supplement with parliamentary Hansard statements and QuanTemp; perturbation set adds controlled items |
| Annotation disagreement on "misleading" | Written trap taxonomy, double annotation, report κ, analyse true/false separately |
| API cost | Open models first; API only for teacher and one comparison |
| Unsafe code execution | Network-isolated, resource-limited container |

## 15. Conclusion
Numbers carry authority in news, and errors spread fast. SemakAngka tests whether letting LLMs compute — not just talk — makes numeric fact-checking more reliable, and offers newsrooms a transparent, reproducible tool that shows its working.

## References (verify and format in IEEE style)
[1] J. Thorne et al., "FEVER: a large-scale dataset for fact extraction and verification," *NAACL*, 2018.
[2] R. Aly et al., "FEVEROUS: Fact extraction and verification over unstructured and structured information," *NeurIPS Datasets & Benchmarks*, 2021.
[3] W. Chen et al., "TabFact: A large-scale dataset for table-based fact verification," *ICLR*, 2020.
[4] M. Schlichtkrull, Z. Guo, A. Vlachos, "AVeriTeC: A dataset for real-world claim verification with evidence from the web," *NeurIPS Datasets & Benchmarks*, 2023.
[5] V. Venktesh, A. Anand, A. Anand, V. Setty, "QuanTemp: A real-world open-domain benchmark for fact-checking numerical claims," *SIGIR*, 2024.
[6] W. Chen, X. Ma, X. Wang, W. W. Cohen, "Program of Thoughts prompting," *TMLR*, 2023.
[7] L. Gao et al., "PAL: Program-aided language models," *ICML*, 2023.
[8] X. Chen et al., "Teaching large language models to self-debug," *ICLR*, 2024.
[9] S. Yao et al., "ReAct: Synergizing reasoning and acting in language models," *ICLR*, 2023.
[10] N. Hassan et al., "ClaimBuster: The first-ever end-to-end fact-checking system," *VLDB*, 2017.
[11] T. Dettmers et al., "QLoRA: Efficient finetuning of quantized LLMs," *NeurIPS*, 2023.
