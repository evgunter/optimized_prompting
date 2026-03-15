# Benchmarking Fine-Tuning Methods on OOD / Unusual Distributions

## What we need

A benchmark where:
1. There is a small dataset of text exhibiting some unusual or out-of-distribution behavior/style/pattern
2. You fine-tune a model on that small dataset using your PEFT method (LoRA, DoRA, Prefix-Tuning, etc.)
3. You evaluate whether the model learned that behavior on held-out examples
4. Multiple PEFT methods have published results for comparison

This would let us answer: "does our fine-tuning method learn weird OOD behaviors better than existing PEFT methods from a small number of examples?"

**No existing benchmark fully matches this paradigm.** The PEFT literature optimizes for standard benchmarks (math, code, commonsense), and the style/personalization literature doesn't do systematic PEFT method comparisons. We will likely need to build a custom evaluation, but several existing benchmarks are useful as part of the picture.

## Closest matches

These three benchmarks each match most of our criteria, though none match all:

### PEFT-U: Parameter-Efficient Fine-Tuning for User Personalization
- **Paper:** [arXiv 2407.18078](https://arxiv.org/abs/2407.18078) | [GitHub](https://github.com/ChrisIsKing/Parameter-Efficient-Personalization)
- **Task format:** Per-user fine-tuning where different users disagree on the same input (e.g., "is this hateful?" varies by person). Train a separate PEFT module per user on their labeled history, evaluate on held-out examples.
- **Judging:** Task-specific metrics (accuracy, F1) on held-out user labels
- **PEFT methods compared:** Adapters, LoRA, Prefix-Tuning — head-to-head. Adapters win on 12/13 tasks (64.4% avg); LoRA second (59.5%).
- **Why it's close:** Per-user fine-tuning on small user-specific data, held-out evaluation, multiple PEFT methods compared directly. The "unusual behavior" is that different users disagree on identical inputs.
- **Why it's not ideal:** Classification only (not generation). The OOD-ness is subjective disagreement, not a genuinely unusual linguistic pattern.

### LaMP + OPPU (One PEFT Per User)
- **Paper:** [LaMP benchmark](https://lamp-benchmark.github.io/) ([arXiv 2304.11406](https://arxiv.org/abs/2304.11406)), [OPPU](https://arxiv.org/html/2402.04401v1) ([GitHub](https://github.com/tamsiuhin/oppu))
- **Task format:** 7 personalized tasks (3 classification, 4 generation) — write a review in *this user's style*, generate *this user's* email subject line, etc. OPPU trains a separate LoRA per user on their history.
- **Judging:** ROUGE, accuracy, and other task-specific metrics on held-out user items
- **PEFT methods compared:** RAG vs. PEFT (LoRA) vs. combined. Multiple follow-up papers (Per-Pcs, CARD, CHAMELEON) compare approaches.
- **Why it's close:** The generation tasks are genuinely "learn this person's pattern from small data." Closest to our paradigm for generation.
- **Why it's not ideal:** Comparisons are mostly RAG vs. PEFT, not LoRA vs. Adapter vs. Prefix-Tuning head-to-head. User histories vary in size. The "unusual" distribution is per-user style, not a globally weird pattern.

### T-Few / (IA)^3
- **Paper:** [arXiv 2205.05638](https://arxiv.org/abs/2205.05638) (NeurIPS 2022)
- **Task format:** Few-shot fine-tuning (32-64 examples per task) on held-out tasks from SuperGLUE (FewGLUE).
- **Judging:** Task-specific metrics (accuracy, F1)
- **PEFT methods compared:** 10 methods head-to-head — (IA)^3, LoRA, Adapters, Prefix-Tuning, Compacter, Prompt Tuning, BitFit, FISH Mask, Intrinsic SAID. The most comprehensive PEFT comparison in the few-shot setting.
- **Why it's close:** Few-shot fine-tuning, held-out evaluation, the widest head-to-head PEFT comparison available. Tasks are "held out" from pretraining mixture.
- **Why it's not ideal:** Tasks are standard SuperGLUE NLU — not OOD or unusual at all. Classification, not generation.

## Other benchmarks considered

### Standard PEFT benchmarks (generation tasks)

These are the most-reproduced benchmarks for comparing PEFT methods. They have excellent cross-method comparability but test standard capabilities, not OOD adaptation.

| Benchmark | Task format | Judging | Why unsuitable |
|---|---|---|---|
| **GSM8K** (+ MetaMathQA training) | "Solve this math word problem" — generate chain-of-thought reasoning | Exact match on final numeric answer | Not OOD — models are pretrained on math. Tests parameter efficiency, not adaptation to unusual distributions. |
| **HumanEval** (+ Magicoder training) | "Write a Python function that..." — generate code | pass@1 (functional correctness via test cases) | Not OOD — models are pretrained on code. Large spread across methods but measures standard capability. |
| **MT-Bench** (+ UltraChat/Alpaca training) | 80 multi-turn dialogue questions across 8 categories | GPT-4 judge, 1-10 scale | Not OOD — instruction following is a core pretrained capability. Methods cluster tightly (5.25-5.97). |
| **SAMSum** | "Summarize this dialogue" — 16K messenger conversations with human summaries | ROUGE-1/2/L | Not OOD — summarization is well-represented in pretraining. Original LoRA paper benchmark (GPT-3 175B). |
| **E2E NLG** | Meaning representation → natural language (restaurant domain) | BLEU, NIST, METEOR, ROUGE-L, CIDEr | Not OOD — constrained NLG is standard. Original LoRA paper benchmark (GPT-2 Medium). |
| **WikiSQL** | "Convert this question to SQL" | Logical form validation accuracy | Not OOD. Original LoRA paper benchmark (GPT-3 175B). |
| **Commonsense 8-task suite** (BoolQ, PIQA, SIQA, HellaSwag, WinoGrande, ARC-e, ARC-c, OBQA) | Multiple-choice commonsense reasoning | Accuracy | Not OOD. Not generation. The most-reproduced PEFT comparison but measures standard reasoning. |

### Constraint-following benchmarks

These test whether models can follow unusual/specific constraints — closer to "OOD behavior" but designed as zero-shot generalization tests, not fine-tuning evaluations.

| Benchmark | Task format | Judging | Why unsuitable |
|---|---|---|---|
| **IFEval** ([arXiv 2311.07911](https://arxiv.org/abs/2311.07911)) | "Do task A under constraints B" — 25 verifiable constraint types (word count, keyword inclusion, format, etc.) across ~541 prompts | Programmatic Python verification functions; strict and loose accuracy | Designed as zero-shot eval. Models have started to overfit on its constraint set. No few-shot fine-tuning paradigm. |
| **IFBench** ([arXiv 2507.02833](https://arxiv.org/abs/2507.02833), [GitHub](https://github.com/allenai/IFBench)) | Same as IFEval but 58 novel OOD constraint types (e.g., "each word starts with next alphabet letter"). ~300 prompts, 5-15 per constraint type. | Programmatic Python verification; same metrics as IFEval | Tests zero-shot generalization to novel constraints. Train/test split is by *constraint type* — you train on 54 types, test on 58 different types. Not "learn this specific constraint from examples." |
| **COLLIE** ([arXiv 2307.08689](https://arxiv.org/abs/2307.08689), [GitHub](https://github.com/princeton-nlp/Collie)) | "Generate text satisfying formal constraints" — compositional constraints at word/sentence/paragraph/passage levels (2,080 instances, 13 structures) | Programmatic constraint parser returns True/False | Zero-shot only — no fine-tuning results published. GPT-4 at 50.9% success. Interesting constraint structures but no adaptation paradigm. |
| **FollowBench** ([arXiv 2310.20410](https://arxiv.org/abs/2310.20410), [GitHub](https://github.com/YJiangcm/FollowBench)) | "Do task A" with 1-5 layered constraints (content, situation, style, format, example), progressively harder | GPT-4 judge + some rule-based; SSR/HSR metrics | Has some fine-tuning results (RL + self-play) but not PEFT method comparisons. LLM judge adds cost and variance. |
| **RECAST** ([arXiv 2505.19030](https://arxiv.org/abs/2505.19030)) | "Do task A" with up to 10+ simultaneous constraints (length, keywords, style, emotion, role-play, formality) | Hybrid: 9 rule-based constraint types + 10 GPT-4o-judged types | Compares SFT vs. RL, not PEFT methods. Has fine-tuning results but on a single method axis. |
| **ComplexBench** ([arXiv 2407.03978](https://arxiv.org/abs/2407.03978)) | Complex instructions with constraint *compositions* (AND, OR, IF-THEN, sequential) | LLM-based evaluators + rules | Evaluation-focused — no fine-tuning results. |
| **InFoBench** ([ACL 2024 Findings](https://aclanthology.org/2024.findings-acl.772/)) | 500 instructions decomposed into 2,250 sub-requirements (content, linguistic, style, format, number) | Decomposed Requirements Following Ratio via GPT-4 | Evaluation-focused — no fine-tuning results. |
| **EIFBENCH** ([arXiv 2506.08375](https://arxiv.org/abs/2506.08375)) | Extremely complex multi-task instructions in plain text, dialogue, and multi-party dialogue | Task-specific evaluation | Has fine-tuning comparison (SegPO vs. GRPO) but a single method axis, not PEFT comparison. |
| **RuLES** ([arXiv 2311.04235](https://arxiv.org/abs/2311.04235)) | 14 role-play scenarios with rules the model must obey under adversarial pressure | Programmatic evaluation per scenario | Tests adversarial robustness of rule-following, not learnability from examples. |
| **RuleArena** ([arXiv 2412.08972](https://arxiv.org/abs/2412.08972)) | Apply correct rules from airline/NBA/tax regulations to specific problems (95 rules, 816 test problems) | Exact match against correct outcomes | Tests rule-guided reasoning, not fine-tuning. Evaluation-only. |

### Style transfer benchmarks

These involve genuinely OOD target distributions but are framed as transduction ("rewrite A in style B") rather than fine-tuning evaluation, and lack PEFT method comparisons.

| Benchmark | Task format | Judging | Why unsuitable |
|---|---|---|---|
| **TSTBench** ([GitHub](https://github.com/FayeXXX/A-Benchmark-of-Text-Style-Transfer)) | "Given sentence in style X, transfer to style Y" — 7 datasets (sentiment, formality, Shakespeare, tense) | RoBERTa classifier for style accuracy + BLEU/BERTScore vs. source & reference + CoLA grammar + perplexity | Compares 13 style transfer *algorithms* (including LLaMA-LoRA), but the algorithms are heterogeneous (not PEFT-vs-PEFT). Target styles (formal, positive) are conventional, not truly OOD. |
| **StylePTB** ([arXiv 2104.05196](https://arxiv.org/abs/2104.05196), [GitHub](https://github.com/lvyiwei1/StylePTB)) | "Given sentence A, apply transformation B" — 21 fine-grained atomic transfers (synonym swap, tense change, voice, emphasis) + compositions | BLEU/METEOR/ROUGE/CIDEr vs. reference + human eval (1-5 Likert) | Fine-grained and compositional but transformations are mechanical (tense change, synonym swap), not genuinely unusual distributions. No PEFT comparisons. |
| **CDS (Corpus of Diverse Styles)** ([GitHub](https://github.com/martiansideofthemoon/style-transfer-paraphrase)) | "Given sentence in style X, paraphrase in style Y" — 11 styles (Shakespeare, Bible, tweets, poetry, lyrics, etc.) | RoBERTa classifier for style + embedding similarity for content + CoLA for fluency + Joint = product | The 11 styles are genuinely diverse and OOD-ish. But framed as style *transfer*, not style *learning* from a small corpus. No PEFT comparisons. |
| **Shakespeare parallel corpus** (Xu et al. 2012, Jhamtani et al. 2017) | "Given modern English, produce Shakespearean equivalent" (or vice versa) — 18K parallel pairs | BLEU + PINC (n-gram dissimilarity from source) + human eval | Genuine distributional shift (Early Modern English). But parallel translation task, not fine-tuning evaluation. No PEFT comparisons. |

### Few-shot / classification benchmarks

| Benchmark | Task format | Judging | Why unsuitable |
|---|---|---|---|
| **RAFT** ([HuggingFace: ought/raft](https://huggingface.co/datasets/ought/raft)) | 11 real-world text classification tasks with only 50 labeled examples each | Macro-F1 on hidden test set | Few-shot, but classification only. Smallest published causal LM result is GPT-2 XL (1.6B) at 45.8% — sub-1B models would barely beat random. No PEFT method comparisons. |
| **PEFT-Bench** ([arXiv 2511.21285](https://arxiv.org/abs/2511.21285)) | 27 NLP datasets, 7 PEFT methods compared | Task-specific (accuracy, ROUGE, etc.) + PSCP cost-aware metric | Comprehensive PEFT comparison but all standard NLU/NLG tasks, nothing OOD. |

### Other domain-specific benchmarks

| Benchmark | Task format | Judging | Why unsuitable |
|---|---|---|---|
| **FinLoRA** ([arXiv 2505.19819](https://arxiv.org/abs/2505.19819)) | 19 financial NLP tasks, 5 LoRA methods × 5 base LLMs | Accuracy, F1, BERTScore + computational cost | Domain-specific but not OOD — finance is well-represented in pretraining. Compares LoRA *variants*, not LoRA vs. other PEFT families. |
| **FineTuneBench** ([arXiv 2411.05059](https://arxiv.org/abs/2411.05059)) | Fine-tune to teach models *new facts* (fictional people, recent news). 625 train / 1075 test. | Factual recall accuracy | Tests knowledge infusion, not behavioral/stylistic adaptation. Only commercial APIs (GPT-4o, Gemini), not open PEFT methods. |
| **PLoRA** ([arXiv 2403.06208](https://arxiv.org/abs/2403.06208)) | Per-user LoRA for text understanding. 4 benchmark datasets, few/zero-shot. | Classification metrics | Classification only. Compares to PEFT baselines but tasks are standard (sentiment, hate speech). |

## Recommendation

Build a custom benchmark. The infrastructure is straightforward:
- Pick 3-4 genuinely OOD target distributions (the creative part)
- Curate or generate ~200 train + 50 test examples each
- Run LoRA, DoRA, Prefix-Tuning, (IA)^3, full fine-tuning, and our method on LLaMA-2-7B
- Evaluate with held-out perplexity + programmatic constraint checks or LLM-as-judge
- HuggingFace PEFT makes running all baseline methods essentially a config change

Supplement with PEFT-U (for direct PEFT method comparison), LaMP+OPPU (for personalized generation), and optionally GSM8K/HumanEval/MT-Bench (for standard PEFT comparability with the literature).
