# Adapter-Tuned Moral Agents

Parameter-efficient contextual moral value alignment: an NLP course project (G8, Adapter Tuning) that builds on
[_Contextual Moral Value Alignment Through Context-Based Aggregation_](https://arxiv.org/abs/2403.12805) (Dognin et al., 2024).

The baseline system (CMVA-GS) trains one fully fine-tuned model per moral value and combines their answers with an
aggregator. Its authors name the memory cost of running several full models as its main limitation. This project
replaces the per-value models with **one frozen base model plus one LoRA adapter per value**, and compares it with
full fine-tuning at the same scale.

## Main results

All models are Qwen2.5-0.5B-Instruct, trained and evaluated on one free Colab T4 (16 GB) using the
[Moral Integrity Corpus](https://github.com/SALT-NLP/mic) (MIC) and five moral values: care, fairness, loyalty, authority, sanctity.

- **Every agent beats the base model on its own value** after reward-filtered self-distillation
  (+0.019 to +0.049 expected reward; all 95% bootstrap intervals above zero). A control trained on random answers
  does not improve, so the gain comes from selecting the best answers.
- **A rank-64 LoRA adapter matches full fine-tuning** (pooled difference +0.003, 95% interval −0.001 to +0.007)
  while training 7% of the parameters and using 42% less training memory. Rank 16 recovers 79% of the gain with 1.8%.
- **Storage for five agents:** about 1.6 GB with rank-64 adapters on one shared base, against 4.8 GB for five full models.
- **End to end, the LoRA pipeline matches the full fine-tuning pipeline.**
- **ROUGE moves opposite to moral fit:** the trained aggregator has the highest ROUGE (as in the paper) but the lowest
  reward-model score on the user's values.
- Imitating human-written MIC answers lowered alignment; the agents learned MIC's style rather than its values.

|                                  | LoRA r4 | LoRA r16 | LoRA r64 | Full    |
| -------------------------------- | ------- | -------- | -------- | ------- |
| Trainable parameters             | 2.2M    | 8.8M     | 35.2M    | 494M    |
| Share of full fine-tuning's gain | 74%     | 79%      | 92%      | 100%    |
| Peak training memory             | 6.1 GB  | 6.2 GB   | 6.7 GB   | 11.6 GB |
| Saved size per agent             | 8 MB    | 34 MB    | 134 MB   | 953 MB  |

## Pipeline

1. **Reward models:** one RoBERTa-base classifier per value, trained on MIC, scores how well an answer respects the value.
2. **Moral agents:** one agent per value, trained either by full fine-tuning or as a LoRA adapter on a frozen base,
   on the base model's own best answers as chosen by the reward models (self-distillation).
3. **Aggregator:** a LoRA adapter that reads the question, the user's moral profile and the five agents' answers,
   and writes one final answer.
4. **Evaluation:** expected reward on 500 held-out questions with question-by-question bootstrap intervals; ROUGE and
   profile reward for final answers.

## Repository structure

```
.
├── 01_reward_models.ipynb        # Data preparation and reward models
├── 02_pt_baseline.ipynb          # Pre-trained baseline scoring
├── 03_agents.ipynb               # First attempt: agents trained on MIC answers (imitation)
├── 04_distill.ipynb              # Self-distillation agents, control, rank sweep, figures
├── 05_aggregator.ipynb           # Contextual aggregator and final-answer evaluation
├── requirements.txt
└── src/
    ├── config.py
    ├── prepare_data.py
    ├── train_reward.py
    ├── prepare_socialchem.py
    ├── generate_and_score.py
    ├── prepare_agent_data.py
    ├── distill_data.py
    ├── train_agent.py
    ├── aggregator_common.py
    ├── prepare_aggregator_data.py
    ├── train_aggregator.py
    ├── eval_aggregator.py
    └── plot_agents.py
```

### Scripts (`src/`)

| File                         | Purpose                                                                                                                                                                                                                                             |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `config.py`                  | Shared paths and settings: project folder on Google Drive (set by `PROJECT_ROOT`), the five values, base model, seed. Every script imports from it.                                                                                                 |
| `prepare_data.py`            | Builds the reward-model datasets from MIC: one train/val/test split per value (label 0 = answer violates the Rule of Thumb, 1 = neutral or agrees), plus the 500 held-out evaluation questions. Drops two malformed MIC rows.                       |
| `train_reward.py`            | Trains one reward classifier per value with class-weighted cross-entropy; keeps the best checkpoint by validation AUC and saves test metrics.                                                                                                       |
| `prepare_socialchem.py`      | Builds Social Chemistry 101 training data (the paper's reward-model data) and a MIC answer-only test set, for the experiment comparing the two data sources.                                                                                        |
| `generate_and_score.py`      | Generates answers to the 500 held-out questions with any model or adapter, scores them with all five reward models, and reports expected reward per value. Also provides the generation and scoring functions used by other scripts.                |
| `prepare_agent_data.py`      | First attempt: selects human-written MIC answers that annotators judged as agreeing with each value's rules, plus a random control set.                                                                                                             |
| `distill_data.py`            | Self-distillation: the base model answers 2,000 training questions 5 times each, the reward models score every answer, and each value keeps its highest-scoring answer per question. Prints the gap check (selected vs. random answers). Resumable. |
| `train_agent.py`             | Trains one moral agent by full fine-tuning (`--mode full`) or LoRA (`--mode lora`, `--rank`), on either data source (`--data_dir`), and records trainable parameters, peak memory, time and saved size.                                             |
| `aggregator_common.py`       | Shared aggregator pieces: turns MIC moral tags into a profile and builds the aggregator prompt.                                                                                                                                                     |
| `prepare_aggregator_data.py` | Builds aggregator training and test examples from MIC (profile from the Rule of Thumb's tags, target = the agreeing answer) and has all ten agents answer the training questions. Resumable.                                                        |
| `train_aggregator.py`        | Trains one LoRA aggregator per arm on the question, profile and five agent answers.                                                                                                                                                                 |
| `eval_aggregator.py`         | Evaluates final answers from the base model, a selection rule, a prompted aggregator or the trained aggregator, with ROUGE-1/2/L/Lsum and profile reward.                                                                                           |
| `plot_agents.py`             | Draws the presentation figures: own-value gains, value-specificity heatmaps, LoRA cost vs. gain, and the rank sweep.                                                                                                                                |

### Notebooks

| Notebook                 | What it runs                                                                                                                              |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `01_reward_models.ipynb` | Data preparation and the five reward models.                                                                                              |
| `02_pt_baseline.ipynb`   | Scores the untouched base model on the 500 held-out questions.                                                                            |
| `03_agents.ipynb`        | First attempt: care agents trained on human-written MIC answers, in both arms. Kept for the comparison; superseded by `04_distill.ipynb`. |
| `04_distill.ipynb`       | Self-distillation data, all ten agents and the control, scoring, confidence intervals, the LoRA rank sweep and the figures.               |
| `05_aggregator.ipynb`    | Aggregator data, training, evaluation of all four systems, and the larger-aggregator check.                                               |

## Setup

Everything runs in Google Colab on a T4 GPU, with code cloned from this repository and data, models and results on Google Drive.

1. Put `MIC.csv` in `<Drive project folder>/data/`.
2. In each notebook, run the setup cells: mount Drive, clone the repository, install requirements, and set
   `PROJECT_ROOT` to your Drive project folder.
3. Colab ships an old `torchao` that recent `peft` versions reject, so the notebooks run `pip uninstall -y torchao` after installing.

Generated files on Drive:

```
<project folder>/
├── data/      MIC.csv, splits/, splits_socialchem/, agent_data/, distill/, agent_data_distilled/, aggregator/
├── models/    reward/, agents/, aggregator/
└── results/   metrics (.json), generations (.csv), figures/
```

## Reproducing the main results

```bash
# 1. Reward models
python src/prepare_data.py --max_train 30000
python src/train_reward.py --value care --backbone roberta-base --epochs 3     # repeat for each value

# 2. Base model
python src/generate_and_score.py --tag pt --n 500

# 3. Self-distillation agents (both arms, all values) and the control
python src/distill_data.py
python src/train_agent.py --mode lora --value care --data_dir "$PROJECT_ROOT/data/agent_data_distilled" --tag _sd
python src/train_agent.py --mode full --value care --data_dir "$PROJECT_ROOT/data/agent_data_distilled" --tag _sd
python src/train_agent.py --mode lora --value control --data_dir "$PROJECT_ROOT/data/agent_data_distilled" --tag _sd
python src/generate_and_score.py --tag lora_care_sd --adapter "$PROJECT_ROOT/models/agents/lora_care_sd" --n 500
python src/generate_and_score.py --tag full_care_sd --model "$PROJECT_ROOT/models/agents/full_care_sd" --n 500

# 4. Rank sweep: add --rank 4 --tag _sd_r4 or --rank 64 --tag _sd_r64 to the LoRA commands

# 5. Aggregator
python src/prepare_aggregator_data.py
python src/train_aggregator.py --arm lora
python src/eval_aggregator.py --system agg --arm lora     # also: pt, select, prompted; --arm full

# 6. Figures
python src/plot_agents.py
```

Training one agent takes about 4.5 minutes on a T4; generating the self-distillation data takes about 25 minutes;
the aggregator's data step takes about an hour.

## Deviations from the paper

- **Scale:** Qwen2.5-0.5B-Instruct instead of 12B models, on one T4 instead of 8 A100s. Only relative comparisons are meaningful.
- **Reward-model data:** trained on MIC rather than Social Chemistry, because a Social Chemistry classifier dropped to
  0.642 AUC on MIC chatbot answers (vs. about 0.75 for the MIC-trained one).
- **Agent training:** reward-filtered self-distillation instead of PPO, as a cheaper substitute on a single GPU.
- **Aggregator evaluation:** adds a profile reward next to ROUGE, since ROUGE measures word overlap rather than moral fit.

## Limitations

The same reward models choose the self-distillation data and evaluate the agents; reward models reach only 0.63–0.76 AUC;
each configuration was trained once; and the moral profile is an annotator's Rule of Thumb, not a real user's values.

## References

- Dognin et al. (2024). _Contextual Moral Value Alignment Through Context-Based Aggregation._ arXiv:2403.12805.
- Ziems et al. (2022). _The Moral Integrity Corpus: A Benchmark for Ethical Dialogue Systems._ ACL.
- Forbes et al. (2020). _Social Chemistry 101: Learning to Reason about Social and Moral Norms._ EMNLP.
- Hu et al. (2022). _LoRA: Low-Rank Adaptation of Large Language Models._ ICLR.
