# Improving Logical Reasoning via Pretraining

Continued pretraining experiments for masked language models (MLM), with optional **logic-focused lexicons**: higher masking rate on lexicon tokens (*selective masking*) and/or **weighted loss** on those tokens during DAPT-style fine-tuning.

## Contents

| Item | Description |
|------|-------------|
| `dapt_train.py` | Train with Hugging Face `Trainer`; plain MLM, `--weighting`, or `--selective_masking` + `lexicon.json`. |
| `eval_mlm_loss.py` | Report average masked CE loss and pseudo-perplexity on a text file. |
| `eval_mlm_accuracy.py` | MLM top-k accuracy; optional `--lexicon_path` for lexicon-related analysis. |
| `Electra_style_Pretraining.ipynb` | ELECTRA-style pretraining exploration and figures. |
| `LLama_selective_masking.ipynb` | Selective masking experiments (e.g., Llama-oriented setup). |
| `*.png` | Diagrams / result plots used in the notebooks. |

## Requirements

- Python 3.8+
- PyTorch, Hugging Face `transformers`, `datasets`, `tqdm`

Example:

```bash
pip install torch transformers datasets tqdm accelerate
```

(CUDA optional but recommended for training.)

## Lexicon format

Provide a JSON list of strings (logic-related terms/phrases). Default path in training is `lexicon.json` if present:

```json
["therefore", "implies", "if", "only if"]
```

## Training (`dapt_train.py`)

Minimal example (plain MLM, no lexicon tricks):

```bash
python dapt_train.py --train_path data/train.txt --out_dir runs/baseline --model roberta-base --max_steps 10000
```

**Selective masking** (boost mask probability for tokens in the lexicon while keeping overall mask rate ~ `--target_mask_rate`):

```bash
python dapt_train.py --train_path data/train.txt --out_dir runs/selective --model roberta-base \
  --selective_masking --lexicon_path lexicon.json --mask_boost 3.0 --target_mask_rate 0.15
```

**Loss weighting** (upweight CE on tokens whose label ID is in the lexicon):

```bash
python dapt_train.py --train_path data/train.txt --out_dir runs/weighted --model roberta-base \
  --weighting --lexicon_path lexicon.json --weight_factor 2.0
```

Useful flags: `--seq_len`, `--batch_size`, `--lr`, `--fp16` / `--bf16`, `--grad_checkpoint`, `--save_steps`, `--logging_steps`.

Training data should be a **text file** (one document or line per record as loaded by `datasets` `load_dataset("text", data_files=...)`).

## Evaluation

**Loss / perplexity:**

```bash
python eval_mlm_loss.py --model path/to/checkpoint --data data/dev.txt --n 5000
```

**Top-k MLM accuracy:**

```bash
python eval_mlm_accuracy.py --model path/to/checkpoint --data data/dev.txt --n 5000 --topk 5
```

Optional: `--lexicon_path path/to/lexicon.json`.

## Citation / team

If you use this code in research, cite the associated paper or project once it is public, and list contributors as appropriate.

## License

If no `LICENSE` file is present in this repository, add one before redistributing.
