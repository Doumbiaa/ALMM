# ALMM — Cheikh at SemEval-2027 Task 6 (MMCultureQA), Kiswahili (Tanzania)

Code, executed notebooks, outputs and submissions of our system for **MMCultureQA** (culturally grounded visual question
answering in Swahili): **Task 2** (written question) and **Task 1** (spoken question).

**Author:** Cheikh Doumbia — African Institute for Mathematical Sciences (AIMS) South Africa.

## Results (dev-test leaderboard, 18 Dec 2026)

| Task | System | Dev F1 | Dev-test F1 | P | R | BLEU | ROUGE-L | Rank |
|---|---|---|---|---|---|---|---|---|
| Task 2 (Textual VQA) | Qwen3.5-27B QLoRA + v7 ensemble, MBR | 0.836 | **0.8186** | 0.8255 | 0.8147 | 38.40 | 0.6180 | 4 |
| Task 1 (Spoken VQA) | Whisper-FT + Qwen3.5-27B QLoRA + 27B 8-shot, MBR | 0.830 | **0.8117** | 0.8186 | 0.8077 | 37.36 | 0.6045 | 4 |

Official metric: BERTScore-F1 with `jhu-clsp/mmBERT-base` (layer 17, case-sensitive).

## Pipeline

1. **Retrieval** of the 8 most similar training items (0.8 × TF-IDF word 1–2 + char 3–5-grams, 0.2 × SigLIP 2 image cosine),
   given as `Swali:/Jibu:` examples in the prompt.
2. **Qwen3.5-27B, 4-bit NF4 + LoRA** (r=16, all LM projections + vision merger), trained once on the written questions of all
   8,386 training items with augmentation (random 8 of the 12 nearest examples, resolution jitter, colour jitter, no flips)
   and cleaned answers. The same adapter answers both tasks.
3. **Answer choice:** greedy (weight 2) + samples, Minimum Bayes Risk selection with the official scorer, then first-letter capitalization.
4. **Task 1:** Whisper-large-v3-turbo with a fine-tuned decoder (dev WER 22.8% → 1.7%); the transcript replaces the question.

## Repository layout

```
notebooks/
  Task1_Spoken_Qwen35-27B_LoRA_executed.ipynb    Colab A100 run that trained the 27B LoRA (Task 1 dev 0.8297)
  Task2_Textual_Qwen35-27B_LoRA_executed.ipynb   Colab A100 run reusing that LoRA for Task 2 (dev 0.8357)
code/
  mmcqa_vlm.py      QLoRA training + candidate generation script used by the notebooks
  pipeline.json     exact configuration of the saved LoRA
results/
  task1_spoken/     dev/dev-test candidates (LoRA and 8-shot), predictions, logs, ASR metrics, figures
  task2_text/       dev/dev-test candidates, predictions, logs, figures
submissions/        the two zip files submitted to the leaderboard (prediction.jsonl, 995 ids)
paper_figures/      analysis figure of the paper
large_files/        LoRA adapter (447 MB) — NOT pushed to GitHub (see below)
```

## Running

Open a notebook in Google Colab with an **A100** GPU and run all cells. The data, images and audio are downloaded from the
official Hugging Face dataset `QCRI/MMCQA-SemEval27`, and the scorer from the official repository
<https://github.com/mmcultureqa-semeval27/mmcultureqa>. The Task 1 notebook expects the outputs of the first Task 1 run
(Whisper transcripts and retrieval) on Google Drive; the Task 2 notebook reuses the LoRA saved by the Task 1 notebook.

## LoRA adapter

`large_files/adapter_qwen35_27b_lora/adapter_model.safetensors` is 447 MB, above GitHub's 100 MB file limit, so `large_files/`
is listed in `.gitignore`. To share it, upload it to the Hugging Face Hub (`huggingface-cli upload <user>/<repo> large_files/adapter_qwen35_27b_lora`)
or use Git LFS.

## Citation

If you use this work, please cite the MMCultureQA task overview paper and the OASIS dataset (Alam et al., 2025, arXiv:2510.06371).
