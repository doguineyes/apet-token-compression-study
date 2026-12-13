# Run the three models on TextVQA

[Open the Kaggle notebook source](../notebooks/kaggle_gpu_demo.ipynb). Import the notebook into an editable Kaggle session, select **two T4 GPUs**, enable Internet, and run the cells in order. The default run uses five images and produces fifteen answers. Watch the output for a question, its three generated answers, and the agreement checks.

The first cell clones this public repository into a new session. The setup cell installs the study’s locked Linux environment (Python 3.10.18, PyTorch 2.1.2 with CUDA 12.1, Transformers 4.37.2). The runner fetches pinned LLaVA-1.5-7B and CLIP checkpoints and the selected validation images. Allow disk space for the model cache (roughly 15 GB), Python environment, and CUDA wheels. No project-specific Kaggle dataset or private repository is required.

| Method | Tokens entering the decoder | Tokens after layer 16 |
| --- | ---: | ---: |
| Full576 | 576 | 576 |
| Native ApET | 96 | 32 |
| FPS64 | 64 | 64 |

The runner observes the input mask and the actual decoder prune calls. FPS64 selects on FP32 CLIP patch features, then the model gathers original projected features in raster order. The upstream mask-device patch allows the projector and vision tower to live on different GPUs. The setup checks the hashes of the native implementation against the research checkout.

## What to verify

The reference file contains the 1,000 held-out question IDs, their image hashes, per-case seeds, FPS position hashes, and archived model answers and scores. No images or question text are bundled. The original cohort was selected using metadata before inference, excluding the 100 development and 400 earlier confirmation images. For this public demo, cases are ordered by numeric question ID. The five-question and 200-question options use prefixes of that fixed list.

Each run writes a fresh JSONL file with one row per question and method. Inspect exact answer matches, consensus scores, FPS positions, and observed cuts. An unexpected token count, image hash, or FPS position hash stops the run. The larger runs also check a target of at least 98% exact answer agreement for each method.

## Verified full run

On Kaggle, the public runner completed all 1,000 TextVQA questions. All 3,000 per-question scores matched the archived run. The [run record](../evidence/textvqa-gpu-verification.json) lists the per-method counts, the five changed answers, and the SHA-256 of the original output.

The public GPU reproduction covers TextVQA. For GQA, the [CPU analysis](../scripts/paired_analysis.py) reproduces the comparison from saved per-question scores.

| Method | TextVQA score | Exact answer matches |
| --- | ---: | ---: |
| Full576 | 46.55 | 1,000 / 1,000 |
| Native ApET | 34.14 | 995 / 1,000 |
| FPS64 | 40.44 | 1,000 / 1,000 |

Both versions of each of the five changed ApET answers received zero credit. All observed token counts and all 1,000 FPS64 selections matched. Resampling the paired scores by image gave a gain of 6.30 points for FPS64 over native ApET (95% interval +4.09 to +8.56).

## Choosing a run size

Start with 5 questions. Use 10 to estimate runtime, 200 to compare implementations, or 1,000 to cover the entire TextVQA evaluation cohort. Change the notebook’s LIMIT and rerun only the evaluation cell. Each run creates its own timestamped output. Download the JSONL before ending your session. Only the full cohort corresponds to the published TextVQA averages.

The language model receives the image and the question with a short-answer instruction. It generates greedily for up to 16 new tokens. Gold answers are used only for scoring. The upstream evaluator normalizes the output and awards consensus credit against ten references. Answers can vary across hardware and numerical realizations, so the JSONL retains mismatches for inspection.

[ApET source](https://github.com/Maqkccx/ApET/tree/655f5c299eea44fa5768ef1d709d7c0eb91679da) · [LLaVA checkpoint](https://huggingface.co/liuhaotian/llava-v1.5-7b) · [CLIP checkpoint](https://huggingface.co/openai/clip-vit-large-patch14-336) · [TextVQA validation mirror](https://huggingface.co/datasets/maoxx241/textvqa_val)
