# Which visual tokens should a VLM keep?

An empirical study of [ApET](https://github.com/Maqkccx/ApET) with LLaVA-1.5-7B.

A model reading a jersey number may need only a few image patches to distinguish a “7” from a “1”. Can we discard most of the visual tokens and still keep the evidence needed to answer the question?

I investigated how three choices in ApET affect answers: how it ranks tokens by reconstruction error, which basis tokens it keeps, and how it merges discarded tokens into the retained set. I compared the released method with a simple alternative: use farthest-point sampling (FPS) to select 64 visually distinct feature vectors before the language model processes the image.

## Main result

| Evaluation cohort | Native ApET | FPS64 | Paired difference in points (95% CI) |
| --- | ---: | ---: | ---: |
| TextVQA, 1,000 questions | 34.14 | 40.44 | +6.30 [+4.09, +8.56] |
| GQA, 800 questions | 64.75 | 65.25 | +0.50 [−1.75, +2.88] |

FPS64 scored higher on TextVQA, where the model had to read the image without OCR hints in the prompt. On GQA, the estimated difference was small and the interval includes improvements in either direction. TextVQA uses consensus scoring and GQA uses answer accuracy.

The two methods have the same average visual-token budget across the language model. Native ApET starts with 96 tokens and reduces them to 32 midway through the model. FPS64 keeps 64 throughout. This comparison measures answer quality at that budget. Wall-clock speed requires a separate measurement.

![Held-out scores for five compression methods on TextVQA and GQA, with the full model as a reference](figures/heldout-results.png)

Grid64 and QR64 are follow-up comparisons on the same cohorts. The plotted scores and paired FPS64 intervals are available in the [TextVQA summary](evidence/textvqa.json) and [GQA summary](evidence/gqa.json).

## Explore the study

[Read the illustrated method and basis experiment](docs/study.md). To check the main comparison from the two aggregate evidence files, run this command from the repository root with Python 3:

```sh
python3 scripts/show_results.py
```

The script uses the Python standard library and runs offline.

## What I contributed

- Built experiments that vary token selection and merging separately, with checks on retained indices and model replay.
- Tested observations from development data on held-out questions and estimated uncertainty from paired results.
- Annotated answer regions in TextVQA images to examine which tokens cover the text and how individual answers change after compression.

ApET and its released implementation are the work of the original authors. This repository presents my independent evaluation and analysis. [Original ApET repository](https://github.com/Maqkccx/ApET)
