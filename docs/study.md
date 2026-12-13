# Why compare ApET with farthest-point sampling?

ApET starts with a puzzle. It uses ten visual tokens to reconstruct all the others, then gives the highest scores to the tokens it reconstructs poorly. The ten tokens that made reconstruction possible get very low scores themselves. How much does the model depend on keeping them?

![ApET uses a ten-token basis, error ranking, basis insertion and merging at two cuts. FPS64 selects tokens once at the input.](../figures/method.png)

## Separate the basis from the ranking

At each cut, ApET chooses ten basis tokens by farthest-point sampling (FPS). Each new pick is the token farthest from its nearest previous pick in feature space. ApET then ranks the tokens by reconstruction error and writes the basis features into the lowest-ranked slots among the retained tokens. Dropped tokens contribute to ordinary retained tokens through cosine-similarity routing and averaging.

On 100 TextVQA development questions, error ranking alone would have retained **zero of the 1,000 basis-token instances** at the input and **zero of 1,000** at the decoder cut. A basis vector can reconstruct itself closely. The separate insertion step therefore changes which features reach the language model. [Basis-rank measurements](../evidence/basis-error-rank-textvqa100.json)

We measured the effect at the decoder cut using the same 96 incoming states and keeping merging off. Both conditions kept the same 22 high-error states. Filling the other ten slots with the next ten error-ranked states gave a TextVQA score of **24.4**. Filling those slots with the FPS basis gave **40.1**. This comparison isolates the choice of those ten states on the development set. It motivated testing a simpler selector on new images.

## Compare two ways to spend the budget

FPS64 chooses 64 of the 576 input features, restores their image order, and sends them through all 32 language-model layers. Native ApET starts with 96 and reduces that to 32 after layer 16. Both spend 2,048 visual token-layers per image. The schedules still differ in when they discard information and how much selection work they perform.

On held-out TextVQA, FPS64 gained 6.30 consensus-score points over native ApET. On GQA, the estimated gain was 0.50 accuracy points, and its paired interval included zero. TextVQA prompts omitted OCR hints, so reading depended on the visual input. The size of the TextVQA gain under an OCR-assisted prompt remains open. [Held-out scores and intervals](../README.md#main-result)

## How to read the evidence files

The TextVQA and GQA summaries give scores on a 0–100 scale. Their confidence intervals come from 10,000 paired bootstrap draws that resample images. This matters especially on GQA, where 800 questions share 100 images. The [paired analysis](../scripts/paired_analysis.py) uses the released question-level scores and anonymous image groups to recalculate both the score differences and the intervals.

Grid64 and QR64 were evaluated later on the same cohorts. Grid64 samples spatially across the content area. QR64 greedily selects the token with the largest residual after reconstruction from the tokens already chosen. Their scores help interpret the comparison, with the reused cohorts limiting claims about a new selector.
