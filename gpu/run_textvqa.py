"""Generate answers on a fixed slice of the held-out TextVQA cohort."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import time

from native import (MODEL_ID, MODEL_REVISION, VISION_ID, VISION_REVISION,
                    generate_native_answer, load_native_model, select_files)

HERE = Path(__file__).resolve().parent
DATA = "maoxx241/textvqa_val"
REVISION = "ddf4bd3dab5428e3ecbb4c0fc88e1c5bcfaf59cd"
ANNOTATION_HASH = "4ceb5aadc1a41719d0a3e4dfdf06838bcfee1db569a9a65ee67d31c99893081d"


def digest(data):
    return hashlib.sha256(data).hexdigest()


@contextmanager
def fps64_input(model, selected):
    """Score raw CLIP patches in FP32. The native caller gathers projected values."""
    import torch
    from llava.model.utils import fps
    previous = model.encode_images

    def encode(pixels):
        sequence, _ = model.get_vision_tower()(pixels)
        patches = sequence[:, 1:]
        if patches.shape[:2] != (1, 576):
            raise ValueError("Expected one 24x24 patch grid")
        projected = model.get_model().mm_projector(patches)
        indices = fps(patches.float(), 64)[0].sort().values
        if indices.unique().numel() != 64:
            raise RuntimeError("Duplicate FPS selection")
        selected.extend(indices.tolist())
        mask = torch.zeros((1, 576), dtype=torch.bool, device=projected.device)
        mask[0, indices.to(mask.device)] = True
        return projected, mask

    model.encode_images = encode
    try:
        yield
    finally:
        model.encode_images = previous


def checkpoint(repo, revision):
    from huggingface_hub import HfApi, snapshot_download
    files = HfApi().model_info(repo, revision=revision).siblings
    return snapshot_download(repo, revision=revision, allow_patterns=[
        file.rfilename for file in select_files(files)
    ])


def run(limit, output, upstream):
    from contextlib import nullcontext
    import torch
    from huggingface_hub import hf_hub_download
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError("Enable the GPU accelerator before running inference.")
    sys.path.insert(0, str(upstream.resolve()))
    from llava.eval.m4c_evaluator import TextVQAAccuracyEvaluator

    def download(name):
        return Path(hf_hub_download(DATA, name, revision=REVISION, repo_type="dataset"))

    annotations = download("TextVQA_0.5.1_val.json").read_bytes()
    if digest(annotations) != ANNOTATION_HASH:
        raise ValueError("Annotation hash mismatch")
    questions = {str(q["question_id"]): q for q in json.loads(annotations)["data"]}
    cases = json.loads((HERE / "textvqa-reference.json").read_text())[:limit]
    evaluator = TextVQAAccuracyEvaluator()
    if output.exists():
        raise FileExistsError(f"Choose a new output filename: {output}")
    tokenizer, model, processor = load_native_model(
        checkpoint(MODEL_ID, MODEL_REVISION), checkpoint(VISION_ID, VISION_REVISION), {})
    hits = dict(full=0, apet=0, fps64=0)
    start = time.monotonic()
    with output.open("x") as stream:
        for i, case in enumerate(cases, 1):
            qid = case["question_id"]
            q = questions[qid]
            path = download("val_images/" + q["image_id"] + ".jpg")
            if q["image_id"] != case["image_id"] or digest(path.read_bytes()) != case["image_sha256"]:
                raise ValueError(f"Image mismatch: {qid}")
            with Image.open(path) as source:
                image = source.convert("RGB")
            prompt = q["question"] + "\nAnswer the question using a single word or phrase."
            print(f"{i}/{limit}  {q['question']}", flush=True)
            gold = evaluator._compute_answer_scores(list(q["answers"]))
            for method in hits:
                positions = []
                with fps64_input(model, positions) if method == "fps64" else nullcontext():
                    row = generate_native_answer(tokenizer, model, processor, image, prompt,
                                                 method, seed=case["seed"], require_nonempty=False)
                answer = row["response"]
                reference, reference_score = case["answers"][method]
                score = gold.get(evaluator.answer_processor(answer), 0.)
                if gold.get(evaluator.answer_processor(reference), 0.) != reference_score:
                    raise ValueError(f"Archived answer scoring mismatch: {qid} {method}")
                same = answer == reference
                hits[method] += same
                trace = row["trace"]
                recorded = dict(question_id=qid, method=method, answer=answer, score=score,
                                archived_answer=reference, archived_score=reference_score,
                                exact_answer_match=same, input_tokens=trace["input"]["after"],
                                decoder_cuts=trace.get("decoder", []), seconds=row["generation_seconds"])
                if method == "fps64":
                    recorded["positions_match"] = digest(",".join(map(str, positions)).encode()) == case["positions_sha256"]
                print(json.dumps(recorded), file=stream, flush=True)
                print(f"  {method}: {answer!r}  score={score:.2f}  exact_match={same}", flush=True)
                if recorded.get("positions_match") is False:
                    raise RuntimeError(f"FPS positions differ for {qid}; inspect {output}")
    print("Exact answer matches:", hits, "out of", limit, "per method")
    print(f"Evaluation wall time (after model load): {time.monotonic()-start:.1f}s")
    if limit >= 200 and min(hits.values()) / limit < 0.98:
        raise RuntimeError("Below 98% exact agreement for at least one method. Inspect the JSONL.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, choices=(5, 10, 200, 1000), default=5)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.limit, args.output, args.upstream)
