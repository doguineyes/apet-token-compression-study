"""Original study loader, generation settings and observed token-count checks."""
from contextlib import contextmanager
import json
from pathlib import Path
import time

GIB = 1024 ** 3
MODEL_ID = "liuhaotian/llava-v1.5-7b"
MODEL_REVISION = "4481d270cc22fd5c4d1bb5df129622006ccd9234"
VISION_ID = "openai/clip-vit-large-patch14-336"
VISION_REVISION = "ce19dc912ca5cd21c8a653c79e251e808ccabcd1"
CONFIGURATIONS = {
    "full": {"input_tokens": 576, "layers": [], "decoder_tokens": []},
    "apet": {"input_tokens": 96, "layers": [16], "decoder_tokens": [32]},
    "fps64": {"input_tokens": 64, "layers": [], "decoder_tokens": []},
}

def validate_native_config(config):
    if (config.get("architectures") != ["LlavaLlamaForCausalLM"]
            or "text_config" in config or "mm_vision_tower" not in config):
        raise ValueError("Use original-format LLaVA-1.5 weights, such as "
                         "liuhaotian/llava-v1.5-7b; llava-hf weights are a different format")


def select_files(siblings):
    """Choose one PyTorch weight format, excluding TF/Flax and extra projectors."""
    names = {file.rfilename for file in siblings if "/" not in file.rfilename}
    safe = {name for name in names if name.endswith(".safetensors")}
    weights = safe or {name for name in names
                       if name.startswith("pytorch_model") and name.endswith(".bin")}
    if not weights:
        raise ValueError("No supported PyTorch checkpoint weights found")
    metadata = {name for name in names if name.endswith(".json") or name == "tokenizer.model"}
    return [file for file in siblings if file.rfilename in weights | metadata]


def configure(model, name, basis_tokens=10):
    config = CONFIGURATIONS[name]
    model.visual_token_num = config["input_tokens"]
    model.model.basis_token_num = basis_tokens
    model.model.layer_list = list(config["layers"])
    model.model.image_token_list = [config["input_tokens"], *config["decoder_tokens"]]
    model.model.visual_id = 0
    return {**config, "basis_tokens": basis_tokens}


@contextmanager
def observe_compression(model, trace):
    """Observe original function outputs; no compression math is replaced."""
    encode = model.encode_images
    prune = model.model.layer_prune

    def observed_encode(*args, **kwargs):
        features, mask = encode(*args, **kwargs)
        trace["input"] = {"before": mask.shape[1], "after": int(mask[0].sum().item())}
        return features, mask

    def observed_prune(*args, **kwargs):
        features = kwargs["features"]
        before = features.shape[1]
        output = prune(*args, **kwargs)
        stage = kwargs["cur_num"]
        visual = min(model.model.image_token_list[stage], model.model.image_tokens[0])
        trace.setdefault("decoder", []).append({
            "layer": kwargs["rank_layer"], "sequence_before": before,
            "sequence_after": output[2].shape[1], "visual_before": visual,
            "visual_after": visual - (before - output[2].shape[1]),
        })
        return output

    model.encode_images = observed_encode
    model.model.layer_prune = observed_prune
    try:
        yield
    finally:
        model.encode_images = encode
        model.model.layer_prune = prune


def validate_trace(name, trace):
    config = CONFIGURATIONS[name]
    if trace.get("input") != {"before": 576, "after": config["input_tokens"]}:
        raise RuntimeError(f"Unexpected input compression for {name}: {trace}")
    decoder = trace.get("decoder", [])
    expected = list(zip(config["layers"], config["decoder_tokens"]))
    if [(row["layer"], row["visual_after"]) for row in decoder] != expected:
        raise RuntimeError(f"Requested decoder compression did not occur for {name}: {trace}")
    if any(row["sequence_before"] - row["sequence_after"] !=
           row["visual_before"] - row["visual_after"] for row in decoder):
        raise RuntimeError("Decoder sequence reduction does not match visual-token reduction")


def load_native_model(model_path, vision_path, report):
    import torch
    from llava.model.builder import load_pretrained_model
    from llava.model.language_model.llava_llama_x import LlavaConfig

    if not torch.cuda.is_available():
        raise RuntimeError("Pretrained smoke requires a GPU; enable T4 x2")
    validate_native_config(json.loads((Path(model_path) / "config.json").read_text()))
    config = LlavaConfig.from_pretrained(model_path)
    # Only the local vision checkpoint path changes; native model and math remain intact.
    config.mm_vision_tower = str(vision_path)
    max_memory = {index: int(torch.cuda.mem_get_info(index)[0] - 2 * GIB)
                  for index in range(torch.cuda.device_count())}
    if any(value <= 0 for value in max_memory.values()):
        raise RuntimeError("Insufficient free GPU memory; stop other model processes")
    max_memory["cpu"] = 0
    started = time.perf_counter()
    tokenizer, model, processor, context_length = load_pretrained_model(
        model_path, None, "llava-v1.5-7b", llm_pruning=True,
        device_map="auto", use_flash_attn=False, config=config,
        max_memory=max_memory, visual_token_num=576, selected_indices=[],
        attn_implementation="sdpa",
    )
    model.eval()
    if type(model).__name__ != "LlavaLlamaForCausalLM_X":
        raise RuntimeError("Original decoder-compression model was not loaded")
    cpu_parameters = [name for name, value in model.named_parameters() if value.device.type != "cuda"]
    if cpu_parameters:
        raise RuntimeError(f"Model has CPU/disk parameters: {cpu_parameters[:5]}")
    report["model"] = {
        "class": type(model).__name__, "module": type(model).__module__,
        "context_length": context_length, "attention": "sdpa", "precision": "float16",
        "device_map": {name: str(device) for name, device in model.hf_device_map.items()},
        "component_devices": {
            "embedding": str(model.get_input_embeddings().weight.device),
            "vision": str(model.get_vision_tower().device),
            "projector": str(next(model.get_model().mm_projector.parameters()).device),
            "lm_head": str(model.lm_head.weight.device),
        },
        "load_seconds": round(time.perf_counter() - started, 3),
    }
    return tokenizer, model, processor


def generate_native_answer(tokenizer, model, processor, image, question, name,
                           seed=590, max_new_tokens=16, min_new_tokens=0, require_nonempty=True,
                           record=None):
    """One native generation; configuration and traces are scoped to this call."""
    import torch
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
    from llava.conversation import conv_templates
    from llava.mm_utils import process_images, tokenizer_image_token

    settings = configure(model, name)
    conversation = conv_templates["vicuna_v1"].copy()
    conversation.append_message(conversation.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + question)
    conversation.append_message(conversation.roles[1], None)
    prompt = conversation.get_prompt()
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0)
    if int((input_ids == IMAGE_TOKEN_INDEX).sum().item()) != 1:
        raise ValueError("Expected one image placeholder in the native prompt")
    expanded_length = input_ids.shape[1] - 1 + settings["input_tokens"]
    limit = min(getattr(model.config, "tokenizer_model_max_length", None) or 2048,
                model.config.max_position_embeddings)
    if expanded_length + max_new_tokens > limit:
        raise ValueError(f"Prompt/output budget exceeds context limit {limit}; "
                         "refusing silent truncation of a scored question")
    device = model.get_input_embeddings().weight.device
    input_ids = input_ids.to(device)
    images, _ = process_images([image.convert("RGB")], processor, model.config)
    if not isinstance(images, torch.Tensor) or images.shape[0] != 1:
        raise RuntimeError("Native runner supports one LLaVA-1.5 image tensor")
    images = images.to(device=device, dtype=torch.float16)
    trace = {}
    record = {} if record is None else record
    record.update({"configuration": name, "settings": settings, "seed": seed,
                   "status": "running", "question": question, "prompt": prompt,
                   "prompt_tokens_before_expansion": input_ids.shape[1],
                   "expanded_prompt_tokens": expanded_length, "trace": trace})
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    for index in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(index)
        torch.cuda.synchronize(index)
    options = {"max_new_tokens": max_new_tokens}
    if min_new_tokens:
        options["min_new_tokens"] = min_new_tokens
    started = time.perf_counter()
    with observe_compression(model, trace), torch.inference_mode():
        output = model.generate(
            input_ids, images=images, image_sizes=[image.size], do_sample=False,
            use_cache=True, return_dict_in_generate=True, output_scores=True, **options,
        )
    for index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(index)
    seconds = round(time.perf_counter() - started, 3)
    response = tokenizer.batch_decode(output.sequences, skip_special_tokens=True)[0].strip()
    generated_tokens = len(output.scores)
    record.update({"generation_seconds": seconds, "response": response,
                   "generated_tokens": generated_tokens,
                   "peak_allocated_gib": {
                str(index): round(torch.cuda.max_memory_allocated(index) / GIB, 3)
                for index in range(torch.cuda.device_count())}})
    if (require_nonempty and not response) or not max(1, min_new_tokens) <= generated_tokens <= max_new_tokens:
        raise RuntimeError("Empty answer or unexpected generation length")
    validate_trace(name, trace)
    record["status"] = "passed"
    return record


