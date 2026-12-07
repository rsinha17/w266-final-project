"""Generate held-out rewrites with a fixed decoder or prompt."""

import argparse
import hashlib
import json
import time

from prepare import ROOT, read_jsonl

LLAMA = "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"
LLAMA_REVISION = "241a666dad6cb93c8ff213d39a7f34a36bf26db4"
GEMMA = "mlx-community/gemma-2-9b-it-4bit"
GEMMA_REVISION = "ff12eb39da2cd9b3b0f4b4f9ffb274603f05bb29"
INSTRUCTION = (
    "Rewrite the Shakespearean text in clear modern English. Preserve its meaning, "
    "names, negation and details. Return only the rewritten text. Do not explain it "
    "or add information."
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["bart_raw", "bart_filtered", "llama", "gemma"])
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true", help="replace saved predictions with a fresh run")
    args = parser.parse_args()
    rows = read_jsonl(ROOT / f"data/processed/{args.split}.jsonl")
    if args.limit:
        rows = rows[:args.limit]
    suffix = f"_{args.limit}" if args.limit else ""
    destination = ROOT / f"results/{args.model}_{args.split}{suffix}.jsonl"
    existing = read_jsonl(destination) if destination.exists() and not args.overwrite else []
    assert [r["id"] for r in existing] == [r["id"] for r in rows[:len(existing)]]
    remaining = rows[len(existing):]
    input_digest = hashlib.sha256(json.dumps([(r["id"], r["source"]) for r in rows], ensure_ascii=False).encode()).hexdigest()
    config = {"model": args.model, "split": args.split, "examples": len(rows), "max_new_tokens": 128,
              "input_sha256": input_digest}
    if args.model in ("llama", "gemma"):
        import mlx.core as mx
        from huggingface_hub import snapshot_download
        from mlx_lm import load, stream_generate
        from mlx_lm.sample_utils import make_sampler

        mx.random.seed(266)
        repository, revision = (LLAMA, LLAMA_REVISION) if args.model == "llama" else (GEMMA, GEMMA_REVISION)
        path = snapshot_download(repository, revision=revision, allow_patterns=["*.json", "*.safetensors"])
        model, tokenizer = load(path)
        prompts = json.loads((ROOT / "prompts.json").read_text())
        train = {r["id"]: r for r in read_jsonl(ROOT / "data/processed/train_filtered.jsonl")}
        messages = [{"role": "system", "content": INSTRUCTION}]
        for identifier in prompts["demonstration_ids"]:
            demo = train[identifier]
            messages.extend([{"role": "user", "content": demo["source"]}, {"role": "assistant", "content": demo["target"]}])
        config.update({"repository": repository, "revision": revision, "temperature": 0,
                       "quantization": "4-bit, group size 64", "instruction": INSTRUCTION,
                       "demonstration_ids": prompts["demonstration_ids"]})
        if args.model == "gemma":
            # Gemma's template accepts alternating user and assistant turns only.
            tokenizer.add_eos_token("<end_of_turn>")
            messages = messages[1:]
            messages[0] = {"role": "user", "content": INSTRUCTION + "\n\n" + messages[0]["content"]}
            config["instruction_role"] = "first_user"
            config["eos_token_ids"] = sorted(tokenizer.eos_token_ids)

        def generate(batch):
            row = batch[0]
            prompt = tokenizer.apply_chat_template(messages + [{"role": "user", "content": row["source"]}], tokenize=False, add_generation_prompt=True)
            text = ""
            response = None
            for response in stream_generate(model, tokenizer, prompt=prompt, max_tokens=128, sampler=make_sampler(temp=0)):
                text += response.text
            return [{"prediction": text.strip(), "tokens": response.generation_tokens, "hit_token_limit": response.generation_tokens >= 128}]

        batch_size = 1
    else:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(ROOT / "models" / args.model)
        model = AutoModelForSeq2SeqLM.from_pretrained(ROOT / "models" / args.model).to(device).eval()
        model.config.use_cache = True
        config.update({"num_beams": 4, "do_sample": False, "length_penalty": 1.0, "device": device})
        with (ROOT / "models" / args.model / "model.safetensors").open("rb") as weights:
            config["checkpoint_sha256"] = hashlib.file_digest(weights, "sha256").hexdigest()

        def generate(batch):
            encoded = tokenizer([r["source"] for r in batch], return_tensors="pt", padding=True).to(device)
            with torch.inference_mode():
                outputs = model.generate(**encoded, num_beams=4, do_sample=False, max_new_tokens=128,
                                         length_penalty=1.0, early_stopping=True)
            texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            result = []
            for text, tokens in zip(texts, outputs.tolist()):
                # BART starts with </s>. Count decoder output excluding that prefix and padding.
                generated = [x for x in tokens[1:] if x != tokenizer.pad_token_id]
                result.append({"prediction": text.strip(), "tokens": len(generated),
                               "hit_token_limit": len(generated) >= 128})
            return result

        batch_size = 8
    config_path = destination.with_suffix(".config.json")
    if existing:
        assert config_path.exists() and json.loads(config_path.read_text()) == config, "resume settings or weights changed"
    started = time.monotonic()
    with destination.open("w" if args.overwrite else "a") as output:
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        for offset in range(0, len(remaining), batch_size):
            batch = remaining[offset:offset + batch_size]
            then = time.monotonic()
            generated = generate(batch)
            seconds = (time.monotonic() - then) / len(batch)
            for row, prediction in zip(batch, generated):
                output.write(json.dumps({"id": row["id"], **prediction, "seconds": seconds}, ensure_ascii=False) + "\n")
            output.flush()
            count = len(existing) + offset + len(batch)
            if count % 20 < batch_size or count == len(rows):
                print(json.dumps({"completed": count, "total": len(rows), "seconds": time.monotonic() - started}), flush=True)


if __name__ == "__main__":
    main()
