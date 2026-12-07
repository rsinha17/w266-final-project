"""Fine-tune BART with fixed updates and select by held-out-play loss."""

import argparse
import json
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq

from prepare import BART_REVISION, ROOT, read_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", choices=["train", "train_filtered"], default="train")
    parser.add_argument("--name", required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--seed", type=int, default=266)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(6)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-base", revision=BART_REVISION)
    model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-base", revision=BART_REVISION).to(device)
    model.config.use_cache = False

    def dataset(split):
        rows = read_jsonl(ROOT / f"data/processed/{split}.jsonl")
        x = tokenizer([r["source"] for r in rows], text_target=[r["target"] for r in rows], truncation=False)
        assert max(map(len, x["input_ids"])) <= 128
        assert max(map(len, x["labels"])) <= 128
        return [{k: x[k][i] for k in x} for i in range(len(rows))]

    collator = DataCollatorForSeq2Seq(tokenizer, model=model, pad_to_multiple_of=8)
    train_data, dev_data = dataset(args.train), dataset("dev")
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    dev_loader = DataLoader(dev_data, batch_size=args.batch_size, collate_fn=collator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    warmup = max(1, int(0.06 * args.steps))
    output = ROOT / "models" / args.name
    output.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), "model": "facebook/bart-base", "revision": BART_REVISION, "device": device,
              "learning_rate": 3e-5, "weight_decay": 0.01, "warmup_steps": warmup,
              "dtype": "float32", "train_examples": len(train_data), "dev_examples": len(dev_data),
              "torch": torch.__version__, "effective_batch_size": args.batch_size * args.accumulate}
    (ROOT / f"results/{args.name}_config.json").write_text(json.dumps(config, indent=2) + "\n")
    log = (ROOT / f"results/{args.name}_training.jsonl").open("w")
    best, best_step, step, micro, running = float("inf"), 0, 0, 0, 0.0
    started = time.monotonic()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    while step < args.steps:
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at update {step}")
            running += loss.item()
            (loss / args.accumulate).backward()
            micro += 1
            if micro % args.accumulate:
                continue
            step += 1
            lr_scale = min(step / warmup, max(0.0, (args.steps - step) / max(1, args.steps - warmup)))
            for group in optimizer.param_groups:
                group["lr"] = 3e-5 * lr_scale
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            record = {"step": step, "train_loss": running / args.accumulate, "seconds": time.monotonic() - started}
            running = 0.0
            if step % args.eval_every == 0 or step == args.steps:
                model.eval()
                total, tokens = 0.0, 0
                with torch.inference_mode():
                    for validation in dev_loader:
                        validation = {k: v.to(device) for k, v in validation.items()}
                        n = (validation["labels"] != -100).sum().item()
                        total += model(**validation).loss.item() * n
                        tokens += n
                record["dev_loss"] = total / tokens
                if record["dev_loss"] < best:
                    best, best_step = record["dev_loss"], step
                    if not args.benchmark:
                        model.save_pretrained(output)
                        tokenizer.save_pretrained(output)
                model.train()
            log.write(json.dumps(record) + "\n")
            log.flush()
            if step % 10 == 0 or "dev_loss" in record:
                print(json.dumps(record), flush=True)
            if step >= args.steps:
                break
    log.close()
    result = {"best_dev_loss": best, "best_step": best_step, "updates": step, "seconds": time.monotonic() - started}
    (ROOT / f"results/{args.name}_training_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
