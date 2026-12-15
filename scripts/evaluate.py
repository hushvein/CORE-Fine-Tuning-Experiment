"""Reconstructed experiment runner; not executed on MLX during archival."""
import argparse
import json
import shutil
from pathlib import Path
import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

ROOT = Path(__file__).resolve().parents[1]
BASE = "mlx-community/Qwen3-1.7B-4bit"
RULES = """
Answer the actual question immediately.
Use plain, precise language.
Explain the purpose and essential mechanism.
Remove repetition and unnecessary complexity.
Preserve accuracy and important exceptions.
Use a concrete example when it improves understanding.
Use tables, formulas or diagrams only when useful.
Do not force a particular response format.
Acknowledge uncertainty when appropriate.
Stop once the question is answered.
"""


def checkpoint(version, step):
    src = ROOT / "adapters" / f"core-{version}"
    dst = ROOT / "reproduced" / "checkpoints" / f"{version}-{step}"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "adapter_config.json", dst / "adapter_config.json")
    shutil.copy2(src / f"{step:07d}_adapters.safetensors", dst / "adapters.safetensors")
    return dst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=["baseline", "finetuned", "diagnostic", "diagnostic-v2", "evaluation-v2", "evaluation-v3"])
    run = parser.parse_args().run
    # label, adapter, use CORE rules, thinking prefix, sampled decoding
    if run == "baseline":
        configs = [("BASE", None, False, False, False)]
    elif run == "finetuned":
        configs = [("V1 checkpoint 40", checkpoint("v1", 40), False, False, False)]
    elif run == "diagnostic":
        configs = [("CHECKPOINT 0", None, False, False, False)] + [(f"CHECKPOINT {i}", checkpoint("v1", i), False, False, False) for i in (20, 40)]
    elif run == "diagnostic-v2":
        a = checkpoint("v1", 20)
        configs = [("BASE - sampled", None, False, False, True), ("ADAPTER - sampled", a, False, False, True), ("ADAPTER - matched prefix", a, False, True, False), ("ADAPTER - both adjustments", a, False, True, True)]
    elif run == "evaluation-v2":
        configs = [(f"CHECKPOINT {i}", checkpoint("v2", i), False, False, False) for i in (20, 40, 60)]
    else:
        a = ROOT / "adapters/core-v3"
        configs = [("A - Base", None, False, False, False), ("B - Prompt engineering", None, True, False, False), ("C - Fine-tuning", a, False, False, False), ("D - Combined", a, True, False, False)]
    split = "test" if run in ("baseline", "finetuned") else "valid"
    cases = [json.loads(line) for line in (ROOT / "data" / f"{split}.jsonl").read_text().splitlines()]
    indices = [0, 2, 5, 6] if run == "diagnostic-v2" else range(len(cases))
    outpath = ROOT / "reproduced" / f"{run}.txt"
    outpath.parent.mkdir(exist_ok=True)
    with outpath.open("w", encoding="utf-8") as out:
        for label, adapter, instructed, thinking, sampled in configs:
            model, tokenizer = load(BASE, **({"adapter_path": str(adapter)} if adapter else {}))
            if run == "diagnostic" and adapter is None:
                from mlx_lm.tuner.datasets import ChatDataset
                train = [json.loads(line) for line in (ROOT / "data/train.jsonl").read_text().splitlines()]
                tokens, offset = ChatDataset(train, tokenizer, mask_prompt=True).process(train[0])
                prompt_ids = tokenizer.apply_chat_template(train[0]["messages"][:-1], tokenize=True, add_generation_prompt=True, enable_thinking=False)
                for name, ids in [("TRAINING FORMAT", tokens[:offset]), ("INFERENCE FORMAT", prompt_ids), ("TRAINING TARGET", tokens[offset:])]:
                    out.write(name + "\n" + repr(tokenizer.decode(ids, skip_special_tokens=False)) + "\n\n")
            sampler = make_sampler(temp=0.7, top_p=0.8, top_k=20) if sampled else make_sampler(temp=0.0)
            out.write(f"\n===== {label} =====\n")
            for i in indices:
                if run == "diagnostic-v2":
                    mx.random.seed(42 + i)
                messages = cases[i]["messages"][:-1]
                if instructed:
                    messages = [{"role": "system", "content": RULES}] + messages
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
                answer = generate(model, tokenizer, prompt=prompt, max_tokens=300, sampler=sampler)
                out.write(f"\n[{i+1}] {messages[-1]['content']}\n{answer}\n")
                out.flush()
                print(f"{label}: question {i+1} complete")
            del model, tokenizer
    print(f"Saved {outpath}")


if __name__ == "__main__":
    main()
