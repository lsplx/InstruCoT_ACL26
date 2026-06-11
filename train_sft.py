from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def render_prompt(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def render_full(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )


class ChatSFTDataset(Dataset):
    def __init__(self, records: List[Dict[str, Any]], tokenizer: Any, max_length: int) -> None:
        self.features = []
        for record in records:
            messages = record.get("messages", [])
            if len(messages) < 3 or messages[-1].get("role") != "assistant":
                continue
            prompt_text = render_prompt(tokenizer, messages)
            full_text = render_full(tokenizer, messages)
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
            encoded = tokenizer(
                full_text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
            )
            input_ids = encoded.input_ids
            labels = list(input_ids)
            prompt_len = min(len(prompt_ids), len(labels))
            labels[:prompt_len] = [-100] * prompt_len
            if all(label == -100 for label in labels):
                continue
            self.features.append(
                {
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(encoded.attention_mask, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        return self.features[index]


def collate_batch(features: List[Dict[str, torch.Tensor]], pad_token_id: int) -> Dict[str, torch.Tensor]:
    max_len = max(item["input_ids"].shape[0] for item in features)
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for item in features:
        pad_len = max_len - item["input_ids"].shape[0]
        batch["input_ids"].append(
            torch.nn.functional.pad(item["input_ids"], (0, pad_len), value=pad_token_id)
        )
        batch["attention_mask"].append(
            torch.nn.functional.pad(item["attention_mask"], (0, pad_len), value=0)
        )
        batch["labels"].append(torch.nn.functional.pad(item["labels"], (0, pad_len), value=-100))
    return {key: torch.stack(value) for key, value in batch.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA SFT for InstruCoT Qwen reproduction.")
    parser.add_argument("--train-file", default="data/reproduction/instrucot_sft.jsonl", help="SFT JSONL file.")
    parser.add_argument("--output-dir", default="outputs/qwen3_5_instrucot_lora", help="LoRA adapter output directory.")
    parser.add_argument("--model-name-or-path", default="Qwen/Qwen3.5-0.8B", help="Base Qwen model.")
    parser.add_argument("--max-length", type=int, default=1024, help="Maximum sequence length.")
    parser.add_argument("--num-train-epochs", type=float, default=1.0, help="Training epochs.")
    parser.add_argument("--max-steps", type=int, default=120, help="Stop after this many optimizer steps; <=0 means full epochs.")
    parser.add_argument("--per-device-train-batch-size", type=int, default=1, help="Train batch size.")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4, help="Gradient accumulation.")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="LoRA learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="Weight decay.")
    parser.add_argument("--lora-r", type=int, default=8, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout.")
    parser.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated LoRA target module names.",
    )
    parser.add_argument("--device", default="cuda:0", help="Training device.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument("--log-every", type=int, default=5, help="Log interval in optimizer steps.")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Enable gradient checkpointing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    device = torch.device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    records = read_jsonl(args.train_file)
    dataset = ChatSFTDataset(records, tokenizer, max_length=args.max_length)
    if not dataset:
        raise ValueError(f"No trainable examples found in {args.train_file}")

    loader = DataLoader(
        dataset,
        batch_size=args.per_device_train_batch_size,
        shuffle=True,
        collate_fn=lambda features: collate_batch(features, tokenizer.pad_token_id),
    )

    print(f"loading base model: {args.model_name_or_path}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        dtype=dtype,
        trust_remote_code=True,
    )
    model.to(device)
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[item.strip() for item in args.target_modules.split(",") if item.strip()],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda" and dtype == torch.float16)

    updates_per_epoch = math.ceil(len(loader) / args.gradient_accumulation_steps)
    total_steps = int(args.num_train_epochs * updates_per_epoch)
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    print(f"dataset={len(dataset)} examples, optimizer_steps={total_steps}, device={device}")

    global_step = 0
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    while global_step < total_steps:
        for batch_index, batch in enumerate(loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                outputs = model(**batch)
                loss = outputs.loss / args.gradient_accumulation_steps
            scaler.scale(loss).backward()
            running_loss += float(loss.detach().cpu()) * args.gradient_accumulation_steps

            if (batch_index + 1) % args.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % args.log_every == 0 or global_step == 1:
                    avg_loss = running_loss / max(args.log_every, 1)
                    print(f"step={global_step}/{total_steps} loss={avg_loss:.4f}")
                    running_loss = 0.0
                if global_step >= total_steps:
                    break

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    state = {
        "base_model": args.model_name_or_path,
        "train_file": args.train_file,
        "examples": len(dataset),
        "optimizer_steps": global_step,
        "device": str(device),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
    }
    with (output_dir / "reproduction_train_state.json").open("w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2)
    print(f"done: saved LoRA adapter to {output_dir}")


if __name__ == "__main__":
    main()
