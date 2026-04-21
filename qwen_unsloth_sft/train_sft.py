#!/usr/bin/env python3
import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List

from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTConfig, SFTTrainer


@dataclass
class ScriptArguments:
    model_name: str
    dataset_path: str
    output_dir: str
    max_seq_length: int
    load_in_4bit: bool
    load_in_16bit: bool
    r: int
    lora_alpha: int
    lora_dropout: float
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    num_train_epochs: float
    warmup_ratio: float
    logging_steps: int
    save_steps: int
    save_total_limit: int
    seed: int


def parse_args() -> ScriptArguments:
    parser = argparse.ArgumentParser(description="Unsloth + LoRA SFT for Qwen models")
    parser.add_argument(
        "--model-name",
        default=os.environ.get("BASE_MODEL_NAME", "Qwen/Qwen3.5-4B"),
        help="Base model name or local model path",
    )
    parser.add_argument(
        "--dataset-path",
        default=os.environ.get("DATASET_PATH", "/vepfs/group03/dsy/data/train.jsonl"),
        help="Path to json/jsonl dataset",
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("OUTPUT_DIR", "/vepfs/group03/dsy/outputs/qwen-unsloth-lora"),
        help="Directory to save checkpoints and final adapter",
    )
    parser.add_argument("--max-seq-length", type=int, default=int(os.environ.get("MAX_SEQ_LENGTH", "4096")))
    parser.add_argument("--r", type=int, default=int(os.environ.get("LORA_R", "16")))
    parser.add_argument("--lora-alpha", type=int, default=int(os.environ.get("LORA_ALPHA", "32")))
    parser.add_argument("--lora-dropout", type=float, default=float(os.environ.get("LORA_DROPOUT", "0.0")))
    parser.add_argument(
        "--per-device-train-batch-size",
        type=int,
        default=int(os.environ.get("PER_DEVICE_TRAIN_BATCH_SIZE", "2")),
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=int(os.environ.get("GRADIENT_ACCUMULATION_STEPS", "8")),
    )
    parser.add_argument("--learning-rate", type=float, default=float(os.environ.get("LEARNING_RATE", "2e-4")))
    parser.add_argument("--num-train-epochs", type=float, default=float(os.environ.get("NUM_TRAIN_EPOCHS", "3")))
    parser.add_argument("--warmup-ratio", type=float, default=float(os.environ.get("WARMUP_RATIO", "0.03")))
    parser.add_argument("--logging-steps", type=int, default=int(os.environ.get("LOGGING_STEPS", "5")))
    parser.add_argument("--save-steps", type=int, default=int(os.environ.get("SAVE_STEPS", "100")))
    parser.add_argument("--save-total-limit", type=int, default=int(os.environ.get("SAVE_TOTAL_LIMIT", "2")))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "3407")))
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("LOAD_IN_4BIT", "false").lower() == "true",
        help="Load model in 4bit mode",
    )
    parser.add_argument(
        "--load-in-16bit",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("LOAD_IN_16BIT", "true").lower() == "true",
        help="Load model in 16bit / bf16 mode",
    )
    args = parser.parse_args()
    return ScriptArguments(
        model_name=args.model_name,
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        max_seq_length=args.max_seq_length,
        load_in_4bit=args.load_in_4bit,
        load_in_16bit=args.load_in_16bit,
        r=args.r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        seed=args.seed,
    )


def infer_text_field(sample: Dict) -> str:
    for key in ("text", "prompt", "messages", "conversations", "instruction"):
        if key in sample:
            return key
    raise ValueError(
        "Unsupported dataset format. Expected one of: text, prompt, messages, conversations, instruction."
    )


def normalize_messages(messages: List[Dict]) -> List[Dict[str, str]]:
    normalized = []
    for item in messages:
        role = item.get("role") or item.get("from")
        content = item.get("content") or item.get("value")
        if role is None or content is None:
            raise ValueError(f"Invalid message item: {item}")
        normalized.append({"role": role, "content": content})
    return normalized


def apply_chat_template(tokenizer, messages: List[Dict[str, str]]) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return "\n".join(f"{item['role']}: {item['content']}" for item in messages)


def render_sample(sample: Dict, tokenizer) -> Dict[str, str]:
    if "text" in sample:
        return {"text": sample["text"]}

    if "messages" in sample:
        messages = normalize_messages(sample["messages"])
        text = apply_chat_template(tokenizer, messages)
        return {"text": text}

    if "conversations" in sample:
        messages = normalize_messages(sample["conversations"])
        text = apply_chat_template(tokenizer, messages)
        return {"text": text}

    if "instruction" in sample and "output" in sample:
        user_content = sample["instruction"]
        if sample.get("input"):
            user_content = f"{user_content}\n\n{sample['input']}"
        messages = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": sample["output"]},
        ]
        text = apply_chat_template(tokenizer, messages)
        return {"text": text}

    if "prompt" in sample and "response" in sample:
        messages = [
            {"role": "user", "content": sample["prompt"]},
            {"role": "assistant", "content": sample["response"]},
        ]
        text = apply_chat_template(tokenizer, messages)
        return {"text": text}

    raise ValueError(f"Unsupported sample schema: {json.dumps(sample, ensure_ascii=True)}")


def main() -> None:
    args = parse_args()
    if args.load_in_4bit and args.load_in_16bit:
        raise ValueError("load_in_4bit and load_in_16bit cannot both be enabled.")
    os.makedirs(args.output_dir, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        dtype="auto",
        load_in_4bit=args.load_in_4bit,
        load_in_16bit=args.load_in_16bit,
        full_finetuning=False,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        max_seq_length=args.max_seq_length,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
        use_rslora=False,
        loftq_config=None,
    )

    dataset = load_dataset("json", data_files=args.dataset_path, split="train")
    if len(dataset) == 0:
        raise ValueError(f"Dataset is empty: {args.dataset_path}")

    _ = infer_text_field(dataset[0])
    dataset = dataset.map(
        lambda sample: render_sample(sample, tokenizer),
        remove_columns=dataset.column_names,
        desc="Formatting dataset",
    )

    training_args = SFTConfig(
        output_dir=args.output_dir,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_ratio=args.warmup_ratio,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        bf16=True,
        fp16=False,
        report_to="none",
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print(f"Training completed. Adapter saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
