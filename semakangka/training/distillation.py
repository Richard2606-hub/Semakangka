"""Trajectory Distillation Exporter & QLoRA Fine-Tuning Recipe for Local 7B Newsroom Models (Section 6.2.7).

Collects execution-verified, dual-agreed StatCheck-PoT trajectories from the benchmark
and exports them into standard Hugging Face TRL / SFT JSONL format for QLoRA fine-tuning
(e.g., Qwen2.5-7B-Instruct or Llama-3.1-8B-Instruct on a single 24 GB GPU).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from semakangka.agent.statcheck_pot import StatCheckPoTAgent
from semakangka.config import EXPORTS_DIR
from semakangka.data.benchmark_builder import load_benchmark
from semakangka.data.catalogue import get_catalogue


def export_verified_trajectories(
    out_path: Path = EXPORTS_DIR / "statcheck_pot_qlora_trajectories.jsonl",
) -> dict[str, Any]:
    """Run StatCheck-PoT across the benchmark and export execution-verified trajectories to JSONL."""
    claims = load_benchmark()
    agent = StatCheckPoTAgent(get_catalogue())

    records: list[dict[str, Any]] = []
    skipped = 0
    for c in claims:
        res = agent.verify(c.claim_text)
        # Keep only execution-verified trajectories whose verdict matches gold (rejection sampling distillation)
        if res.verdict != c.gold_verdict:
            skipped += 1
            continue
        if c.gold_verdict != "unverifiable" and not res.dual_agreement:
            skipped += 1
            continue

        code_block = "\n\n".join(
            f"# {ex.path_name}\n{ex.code}" for ex in res.executions
        )
        assistant_payload = {
            "numeric_frame": res.frame.model_dump(),
            "selected_table_id": res.selected_table.table_id if res.selected_table else None,
            "verification_code": code_block,
            "recovered_value": res.recovered_value,
            "framing_checks": [fc.model_dump() for fc in res.framing_checks if fc.triggered],
            "verdict": res.verdict,
            "calibrated_confidence": res.confidence,
            "explanation": res.explanation,
        }
        records.append(
            {
                "claim_id": c.claim_id,
                "language": c.language,
                "trap_type": c.trap_type,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are StatCheck-PoT, a bilingual numerical fact-checking agent for journalists. "
                            "Decompose the claim into a NumericFrame, retrieve the official table, write dual "
                            "verification code using typed stats_helpers, run counterfactual framing checks, "
                            "and output a calibrated JSON verdict."
                        ),
                    },
                    {"role": "user", "content": c.claim_text},
                    {"role": "assistant", "content": json.dumps(assistant_payload, ensure_ascii=False)},
                ],
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "output_path": str(out_path),
        "exported_trajectories": len(records),
        "filtered_out": skipped,
        "retention_rate_pct": round(len(records) / max(1, len(claims)) * 100.0, 1),
    }


QLORA_TRAINING_SCRIPT = '''"""PEFT QLoRA 4-bit Fine-Tuning Script for Local Newsroom StatCheck-PoT (7B Model, 1x24GB GPU)."""

import argparse
import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dataset_jsonl", default="data/exports/statcheck_pot_qlora_trajectories.jsonl")
    parser.add_argument("--output_dir", default="checkpoints/statcheck-pot-7b-qlora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    dataset = load_dataset("json", data_files=args.dataset_jsonl, split="train")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        peft_config=lora_cfg,
        args=SFTConfig(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            learning_rate=args.lr,
            bf16=True,
            logging_steps=10,
            save_strategy="epoch",
            max_seq_length=2048,
        ),
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    print(f"Saved distilled StatCheck-PoT QLoRA adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
'''
