"""DPO on the expert's choices, starting from the merged SFT model.

  python tools/train_dpo.py --pairs data/dpo_round1.jsonl --export-gguf q8_0

The reference model is the SFT model itself (a fresh LoRA is added on top of the merged
SFT weights, and TRL uses the model with that LoRA switched off as the reference).
Start small: try --limit 50 first to check everything runs.
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from softly_heldout import refuse_held_out  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sft", default="outputs/sft_4b/merged")
    p.add_argument("--pairs", default="data/dpo_round1.jsonl")
    p.add_argument("--out", default="outputs/dpo_4b_round1")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-seq", type=int, default=2048)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--export-gguf", default="")
    a = p.parse_args()
    refuse_held_out(a.pairs)

    from unsloth import FastLanguageModel
    try:
        from unsloth import PatchDPOTrainer
        PatchDPOTrainer()
    except ImportError:
        pass
    from datasets import load_dataset
    from trl import DPOConfig, DPOTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=a.sft, max_seq_length=a.max_seq, load_in_4bit=False, load_in_16bit=True,
        device_map={"": 0})  # whole model on GPU 0
    model = FastLanguageModel.get_peft_model(
        model, r=a.rank, lora_alpha=a.rank, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=3407, max_seq_length=a.max_seq)

    # rows: {"prompt": [system, user], "chosen": [assistant], "rejected": [assistant]}  (conversational format)
    ds = load_dataset("json", data_files=a.pairs, split="train")
    ds = ds.select_columns(["prompt", "chosen", "rejected"])
    if a.limit:
        ds = ds.select(range(min(a.limit, len(ds))))
    print(f"{len(ds)} preference pairs")

    args = DPOConfig(beta=a.beta, learning_rate=a.lr, num_train_epochs=a.epochs,
                     per_device_train_batch_size=1, gradient_accumulation_steps=a.grad_accum,
                     max_length=a.max_seq, max_prompt_length=a.max_seq - 400,
                     warmup_ratio=0.1, lr_scheduler_type="linear", optim="adamw_8bit",
                     logging_steps=5, save_strategy="no", output_dir=a.out, report_to="none", seed=3407)
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)  # Qwen3.5 loads a text+image processor
    try:
        trainer = DPOTrainer(model=model, ref_model=None, args=args, train_dataset=ds, processing_class=text_tok)
    except TypeError:  # older TRL
        trainer = DPOTrainer(model=model, ref_model=None, args=args, train_dataset=ds, tokenizer=text_tok)
    trainer.train()
    # Watch rewards/margins and rewards/accuracies in the log: both should rise.

    model.save_pretrained(f"{a.out}/lora")
    tokenizer.save_pretrained(f"{a.out}/lora")
    model.save_pretrained_merged(f"{a.out}/merged", tokenizer, save_method="merged_16bit")
    if a.export_gguf:
        model.save_pretrained_gguf(f"{a.out}/gguf", tokenizer, quantization_method=a.export_gguf)
    print(f"Done. Saved to {a.out}")


if __name__ == "__main__":
    main()
