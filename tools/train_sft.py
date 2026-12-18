"""Supervised fine-tuning: Qwen3.5-4B + bf16 LoRA with Unsloth (run in WSL2 or Linux with an NVIDIA GPU).

  python tools/train_sft.py                      # train with defaults
  python tools/train_sft.py --export-gguf q8_0   # also make a GGUF for Ollama

Outputs (in outputs/sft_4b/):
  lora/    the LoRA adapter
  merged/  base + adapter merged to 16-bit: the starting point for DPO
  gguf/    (with --export-gguf) the file to load into Ollama
Settings follow Unsloth's Qwen3.5 recipe (bf16 LoRA; 4-bit QLoRA is not recommended for Qwen3.5).
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from softly_heldout import refuse_held_out  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--train", default="data/sft_train.jsonl")
    p.add_argument("--val", default="data/sft_val.jsonl")
    p.add_argument("--out", default="outputs/sft_4b")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-seq", type=int, default=2048)
    p.add_argument("--export-gguf", default="", help="e.g. q8_0 or q4_k_m")
    p.add_argument("--no-merge", action="store_true", help="skip saving the merged 16-bit model")
    p.add_argument("--skip-train", action="store_true",
                   help="don't train: load the saved adapter from OUT/lora, then test, merge and export")
    a = p.parse_args()
    refuse_held_out(a.train, a.val)

    from unsloth import FastLanguageModel  # import unsloth before transformers/trl
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    if a.skip_train:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=f"{a.out}/lora", max_seq_length=a.max_seq, load_in_4bit=False, load_in_16bit=True,
            device_map={"": 0})
        print(f"Loaded saved adapter from {a.out}/lora (no training)")
    else:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=a.model, max_seq_length=a.max_seq,
            load_in_4bit=False, load_in_16bit=True, full_finetuning=False,
            device_map={"": 0})  # whole model on GPU 0: auto-placement can leave layers on 'meta' and crash backward
        model = FastLanguageModel.get_peft_model(
            model, r=a.rank, lora_alpha=a.rank, lora_dropout=0, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing="unsloth", random_state=3407, max_seq_length=a.max_seq)

        ds = load_dataset("json", data_files={"train": a.train, "val": a.val})
        fmt = lambda ex: {"text": tokenizer.apply_chat_template(ex["messages"], tokenize=False)}
        ds = ds.map(fmt, remove_columns=[c for c in ds["train"].column_names if c != "id"])
        print("=" * 60, "\nOne formatted training example (check the template looks right):\n")
        print(ds["train"][0]["text"])
        print("=" * 60)

        trainer = SFTTrainer(
            model=model, tokenizer=tokenizer, train_dataset=ds["train"], eval_dataset=ds["val"],
            args=SFTConfig(
                dataset_text_field="text", max_seq_length=a.max_seq,
                per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
                num_train_epochs=a.epochs, learning_rate=a.lr, warmup_steps=10,
                lr_scheduler_type="linear", optim="adamw_8bit", weight_decay=0.01,
                logging_steps=5, eval_strategy="steps", eval_steps=50, save_strategy="no",
                output_dir=a.out, seed=3407, dataset_num_proc=1, report_to="none"))

        # Learn only the answers, not the prompt (big win for short outputs like ours).
        try:
            from unsloth.chat_templates import train_on_responses_only
            trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                              response_part="<|im_start|>assistant\n")
            print("Training on assistant answers only.")
        except Exception as e:  # template markers differ: fall back to the whole text
            print(f"train_on_responses_only not applied ({e}); training on full text.")

        trainer.train()
        model.save_pretrained(f"{a.out}/lora")
        tokenizer.save_pretrained(f"{a.out}/lora")
        print(f"Saved adapter to {a.out}/lora")

    # Quick look at a few validation answers.
    # Qwen3.5's "tokenizer" is a text+image processor: pass text= explicitly, and decode with the text tokenizer.
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    FastLanguageModel.for_inference(model)
    with open(a.val, encoding="utf-8") as f:
        samples = [json.loads(l) for _, l in zip(range(3), f)]
    for s in samples:
        # thinking off, exactly like training and like Ollama with think=False
        try:
            prompt = tokenizer.apply_chat_template(s["messages"][:-1], tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
        except TypeError:
            prompt = tokenizer.apply_chat_template(s["messages"][:-1], tokenize=False, add_generation_prompt=True)
        ids = text_tok(text=prompt, return_tensors="pt").to(model.device)
        out = model.generate(**ids, max_new_tokens=200, temperature=0.3, do_sample=True)
        print("\nDRAFT:", json.loads(s["messages"][1]["content"])["draft"])
        print("MODEL:", text_tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
        print("WANT: ", s["messages"][-1]["content"])

    if not a.no_merge:
        model.save_pretrained_merged(f"{a.out}/merged", tokenizer, save_method="merged_16bit")
        print(f"Saved merged 16-bit model to {a.out}/merged (start point for DPO)")
    if a.export_gguf:
        model.save_pretrained_gguf(f"{a.out}/gguf", tokenizer, quantization_method=a.export_gguf)
        print(f"Saved GGUF to {a.out}/gguf. Next: tools/TRAINING.md, 'Load into Ollama'.")


if __name__ == "__main__":
    main()
