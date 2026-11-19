import os
import sys

checkpoint_dir = os.path.join("outputs_full", "checkpoint-2115")
print(f"Loading trained checkpoint for GGUF export from {checkpoint_dir}...")

from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = checkpoint_dir,
    max_seq_length = 2048,
    dtype = None,
    load_in_4bit = True,
)

out_gguf_dir = "gemma2_legal_gguf"
os.makedirs(out_gguf_dir, exist_ok=True)

print("Exporting to GGUF... (This will download llama.cpp if missing, merge the model properly, and export to Q4_K_M)")
model.save_pretrained_gguf(out_gguf_dir, tokenizer, quantization_method="q4_k_m")

print(f"GGUF Export Complete! Saved to {out_gguf_dir}")
