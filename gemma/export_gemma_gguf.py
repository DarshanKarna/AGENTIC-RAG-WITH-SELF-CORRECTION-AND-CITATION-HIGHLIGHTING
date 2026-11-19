import os
import sys
import torch
import numpy._core.multiarray

# PyTorch 2.5 safe load monkeypatch
_orig_torch_load = torch.load
def _safe_torch_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _orig_torch_load(*args, **kwargs)
torch.load = _safe_torch_load

from unsloth import FastLanguageModel

max_seq_length = 2048
dtype = None
load_in_4bit = True

checkpoint_dir = os.path.join("outputs_full", "checkpoint-2115")
print(f"Loading fully trained checkpoint from {checkpoint_dir}...")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = checkpoint_dir,
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

print("Exporting model to GGUF (q4_k_m) format for Ollama...")
model.save_pretrained_gguf(
    "outputs_ollama_gguf",
    tokenizer,
    quantization_method = "q4_k_m"
)
print("GGUF Export successfully completed!")
