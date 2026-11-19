import os
import sys
import torch

_orig_torch_load = torch.load
def _safe_torch_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _orig_torch_load(*args, **kwargs)
torch.load = _safe_torch_load

from unsloth import FastLanguageModel
import unsloth_zoo.llama_cpp
unsloth_zoo.llama_cpp.install_package = lambda *args, **kwargs: None


checkpoint_dir = os.path.join("outputs_full", "checkpoint-2115")
print(f"Loading trained checkpoint from {checkpoint_dir}...")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = checkpoint_dir,
    max_seq_length = 2048,
    load_in_4bit = True,
)

print("Exporting LoRA GGUF adapter...")
model.save_pretrained_gguf(
    "outputs_ollama_gguf",
    tokenizer,
    save_method = "lora"
)
print("LoRA GGUF Export complete!")
