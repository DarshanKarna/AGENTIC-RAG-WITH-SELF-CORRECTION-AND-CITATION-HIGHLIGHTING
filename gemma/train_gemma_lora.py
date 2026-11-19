import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["TRITON_DISABLE"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"
import torch._dynamo
torch._dynamo.config.disable = True
import sys
import json
import torch
# PyTorch 2.5 weights_only fix for local checkpoints
_orig_torch_load = torch.load
def _safe_torch_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _orig_torch_load(*args, **kwargs)
torch.load = _safe_torch_load

import psutil
from datasets import load_dataset, Dataset, DatasetDict
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments, TrainerCallback
from unsloth import is_bfloat16_supported
import pandas as pd
from sklearn.model_selection import train_test_split

class MetricsCallback(TrainerCallback):
    def __init__(self, output_path):
        self.output_path = output_path
        self.metrics = []
        # Clear previous metrics if exists
        if os.path.exists(self.output_path):
            os.remove(self.output_path)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        
        step = state.global_step
        if "loss" in logs:
            self.metrics.append({
                "model": "gemma4:e2b",
                "step": step,
                "type": "train",
                "loss": float(logs["loss"])
            })
        if "eval_loss" in logs:
            self.metrics.append({
                "model": "gemma4:e2b",
                "step": step,
                "type": "eval",
                "loss": float(logs["eval_loss"])
            })
            
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=4)

def print_memory_usage(stage):
    process = psutil.Process(os.getpid())
    ram_gb = process.memory_info().rss / (1024 ** 3)
    if torch.cuda.is_available():
        vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        vram_reserved_gb = torch.cuda.memory_reserved() / (1024 ** 3)
        print(f"[{stage}] System RAM: {ram_gb:.2f} GB | VRAM Allocated: {vram_gb:.2f} GB | VRAM Reserved: {vram_reserved_gb:.2f} GB")
    else:
        print(f"[{stage}] System RAM: {ram_gb:.2f} GB | No CUDA available")

def format_instruction(example):
    if example.get("input", ""):
        prompt = f"Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.\n\n### Instruction:\n{example['instruction']}\n\n### Input:\n{example['input']}\n\n### Response:\n"
    else:
        prompt = f"Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{example['instruction']}\n\n### Response:\n"
    
    return {"text": prompt + example["output"] + "<|endoftext|>"}

def main(pilot_mode=False, resume=False):
    print_memory_usage("Start")
    max_seq_length = 2048 
    dtype = None 
    load_in_4bit = True 

    model_name = "unsloth/gemma-2-9b-it-bnb-4bit" 

    print(f"Loading Model: {model_name}")
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name = model_name,
            max_seq_length = max_seq_length,
            dtype = dtype,
            load_in_4bit = load_in_4bit,
            low_cpu_mem_usage = True,
        )
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    print_memory_usage("After Model Load")

    model = FastLanguageModel.get_peft_model(
        model,
        r = 16, 
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj",],
        lora_alpha = 16,
        lora_dropout = 0, 
        bias = "none",    
        use_gradient_checkpointing = True, 
        random_state = 3407,
        use_rslora = False,
        loftq_config = None,
    )

    print_memory_usage("After PEFT setup")

    data_path = os.path.join("..", "data", "finaldata.jsonl")
    df = pd.read_json(data_path, lines=True)
    df['section'] = df['section'].astype(str)

    df['stratify_col'] = df['doc_type'].astype(str) + "_" + df['language'].astype(str)
    
    counts = df['stratify_col'].value_counts()
    valid_classes = counts[counts > 1].index
    df = df[df['stratify_col'].isin(valid_classes)]

    if pilot_mode:
        print("PILOT MODE: Using only 200 samples")
        df = df.sample(n=200, random_state=42)
        train_df, val_df = train_test_split(df, test_size=0.1, random_state=42)
    else:
        train_df, val_df = train_test_split(df, test_size=0.1, stratify=df['stratify_col'], random_state=42)
    
    dataset = DatasetDict({
        "train": Dataset.from_pandas(train_df),
        "test": Dataset.from_pandas(val_df)
    })
    
    train_dataset = dataset["train"].map(format_instruction)
    eval_dataset = dataset["test"].map(format_instruction)
    
    print_memory_usage("After Dataset Load")

    metrics_path = os.path.join("..", "matrix", "gemma_metrics.json")
    callbacks = [MetricsCallback(metrics_path)]

    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = train_dataset,
        eval_dataset = eval_dataset,
        dataset_text_field = "text",
        max_seq_length = max_seq_length,
        dataset_num_proc = 1,
        packing = False,
        callbacks = callbacks,
        args = TrainingArguments(
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 4,
            warmup_steps = 5,
            num_train_epochs = 1 if pilot_mode else 3,
            learning_rate = 1e-5,
            fp16 = not is_bfloat16_supported(),
            bf16 = is_bfloat16_supported(),
            logging_steps = 10,
            eval_strategy = "steps",
            eval_steps = 200,
            optim = "adamw_8bit",
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = 3407,
            output_dir = "outputs_pilot" if pilot_mode else "outputs_full",
            report_to = "none",
            save_strategy="steps",
            save_steps=50,
            save_total_limit=2,
        ),
    )

    original_torch_save = torch.save
    def safe_torch_save(obj, f, *args, **kwargs):
        if isinstance(f, str) and f.endswith("training_args.bin"):
            try:
                return original_torch_save(obj, f, *args, **kwargs)
            except Exception as e:
                if "SFTConfig" in str(e):
                    print(f"Skipping training_args.bin save due to pickling error: {e}")
                    return
        return original_torch_save(obj, f, *args, **kwargs)
    
    torch.save = safe_torch_save

    print("Starting Training...")
    try:
        trainer_stats = trainer.train(resume_from_checkpoint=resume)
        print("Training Complete!")
        
        print("Exporting model to GGUF format for Ollama...")
        model.save_pretrained_gguf(
            "outputs_ollama_gguf", 
            tokenizer, 
            quantization_method = "q4_k_m"
        )
        print("Export complete! You can now load this model in Ollama.")
    except Exception as e:
        print(f"Training failed: {e}")
    
    print_memory_usage("End Training")

if __name__ == "__main__":
    pilot = "--pilot" in sys.argv
    resume = "--resume" in sys.argv
    main(pilot_mode=pilot, resume=resume)
