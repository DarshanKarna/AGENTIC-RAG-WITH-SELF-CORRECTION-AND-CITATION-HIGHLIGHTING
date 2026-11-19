from unsloth import FastLanguageModel

def main():
    print("Loading model from checkpoint-2115...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = "outputs_full/checkpoint-2115",
        max_seq_length = 2048,
        dtype = None,
        load_in_4bit = True,
    )
    
    print("Exporting to D: drive...")
    model.save_pretrained_gguf(
        "D:\\outputs_ollama_gguf", 
        tokenizer, 
        quantization_method = "q4_k_m"
    )
    print("Done!")

if __name__ == "__main__":
    main()
