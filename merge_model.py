import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os

print("="*60)
print("Merging LoRA weights into base model")
print("="*60)

BASE_MODEL    = "unsloth/Llama-3.2-3B-Instruct"
ADAPTER_PATH  = "./emy-finetuned"
OUTPUT_PATH   = "./emy-merged"

# Load tokenizer
print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token

# Load base model
print("Loading base model (takes a few minutes)...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=torch.float16,
    low_cpu_mem_usage=True,
    device_map="cpu"
)
print("Base model loaded.")

# Load and merge LoRA adapter
print("\nMerging LoRA adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model = model.merge_and_unload()
print("Merge complete!")

# Save merged model
print(f"\nSaving merged model to {OUTPUT_PATH}...")
os.makedirs(OUTPUT_PATH, exist_ok=True)
model.save_pretrained(OUTPUT_PATH, safe_serialization=True)
tokenizer.save_pretrained(OUTPUT_PATH)

print("\n" + "="*60)
print("SUCCESS! Merged model saved.")
print(f"Location: {OUTPUT_PATH}")
print("="*60)