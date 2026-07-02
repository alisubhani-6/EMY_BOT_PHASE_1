import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    Trainer
)
from peft import LoraConfig, get_peft_model, TaskType

# ── MEMORY FIX FOR M1 ──────────────────────────────────────
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

print("="*60)
print("EMY Fine-Tuning — Memory Optimized for M1")
print("="*60)

# ── CONFIG — reduced for M1 memory ────────────────────────
MODEL_NAME     = "unsloth/Llama-3.2-3B-Instruct"
OUTPUT_DIR     = "./emy-finetuned"
DATA_FILE      = "data/emy_final_dataset.jsonl"
MAX_SEQ_LENGTH = 256   # reduced from 512
BATCH_SIZE     = 1     # reduced from 2
GRAD_ACCUM     = 8     # increased to compensate
EPOCHS         = 3
LEARNING_RATE  = 2e-4
LORA_RANK      = 8     # reduced from 16

# ── LOAD TOKENIZER ─────────────────────────────────────────
print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
print("Tokenizer loaded.")

# ── LOAD MODEL ON CPU FIRST ────────────────────────────────
print("\nLoading model on CPU (memory safe)...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float32,
    device_map="cpu",
    low_cpu_mem_usage=True
)
print("Model loaded on CPU.")

# ── APPLY LORA ─────────────────────────────────────────────
print("\nApplying LoRA (smaller rank for memory)...")
lora_config = LoraConfig(
    r=LORA_RANK,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ── LOAD DATASET ───────────────────────────────────────────
print("\nLoading dataset...")

def format_conversation(example):
    messages = example["messages"]
    text = ""
    for msg in messages:
        if msg["role"] == "user":
            text += f"<|user|>\n{msg['content']}\n"
        elif msg["role"] == "assistant":
            text += f"<|assistant|>\n{msg['content']}\n"
    text += tokenizer.eos_token
    return {"text": text}

def tokenize_function(examples):
    result = tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
        padding="max_length",
    )
    result["labels"] = result["input_ids"].copy()
    return result

dataset = load_dataset("json", data_files=DATA_FILE, split="train")
dataset = dataset.map(format_conversation)
tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=dataset.column_names
)

print(f"Dataset ready: {len(tokenized_dataset)} conversations")

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

# ── TRAINING ARGS — CPU optimized ─────────────────────────
print("\nSetting up trainer...")
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    fp16=False,
    bf16=False,
    logging_steps=5,
    save_steps=100,
    save_total_limit=1,
    warmup_steps=10,
    lr_scheduler_type="cosine",
    report_to="none",
    optim="adamw_torch",
    dataloader_num_workers=0,
    dataloader_pin_memory=False,
    use_cpu=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

# ── TRAIN ──────────────────────────────────────────────────
print("\n" + "="*60)
print("Starting fine-tuning on CPU...")
print(f"Conversations: {len(tokenized_dataset)}")
print(f"Epochs: {EPOCHS}")
print(f"Estimated time: 2-4 hours on M1 CPU")
print("Do not close terminal or sleep your Mac!")
print("="*60 + "\n")

trainer.train()

# ── SAVE ───────────────────────────────────────────────────
print("\nSaving fine-tuned model...")
os.makedirs(OUTPUT_DIR, exist_ok=True)
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\n" + "="*60)
print("Fine-tuning COMPLETE!")
print(f"Model saved to: {OUTPUT_DIR}")
print("="*60)