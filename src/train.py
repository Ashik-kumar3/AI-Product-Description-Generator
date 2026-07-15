import torch

torch.set_float32_matmul_precision("high")

device = torch.device("cuda")
print("Using:", torch.cuda.get_device_name(0))

import os

from transformers import (
    GPT2Tokenizer,
    GPT2LMHeadModel,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

from src.dataset import ProductDataset


# -----------------------------------
# Load Tokenizer
# -----------------------------------

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token


# -----------------------------------
# Load Model
# -----------------------------------

model = GPT2LMHeadModel.from_pretrained("gpt2")

model.resize_token_embeddings(len(tokenizer))
model.config.pad_token_id = tokenizer.pad_token_id


# -----------------------------------
# Dataset
# -----------------------------------

train_dataset = ProductDataset(
    "dataset/train.csv",
    tokenizer
)

test_dataset = ProductDataset(
    "dataset/test.csv",
    tokenizer
)


# -----------------------------------
# Data Collator
# -----------------------------------

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)


# -----------------------------------
# Training Arguments
# -----------------------------------

training_args = TrainingArguments(

    output_dir="outputs",

    overwrite_output_dir=True,

    num_train_epochs=3,

    per_device_train_batch_size=2,

    per_device_eval_batch_size=2,

    evaluation_strategy="epoch",

    save_strategy="epoch",

    logging_steps=100,

    learning_rate=5e-5,

    weight_decay=0.01,

    warmup_steps=200,

    save_total_limit=2,

    load_best_model_at_end=True,

    fp16=False,

    report_to="none"
)


# -----------------------------------
# Trainer
# -----------------------------------

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=test_dataset,

    data_collator=data_collator,
)


# -----------------------------------
# Train
# -----------------------------------

print("\nStarting GPT-2 Fine-Tuning...\n")

trainer.train()


# -----------------------------------
# Save Model
# -----------------------------------

os.makedirs("model", exist_ok=True)

trainer.save_model("model")

tokenizer.save_pretrained("model")

print("\nTraining Completed Successfully!")

print("\nModel saved inside /model")