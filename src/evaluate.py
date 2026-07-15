import math
import torch
import pandas as pd

from transformers import GPT2LMHeadModel, GPT2Tokenizer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

# ----------------------------
# Device
# ----------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------
# Load Model
# ----------------------------

model = GPT2LMHeadModel.from_pretrained("model").to(device)
tokenizer = GPT2Tokenizer.from_pretrained("model")

tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id

model.eval()

# ----------------------------
# Load Test Data
# ----------------------------

test_df = pd.read_csv("dataset/test.csv")

# ----------------------------
# ROUGE
# ----------------------------

scorer = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"],
    use_stemmer=True
)

smooth = SmoothingFunction().method1

bleu_scores = []

rouge1_scores = []
rouge2_scores = []
rougeL_scores = []

losses = []

# ----------------------------
# Evaluate
# ----------------------------

for _, row in test_df.head(100).iterrows():

    text = row["text"]

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256
    ).to(device)

    with torch.no_grad():

        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=inputs["input_ids"]
        )

    losses.append(outputs.loss.item())

    generated_ids = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=80,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )


    prediction = tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True
    )

    reference = text

    bleu = sentence_bleu(
        [reference.split()],
        prediction.split(),
        smoothing_function=smooth
    )

    bleu_scores.append(bleu)

    rouge = scorer.score(reference, prediction)

    rouge1_scores.append(rouge["rouge1"].fmeasure)
    rouge2_scores.append(rouge["rouge2"].fmeasure)
    rougeL_scores.append(rouge["rougeL"].fmeasure)

# ----------------------------
# Results
# ----------------------------

avg_loss = sum(losses) / len(losses)
perplexity = math.exp(avg_loss)

print("=" * 60)
print("Evaluation Results")
print("=" * 60)

print(f"Loss       : {avg_loss:.4f}")
print(f"Perplexity : {perplexity:.4f}")

print(f"BLEU       : {sum(bleu_scores)/len(bleu_scores):.4f}")

print(f"ROUGE-1    : {sum(rouge1_scores)/len(rouge1_scores):.4f}")
print(f"ROUGE-2    : {sum(rouge2_scores)/len(rouge2_scores):.4f}")
print(f"ROUGE-L    : {sum(rougeL_scores)/len(rougeL_scores):.4f}")