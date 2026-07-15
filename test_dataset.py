from transformers import GPT2Tokenizer
from src.dataset import ProductDataset

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

dataset = ProductDataset(
    "dataset/train.csv",
    tokenizer
)

print("Dataset Size:", len(dataset))

sample = dataset[0]

print(sample.keys())
print(sample["input_ids"].shape)
print(sample["attention_mask"].shape)