import pandas as pd
from sklearn.model_selection import train_test_split
import os

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("dataset/flipkart_data.csv")

print("Original Shape:", df.shape)

# -----------------------------
# Keep only required columns
# -----------------------------
df = df[
    [
        "product_name",
        "product_category_tree",
        "brand",
        "description"
    ]
]

# -----------------------------
# Handle missing values
# -----------------------------
df["brand"] = df["brand"].fillna("Unknown")

df = df.dropna(subset=["product_name", "description"])

# -----------------------------
# Remove duplicate products
# -----------------------------
df = df.drop_duplicates(subset=["product_name"])

# -----------------------------
# Clean category
# -----------------------------
df["product_category_tree"] = (
    df["product_category_tree"]
    .str.replace('[', '', regex=False)
    .str.replace(']', '', regex=False)
    .str.replace('"', '', regex=False)
)

# -----------------------------
# Create GPT-2 training text
# -----------------------------
def create_prompt(row):

    return f"""### Product Name:
{row['product_name']}

### Category:
{row['product_category_tree']}

### Brand:
{row['brand']}

### Description:
{row['description']}"""

df["text"] = df.apply(create_prompt, axis=1)

# Keep only text column
df = df[["text"]]

print("Final Shape:", df.shape)

# -----------------------------
# Train-Test Split
# -----------------------------
train_df, test_df = train_test_split(
    df,
    test_size=0.1,
    random_state=42
)

# -----------------------------
# Save
# -----------------------------
os.makedirs("dataset", exist_ok=True)

train_df.to_csv("dataset/train.csv", index=False)
test_df.to_csv("dataset/test.csv", index=False)

print("Train:", train_df.shape)
print("Test :", test_df.shape)

print("\nPreprocessing Completed Successfully!")