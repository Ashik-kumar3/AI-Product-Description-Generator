import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# -------------------------------------
# Device
# -------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------------
# Load Model
# -------------------------------------

model = GPT2LMHeadModel.from_pretrained("model")
tokenizer = GPT2Tokenizer.from_pretrained("model")

tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id

model.to(device)
model.eval()

# -------------------------------------
# Generate Description Function
# -------------------------------------

def generate_description(product_name, category, brand):

    prompt = f"""### Product Name:
{product_name}

### Category:
{category}

### Brand:
{brand}

### Description:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():

        outputs = model.generate(

            **inputs,

            max_new_tokens=120,

            temperature=0.8,

            top_k=50,

            top_p=0.95,

            do_sample=True,

            repetition_penalty=1.2,

            eos_token_id=tokenizer.eos_token_id,

            pad_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    description = generated.split("### Description:")[-1].strip()

    return description


# -------------------------------------
# Test
# -------------------------------------

if __name__ == "__main__":

    product = input("Product Name : ")
    category = input("Category     : ")
    brand = input("Brand        : ")

    print("\nGenerating...\n")

    result = generate_description(
        product,
        category,
        brand
    )

    print(result)