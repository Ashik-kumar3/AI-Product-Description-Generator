
import streamlit as st
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

st.set_page_config(
    page_title="AI Product Description Generator",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Minimal Styling ----------
st.markdown("""
<style>
.hero{
padding:22px;
border-radius:15px;
background:linear-gradient(90deg,#2563EB,#06B6D4);
color:white;
margin-bottom:20px;
}
.block{
border:1px solid #dcdcdc;
border-radius:12px;
padding:18px;
background:#fafafa;
}
.footer{
text-align:center;
color:gray;
padding-top:20px;
font-size:15px;
}
</style>
""", unsafe_allow_html=True)

# ---------- Load Model ----------
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = GPT2LMHeadModel.from_pretrained("model")
    tokenizer = GPT2Tokenizer.from_pretrained("model")

    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

    model.to(device)
    model.eval()

    return model, tokenizer, device

model, tokenizer, device = load_model()

# ---------- Generator ----------
def generate_description(product_name, category, brand):

    prompt = f"""### Product Name:
{product_name}

### Category:
{category}

### Brand:
{brand}

### Description:
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            temperature=0.8,
            top_k=50,
            top_p=0.95,
            repetition_penalty=1.2,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return generated.split("### Description:")[-1].strip()


# ---------- Sidebar ----------
with st.sidebar:
    st.title("📊 Project Dashboard")
    st.success("Model Loaded")

    st.metric("Model", "GPT‑2")
    st.metric("Dataset", "Flipkart")
    st.metric("BLEU", "0.596")
    st.metric("ROUGE-L", "0.726")
    st.metric("Perplexity", "1.97")

    st.divider()

    with st.expander("💡 Example Inputs", expanded=True):
        st.code("Apple iPhone 15\nSmartphones\nApple")
        st.code("Nike Air Max\nShoes\nNike")
        st.code("Boat Rockerz 450\nHeadphones\nBoat")

    st.info("The model generates descriptions in the style of the Flipkart dataset.")

# ---------- Hero ----------
st.markdown("""
<div class='hero'>
<h1>🛍️ AI Product Description Generator</h1>
<p>Generate product descriptions using your fine-tuned GPT‑2 model.</p>
</div>
""", unsafe_allow_html=True)

# ---------- Metrics ----------
m1, m2, m3, m4 = st.columns(4)

m1.metric("Framework", "PyTorch")
m2.metric("Transformers", "GPT‑2")
m3.metric("Inference", "GPU" if torch.cuda.is_available() else "CPU")
m4.metric("Status", "Ready")

st.divider()

# ---------- Main Layout ----------
left, right = st.columns([1,1.2], gap="large")

with left:
    st.markdown("<div class='block'>", unsafe_allow_html=True)

    st.subheader("📦 Product Information")

    product = st.text_input("Product Name", placeholder="Apple iPhone 15")

    category = st.text_input("Category", placeholder="Smartphones")

    brand = st.text_input("Brand", placeholder="Apple")

    c1, c2 = st.columns(2)

    generate = c1.button("🚀 Generate", use_container_width=True)

    clear = c2.button("🗑 Clear", use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

with right:

    st.markdown("<div class='block'>", unsafe_allow_html=True)

    st.subheader("✨ Generated Description")

    if clear:
        st.rerun()

    if generate:

        if not(product and category and brand):
            st.warning("Please fill all fields.")

        else:

            with st.spinner("🧠 GPT‑2 is generating..."):

                description = generate_description(
                    product,
                    category,
                    brand
                )

            st.success("Description Generated Successfully!")

            st.text_area(
                "Output",
                description,
                height=280
            )

            st.download_button(
                "📄 Download Description",
                description,
                file_name="generated_description.txt",
                mime="text/plain",
                use_container_width=True
            )

    else:

        st.info("Enter product details and click **Generate**.")

    st.markdown("</div>", unsafe_allow_html=True)

st.divider()

with st.expander("ℹ About this Project"):

    st.write("""
This application uses a fine-tuned GPT‑2 language model trained on the
Flipkart Product Dataset to generate product descriptions.

The generated descriptions follow the writing style present in the training
dataset.
""")

st.markdown(
"""
<div class='footer'>
❤️ Built by Ashik Kumar • PyTorch • Hugging Face • GPT‑2 • Streamlit
</div>
""",
unsafe_allow_html=True
)
