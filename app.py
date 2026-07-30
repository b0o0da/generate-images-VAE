import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from huggingface_hub import hf_hub_download

from vae_model import load_vae_from_file, IMG_SIZE, LATENT_DIM

st.set_page_config(page_title="VAE Anime Face Generator", layout="wide")

# ---- Hugging Face model repo ----
HF_REPO_ID = "B0o0da/Generate_Images_VAE"
HF_WEIGHTS_FILENAME = "best_VAE.weights.h5"  # update this if your uploaded filename differs


@st.cache_resource(show_spinner="Downloading model weights from Hugging Face...")
def load_vae():
    weights_path = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_WEIGHTS_FILENAME)
    # This file is a FULL saved model (architecture + weights + optimizer state),
    # not weights-only, so we use load_model rather than load_weights.
    vae, encoder, decoder = load_vae_from_file(weights_path)
    return vae, encoder, decoder


def to_display(img_arr: np.ndarray) -> Image.Image:
    arr = np.clip(img_arr, 0.0, 1.0)
    return Image.fromarray((arr * 255).astype(np.uint8))


st.title("🎨 Variational Autoencoder — Image Generation")
st.write(
    "A Residual VAE trained on the Anime Face dataset. Generate brand-new faces "
    "from random latent vectors, or upload an image to see its VAE reconstruction."
)

with st.spinner("Loading model..."):
    try:
        vae, encoder, decoder = load_vae()
        model_ready = True
    except Exception as e:
        model_ready = False
        st.error(
            f"Couldn't load the model from Hugging Face repo `{HF_REPO_ID}` "
            f"(file `{HF_WEIGHTS_FILENAME}`). Error: {e}"
        )

tab_generate, tab_reconstruct = st.tabs(["✨ Generate", "🔁 Reconstruct"])

with tab_generate:
    st.subheader("Generate new images from random noise")
    n_images = st.slider("Number of images", min_value=1, max_value=16, value=9)
    seed = st.number_input("Random seed", min_value=0, max_value=10_000, value=42, step=1)

    if st.button("Generate", type="primary", disabled=not model_ready):
        rng = np.random.default_rng(seed)
        z = rng.normal(size=(n_images, LATENT_DIM)).astype("float32")
        generated = decoder.predict(z, verbose=0)

        cols = st.columns(min(n_images, 4))
        for i, img in enumerate(generated):
            cols[i % len(cols)].image(to_display(img), use_container_width=True)

with tab_reconstruct:
    st.subheader("Reconstruct an uploaded image")
    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

    if uploaded is not None and model_ready:
        image = Image.open(uploaded).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        img_arr = np.asarray(image).astype("float32")

        z_mean, z_log_var, z = encoder.predict(img_arr[np.newaxis, ...], verbose=0)
        reconstruction = decoder.predict(z_mean, verbose=0)[0]

        col1, col2 = st.columns(2)
        col1.image(image, caption="Original", use_container_width=True)
        col2.image(to_display(reconstruction), caption="VAE Reconstruction", use_container_width=True)

st.markdown("---")
st.caption(
    "Model: Residual Variational Autoencoder (latent dim = 128), trained on the "
    "Anime Face dataset. Weights loaded from Hugging Face Hub — "
    f"[{HF_REPO_ID}](https://huggingface.co/{HF_REPO_ID})."
)
