# Generate Images with a Variational Autoencoder (VAE)

A **Residual Variational Autoencoder** trained on the Anime Face dataset to **generate new anime-style faces** from random latent vectors, and to **reconstruct** uploaded images. Model weights are hosted on **Hugging Face** and loaded on demand by an interactive **Streamlit** app.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![HuggingFace](https://img.shields.io/badge/🤗%20Model-HuggingFace-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

## 📌 Overview

This project trains a Variational Autoencoder with residual convolutional blocks to learn a compact latent representation of anime faces, then uses that latent space to:

- **Generate** brand-new faces by sampling random vectors from a standard normal distribution and decoding them.
- **Reconstruct** real uploaded images by encoding them to their latent mean and decoding back to pixel space.

## 🗂️ Dataset

- **Source**: [Anime Face Dataset](https://www.kaggle.com/datasets/splcher/animefacedataset) (Kaggle)
- Images resized to `256×256`, split into train / validation / test (80% / 10% / 10%).

## 🧠 Model Architecture

| Component     | Details                                                             |
|---------------|----------------------------------------------------------------------|
| Encoder       | 5 strided Conv2D blocks (32→512 filters) with residual blocks, ending in a dense bottleneck |
| Latent space  | `LATENT_DIM = 128`, with a `Sampling` layer (reparameterization trick) |
| Decoder       | Dense → reshape → 5 Conv2DTranspose blocks with residual blocks, sigmoid output |
| Loss          | Reconstruction loss (binary cross-entropy) + β-weighted KL divergence (β = 0.5) |
| Optimizer     | Adam (lr = 1e-3, clipnorm = 1.0)                                     |

Training uses `EarlyStopping`, `ReduceLROnPlateau`, and `ModelCheckpoint` callbacks, saving only the best weights (`best_VAE.weights.h5`).

## 🤗 Pretrained Model

The trained weights are hosted on Hugging Face Hub, keeping this repository lightweight:

👉 **[B0o0da/Generate_Images_VAE](https://huggingface.co/B0o0da/Generate_Images_VAE)**

The Streamlit app downloads the weights automatically at runtime via `huggingface_hub` — no need to manually download or commit large model files.

## 🚀 Streamlit App

The app (`app.py`) has two tabs:

- **✨ Generate** — sample random latent vectors and decode them into new faces (adjustable count and seed).
- **🔁 Reconstruct** — upload your own image and see how the VAE encodes and reconstructs it.

### Run locally

```bash
git clone https://github.com/<your-username>/generate-images-vae.git
cd generate-images-vae
pip install -r requirements.txt
streamlit run app.py
```

The first run will automatically download the model weights from Hugging Face and cache them locally.

> If you re-upload the weights under a different filename on Hugging Face, update `HF_WEIGHTS_FILENAME` at the top of `app.py`.

## 📁 Project Structure

```
.
├── generate-images-variational-autoencoder.ipynb   # Training & evaluation notebook
├── vae_model.py                                     # VAE architecture (encoder, decoder, VAE class)
├── app.py                                           # Streamlit app (generation + reconstruction)
├── requirements.txt                                 # Python dependencies
└── README.md
```

## 🛠️ Tech Stack

- TensorFlow / Keras
- Hugging Face Hub (model hosting & download)
- Streamlit (deployment)

## 📄 License

This project is released under the MIT License.

---

## 🇸🇦 نبذة بالعربي

المشروع ده بيدرّب **Variational Autoencoder (VAE)** بمكونات Residual على داتاست وجوه أنمي، عشان يقدر يولّد صور وجوه جديدة من متجهات عشوائية (latent vectors)، وكمان يعيد بناء (Reconstruct) أي صورة ترفعها. الموديل المدرّب مرفوع على Hugging Face، والتطبيق بتاع Streamlit بيحمّله تلقائيًا وقت التشغيل.
