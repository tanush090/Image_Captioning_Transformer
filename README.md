# 🖼️ Image Captioning Using ViT + Transformer

### Deep Learning | Computer Vision | Natural Language Generation

<p align="center">
  <strong>Bridging computer vision and natural language processing to turn images into meaningful descriptions.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face"/>
  <img src="https://img.shields.io/badge/Transformers-8A2BE2?style=for-the-badge&logoColor=white" alt="Transformers"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=black" alt="Google Colab"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Task-Image_Captioning-6C63FF?style=flat-square" alt="Image Captioning"/>
  <img src="https://img.shields.io/badge/Encoder-Vision_Transformer-2EA44F?style=flat-square" alt="Vision Transformer"/>
  <img src="https://img.shields.io/badge/Decoder-Custom_Transformer-blue?style=flat-square" alt="Custom Transformer"/>
  <img src="https://img.shields.io/badge/Status-Completed_Training-success?style=flat-square" alt="Training Status"/>
</p>

---

## 🎯 Overview

Image captioning is a deep learning task that combines computer vision and natural language processing to automatically generate textual descriptions of images.

This project implements an **Image Captioning Model using a pretrained Vision Transformer (ViT) encoder and a custom Transformer decoder built with PyTorch**.

The ViT encoder extracts visual representations from input images, while the Transformer decoder uses self-attention and cross-attention mechanisms to generate meaningful captions.

The model is trained on the Flickr30k dataset using teacher forcing, mixed-precision training, and several optimization techniques.

**Important:** The ViT encoder is pretrained and frozen during training. The custom Transformer decoder is trained on the image-caption dataset. GPT-2 is used as the tokenizer, not as the decoder architecture.

## ✨ Key Features

- 🖼️ Image feature extraction using a pretrained Vision Transformer.
- 🔒 Frozen ViT encoder for transfer learning.
- 🧠 Custom Transformer decoder implemented using PyTorch.
- 🔤 GPT-2 tokenizer with custom padding, BOS, and EOS tokens.
- 🔍 Multi-head masked self-attention.
- 🔗 Cross-attention between text representations and image features.
- 📍 Sinusoidal positional encoding.
- 🎯 Teacher forcing for sequence training.
- ⚡ Automatic Mixed Precision (FP16) training.
- 📉 AdamW optimizer and learning-rate scheduling.
- 🛑 Gradient clipping and early stopping.
- ✍️ Greedy decoding for caption generation.
- 🌐 Streamlit interface for image captioning.

## 📁 Dataset

**Dataset:** Flickr30k  
**Source:** [Hugging Face — AnyModal/Flickr30k](https://huggingface.co/datasets/AnyModal/flickr30k)

Flickr30k contains images paired with human-written descriptions. Each image is associated with five captions, providing multiple textual descriptions of the same visual content.

| Split | Images | Image-Caption Pairs |
|---|---:|---:|
| Training | 29,000 | 145,000 |
| Validation | 1,014 | 5,070 |
| Testing | 1,000 | 5,000 |
| **Total** | **31,014** | **155,070** |

**Caption preprocessing:**
- GPT-2 tokenizer.
- Vocabulary size: 50,259.
- Maximum sequence length: 40 tokens.
- Special tokens: Padding, Beginning of Sequence (BOS), and End of Sequence (EOS).
- Padding and attention masks for consistent sequence lengths.

> The dataset is loaded directly through the Hugging Face `datasets` library. It is not included in this repository.

## 🏗️ Model Architecture

The architecture consists of two main components:

### 1. Vision Transformer (ViT) Encoder

**Pretrained model:** `google/vit-base-patch16-224-in21k`

- Input image size: 224 × 224.
- Patch size: 16 × 16.
- Number of visual tokens: 197 (196 image patches + 1 CLS token).
- Hidden dimension: 768.
- Encoder parameters: Frozen during training.

The encoder extracts visual features from the input image.

### 2. Custom Transformer Decoder

The decoder is implemented from scratch using PyTorch modules.

| Component | Configuration |
|---|---|
| Decoder layers | 4 |
| Embedding dimension | 512 |
| Attention heads | 8 |
| Feed-forward dimension | 2048 |
| Dropout | 0.1 |
| Positional encoding | Sinusoidal |
| Output vocabulary | 50,259 |

The extracted image features are projected from 768 to 512 dimensions before being passed to the decoder.

**Attention mechanisms:**

- **Masked self-attention:** Learns relationships between previously generated caption tokens without accessing future tokens.
- **Cross-attention:** Allows text representations to attend to image features.
- **Padding mask:** Prevents padded tokens from participating as valid attention keys.

## 🔄 Project Workflow

```mermaid
flowchart TD
    A[Input Image] --> B[Image Preprocessing]
    B --> C[Pretrained ViT Encoder]
    C --> D[Visual Feature Extraction]
    D --> E[Visual Projection: 768 to 512]
    E --> H[Transformer Decoder]

    F[Input Caption] --> G[GPT-2 Tokenizer]
    G --> H

    H --> I[Masked Self-Attention]
    I --> J[Cross-Attention with Image Features]
    J --> K[Feed-Forward Network]
    K --> L[Output Projection]
    L --> M[Next Token Prediction]
    M --> N[Greedy Decoding]
    N --> O[Generated Caption]
```

## 📈 Training Results

The model was trained using the following configuration:

| Parameter | Value |
|---|---|
| Batch size | 32 |
| Maximum epochs | 15 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Loss function | Cross Entropy Loss |
| Mixed precision | FP16 |
| Gradient clipping | 1.0 |
| LR scheduler | ReduceLROnPlateau |
| Early stopping patience | 3 |

### Best Validation Result

<p align="center">
  <img src="https://img.shields.io/badge/Best_Validation_Loss-2.8558-2EA44F?style=for-the-badge" alt="Best Validation Loss"/>
  <img src="https://img.shields.io/badge/Best_Epoch-7-blue?style=for-the-badge" alt="Best Epoch"/>
</p>

- Best validation loss: **2.8558**
- Best epoch: **7**
- Early stopping: **Epoch 10**
- Trainable component: Custom Transformer decoder.
- Frozen component: Pretrained ViT encoder.

> Validation loss measures the model's token-prediction error. BLEU, METEOR, and CIDEr scores have not been reported because a verified evaluation of these caption-generation metrics is not included here.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Model implementation and training |
| Hugging Face Transformers | Pretrained ViT and GPT-2 tokenizer |
| Hugging Face Datasets | Flickr30k dataset loading |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Pillow | Image processing |
| Matplotlib | Visualization |
| Streamlit | Interactive web application |
| Google Colab | GPU-based model training |

## 📂 Repository Structure

```text
Image_Captioning_Transformer/
│
├── app/
│   └── app.py
│
├── configs/
│   └── config.py
│
├── src/
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── inference.py
│   └── utils.py
│
├── notebooks/
│   └── Image_Captioning_VIT_Transformer.ipynb
│
├── outputs/
│   └── sample_predictions/
│
├── requirements.txt
├── README.md
└── .gitignore
```

The dataset, Hugging Face cache, and trained model checkpoints are excluded from Git tracking. The trained checkpoint is required for inference.

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Image_Captioning_Transformer
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

Run the training script from the project root:

```bash
python -m src.train
```

The dataset will be loaded through Hugging Face. Training will save the best decoder checkpoint in:

```text
checkpoints/best_model.pth
```

### 4. Generate captions

After training, use the inference module to load the trained decoder and generate captions for images.

### 5. Run the Streamlit application

```bash
streamlit run app/app.py
```

Upload an image through the interface to generate its predicted caption.

### 6. Explore the notebook

Open `Image_Captioning_VIT_Transformer.ipynb` inside the `notebooks/` directory to explore the complete training process and implementation.

## 🔮 Future Improvements

- Evaluate caption quality using BLEU, METEOR, and CIDEr.
- Implement beam search for improved caption generation.
- Compare different pretrained vision encoders.
- Experiment with pretrained language-model decoders.
- Improve caption fluency and semantic accuracy.
- Add more qualitative prediction examples.
- Compare different attention mechanisms.
- Deploy the application as a public web service.

## 👨‍💻 Author

**Tanush Kumar**  
B.Tech — Computer Science and Engineering (AI & ML)  
Graduation Year: 2028

[GitHub](https://github.com/tanush090) | [LinkedIn](https://www.linkedin.com/in/tanush0900/)

---

<p align="center">
  <em>Exploring the connection between visual intelligence and natural language generation through Deep Learning.</em>
</p>
