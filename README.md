# 🌕 Moon Landing: A Data-Driven Exploration of the Evidence

> 🔍 **Analyzing the Truth Through Data Science and AI**

This project investigates the authenticity of the historic Apollo moon landing using real data, AI-powered image/video analysis, NLP, and statistical inference. The objective is to apply data science methods to explore and verify (or challenge) claims surrounding the moon landing event.

---

## 📘 Table of Contents

- [🔍 Background](#-background)
- [📁 Project Structure](#-project-structure)
- [📊 Data Sources](#-data-sources)
- [🧪 Key Components](#-key-components)
- [🛠️ Technologies Used](#️-technologies-used)
- [🚀 How to Run](#-how-to-run)
- [📌 Conclusion](#-conclusion)

---

## 🔍 Background

The 1969 Apollo 11 Moon landing has been the subject of extensive conspiracy theories suggesting the footage was fabricated. Using modern tools — AI, machine learning, image processing, and NLP — this project revisits the moon landing evidence through data.

---

## 📁 Project Structure

### 🔬 Jupyter Notebooks

- [Moon Landing.ipynb](./Moon%20Landing.ipynb)  
  → Data collection, preprocessing, time series analysis, ML classification.
  
- [image analysis.ipynb](./image%20analysis.ipynb)  
  → Image preprocessing and edge detection for anomaly detection.
  
- [VideoDetection.ipynb](./VideoDetection.ipynb)  
  → AI-assisted video manipulation detection on Apollo mission videos.
  
- [statistical_testing.ipynb](./statistical_testing.ipynb)  
  → Hypothesis testing against conspiracy claims (e.g. "waving flag", "shadow direction").

### 📊 Data Files

- [moon_edge_stats.csv](./moon_edge_stats.csv) — Edge statistics from Apollo vs fake images  
- [moon_image_grayscale_stats.csv](./moon_image_grayscale_stats.csv) — Grayscale histogram metrics  

### 📂 Resources Folder

- `Moon Landing Images and Forum Reviews/`  
  → Contains all collected images (real + fake) and text-based public forum comments.

---

## 📊 Data Sources

- ✅ **NASA Image and Video Library**: [https://images.nasa.gov](https://images.nasa.gov)  
- ✅ **Fake/Simulated Media**: Screenshots from films (e.g. *Apollo 18*), AI-generated media  
- ✅ **Forum Comments**: Online discussions (e.g. Reddit, YouTube, blogs)

---

## 🧪 Key Components

| Module | Description |
|--------|-------------|
| **Image Analysis** | Edge detection, grayscale stats, visual anomaly detection |
| **Text Analysis** | Sentiment analysis on moon landing conspiracy comments |
| **Time Series** | Public interest trend analysis (Google Trends/news corpus) |
| **Machine Learning** | Image classification (real vs fake), deepfake detection |
| **Video AI** | Frame-by-frame analysis to detect manipulations |
| **Statistical Testing** | Validating or disproving popular conspiracy claims |

---

## 🛠️ Technologies Used

- 🐍 Python 3.x
- 📊 Pandas, NumPy, Matplotlib, Seaborn
- 🧠 Scikit-learn, TensorFlow / Keras
- 🖼️ OpenCV, PIL
- 🗣️ NLTK / SpaCy (for NLP tasks)
- 📈 Streamlit / Jupyter Notebook for visualization

---

## 🚀 How to Run

> Clone the repo and install dependencies:
```bash
git clone https://github.com/yourusername/Moon-Landing.git
cd Moon-Landing
pip install -r requirements.txt
