# 🌕 Moon Landing: A Data-Driven Exploration of the Evidence

> 🎯 Verifying the truth behind the Apollo Moon Landing using AI, Data Science, and Public Sentiment Analysis.

This open-source project investigates the authenticity of the Apollo 11 Moon landing by applying modern data science techniques, machine learning, image and video analysis, and natural language processing to evidence and conspiracy claims.

---

## 📘 Table of Contents

- [🔍 Project Overview](#-project-overview)
- [📁 File Structure](#-file-structure)
- [📊 Key Features](#-key-features)
- [📦 Installation](#-installation)
- [🚀 How to Run the Streamlit App](#-how-to-run-the-streamlit-app)
- [📚 Dataset Summary](#-dataset-summary)
- [📌 Notebooks](#-notebooks)
- [🧠 Results Summary](#-results-summary)
- [📌 Conclusion](#-conclusion)
- [🧰 Technologies Used](#-technologies-used)
- [📜 License](#-license)
- [👨‍💻 Authors](#-authors)

---

## 🔍 Project Overview

This project takes a scientific and technical approach to evaluating whether the Moon landing was real or staged. It analyzes:

- 🖼️ Photographic evidence using computer vision  
- 🎥 Videos using deepfake and anomaly detection  
- 📈 Public opinion through NLP and time series trends  
- 📊 Statistical testing to evaluate conspiracy claims

---

## 📁 File Structure

```
Moon-Landing/
├── Moon Landing Images and Forum Reviews/   # Images (real/fake) + forum comment data
│   ├── real/                                # NASA Apollo images
│   ├── fake/                                # Fake/movie/AI-generated images
│   └── reviews.csv                          # Forum and social media comments
├── moon_edge_stats.csv                      # Edge detection image metrics
├── moon_image_grayscale_stats.csv           # Brightness/grayscale metrics
├── image analysis.ipynb                     # Image feature extraction + ML
├── Moon Landing.ipynb                       # NLP + Time series + classification
├── VideoDetection.ipynb                     # Video forgery detection
├── statistical_testing.ipynb                # Hypothesis testing (e.g. shadows, flags)
├── App.py                                   # Streamlit app (interactive dashboard)
├── requirements.txt                         # Python dependencies
└── README.md                                # This file
```

---

## 📊 Key Features

| Feature | Description |
|--------|-------------|
| 📷 Image Analysis | Detect shadows, light anomalies, edge density |
| 🧠 ML Classification | Train CNN to detect real vs fake images |
| 💬 Sentiment Analysis | Analyze forum and public opinions |
| 🕵️ Deepfake Detection | Frame-by-frame video analysis |
| 📈 Time Series | Track conspiracy trend interest over time |
| 📐 Statistical Testing | Validate or disprove common moon hoax claims |

---

## 📦 Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/Moon-Landing.git
cd Moon-Landing
```

### 2. Install required dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run the Streamlit App

To launch the interactive dashboard for image, text, and video analysis:

```bash
streamlit run App.py
```

The dashboard includes:
- 📷 **Image Classification Tab**: Upload an image to see if it's real or fake.
- 📊 **Data Visualization Tab**: View grayscale, edge, and brightness analysis.
- 🎥 **Video Detection Tab**: Check frames from Apollo landing videos for deepfake artifacts.
- 📚 **Summary Tab**: Review final results and conclusions.

---

## 📚 Dataset Summary

- 🔹 100+ NASA Apollo mission images  
- 🔸 100+ fake/movie/AI-generated images  
- 📝 300+ forum comments (Reddit, YouTube)  
- 📽️ Real Apollo 11 footage and AI-generated moonwalk clips  

---

## 📌 Notebooks

| Notebook | Description |
|----------|-------------|
| [`Moon Landing.ipynb`](./Moon%20Landing.ipynb) | Sentiment analysis, ML training, trend detection |
| [`image analysis.ipynb`](./image%20analysis.ipynb) | Image preprocessing and CNN model |
| [`VideoDetection.ipynb`](./VideoDetection.ipynb) | Video deepfake detection with TensorFlow |
| [`statistical_testing.ipynb`](./statistical_testing.ipynb) | Physics-based hypothesis testing (shadows, flag motion) |
| [`moon_edge_stats.csv`](./moon_edge_stats.csv) | Image edge data (used for training/stats) |
| [`moon_image_grayscale_stats.csv`](./moon_image_grayscale_stats.csv) | Brightness stats of each image |

---

## 🧠 Results Summary

- ✅ CNN achieved **~92% accuracy** on image classification (real vs fake)  
- ✅ Statistical testing found **no violation of physical laws**  
- ✅ Sentiment analysis revealed **public doubt peaks** during movie releases  
- ✅ AI detected **no deepfake-like artifacts** in real Apollo footage  

---

## 📌 Conclusion

This project demonstrates that modern **AI** and **data science techniques** can be applied to verify or challenge historical events with objectivity and precision.

Based on our analyses:
- ✅ Images from NASA show consistent lighting, shadows, and features expected in lunar conditions.  
- ✅ Deep learning models were able to distinguish real vs fake images with **~92% accuracy**.  
- ✅ Public sentiment fluctuates with media releases but does not align with strong factual rebuttals.  
- ✅ Deepfake analysis found **no frame anomalies or manipulations** in original footage.  
- ✅ Physics-based claims (e.g. "waving flag", "non-parallel shadows") were statistically invalidated.  

> 🧠 **Conclusion**: The Moon landing shows **no signs of falsification**, and AI-based analysis supports its authenticity.

### 💡 Final Thought

This project illustrates how artificial intelligence is not just a predictive tool — it can also be used to **detect misinformation**, **verify facts**, and **protect historical truth**.

---

## 🧰 Technologies Used

- Python 3.x  
- Streamlit  
- OpenCV  
- TensorFlow / Keras  
- Scikit-learn  
- Matplotlib / Seaborn / Plotly  
- Pandas / NumPy  
- NLTK / VADER / SpaCy  

---

## 📜 License

This project is open-source under the MIT License. See `LICENSE` for details.

---

## 👨‍💻 Authors

Developed by **[Your Name / Team Name]**, 2025  
For questions or collaborations, feel free to open an issue or contact us.

---
