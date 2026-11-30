# 🌕 Moon Landing: A Data-Driven Exploration of the Evidence

> 🎯 Verifying the truth behind the Apollo Moon Landing using AI, Data Science, and Public Sentiment Analysis.

This open-source project investigates the authenticity of the Apollo 11 Moon landing by applying modern data science techniques, machine learning, image and video analysis, and natural language processing to evidence and conspiracy claims.

---

## 📘 Table of Contents

- [🔍 Project Overview](#-project-overview)
- [📊 Key Features](#-key-features)
- [📦 Installation](#-installation)
- [🚀 How to Run the Streamlit App](#-how-to-run-the-streamlit-app)
- [📚 Dataset Summary](#-dataset-summary)
- [📌 Notebooks](#-notebooks)
- [🧠 Results Summary](#-results-summary)
- [📌 Conclusion](#-conclusion)
- [🧰 Technologies Used](#-technologies-used)
- [📜 License](#-license)

---

## 🔍 Project Overview

This project takes a scientific and technical approach to evaluating whether the Moon landing was real or staged. It analyzes:

- 🖼️ Photographic evidence using computer vision  
- 🎥 Videos using deepfake and anomaly detection  
- 📈 Public opinion through NLP and time series trends  
- 📊 Statistical testing to evaluate conspiracy claims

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
git clone https://github.com/phoebe2z/Moon-Landing.git
cd Moon-Landing
```

### 2. Install required dependencies

```bash
python -m pip install -r requirements.txt
```

---

## 🚀 How to Run the Streamlit App

To launch the interactive dashboard for image, text, and video analysis:

```bash
python -m streamlit run streamlit_app.py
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


## Local recovery notes (2026-11-30)

The recovered app starts from the repository root with `python -m streamlit run streamlit_app.py`.
The original entry point remains `Moon Landing Images and Forum Reviews/App.py`; all local resources now resolve relative to that script and the repository, not the current working directory.

This repair directory is a **minimal runtime snapshot**, not a complete Git clone. It includes the original app, two existing repository sample images, CSV measurements, and the two source notebooks used to inspect image/video behavior. No remote repository has been changed. A patch is provided separately for applying the source changes to a complete checkout.

### What is available

- The five original presentation tabs.
- Collection examples using real files already tracked by the upstream repository.
- Interactive distributions of the original CSV measurements (brightness, contrast and edge count).
- The original recorded research narrative, explicitly distinguished from live computation.

### Artifacts still needed for the original functionality

- `histogram_data/*.npy`: the category-specific arrays are not tracked upstream. The CSV histograms are separately labeled; they do not replace those category analyses.
- `train_dataset/train/real` and `train_dataset/train/fake`: the video training frames are absent. The repository's image-classification dataset is not silently substituted.
- `moon_video_detector_model.h5`: the live video model is absent. `MoonLanding_classifier.h5` is a different artifact and must not be renamed to stand in for it.
- Restoring the real video model also requires `python -m pip install -r requirements-video.txt`. TensorFlow is optional for the dashboard itself.

For Streamlit Community Cloud, use `streamlit_app.py` as the main file and the repository-root `requirements.txt`. Use a supported Python version; this repair is tested on Python 3.12. This does not repair an existing cloud deployment until the files are applied to its repository and redeployed.

Recorded notebook/model results have not been independently revalidated. An experimental classifier's output does not prove historical authenticity.

### Validation

`python -m unittest test_dashboard.py -v` passed both regression tests: all six analysis categories, all three CSV metrics, and launches from different working directories. Browser verification confirmed the live CSV histogram and table. Live video inference is not tested because its original model is absent.
