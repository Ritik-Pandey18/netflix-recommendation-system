# 🎬 Netflix **Genre Recommender** 

**ML-powered movie recommendations using pure GENRE similarity!**

[![Streamlit](https://img.shields.io/badge/Streamlit-%23FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://your-app.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)

## ✨ **Features**
- 🎯 **Genre Similarity** - MultiLabelBinarizer + Cosine Similarity
- ⭐ **Realistic Scores** - 65%+ threshold (no fake 100%)
- 🖼️ **Poster-Only** - OMDB API integration
- 🔄 **Full Pipeline** - Raw → Cleaned → Features → Model

## 🛠️ **Tech Stack**
streamlit
pandas
scikit-learn
requests
numpy


## 🚀 **Live Demo**
[![Demo](https://img.shields.io/badge/Live_Demo-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://your-app.streamlit.app)

## 📊 **How It Works**
1. **Genre Extraction** - `listed_in` → `["Dramas", "Thrillers"]`
2. **Vectorization** - Binary genre matrix
3. **Similarity** - Cosine distance → 65%+ filter
4. **Posters** - OMDB API lookup

## 🏃‍♂️ **Run Locally**
```bash
pip install -r requirements.txt
streamlit run app.py
