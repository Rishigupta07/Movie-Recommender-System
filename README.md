# 🎬 Movie Recommender System 

A Streamlit web application for discovering similar Hindi and English movies from a curated TMDB dataset of 6,825 titles.  

Instead of basic keyword matching, it uses dense semantic embeddings (`all-MiniLM-L6-v2` + Cosine Similarity) across plot summaries, taglines, genres, and keywords to find contextually relevant recommendations.


🚀 **Live Demo:** [Semantic Movie Finder](https://movie-recommender-system-pjycxpyrzfvtork8cpytr.streamlit.app)
---

## 🚀 Features

- Browse and select from 6,825 Hindi and English movies in the catalog
- Filter recommendations by language (`All`, `Hindi`, `English`), minimum rating, and number of picks (`3` to `10`)
- Displays movie posters, release year, genres, rating, overview, and similarity match score
- Instant local recommendations using precomputed semantic embeddings (no external API keys required)

---

## 🧠 Tech Stack

- Python
- pandas, NumPy
- Sentence-Transformers (`all-MiniLM-L6-v2` for semantic embeddings)
- Cosine Similarity (via normalized dot product)
- Streamlit for UI

---

## 🗂 Dataset

- TMDB Movies Dataset 2023 (Filtered subset of 6,825 Hindi and English movies)  
  Source: [Kaggle](https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies)

  ---

 ## 🛠 How to Run Locally

1. Clone the repository:
```bash

git clone https://github.com/Rishigupta07/Movie-Recommender-System.git
cd Movie-Recommender-System
```

2. Install requirements:
```bash
pip install -r requirements.txt
```

3. Run the app:
```bash
streamlit run streamlit_app.py
```

---

## 📸 Screenshot

![Movie Recommender Screenshot](screenshot.png)

---

## ✍️ Author

**Rishi Gupta**  
GitHub: [Rishigupta07](https://github.com/Rishigupta07)

---
