import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

use_cols = [
    "id", "title", "overview", "genres", "keywords", "tagline",
    "original_language", "release_date", "vote_average", "vote_count",
    "popularity", "poster_path", "status"
]

data = pd.read_csv("Data/TMDB_movie_dataset_v11.csv", usecols=use_cols)

# sirf released hindi aur english movies rakh rahe hain jinke votes >= 20 hain
data = data[data["original_language"].isin(["hi", "en"]) & (data["status"] == "Released")]
data = data.dropna(subset=["title", "overview", "genres"])
data = data[data["vote_count"] >= 20]

hi_movies = data[data["original_language"] == "hi"].nlargest(4000, "popularity")
en_movies = data[data["original_language"] == "en"].nlargest(6000, "popularity")

final_df = pd.concat([hi_movies, en_movies]).drop_duplicates("id").reset_index(drop=True)

for col in ["overview", "genres", "keywords", "tagline"]:
    final_df[col] = final_df[col].fillna("")

final_df.to_csv("Data/movies.csv", index=False)
print("Data/movies.csv save ho gaya")

combined_text = (
    "Title: " + final_df["title"] +
    ". Genres: " + final_df["genres"] +
    ". Tagline: " + final_df["tagline"] +
    ". Keywords: " + final_df["keywords"] +
    ". Plot: " + final_df["overview"]
).tolist()

print("Embeddings bana rahe hain, 1-2 minute lag sakta hai...")
st_model = SentenceTransformer("all-MiniLM-L6-v2")
emb_matrix = st_model.encode(
    combined_text,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True,
)

np.save("Data/embeddings.npy", emb_matrix.astype(np.float32))
print("Data/embeddings.npy save ho gaya")