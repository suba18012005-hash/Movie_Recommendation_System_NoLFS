import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1️Load movies data
movies_df = pd.read_csv("movies.csv")

# 2️Fill missing genres and prepare genres string
movies_df['genres_clean'] = movies_df['genres_list'].fillna('')

# 3️Compute TF-IDF matrix for content-based similarity
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies_df['genres_clean'])

# 4 Compute cosine similarity
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Save precomputed data
with open("movies_precomputed.pkl", "wb") as f:
    pickle.dump(movies_df, f)

with open("cosine_sim.pkl", "wb") as f:
    pickle.dump(cosine_sim, f)

print("✅ Precomputed files created successfully!")
