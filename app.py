import streamlit as st
import pandas as pd
import pickle

# 1️⃣ Load precomputed data and trained SVD model
with open("movies_precomputed.pkl", "rb") as f:
    movies_df = pickle.load(f)

with open("cosine_sim.pkl", "rb") as f:
    cosine_sim = pickle.load(f)

with open("final_model.pkl", "rb") as f:
    svd_model = pickle.load(f)

# 2️⃣ Collaborative filtering prediction function
def get_cf_predictions(user_id):
    """Predict ratings for all movies for a given user."""
    predictions = []
    for movie_id in movies_df['movieId']:
        pred = svd_model.predict(user_id, movie_id).est
        predictions.append((movie_id, pred))
    return pd.DataFrame(predictions, columns=['movieId', 'predicted_rating'])

# 3️⃣ Hybrid recommendation function
def get_hybrid_recommendations(user_id, movie_name, n_recs=5, alpha=0.7):
    """Combine collaborative filtering and content-based similarity."""
    # Collaborative filtering
    cf_df = get_cf_predictions(user_id)

    # Content-based similarity
    idx = movies_df[movies_df['title_clean'] == movie_name].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    content_df = pd.DataFrame(sim_scores, columns=['idx', 'similarity_score'])
    content_df['movieId'] = movies_df.iloc[content_df['idx']]['movieId'].values

    # Merge CF and content
    hybrid_df = pd.merge(cf_df, content_df[['movieId', 'similarity_score']], on='movieId')

    # Normalize columns
    hybrid_df['predicted_rating_norm'] = hybrid_df['predicted_rating'] / hybrid_df['predicted_rating'].max()
    hybrid_df['similarity_norm'] = hybrid_df['similarity_score'] / hybrid_df['similarity_score'].max()

    # Weighted hybrid score
    hybrid_df['hybrid_score'] = alpha * hybrid_df['predicted_rating_norm'] + (1 - alpha) * hybrid_df['similarity_norm']

    # Return top N recommendations
    top_movies = hybrid_df.sort_values('hybrid_score', ascending=False).head(n_recs)
    top_movies = pd.merge(top_movies, movies_df[['movieId', 'title_clean', 'genres_clean']], on='movieId')

    return top_movies[['title_clean', 'genres_clean', 'hybrid_score']]

# 4️⃣ Streamlit app UI
st.title("🎬 Movie Recommendation System")
st.subheader("Hybrid Recommender (Collaborative + Content-Based)")
st.write("Select a movie below to get personalized recommendations.")

# Movie selection dropdown
movie_name = st.selectbox("Choose a movie:", movies_df['title_clean'].values)

# Number of recommendations
n_recs = st.slider("Number of recommendations:", 1, 10, 5)

# Alpha slider for hybrid weighting
alpha = st.slider("Weight for CF vs Content:", 0.0, 1.0, 0.7)

# Button to get recommendations
if st.button("Get Recommendations"):
    recommendations = get_hybrid_recommendations(
        user_id=1,
        movie_name=movie_name,
        n_recs=n_recs,
        alpha=alpha
    )
    st.write(recommendations)
