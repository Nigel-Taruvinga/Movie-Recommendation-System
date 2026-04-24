# Movie Recommendation System

Collaborative filtering recommendation system trained on MovieLens 100k (100,000 ratings from 943 users on 1,682 movies). Three recommendation methods are implemented and evaluated.

## Results

| Model | RMSE | Precision@10 |
|---|---|---|
| Global Mean Baseline | 1.124 | -- |
| User-Based CF | 1.063 | -- |
| SVD Matrix Factorization | -- | 30.6% |

30.6% Precision@10 means 3 out of every 10 recommendations are movies the user genuinely rated 4 or above.

## Methods

### 1. User-Based Collaborative Filtering
Finds users with similar rating patterns using cosine similarity and recommends movies they liked. RMSE 1.063 beats the global mean baseline.

### 2. Item-Based Collaborative Filtering
Computes movie-to-movie similarity based on user rating patterns. Enter any movie title and get the most similar movies.

### 3. SVD Matrix Factorization
Decomposes the user-item rating matrix into latent factors using TruncatedSVD (50 components, 23% explained variance). Generates personalized recommendations for any user.

## Dataset

- Source: MovieLens 100k (GroupLens Research)
- 100,000 ratings from 943 users on 1,682 movies
- Rating scale: 1-5 stars
- Matrix sparsity: 93.7%
- Average rating: 3.53

## Tech Stack

Python, NumPy, pandas, scikit-learn, Matplotlib, Seaborn, Gradio

## How to Run

1. Install dependencies:
   pip install numpy pandas scikit-learn matplotlib seaborn gradio requests

2. Run all cells in Recommendation_System.ipynb

3. Dataset downloads automatically from GroupLens

## Key Findings

- Item-based CF produces intuitive recommendations: Star Wars -> Return of the Jedi, Empire Strikes Back
- User-based CF outperforms the global mean baseline on RMSE
- SVD achieves 30.6% Precision@10 -- 3 in 10 recommendations are genuinely liked
- 93.7% matrix sparsity is typical for real-world recommendation problems


## Gradio Interface Demo (HuggingFace Space)
- https://huggingface.co/spaces/NigelTaruvinga/movie-recommendation-system
