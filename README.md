# 🎬 CineMatch: Movie Recommendation System

A recommender system built on the MovieLens dataset (100K ratings, 610 users, about 9.7K movies), deployed as a web app.

🔗 Live demo: https://cinenova01.streamlit.app/

![App screenshot](assets/screenshot.png)

## Problem
Given a user's past ratings, recommend movies they are likely to rate 4 or higher. The data is 98.3% sparse, and a few popular movies receive most of the ratings.

## Approach
1. EDA: sparsity, long-tail popularity, rating distribution.
2. Time-based split: each user's oldest 80% of ratings for training, newest 20% for testing. A validation set carved out of train was used for tuning, so the test set was scored once.
3. Models: popularity baseline, content-based (genres + popularity), item-based CF, SVD matrix factorization, neural CF (PyTorch), and an SVD + NCF hybrid.
4. Metrics: Precision@10, Recall@10 and NDCG@10. A movie counts as relevant if the user rated it 4 or higher.

## Results (held-out test set)

| Model | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|
| Popularity | 0.0565 | 0.0510 | 0.0743 |
| Item-based CF | 0.0844 | 0.0843 | 0.1060 |
| Neural CF | 0.0724 | 0.0714 | 0.0900 |
| SVD + NCF hybrid | 0.0895 | 0.0892 | 0.1154 |
| **SVD (20 factors)** | **0.0898** | **0.0896** | **0.1161** |

## Key findings
- SVD improved NDCG@10 by about 56% over the popularity baseline (0.116 vs 0.074).
- Genre-only content filtering performed poorly (Precision@10 = 0.004). Filtering rare movies and blending in popularity helped, but it stayed below collaborative methods.
- Neural CF underperformed SVD, likely because the dataset is small. Simpler factorization generalized better.
- The hybrid gave no gain over SVD on the test set, so the simpler SVD model was chosen.
- Results come from a single run with fixed seeds, so small differences are within noise.

## Cold start
A new user picks a few movies they like. Those picks are projected into SVD's latent space to produce recommendations, with no retraining.

## Limitations
- Only "liked" (4+) ratings are used, not the full rating scale.
- Recommendations lean toward popular movies.
- Small dataset, so results may not transfer to larger ones.

## Run locally
bash
git clone https://github.com/Pritisundar23/movie-recommender.git
cd movie-recommender
pip install -r requirements.txt
streamlit run app/app.py

To reproduce the experiments, download MovieLens 'ml-latest-small' from grouplens.org into 'data/', install 'requirements-dev.txt', and run 'notebooks/01_eda.ipynb'.

## Tech stack
Python, pandas, NumPy, scikit-learn, PyTorch, Streamlit

## Author
Pritisundar Nayak · [LinkedIn](https://www.linkedin.com/in/pritisundar-nayak/)