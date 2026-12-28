# Netflix Movie Recommendation System

This is my unsupervised learning project. I built a movie recommender like Netflix using the MovieLens 100K dataset (943 users, 1,682 movies, 100,000 ratings).

I used three methods:
- **Collaborative filtering (SVD):** recommends movies that similar users liked
- **Content-based filtering:** recommends movies with similar genres
- **Hybrid:** a mix of both

I also made a small web app where you rate some movies and get recommendations.



## Files

| File | What it is |
|---|---|
| `Movie_Recommendation_System.ipynb` | Full project with code and explanations |
| `Movie_Recommendation_Report.pdf` | PDF report of the analysis |
| `app.py` | Web app (Flask) |
| `model.pkl` | Trained model used by the web app |
| `data/Movie_Ratings.xlsx` | Dataset |

## How to run

1. Install Python, then install the libraries:
```
pip install -r requirements.txt
```
2. Open the notebook:
```
jupyter notebook Movie_Recommendation_System.ipynb
```
3. To start the web app:
```
python app.py
```
Then open  https://movie-recommender-x5r8.onrender.com/  in the browser.

You can also run the notebook on Google Colab. Upload the notebook and the dataset file.

## What I did

1. **Loaded and explored the data** (missing values, ratings, genres, sparsity)
2. **Cleaned the data:**
   - removed 2 movies with no genre or title
   - merged 18 movies that were listed twice
   - removed movies with fewer than 10 ratings and users with fewer than 20
   - kept 97.4% of the ratings (100,000 to 97,409)
3. **Built the user-movie matrix** and subtracted each user's average rating
4. **Trained SVD** and chose the number of factors (k = 10) by testing different values
5. **Made recommendations** for existing users and for a new user
6. **Built the content-based model** using genres
7. **Built the hybrid model** (60% collaborative + 40% content)
8. **Made a Flask web app**

## Results

I hid 20% of the ratings and checked how well the model predicts them (RMSE, lower is better).

| Model | RMSE |
|---|---|
| Average rating of each user (baseline) | 1.0391 |
| SVD (k = 10) | **0.9797** |

SVD is better than the baseline.

## Limitations

- I picked k using the same test set, so the result is a little optimistic
- The hybrid weights (0.6 and 0.4) were chosen by hand
- Content-based filtering only uses genres
- The data is old (1990s)

## Dataset

MovieLens 100K from GroupLens. Harper and Konstan (2015), *The MovieLens Datasets: History and Context*, ACM TiiS.

