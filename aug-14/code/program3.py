import numpy as np
import pandas as pd
import os

# data to hold the movies dataset
DATA_DIRECTORY = "./data/ml-1m"

# set the file locations
ratings_file = os.path.join(DATA_DIRECTORY, "ratings.dat")
users_file = os.path.join(DATA_DIRECTORY, "users.dat")
movies_file = os.path.join(DATA_DIRECTORY, "movies.dat")

# load the ratings data
ratings = pd.read_csv(
    ratings_file, sep="::", engine="python",
    names= ["user_id", "movie_id", "ratings", "timestamp"]
)

# load the movies data
movies = pd.read_csv(
    movies_file, sep="::", engine="python",
    names=["movie_id", "title", "genres"],
    encoding="latin-1"
)

# load the users data
users = pd.read_csv(
    users_file, sep="::", engine="python",
    names=["user_id", "gender", "age", "occupation", "zip_code"]
)

print(f"Users  = {users.shape}")
print(f"Movies  = {movies.shape}")
print(f"Ratings  = {ratings.shape}")
print('-' * 80)

# get the ratings for user 5
movie_ids = ratings[ratings['user_id'] == 5]['movie_id']

# find the movie names watched by user 5
print(movies[movies['movie_id'].isin(movie_ids)])