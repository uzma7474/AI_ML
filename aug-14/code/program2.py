from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

import numpy as np
import torch
import torch.nn as nn
import pandas as pd
import os

## section 0: configuration

# data to hold the movies dataset
DATA_DIRECTORY = "./data/ml-1m"

# define the batch_size
BATCH_SIZE = 1024

# define the epochs
EPOCHS = 5

# learning rate
learning_rate = 0.0001

# embedding dimension
EMBEDDING_DIM = 32

device = ''
if torch.cuda.is_available():
    device = 'cuda'
elif torch.backends.mps.is_available():
    device = 'mps'
else:
    device = 'cpu'

print(f"using device = {device}")
print('-' * 80)

## section 1: load the dataset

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

## section 2: generate internal IDs from ratings dataset
# - used to generate embeddings (user_to_index)
# - used while inferencing (index_to_user)

# find the uniques userIDs and movieIDs
user_ids = ratings['user_id'].unique()
movie_ids = ratings['movie_id'].unique()

# build a dictionary for mapping user_ids
user_to_index = {user_id: index for index, user_id in enumerate(user_ids)}
index_to_user = {index: user_id for index, user_id in enumerate(user_ids)}

# build a dictionary for mapping movie_ids
movie_to_index = {movie_id: index for index, movie_id in enumerate(movie_ids)}
index_to_movie = {index: movie_id for index, movie_id in enumerate(movie_ids)}

# merge the user_index and movie_index in the ratings dataset
ratings['user_index'] = ratings['user_id'].map(user_to_index)
ratings['movie_index'] = ratings['movie_id'].map(movie_to_index)

print(f"colums = {ratings.columns}")
print('-' * 80)

# calculate lengths 
num_users = len(user_to_index)
num_movies = len(movie_to_index)

# get the total count
print(f"# unique users  = {num_users}")
print(f"# unique movies = {num_movies}")
print('-' * 80)

## section3: generate train and test dataset

train_data, test_data = train_test_split(ratings, test_size=0.2, random_state=42)
print(f"training dataset length = {len(train_data)}")
print(f"testing dataset length  = {len(test_data)}")
print('-' * 80)

## section4: create pytorch dataset

class MoviesDataset(Dataset):
    def __init__(self, dataframe):
        super().__init__()

        # get the user_ids in tensor
        self.users = torch.tensor(
            dataframe['user_index'].values, dtype=torch.long)

        # get the movie_ids in tensor
        self.movies = torch.tensor(
            dataframe['movie_index'].values, dtype=torch.long)

        # get the ratings in tensor
        self.ratings = torch.tensor(
            dataframe['ratings'].values, dtype=torch.float32
        )
    def __len__(self):
        # get the length of the data
        return len(self.ratings)

    def __getitem__(self, index):
        # get the data at the required index position
        return (self.users[index], self.movies[index], self.ratings[index])
    
# create the training and testing datasets
train_dataset = MoviesDataset(train_data)
test_dataset = MoviesDataset(test_data)

# create training and testing loaders
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

## section5: define the NN model for collaborative recommendation

class RecommendationModel(nn.Module):
    def __init__(self, num_users, num_movies, embedding_dim=EMBEDDING_DIM):
        super().__init__()

        # create the embeddings layer for users and movies
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.movie_embedding = nn.Embedding(num_movies, embedding_dim)

        # define the sequential model
        self.netword = nn.Sequential(
            # linear layer
            nn.Linear(embedding_dim * 2, 128),

            # set activation function
            nn.ReLU(),

            # dropout to reduce the overfitting of the model
            nn.Dropout(0.2),

            # linear layer
            nn.Linear(128, 64),

            # set activation function
            nn.ReLU(),

            # dropout to reduce the overfitting of the model
            nn.Dropout(0.2),

            # linear layer
            nn.Linear(64, 32),

            # set activation function
            nn.ReLU(),

            # linear layer
            nn.Linear(32, 1)
        )

    def forward(self, user_ids, movie_ids):
        # get the embeddings for user_ids
        user_vector = self.user_embedding(user_ids)

        # get the embeddings for movie_ids
        movie_vector = self.movie_embedding(movie_ids)

        # create a single tensor to combine both user_vector and movie_vector
        x = torch.cat([user_vector, movie_vector], dim=1)

        # pass the independent variable (x) to the sequential model
        output = self.netword(x)

        # squeeze the dimension of output
        return output.squeeze()

## section6: create the model and define hyperparameters

# create the model
model = RecommendationModel(num_users, num_movies)

# move the model to the device
model = model.to(device)

# loss function
loss_function = nn.MSELoss()

# optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

## section 7: train the model

print('training started...')

# enable the model training flag
model.train()

for epoch in range(EPOCHS):
    # capature the total loss
    total_loss = 0

    # train the model batch by batch
    for users_batch, movies_batch, ratings_batch in train_loader:
        # move the data to the device
        users_batch = users_batch.to(device)
        movies_batch = movies_batch.to(device)
        ratings_batch = ratings_batch.to(device)

        # forward propagation
        predictions = model(users_batch, movies_batch)

        # calculate the loss
        loss = loss_function(predictions, ratings_batch)

        # reset the gradients
        optimizer.zero_grad()

        # backpropagation
        loss.backward()

        # udpate the parameters
        optimizer.step()

        # capture the loss 
        total_loss += loss.item()

    print(f"- epoch = {epoch}, loss = {total_loss}")

print('training stopped')
print('-' * 80)

# save the model
torch.save({
    "model_state_dictionary": model.state_dict(),
    "num_users": num_users,
    "num_movies": num_movies,
    "embedding_dimensions": EMBEDDING_DIM,
    "user_to_index": user_to_index,
    "movie_to_index": movie_to_index
}, "recommendation_model.pth")


# recommend 10 movies to a user
def recommend_movies_to_user(original_user_id, top_k=10):

    # check if the original user id exists
    if original_user_id not in user_to_index:
        print("enter correct user id")
        return

    # convert the original user id to internal id
    user_index = user_to_index[original_user_id]

    # find the movies user already has watched 
    watched_movies = set(ratings[ratings['user_id'] == original_user_id]['movie_id'])

    # create the cadidate movie set
    candidate_movie_indices = []
    candidate_movie_ids = []

    # find all the movies
    for movie_index, movie_id in index_to_movie.items():
        # find the movies user has not yet watched
        if movie_id not in watched_movies:
            candidate_movie_ids.append(movie_id)
            candidate_movie_indices.append(movie_index)

    # create user tensor
    user_tensor = torch.tensor(
        [user_index] * len(candidate_movie_indices), 
        dtype=torch.long).to(device)

    # create movie tensor
    movie_tensor = torch.tensor(
        candidate_movie_indices, 
        dtype=torch.long).to(device)

    # enable the eval model
    model.eval()

    # disable learning
    with torch.no_grad():
        # predict the ratings of unwatched movies
        predictions = model(user_tensor, movie_tensor)

    # get the prediction values
    predictions = predictions.cpu().numpy()

    # find the top_k values
    top_indices = np.argsort(predictions)[::-1][:top_k]

    # find the actual movie ids
    recommended_movie_ids = [candidate_movie_ids[index] for index in top_indices]

    # get the ratings generated by the model
    # recommended_ratings = [predictions[index] for index in top_indices]

    # get the movie information
    recommendation_df = movies[
        movies['movie_id'].isin(recommended_movie_ids)
    ]

    print(recommendation_df)

recommend_movies_to_user(5)