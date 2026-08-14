import urllib.request
import os
import zipfile

# url to download the 1m movielense dataset
DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"

# data to hold the movies dataset
DATA_DIRECTORY = "./data"

# file name to download
ZIP_FILE = os.path.join(DATA_DIRECTORY, "ml-1m.zip")

# create data directory if it does not exist
os.makedirs(DATA_DIRECTORY, exist_ok=True)

print("downloading dataset started...")

# download the file from dataset url
urllib.request.urlretrieve(DATASET_URL, ZIP_FILE)

print("downloading dataset finished...")
print("extracting dataset ...")

# unzip the dataset file
with zipfile.ZipFile(ZIP_FILE, "r") as file:
    file.extractall(DATA_DIRECTORY)

print("extracted dataset")