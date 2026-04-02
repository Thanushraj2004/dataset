import pandas as pd
from datasets import Dataset

print("Step 1: Downloading official MovieLens 100k dataset directly from the source...")
url = "http://files.grouplens.org/datasets/movielens/ml-100k/u.data"
df = pd.read_csv(url, sep='\t', names=["user_id", "movie_id", "rating", "timestamp"])

dataset = Dataset.from_pandas(df)

print(f"Original dataset size: {len(dataset)} ratings")

print("\nStep 2: Cleaning the Data (Frequency Filtering)...")
movie_counts = {}
for movie_id in dataset['movie_id']:
    movie_counts[movie_id] = movie_counts.get(movie_id, 0) + 1

dataset = dataset.filter(lambda x: movie_counts[x['movie_id']] >= 50)
print(f"Size after filtering out unpopular movies: {len(dataset)} ratings")

print("\nStep 3: Mapping IDs to Contiguous Indices...")
unique_users = sorted(list(set(dataset['user_id'])))
unique_movies = sorted(list(set(dataset['movie_id'])))

user2idx = {old_id: new_idx for new_idx, old_id in enumerate(unique_users)}
movie2idx = {old_id: new_idx for new_idx, old_id in enumerate(unique_movies)}

def encode_ids(example):
    example['user_index'] = user2idx[example['user_id']]
    example['movie_index'] = movie2idx[example['movie_id']]
    return example

dataset = dataset.map(encode_ids)

print("\nStep 4: Performing a Chronological Train/Test Split...")
dataset = dataset.sort("timestamp")

split_dataset = dataset.train_test_split(test_size=0.2, shuffle=False)

print("\nStep 5: Formatting for PyTorch and Saving...")
columns_to_keep = ['user_index', 'movie_index', 'rating']
columns_to_remove = [col for col in split_dataset['train'].column_names if col not in columns_to_keep]

split_dataset = split_dataset.remove_columns(columns_to_remove)

split_dataset.set_format("torch")

split_dataset.save_to_disk("./processed_movielens_data")

print("\nSuccess! Data saved to './processed_movielens_data'")
print(f"Train set: {len(split_dataset['train'])} ratings")
print(f"Test set:  {len(split_dataset['test'])} ratings")