import pandas as pd

# Load data
train = pd.read_csv("data/train_hp.csv")
test = pd.read_csv("data/test_hp.csv")

print("Train shape:", train.shape)
print("Test shape:", test.shape)

print("\nColumns:")
print(train.columns)

print("\nFirst rows:")
print(train.head())