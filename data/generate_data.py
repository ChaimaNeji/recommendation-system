"""Generate a sample ratings dataset for testing."""
import csv
import random

random.seed(42)

users = range(1, 51)       # 50 users
items = range(1, 101)      # 100 items (movies)
ratings = []

for user in users:
    # Each user rates between 10 and 30 items
    rated_items = random.sample(list(items), random.randint(10, 30))
    for item in rated_items:
        rating = round(random.uniform(1, 5) * 2) / 2  # ratings: 0.5 to 5.0
        ratings.append((user, item, rating))

with open("ratings.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["userId", "movieId", "rating"])
    writer.writerows(ratings)

print(f"Generated {len(ratings)} ratings.")
