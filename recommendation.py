import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Sample user-movie ratings
data = {
    'Toy Story':  [5, 4, 0, 0],
    'Avengers':   [4, 5, 0, 0],
    'Inception':  [3, 0, 5, 4],
    'Matrix':     [0, 2, 4, 5],
    'Titanic':    [0, 0, 5, 4]
}
users = ['A', 'B', 'C', 'D']
df = pd.DataFrame(data, index=users)

def recommend_movies(user_name, df, top_n=2):
    if user_name not in df.index:
        print("User not found.")
        return

    # Compute similarity between users
    user_sim = cosine_similarity(df)
    sim_df = pd.DataFrame(user_sim, index=df.index, columns=df.index)

    # Get similar users
    similar_users = sim_df[user_name].sort_values(ascending=False)[1:]

    # Weighted ratings from similar users
    weighted_scores = pd.Series(0, index=df.columns, dtype=float)
    sim_sums = pd.Series(0, index=df.columns, dtype=float)

    for other_user, similarity in similar_users.items():
        ratings = df.loc[other_user]
        weighted_scores += ratings * similarity
        sim_sums += (ratings > 0) * similarity

    # Avoid division by zero
    sim_sums[sim_sums == 0] = 1
    predicted_ratings = weighted_scores / sim_sums

    # Remove already rated items
    unrated = df.loc[user_name] == 0
    recommendations = predicted_ratings[unrated].sort_values(ascending=False)

    return recommendations.head(top_n)

# Example
if __name__ == "__main__":
    print("User ratings:")
    print(df)
    print("\nRecommendations for User A:")
    print(recommend_movies('A', df))
