from sklearn.model_selection import GridSearchCV
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

df=pd.read_csv("universal_top_spotify_songs.csv")

def popularity_to_class(x):
    if x<40:
        return 0
    elif x<70:
        return 1
    elif x<80:
        return 2
    else:
        return 3

df["label"]=df["popularity"].apply(popularity_to_class)


X = df[["daily_rank", "daily_movement", "weekly_movement"]]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
