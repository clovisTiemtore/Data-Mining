import pandas as pd

data_path = "universal_top_spotify_songs.csv"

df = pd.read_csv(data_path, low_memory=False)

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


from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report

X = df[["daily_rank", "daily_movement", "weekly_movement"]]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

print(classification_report(y_test, y_pred))