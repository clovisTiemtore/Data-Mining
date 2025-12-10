import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.tree import plot_tree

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

knn = RandomForestClassifier(n_estimators=5)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)
print(accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

rf = RandomForestClassifier(n_estimators=5, max_depth=3)
rf.fit(X_train, y_train)

plt.figure(figsize=(20, 10))
plot_tree(
    rf.estimators_[0],
    feature_names=X.columns,
    class_names=["0", "1", "2", "3"],
    filled=True,
    rounded=True,
    fontsize=8
)
plt.show()
