import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

df = pd.read_csv('iris.csv', header=0)
mask = np.random.rand(len(df)) < 0.8
df_train = df[mask]
df_test = df[~mask]

def plotdata(df, title):
  subset = df[df['species'] == 'setosa']
  plt.scatter(subset['sepal_length'], subset['sepal_width'], label='setosa')

  subset = df[df['species'] == 'versicolor']
  plt.scatter(subset['sepal_length'], subset['sepal_width'], label='versicolor')

  subset = df[df['species'] == 'virginica']
  plt.scatter(subset['sepal_length'], subset['sepal_width'], label='virginica')

  plt.xlabel('sepal_length')
  plt.ylabel('sepal_width')
  plt.title(title)
  plt.legend()
  plt.show()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

df = pd.read_csv('iris.csv', header=0)
mask = np.random.rand(len(df)) < 0.8
df_train = df[mask]
df_test = df[~mask]

def predict(row):
    if (row['sepal_length'] < 5.2) :
        return 'setosa'
    else :
        return 'versicolor/virginica'

df_test["prediction"] = df_test.apply(predict, axis=1)
result = confusion_matrix(df_test["species"], df_test["prediction"])

print(result)

clas = classification_report(df_test["species"], df_test["prediction"])
print(clas)

plt.axvline(x=5.2, color="red", linestyle="--")
