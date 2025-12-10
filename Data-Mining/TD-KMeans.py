from PIL import Image
from IPython.display import display

im = Image.open("../Emphysema_H_and_E.jpg")
display(im)
#im.show()

import numpy as np
rgb = np.array(im.convert("RGB").getdata())

def euc_dist(a,b):
  return np.linalg.norm(a-b)

print("euclidean distance = ",euc_dist(rgb[0],rgb[1]))

def average(points):
  # Votre code ici
  return 0

print(average([rgb[0],rgb[1],rgb[2]]))

