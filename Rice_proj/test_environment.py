
import sys
import numpy as np
import pandas as pd
import cv2
import skimage
import sklearn
import matplotlib
import joblib
import PIL
import streamlit

print("===== RICE ML ENVIRONMENT CHECK =====")

print("Python:", sys.version)
print("Python location:", sys.executable)

print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("OpenCV:", cv2.__version__)
print("Scikit-image:", skimage.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Joblib:", joblib.__version__)
print("Pillow:", PIL.__version__)
print("Streamlit:", streamlit.__version__)

print("\nAll libraries imported successfully!")
