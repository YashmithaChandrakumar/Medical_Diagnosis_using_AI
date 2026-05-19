import numpy as np
from PIL import Image
import pickle

IMG_SIZE = (64, 64)

with open("medical_model.pkl", "rb") as file:
    model = pickle.load(file)

def predict_image(image_path):

    image = Image.open(image_path).convert("L")

    image = image.resize(IMG_SIZE)

    image_array = np.array(image)

    image_array = image_array.flatten() / 255.0

    image_array = image_array.reshape(1, -1)

    prediction = model.predict(image_array)[0]

    if prediction  == 1:
        print("Prediction: Disease Detected")
    else:
        print("Prediction: Normal")

predict_image("sample_xray.jpg")