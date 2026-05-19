import os
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pickle

IMG_SIZE = (64, 64)
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

def load_images(folder_path, label):
    images = []
    labels = []

    if not os.path.exists(folder_path):
        print("Folder not found:", folder_path)
        return images, labels

    for file_name in os.listdir(folder_path):
        if not file_name.lower().endswith(VALID_EXTENSIONS):
            continue

        image_path = os.path.join(folder_path, file_name)

        try:
            img = Image.open(image_path).convert("L")
            img = img.resize(IMG_SIZE)

            img_array = np.array(img).flatten() / 255.0

            images.append(img_array)
            labels.append(label)

        except Exception as e:
            print("Skipped:", image_path)
            print("Reason:", e)

    print(folder_path, "images loaded:", len(images))
    return images, labels

normal_train, normal_train_labels = load_images("dataset/train/normal", 0)
disease_train, disease_train_labels = load_images("dataset/train/disease", 1)

normal_test, normal_test_labels = load_images("dataset/test/normal", 0)
disease_test, disease_test_labels = load_images("dataset/test/disease", 1)

X_train = np.array(normal_train + disease_train)
y_train = np.array(normal_train_labels + disease_train_labels)

X_test = np.array(normal_test + disease_test)
y_test = np.array(normal_test_labels + disease_test_labels)

if len(X_train)  ==0:
    print("Error: No training images found.")
    print("Add images inside dataset/train/normal and dataset/train/disease")
    exit()

if len(X_test)  ==0:
    print("Error: No test images found.")
    print("Add images inside dataset/test/normal and dataset/test/disease")
    exit()

if len(set(y_train)) < 2:
    print("Error: Training data needs both normal and disease images.")
    exit()

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

with open("medical_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model saved as medical_model.pkl")