import numpy as np
import cv2
import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from keras.utils import to_categorical
from keras import layers, Sequential
import matplotlib.pyplot as plt
import joblib

# =====================
# DATA LOADING
# Folder structure (inside Assignment2):
# Q1/train/cat/*.jpg
# Q1/train/dog/*.jpg
# =====================

data_list = []
label_list = []

for i, address in enumerate(glob.glob("Assignment2\\Q1\\train\\*\\*.jpg")):
    img = cv2.imread(address)
    if img is None:
        continue
    img = cv2.resize(img, (32, 32))
    img = img / 255.0
    data_list.append(img)

    # path: Assignment2\Q1\train\cat\image.jpg
    # split -> ['Assignment2', 'Q1', 'train', 'cat', 'image.jpg']
    label = address.split("\\")[3]
    label_list.append(label)

    if i % 200 == 0:
        print(f"[INFO] {i} images processed!")

X = np.array(data_list)
y = np.array(label_list)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

le = LabelEncoder()
y_train = le.fit_transform(y_train)
y_test = le.transform(y_test)

y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# =====================
# MODEL (CNN like fire_detection_NN-2)
# =====================

model = Sequential([
    layers.Conv2D(8, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.MaxPool2D((2, 2)),
    layers.Conv2D(16, (3, 3), activation='relu'),
    layers.MaxPool2D((2, 2)),
    layers.Flatten(),
    layers.Dense(10, activation='relu'),
    layers.Dense(8, activation='relu'),
    layers.Dense(2, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

H = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=10
)

# =====================
# SAVE MODEL + LABEL ENCODER
# =====================

model.save("Assignment2\\Q1\\cats_dogs_cnn.h5")
joblib.dump(le, "Assignment2\\Q1\\cats_dogs_label_encoder.z")

# =====================
# PLOTS (optional)
# =====================
plt.plot(H.history['accuracy'], label='train acc')
plt.plot(H.history['val_accuracy'], label='val acc')
plt.plot(H.history['loss'], label='train loss')
plt.plot(H.history['val_loss'], label='val loss')
plt.legend()
plt.show()
