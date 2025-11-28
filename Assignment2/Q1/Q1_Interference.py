import cv2
import numpy as np
import joblib
from keras.models import load_model

# Load model and label encoder
model = load_model("Assignment2\\Q1\\cats_dogs_cnn.h5")
le = joblib.load("Assignment2\\Q1\\cats_dogs_label_encoder.z")

# test image path: put some jpgs into Q1/test/
img = cv2.imread("Assignment2\\Q1\\dog_internet.jpeg")   # change filename as needed

image = cv2.resize(img, (32, 32))
image = image / 255.0
image = np.expand_dims(image, axis=0)     # shape (1, 32, 32, 3)

probs = model.predict(image)[0]
idx = np.argmax(probs)
pred_label = le.inverse_transform([idx])[0]
conf = probs[idx]

print(f"Prediction: {pred_label}, confidence={conf:.2f}")

cv2.putText(img, f"{pred_label}: {conf:.2f}", (20, 40),
            cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2)

cv2.imshow("Prediction", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
