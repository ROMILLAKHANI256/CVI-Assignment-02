import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib

# =====================
# LOAD DATA
# =====================

train_df = pd.read_csv("Assignment2\\Q2\\mnist_train.csv")
test_df  = pd.read_csv("Assignment2\\Q2\\mnist_test.csv")

print("Train columns:", train_df.columns.tolist())
print("Test columns :", test_df.columns.tolist())

# In your files:
# - first column of train_df ('5') is the label
# - first column of test_df  ('7') is the label
TRAIN_LABEL_COL = train_df.columns[0]  # '5'
TEST_LABEL_COL  = test_df.columns[0]   # '7'

# Features and labels
X_train = train_df.drop(columns=[TRAIN_LABEL_COL]).values
y_train = train_df[TRAIN_LABEL_COL].values

X_test = test_df.drop(columns=[TEST_LABEL_COL]).values
y_test = test_df[TEST_LABEL_COL].values

# =====================
# SCALE FEATURES
# =====================

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test  = sc.transform(X_test)

# =====================
# MODEL: LOGISTIC REGRESSION
# =====================

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# =====================
# EVALUATE
# =====================

predictions = model.predict(X_test)
acc = accuracy_score(y_test, predictions)
print(f"MNIST Logistic Regression Accuracy = {acc*100:.2f}%")

# =====================
# SAVE MODEL + SCALER
# =====================

joblib.dump(model, "Assignment2\\Q2\\mnist_logistic_model.z")
joblib.dump(sc, "Assignment2\\Q2\\mnist_scaler.z")
