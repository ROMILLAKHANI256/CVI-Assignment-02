import pandas as pd
import numpy as np
import joblib

# =====================
# LOAD SCALER + MODEL
# =====================

scaler = joblib.load("Assignment2\\Q2\\mnist_scaler.z")
model  = joblib.load("Assignment2\\Q2\\mnist_logistic_model.z")

# =====================
# LOAD TEST DATA
# =====================

test_df = pd.read_csv("Assignment2\\Q2\\mnist_test.csv")

# First column is the label (same as in Q2_train.py)
TEST_LABEL_COL = test_df.columns[0]

X_test = test_df.drop(columns=[TEST_LABEL_COL]).values
y_test = test_df[TEST_LABEL_COL].values

# Apply same scaling
X_test = scaler.transform(X_test)

# =====================
# SHOW PREDICTIONS FOR A FEW SAMPLES
# =====================

for i in range(5):
    x_sample = X_test[i].reshape(1, -1)
    pred = model.predict(x_sample)[0]
    print(f"Sample {i}: True={y_test[i]}, Pred={pred}")
