# # Breast Cancer Classification Using an Artificial Neural Network (ANN)
# **Objective:** classify breast tumours as Malignant or Benign from 30 cell nucleus measurements.
# 
# ## 1. Environment Setup
# If a library is missing, run: `pip install tensorflow numpy pandas matplotlib scikit-learn`

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay, classification_report,
                             accuracy_score, precision_score, recall_score, f1_score)

# Fixed seed so that results are repeatable
tf.keras.utils.set_random_seed(42)

# ## 2. Dataset Loading

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")   # 0 = Malignant, 1 = Benign

# ## 3. Data Exploration

print("First five records:")
print(X.head())
print("Rows and columns:", X.shape)
print("\nFeature names:")
for i, name in enumerate(data.feature_names, 1):
    print(f"{i:2d}. {name}")
print("\nTarget classes: 0 =", data.target_names[0], ", 1 =", data.target_names[1])
print("\nClass counts:")
print(y.map({0: "Malignant", 1: "Benign"}).value_counts())
print("\nMissing values:", X.isnull().sum().sum())

# **Input:** 30 numeric features (mean, standard error and worst value of 10 nucleus properties such as radius, texture and area).
# **Output:** tumour class (0 = Malignant, 1 = Benign).
# 
# ## 4. Data Preprocessing

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # fit on training data only
X_test_scaled = scaler.transform(X_test)        # reuse the same scaling

print("Training samples:", X_train.shape[0])
print("Testing samples :", X_test.shape[0])

# ## 5. ANN Model Development

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(30,)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])
model.summary()

# ## 6. Model Compilation and Training

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
history = model.fit(X_train_scaled, y_train, epochs=30, batch_size=16,
                    validation_split=0.2, verbose=2)

# ## 7. Model Evaluation

train_loss, train_acc = model.evaluate(X_train_scaled, y_train, verbose=0)
test_loss, test_acc = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"Training accuracy: {train_acc:.4f}   Training loss: {train_loss:.4f}")
print(f"Testing accuracy : {test_acc:.4f}   Testing loss : {test_loss:.4f}")

y_prob = model.predict(X_test_scaled, verbose=0).ravel()
y_pred = (y_prob >= 0.5).astype(int)

results = pd.DataFrame({"Actual": y_test.values, "Probability_Benign": y_prob.round(4),
                        "Predicted": y_pred})
print(results.head(10))

# ## 8. Performance Analysis

cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix:\n", cm)
ConfusionMatrixDisplay(cm, display_labels=["Malignant", "Benign"]).plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.show()

print(classification_report(y_test, y_pred, target_names=["Malignant", "Benign"], digits=4))

# Malignant (label 0) is treated as the positive class, since it is the disease
print(f"Accuracy             : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision (Malignant): {precision_score(y_test, y_pred, pos_label=0):.4f}")
print(f"Recall (Malignant)   : {recall_score(y_test, y_pred, pos_label=0):.4f}")
print(f"F1-score (Malignant) : {f1_score(y_test, y_pred, pos_label=0):.4f}")

# ## 9. Visualization

epochs = range(1, len(history.history["accuracy"]) + 1)
plt.figure(figsize=(8, 5))
plt.plot(epochs, history.history["accuracy"], label="Training accuracy")
plt.plot(epochs, history.history["val_accuracy"], label="Validation accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# ## 10. Explanation and Results
# This project uses an ANN to classify breast tumours as Malignant or Benign using the Breast Cancer Wisconsin Diagnostic dataset (569 samples, 30 features). The data was split 80/20, and the features were standardized with a scaler fitted only on the training data to avoid data leakage.
# 
# **Architecture:** 30 inputs → 16 neurons (ReLU) → 8 neurons (ReLU) → 1 neuron (Sigmoid), 641 trainable parameters. It was trained with Adam and binary crossentropy for 30 epochs, batch size 16 and a 20% validation split.
# 
# **Results:** training accuracy was 99.12% and testing accuracy 94.74% (test loss 0.0958). Of 42 malignant tumours, 41 were detected and 1 was missed. Of 72 benign tumours, 67 were correct and 5 were flagged as malignant. For the malignant class, precision was 89.13%, recall 97.62% and F1-score 93.18%.
# 
# **Analysis:** training and validation accuracy rise together, so the graph shows no clear sign of overfitting. The test accuracy is somewhat lower than the training accuracy, and with only 114 test samples each error changes it by about 0.9 points. Recall for malignant tumours matters most, because a missed cancer is more serious than a false alarm.
# 
# **Limitation:** this is an educational model and is not suitable for real medical diagnosis.
