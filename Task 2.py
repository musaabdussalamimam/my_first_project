# Task 2: Logistic Regression: Breast Cancer Classification

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, precision_score,
                             recall_score, f1_score,
                             roc_auc_score, roc_curve, classification_report)

# Load & Inspect Data
data = load_breast_cancer()
X, y = data.data, data.target

# Inspect Data
print("Data Inspection")
print(f"Dataset Shape: {X.shape}")
print(f"Missing values: {np.isnan(X).sum()}")
# In sklearn, target 0 = malignant, 1 = benign
malignant_count = np.sum(y == 0)
benign_count = np.sum(y == 1)
print(f"Class Balance: {malignant_count} malignant, {benign_count} benign\\n")

# Preprocess & Split
# Split into 80% train and 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Standardize features (fit ONLY on training data to prevent data leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model Training
# Train a Logistic Regression classifier (max_iter increased to ensure convergence)
clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_train_scaled, y_train)

# Evaluation Metrics
# Get predictions and probabilities for the positive class (benign = 1)
y_pred = clf.predict(X_test_scaled)
y_proba = clf.predict_proba(X_test_scaled)[:, 1]

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix")
print(cm)

# Unpack confusion matrix (Note: Target 0 = Malignant/Negative, Target 1 = Benign/Positive)
# For this dataset: 0 = Malignant, 1 = Benign
true_malignant, false_benign, false_malignant, true_benign = cm.ravel()

print(f"True Malignant (Correctly caught cancer): {true_malignant}")
print(f"False Benign (Missed cancer): {false_benign}")
print(f"False Malignant (False alarm): {false_malignant}")
print(f"True Benign (Correctly cleared): {true_benign}")
print(f"True Positives (Benign correctly identified): {tp}")
print(f"True Negatives (Malignant correctly identified): {tn}")
print(f"False Positives (Malignant incorrectly identified as Benign): {fp}")
print(f"False Negatives (Benign incorrectly identified as Malignant): {fn}\\n")

# Metrics
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

print("Evaluation Metrics")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")
print(f"ROC-AUC:   {auc:.4f}\\n")

print("Detailed Classification Report")
print(classification_report(y_test, y_pred, target_names=["Malignant (0)", "Benign (1)"]))

# Plot ROC-AUC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {auc:.3f})')
plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) - Breast Cancer')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()