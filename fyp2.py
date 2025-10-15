
#!/usr/bin/env python3
"""
dos_detection.py
----------------
Enhanced DoS Attack Detection System.

Models:
  • Random Forest (baseline)
  • Feedforward Neural Network (Keras)
  • LSTM Neural Network (Keras)

Features:
  • Auto feature detection
  • SMOTE balancing
  • ROC & AUC visualization
  • Modular design for reuse
  • Saves models and metrics

Author: Samran Abbas (Final Year Project)
For research and defensive cybersecurity use only.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    classification_report, roc_curve, auc
)
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import joblib

# Keras / TensorFlow
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# -----------------------
# Configuration
# -----------------------
TRAIN_PATH = "data/train.csv"
TEST_PATH  = "data/test.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)
RANDOM_STATE = 42

# -----------------------
# Utility Functions
# -----------------------
def load_csv_auto(path):
    """Load CSV safely."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)

def identify_feature_types(df, label_col):
    """Identify numeric and categorical columns."""
    X = df.drop(columns=[label_col])
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = X.select_dtypes(exclude=[np.number]).columns.tolist()
    return numeric, categorical

def binarize_label(s):
    """Map all attack types → 'attack', else 'normal'."""
    return np.where(s.str.lower().isin(["normal", "benign"]), "normal", "attack")

def evaluate_model(y_true, y_pred, model_name):
    """Print evaluation metrics."""
    print(f"\n=== {model_name} Evaluation ===")
    print("Accuracy :", round(accuracy_score(y_true, y_pred), 4))
    print("Precision:", round(precision_score(y_true, y_pred, pos_label="attack"), 4))
    print("Recall   :", round(recall_score(y_true, y_pred, pos_label="attack"), 4))
    print("F1 Score :", round(f1_score(y_true, y_pred, pos_label="attack"), 4))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
    print("Classification Report:\n", classification_report(y_true, y_pred))
    print("-" * 60)

# -----------------------
# Data Loading
# -----------------------
df_train = load_csv_auto(TRAIN_PATH)
df_test = load_csv_auto(TEST_PATH) if os.path.exists(TEST_PATH) else None

label_col = df_train.columns[-1]
df_train[label_col] = binarize_label(df_train[label_col].astype(str))
if df_test is not None:
    df_test[label_col] = binarize_label(df_test[label_col].astype(str))

# Identify features
numeric_cols, categorical_cols = identify_feature_types(df_train, label_col)
print("Numeric columns:", numeric_cols)
print("Categorical columns:", categorical_cols)

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse=False), categorical_cols)
])

X = df_train.drop(columns=[label_col])
y = df_train[label_col].values
if df_test is not None:
    X_test = df_test.drop(columns=[label_col])
    y_test = df_test[label_col].values
else:
    X, X_test, y, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

print("Fitting preprocessor...")
preprocessor.fit(X)
X_train = preprocessor.transform(X)
X_test = preprocessor.transform(X_test)

# Balance classes with SMOTE
print("Class balance before SMOTE:", pd.Series(y).value_counts().to_dict())
sm = SMOTE(random_state=RANDOM_STATE, n_jobs=-1)
X_bal, y_bal = sm.fit_resample(X_train, y)
print("Class balance after SMOTE:", pd.Series(y_bal).value_counts().to_dict())

# -----------------------
# 1️⃣ Random Forest
# -----------------------
rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_bal, y_bal)
y_pred_rf = rf.predict(X_test)
evaluate_model(y_test, y_pred_rf, "Random Forest")
joblib.dump(rf, os.path.join(MODEL_DIR, "rf_model.joblib"))

# -----------------------
# 2️⃣ Feedforward Neural Network
# -----------------------
le = LabelEncoder()
y_bal_enc = le.fit_transform(y_bal)
y_test_enc = le.transform(y_test)

def build_ffnn(input_dim):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

ffnn = build_ffnn(X_bal.shape[1])
early_stop = callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
history = ffnn.fit(X_bal, y_bal_enc, validation_split=0.2, epochs=40, batch_size=256, verbose=2, callbacks=[early_stop])

y_pred_prob = ffnn.predict(X_test).ravel()
y_pred_nn = (y_pred_prob >= 0.5).astype(int)
evaluate_model(y_test_enc, y_pred_nn, "Feedforward NN")
ffnn.save(os.path.join(MODEL_DIR, "ffnn_model.h5"))

# -----------------------
# 3️⃣ LSTM Model (for sequential / time-dependent features)
# -----------------------
# Reshape data for LSTM: [samples, timesteps, features]
X_lstm = np.expand_dims(X_bal, axis=1)
X_test_lstm = np.expand_dims(X_test, axis=1)

def build_lstm(input_shape):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

lstm = build_lstm((1, X_bal.shape[1]))
history_lstm = lstm.fit(X_lstm, y_bal_enc, validation_split=0.2, epochs=30, batch_size=128, verbose=2, callbacks=[early_stop])

y_pred_prob_lstm = lstm.predict(X_test_lstm).ravel()
y_pred_lstm = (y_pred_prob_lstm >= 0.5).astype(int)
evaluate_model(y_test_enc, y_pred_lstm, "LSTM Network")
lstm.save(os.path.join(MODEL_DIR, "lstm_model.h5"))

# -----------------------
# ROC Curve (All Models)
# -----------------------
plt.figure(figsize=(7,6))

# Random Forest ROC
rf_probs = rf.predict_proba(X_test)[:, 1]
fpr_rf, tpr_rf, _ = roc_curve((y_test == "attack").astype(int), rf_probs)
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC={auc(fpr_rf, tpr_rf):.3f})")

# FFNN ROC
fpr_nn, tpr_nn, _ = roc_curve(y_test_enc, y_pred_prob)
plt.plot(fpr_nn, tpr_nn, label=f"FFNN (AUC={auc(fpr_nn, tpr_nn):.3f})")

# LSTM ROC
fpr_lstm, tpr_lstm, _ = roc_curve(y_test_enc, y_pred_prob_lstm)
plt.plot(fpr_lstm, tpr_lstm, label=f"LSTM (AUC={auc(fpr_lstm, tpr_lstm):.3f})")

plt.plot([0,1],[0,1],'--',color='gray')
plt.title("ROC Curve - DoS Attack Detection")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "roc_curve_all.png"))
print("Saved ROC Curve as roc_curve_all.png")

# -----------------------
# Save preprocessing objects
# -----------------------
joblib.dump(preprocessor, os.path.join(MODEL_DIR, "preprocessor.joblib"))
joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.joblib"))

print("\n✅ All models and preprocessing objects saved in 'models/' folder.")
print("✅ Training complete. ROC and metrics available.")
