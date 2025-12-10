"""
NETWORK INTRUSION DETECTION WITH EXPLAINABILITY ANALYSIS
=========================================================
Using UNSW-NB15 Dataset (15,000 samples)
Course: Deep Learning 6011-03
Team: Shruti Brahma, Priyanka Singh, Ishika Dubey
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
np.random.seed(42)
tf.random.set_seed(42)

print("="*80)
print("🚀 NETWORK INTRUSION DETECTION WITH EXPLAINABILITY ANALYSIS")
print("="*80)

# ============================================================================
# LOAD THE ACTUAL DATASET
# ============================================================================
print("\n📁 Loading UNSW-NB15 Dataset...")

# Load without headers
df = pd.read_excel('/mnt/user-data/uploads/DL-Dataset.xlsx', header=None)

# Define proper column names for UNSW-NB15
feature_names = [
    'srcip', 'sport', 'dstip', 'dsport', 'proto', 'state', 'dur', 
    'sbytes', 'dbytes', 'sttl', 'dttl', 'sloss', 'dloss', 'service',
    'sload', 'dload', 'spkts', 'dpkts', 'swin', 'dwin', 'stcpb', 'dtcpb',
    'smeansz', 'dmeansz', 'trans_depth', 'res_bdy_len', 'sjit', 'djit',
    'stime', 'ltime', 'sintpkt', 'dintpkt', 'tcprtt', 'synack', 'ackdat',
    'is_sm_ips_ports', 'ct_state_ttl', 'ct_flw_http_mthd', 'is_ftp_login',
    'ct_ftp_cmd', 'ct_srv_src', 'ct_srv_dst', 'ct_dst_ltm', 'ct_src_ltm',
    'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm',
    'attack_cat', 'label'
]

df.columns = feature_names

print(f"✅ Dataset loaded: {df.shape[0]} samples × {df.shape[1]} features")
print(f"\n📊 Attack Distribution:")
print(df['attack_cat'].value_counts())
print(f"\n📈 Label Distribution:")
print(f"  Normal (0): {(df['label'] == 0).sum()}")
print(f"  Attack (1): {(df['label'] == 1).sum()}")

# ============================================================================
# PREPROCESSING
# ============================================================================
print("\n🔧 Preprocessing data...")

# Select numeric features only
numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
if 'label' in numeric_features:
    numeric_features.remove('label')

# Clean data
df[numeric_features] = df[numeric_features].apply(lambda col: pd.to_numeric(col, errors='coerce'))
df[numeric_features] = df[numeric_features].fillna(df[numeric_features].median())
df[numeric_features] = df[numeric_features].replace([np.inf, -np.inf], [1e10, -1e10])

# Extract features and labels
X = df[numeric_features].values
y = df['label'].values

print(f"Features: {len(numeric_features)}")
print(f"Samples: {X.shape[0]}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training: {X_train_scaled.shape[0]}, Testing: {X_test_scaled.shape[0]}")

# Save data
np.save('X_train_scaled.npy', X_train_scaled)
np.save('X_test_scaled.npy', X_test_scaled)
np.save('y_train.npy', y_train)
np.save('y_test.npy', y_test)

# Save feature names
pd.DataFrame({'feature': numeric_features}).to_csv('feature_names.csv', index=False)

print("✅ Preprocessing complete!")

# ============================================================================
# TRAIN MODELS
# ============================================================================
print("\n🤖 Training Models...")

results = {}

# 1. Logistic Regression
print("\n  1️⃣  Logistic Regression...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)

results['Logistic Regression'] = {
    'accuracy': accuracy_score(y_test, lr_pred),
    'precision': precision_score(y_test, lr_pred),
    'recall': recall_score(y_test, lr_pred),
    'f1': f1_score(y_test, lr_pred)
}
print(f"     Accuracy: {results['Logistic Regression']['accuracy']:.4f}")

# 2. Random Forest
print("\n  2️⃣  Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=15)
rf_model.fit(X_train_scaled, y_train)
rf_pred = rf_model.predict(X_test_scaled)

results['Random Forest'] = {
    'accuracy': accuracy_score(y_test, rf_pred),
    'precision': precision_score(y_test, rf_pred),
    'recall': recall_score(y_test, rf_pred),
    'f1': f1_score(y_test, rf_pred)
}
print(f"     Accuracy: {results['Random Forest']['accuracy']:.4f}")

# 3. Feedforward Neural Network
print("\n  3️⃣  Feedforward Neural Network...")
ffnn_model = Sequential([
    layers.Dense(128, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

ffnn_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
ffnn_model.fit(X_train_scaled, y_train, epochs=30, batch_size=64, validation_split=0.2, verbose=0)

ffnn_proba = ffnn_model.predict(X_test_scaled, verbose=0)
ffnn_pred = (ffnn_proba > 0.5).astype(int).flatten()

results['FFNN'] = {
    'accuracy': accuracy_score(y_test, ffnn_pred),
    'precision': precision_score(y_test, ffnn_pred),
    'recall': recall_score(y_test, ffnn_pred),
    'f1': f1_score(y_test, ffnn_pred)
}
print(f"     Accuracy: {results['FFNN']['accuracy']:.4f}")

# 4. LSTM
print("\n  4️⃣  LSTM...")
X_train_lstm = X_train_scaled.reshape(X_train_scaled.shape[0], 1, X_train_scaled.shape[1])
X_test_lstm = X_test_scaled.reshape(X_test_scaled.shape[0], 1, X_test_scaled.shape[1])

lstm_model = Sequential([
    layers.LSTM(64, return_sequences=True, input_shape=(1, X_train_scaled.shape[1])),
    layers.Dropout(0.3),
    layers.LSTM(32),
    layers.Dropout(0.2),
    layers.Dense(16, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

lstm_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
lstm_model.fit(X_train_lstm, y_train, epochs=30, batch_size=64, validation_split=0.2, verbose=0)

lstm_proba = lstm_model.predict(X_test_lstm, verbose=0)
lstm_pred = (lstm_proba > 0.5).astype(int).flatten()

results['LSTM'] = {
    'accuracy': accuracy_score(y_test, lstm_pred),
    'precision': precision_score(y_test, lstm_pred),
    'recall': recall_score(y_test, lstm_pred),
    'f1': f1_score(y_test, lstm_pred)
}
print(f"     Accuracy: {results['LSTM']['accuracy']:.4f}")

# Save results
results_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [results[m]['accuracy'] for m in results.keys()],
    'Precision': [results[m]['precision'] for m in results.keys()],
    'Recall': [results[m]['recall'] for m in results.keys()],
    'F1-Score': [results[m]['f1'] for m in results.keys()]
})
results_df.to_csv('model_performance_real.csv', index=False)

print("\n📊 MODEL PERFORMANCE:")
print(results_df.to_string(index=False))

# Save models
import pickle
pickle.dump(lr_model, open('lr_model.pkl', 'wb'))
pickle.dump(rf_model, open('rf_model.pkl', 'wb'))
ffnn_model.save('ffnn_model.h5')
lstm_model.save('lstm_model.h5')

print("\n✅ All models trained and saved!")
print("\n" + "="*80)
