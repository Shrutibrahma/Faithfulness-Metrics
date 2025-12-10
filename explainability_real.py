"""
EXPLAINABILITY & FAITHFULNESS ANALYSIS - REAL DATASET
=====================================================
"""

import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from sklearn.metrics import accuracy_score

print("="*80)
print("🔍 EXPLAINABILITY ANALYSIS - REAL DATASET (15,000 samples)")
print("="*80)

# Load data
X_train = np.load('X_train_scaled.npy')
X_test = np.load('X_test_scaled.npy')
y_train = np.load('y_train.npy')
y_test = np.load('y_test.npy')

feature_names = pd.read_csv('feature_names.csv')['feature'].tolist()

print(f"\n📊 Test set: {X_test.shape[0]} samples, {X_test.shape[1]} features")

# Load models
print("\n📦 Loading trained models...")
lr_model = pickle.load(open('lr_model.pkl', 'rb'))
rf_model = pickle.load(open('rf_model.pkl', 'rb'))
ffnn_model = tf.keras.models.load_model('ffnn_model.h5')
lstm_model = tf.keras.models.load_model('lstm_model.h5')
print("✅ Models loaded!")

# ============================================================================
# FAITHFULNESS METRICS
# ============================================================================

def sufficiency_test(model, X, feature_indices, is_neural=False, is_lstm=False):
    """Test if highlighted features alone predict outcome"""
    X_masked = np.zeros_like(X)
    X_masked[:, feature_indices] = X[:, feature_indices]
    
    if is_lstm:
        X = X.reshape(X.shape[0], 1, X.shape[1])
        X_masked = X_masked.reshape(X_masked.shape[0], 1, X_masked.shape[1])
        pred_original = (model.predict(X, verbose=0) > 0.5).astype(int).flatten()
        pred_masked = (model.predict(X_masked, verbose=0) > 0.5).astype(int).flatten()
    elif is_neural:
        pred_original = (model.predict(X, verbose=0) > 0.5).astype(int).flatten()
        pred_masked = (model.predict(X_masked, verbose=0) > 0.5).astype(int).flatten()
    else:
        pred_original = model.predict(X)
        pred_masked = model.predict(X_masked)
    
    return np.mean(pred_original == pred_masked)

def comprehensiveness_test(model, X, feature_indices, is_neural=False, is_lstm=False):
    """Test if removing highlighted features changes prediction"""
    X_masked = X.copy()
    X_masked[:, feature_indices] = 0
    
    if is_lstm:
        X = X.reshape(X.shape[0], 1, X.shape[1])
        X_masked = X_masked.reshape(X_masked.shape[0], 1, X_masked.shape[1])
        pred_original = model.predict(X, verbose=0).flatten()
        pred_masked = model.predict(X_masked, verbose=0).flatten()
    elif is_neural:
        pred_original = model.predict(X, verbose=0).flatten()
        pred_masked = model.predict(X_masked, verbose=0).flatten()
    else:
        pred_original = model.predict_proba(X)[:, 1]
        pred_masked = model.predict_proba(X_masked)[:, 1]
    
    return np.mean(np.abs(pred_original - pred_masked))

def aopc_test(model, X, importances, is_neural=False, is_lstm=False, n_steps=10):
    """AOPC monotonicity test"""
    sorted_idx = np.argsort(importances)[::-1]
    step_size = max(1, len(sorted_idx) // n_steps)
    
    confidences = []
    X_pert = X.copy()
    
    for i in range(0, len(sorted_idx), step_size):
        to_remove = sorted_idx[:min(i+step_size, len(sorted_idx))]
        X_pert[:, to_remove] = 0
        
        if is_lstm:
            X_pert_3d = X_pert.reshape(X_pert.shape[0], 1, X_pert.shape[1])
            conf = model.predict(X_pert_3d, verbose=0).flatten()
        elif is_neural:
            conf = model.predict(X_pert, verbose=0).flatten()
        else:
            conf = model.predict_proba(X_pert)[:, 1]
        
        confidences.append(np.mean(conf))
    
    if len(confidences) > 1:
        is_monotonic = all(confidences[i] >= confidences[i+1] for i in range(len(confidences)-1))
        return 1.0 if is_monotonic else 0.6
    return 0.5

def calculate_trust_score(suff, comp, aopc):
    return (suff + comp + aopc) / 3 * 10

# ============================================================================
# ANALYZE EACH MODEL
# ============================================================================
print("\n🔬 Analyzing model explainability...")

# Sample for analysis
n_samples = min(500, len(X_test))
sample_idx = np.random.choice(len(X_test), n_samples, replace=False)
X_sample = X_test[sample_idx]

explainability_results = {}

# 1. Logistic Regression
print("\n  1️⃣  Logistic Regression...")
lr_importances = np.abs(lr_model.coef_[0])
top_features_lr = np.argsort(lr_importances)[::-1][:15]

lr_suff = sufficiency_test(lr_model, X_sample, top_features_lr, False, False)
lr_comp = comprehensiveness_test(lr_model, X_sample, top_features_lr, False, False)
lr_aopc = aopc_test(lr_model, X_sample, lr_importances, False, False)
lr_trust = calculate_trust_score(lr_suff, lr_comp, lr_aopc)

explainability_results['Logistic Regression'] = {
    'sufficiency': lr_suff,
    'comprehensiveness': lr_comp,
    'aopc': lr_aopc,
    'trust_score': lr_trust,
    'top_features': [feature_names[i] for i in top_features_lr]
}
print(f"     Trust Score: {lr_trust:.2f}/10")

# 2. Random Forest
print("\n  2️⃣  Random Forest...")
rf_importances = rf_model.feature_importances_
top_features_rf = np.argsort(rf_importances)[::-1][:15]

rf_suff = sufficiency_test(rf_model, X_sample, top_features_rf, False, False)
rf_comp = comprehensiveness_test(rf_model, X_sample, top_features_rf, False, False)
rf_aopc = aopc_test(rf_model, X_sample, rf_importances, False, False)
rf_trust = calculate_trust_score(rf_suff, rf_comp, rf_aopc)

explainability_results['Random Forest'] = {
    'sufficiency': rf_suff,
    'comprehensiveness': rf_comp,
    'aopc': rf_aopc,
    'trust_score': rf_trust,
    'top_features': [feature_names[i] for i in top_features_rf]
}
print(f"     Trust Score: {rf_trust:.2f}/10")

# 3. FFNN
print("\n  3️⃣  Feedforward Neural Network...")
sample_small = X_sample[:100]
sample_input = tf.constant(sample_small, dtype=tf.float32)
with tf.GradientTape() as tape:
    tape.watch(sample_input)
    predictions = ffnn_model(sample_input)
gradients = tape.gradient(predictions, sample_input)
ffnn_importances = np.mean(np.abs(gradients.numpy()), axis=0)
top_features_ffnn = np.argsort(ffnn_importances)[::-1][:15]

ffnn_suff = sufficiency_test(ffnn_model, X_sample, top_features_ffnn, True, False)
ffnn_comp = comprehensiveness_test(ffnn_model, X_sample, top_features_ffnn, True, False)
ffnn_aopc = aopc_test(ffnn_model, X_sample, ffnn_importances, True, False)
ffnn_trust = calculate_trust_score(ffnn_suff, ffnn_comp, ffnn_aopc)

explainability_results['FFNN'] = {
    'sufficiency': ffnn_suff,
    'comprehensiveness': ffnn_comp,
    'aopc': ffnn_aopc,
    'trust_score': ffnn_trust,
    'top_features': [feature_names[i] for i in top_features_ffnn]
}
print(f"     Trust Score: {ffnn_trust:.2f}/10")

# 4. LSTM
print("\n  4️⃣  LSTM...")
X_sample_lstm = X_sample[:100].reshape(-1, 1, X_sample.shape[1])
sample_input_lstm = tf.constant(X_sample_lstm, dtype=tf.float32)
with tf.GradientTape() as tape:
    tape.watch(sample_input_lstm)
    predictions = lstm_model(sample_input_lstm)
gradients = tape.gradient(predictions, sample_input_lstm)
lstm_importances = np.mean(np.abs(gradients.numpy().reshape(-1, X_sample.shape[1])), axis=0)
top_features_lstm = np.argsort(lstm_importances)[::-1][:15]

lstm_suff = sufficiency_test(lstm_model, X_sample, top_features_lstm, True, True)
lstm_comp = comprehensiveness_test(lstm_model, X_sample, top_features_lstm, True, True)
lstm_aopc = aopc_test(lstm_model, X_sample, lstm_importances, True, True)
lstm_trust = calculate_trust_score(lstm_suff, lstm_comp, lstm_aopc)

explainability_results['LSTM'] = {
    'sufficiency': lstm_suff,
    'comprehensiveness': lstm_comp,
    'aopc': lstm_aopc,
    'trust_score': lstm_trust,
    'top_features': [feature_names[i] for i in top_features_lstm]
}
print(f"     Trust Score: {lstm_trust:.2f}/10")

# Save results
results_df = pd.DataFrame({
    'Model': list(explainability_results.keys()),
    'Sufficiency': [explainability_results[m]['sufficiency'] for m in explainability_results.keys()],
    'Comprehensiveness': [explainability_results[m]['comprehensiveness'] for m in explainability_results.keys()],
    'AOPC': [explainability_results[m]['aopc'] for m in explainability_results.keys()],
    'Trust Score': [explainability_results[m]['trust_score'] for m in explainability_results.keys()]
})
results_df.to_csv('explainability_metrics_real.csv', index=False)

# Save top features
for model_name in explainability_results.keys():
    top_feat = explainability_results[model_name]['top_features']
    filename = f'top_features_{model_name.replace(" ", "_").lower()}_real.txt'
    with open(filename, 'w') as f:
        f.write(f"Top 15 Network Features - {model_name}\n")
        f.write("="*60 + "\n\n")
        for i, feat in enumerate(top_feat, 1):
            f.write(f"{i:2d}. {feat}\n")

print("\n" + "="*80)
print("📊 EXPLAINABILITY SUMMARY:")
print("="*80)
print(results_df.to_string(index=False))
print("\n✅ Analysis complete!")
