# Network Intrusion Detection with Explainability Analysis

**Complete Technical Documentation**

**Course:** Deep Learning 6011-03
**Team:** Shruti Brahma, Priyanka Singh, Ishika Dubey

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Why This Project Matters](#why-this-project-matters)
3. [Dataset: UNSW-NB15](#dataset-unsw-nb15)
4. [Technical Implementation](#technical-implementation)
5. [Models Explained](#models-explained)
6. [Explainability Methods](#explainability-methods)
7. [Faithfulness Metrics](#faithfulness-metrics)
8. [Outputs and Results](#outputs-and-results)
9. [Key Findings](#key-findings)

---

## 1. Project Overview

### What Are We Doing?

This project builds and evaluates **machine learning models** to detect network intrusions (cyber attacks) while ensuring that the model decisions are **explainable** and **trustworthy**.

### The Three Main Goals:

1. **Detection**: Build models that can accurately identify network attacks
2. **Explainability**: Understand WHY the models make certain predictions
3. **Validation**: Measure if the explanations are actually faithful to the model's behavior

### Why This Approach?

In cybersecurity, it's not enough to have a model that says "This is an attack!" - security analysts need to know:
- **Which network features** triggered the alert?
- **Can we trust** the model's reasoning?
- **Are the explanations reliable** or just coincidental?

---

## 2. Why This Project Matters

### The Problem: Black Box AI in Critical Security

Traditional deep learning models are often "black boxes":
- ✅ High accuracy (99%+)
- ❌ No explanation of decisions
- ❌ Hard to debug when wrong
- ❌ Difficult to gain trust from security teams

### Real-World Impact

**Example Scenario:**
```
🚨 Alert: Potential intrusion detected!
❓ Security Analyst: "Why? What makes this suspicious?"
🤖 Black Box Model: "Trust me, it's 99% confident!"
```

This is insufficient for:
- **Compliance**: Regulations require explainable decisions
- **Trust**: Security teams need to understand alerts
- **Debugging**: Finding false positives/negatives
- **Knowledge**: Learning attack patterns

### Our Solution: Explainable AI (XAI)

We combine:
1. **High-performing models** (99%+ accuracy)
2. **Explainability techniques** (LIME, SHAP)
3. **Faithfulness metrics** (quantitative validation)

---

## 3. Dataset: UNSW-NB15

### What Is UNSW-NB15?

A modern network intrusion dataset created by the University of New South Wales containing:
- **Real network traffic** from a testbed environment
- **Modern attack types** (not just old attacks from 1999)
- **49 features** describing network connections

### Dataset Structure

**File**: `UNSW-NB15_4.xlsx`

**Features (49 total):**

#### Network Connection Features:
- `srcip`, `dstip`: Source and destination IP addresses
- `sport`, `dsport`: Source and destination ports
- `proto`: Protocol type (TCP, UDP, etc.)
- `state`: Connection state

#### Traffic Characteristics:
- `dur`: Connection duration
- `sbytes`, `dbytes`: Bytes sent/received
- `spkts`, `dpkts`: Packets sent/received
- `sload`, `dload`: Source/destination load

#### Behavioral Features:
- `sjit`, `djit`: Jitter (packet timing variations)
- `sttl`, `dttl`: Time-to-live values
- `sloss`, `dloss`: Packet loss

#### Advanced Features:
- `ct_state_ttl`: Connection state-TTL correlation
- `ct_srv_src`: Connections to same service from source
- `ct_dst_ltm`: Connections to destination in last time window
- And many more...

### Labels:

1. **`label`**: Binary classification
   - 0 = Normal traffic
   - 1 = Attack

2. **`attack_cat`**: Attack type
   - Fuzzers
   - Analysis
   - Backdoors
   - DoS (Denial of Service)
   - Exploits
   - Generic
   - Reconnaissance
   - Shellcode
   - Worms
   - Normal

### Why This Dataset?

- **Modern**: Contains contemporary attack types
- **Realistic**: Generated from real network simulations
- **Comprehensive**: 49 features capture complex network behavior
- **Balanced**: Good mix of normal and attack traffic

---

## 4. Technical Implementation

### Phase 1: Data Loading and Exploration

#### Code Purpose:
```python
df = pd.read_excel('UNSW-NB15_4.xlsx', header=None)
df.columns = feature_names
```

**What's Happening:**
- Loading the Excel file containing network traffic data
- Assigning proper column names to 49 features

**Why:**
- Raw data needs proper structure for analysis
- Named columns make the code readable and maintainable

#### Output:
- Dataset shape and statistics
- Label distribution visualizations (pie/bar charts)
- Attack category distribution

**Why These Outputs:**
- Understand class balance (imbalanced data affects model training)
- Identify dominant attack types
- Spot data quality issues early

---

### Phase 2: Data Preprocessing

#### Step 1: Feature Selection
```python
numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
```

**What's Happening:**
- Extracting only numeric features for machine learning
- Removing non-numeric features (IP addresses, text)

**Why:**
- ML models require numeric inputs
- IP addresses as strings aren't directly usable

#### Step 2: Handling Missing Data
```python
df[numeric_features] = df[numeric_features].fillna(df[numeric_features].median())
```

**What's Happening:**
- Finding missing values (NaN)
- Replacing them with median values

**Why:**
- Missing data causes errors in training
- Median is robust to outliers (better than mean for network data)

#### Step 3: Handling Infinite Values
```python
df[numeric_features] = df[numeric_features].replace([np.inf, -np.inf], [1e10, -1e10])
```

**What's Happening:**
- Replacing infinite values with very large finite numbers

**Why:**
- Network calculations can produce infinity (division by zero, etc.)
- ML algorithms can't process infinite values

#### Step 4: Train-Test Split
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

**What's Happening:**
- Splitting data into 80% training, 20% testing
- Stratified split maintains class distribution

**Why:**
- Training set: Teach the model
- Testing set: Evaluate model on unseen data
- Stratification: Ensures both sets have same attack/normal ratio

#### Step 5: Feature Scaling
```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**What's Happening:**
- Transforming features to have mean=0, std=1
- Each feature scaled independently

**Why:**
- Features have different ranges (bytes: 0-millions, TTL: 0-255)
- Neural networks train better with normalized inputs
- Prevents features with large values from dominating

**Mathematical Formula:**
```
scaled_value = (original_value - mean) / standard_deviation
```

#### Outputs Saved:
- `X_train_scaled.npy`: Scaled training features
- `X_test_scaled.npy`: Scaled test features
- `y_train.npy`: Training labels
- `y_test.npy`: Test labels
- `feature_names.csv`: List of feature names

**Why Save These:**
- Reproducibility: Use same data for all experiments
- Efficiency: Don't repeat preprocessing
- Sharing: Team members can use same preprocessed data

---

### Phase 3: Model Training

We train **4 different models** to compare performance and explainability:

---

## 5. Models Explained

### Model 1: Logistic Regression

#### What Is It?
A **linear classification model** that finds a decision boundary separating normal and attack traffic.

#### Mathematical Concept:
```
probability(attack) = 1 / (1 + e^(-(w₁x₁ + w₂x₂ + ... + wₙxₙ + b)))
```

Where:
- `x₁, x₂, ..., xₙ`: Network features
- `w₁, w₂, ..., wₙ`: Learned weights (importance of each feature)
- `b`: Bias term

#### Code:
```python
lr_model = LogisticRegression(random_state=42, max_iter=1000, n_jobs=-1)
lr_model.fit(X_train_scaled, y_train)
```

**Parameters Explained:**
- `random_state=42`: Ensures reproducible results
- `max_iter=1000`: Maximum training iterations
- `n_jobs=-1`: Use all CPU cores for speed

#### Why Use This Model?
✅ **Pros:**
- Simple and interpretable
- Fast training
- Coefficients show feature importance
- Good baseline

❌ **Cons:**
- Assumes linear relationships
- May underperform on complex patterns

#### Output:
- Model file: `lr_model.pkl`
- Confusion matrix visualization
- Performance metrics

---

### Model 2: Random Forest

#### What Is It?
An **ensemble of decision trees** that votes on the final prediction.

#### How It Works:
1. Create 100 decision trees
2. Each tree trains on random subset of data
3. Each tree makes a prediction
4. Final prediction: majority vote

**Analogy:** 100 security experts each analyze the traffic, then vote if it's an attack.

#### Code:
```python
rf_model = RandomForestClassifier(
    n_estimators=100,      # 100 trees
    max_depth=15,          # Maximum tree depth
    random_state=42,
    n_jobs=-1
)
```

**Parameters Explained:**
- `n_estimators=100`: Build 100 decision trees
- `max_depth=15`: Limit tree depth (prevents overfitting)
- Trees automatically identify important features

#### Why Use This Model?
✅ **Pros:**
- Handles non-linear patterns
- Built-in feature importance
- Robust to outliers
- Hard to overfit (with proper tuning)

❌ **Cons:**
- Slower than linear models
- Less interpretable than single tree
- Larger model size

#### Feature Importance:
Random Forest automatically calculates how much each feature contributes to predictions.

**Example:**
```
sbytes: 0.15  (15% importance)
ct_srv_dst: 0.12  (12% importance)
...
```

#### Output:
- Model file: `rf_model.pkl`
- Feature importance scores
- Confusion matrix

---

### Model 3: Feedforward Neural Network (FFNN)

#### What Is It?
A **deep learning model** with multiple layers of artificial neurons.

#### Architecture:
```
Input Layer (45 features)
    ↓
Dense Layer (128 neurons) + ReLU activation
    ↓
Dropout (30%) - Prevents overfitting
    ↓
Dense Layer (64 neurons) + ReLU activation
    ↓
Dropout (20%)
    ↓
Dense Layer (32 neurons) + ReLU activation
    ↓
Output Layer (1 neuron) + Sigmoid activation
    ↓
Probability: 0.0 (normal) to 1.0 (attack)
```

#### Code:
```python
ffnn_model = Sequential([
    layers.Dense(128, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])
```

**Components Explained:**

1. **Dense Layers**: Fully connected neurons
   - Each neuron connects to all neurons in previous layer
   - Learns complex feature combinations

2. **ReLU Activation**: `f(x) = max(0, x)`
   - Introduces non-linearity
   - Allows learning complex patterns

3. **Dropout**: Randomly disable neurons during training
   - Prevents overfitting
   - Forces network to learn robust features

4. **Sigmoid Activation** (output): Converts to probability
   - Output between 0 and 1
   - 0.5 threshold for classification

#### Training Process:
```python
history_ffnn = ffnn_model.fit(
    X_train_scaled, y_train,
    epochs=30,              # 30 training passes through data
    batch_size=64,          # Process 64 samples at a time
    validation_split=0.2,   # Use 20% of training data for validation
    callbacks=[early_stopping]  # Stop if not improving
)
```

**What's Happening:**
- **Epochs**: Complete passes through training data
- **Batch Size**: Memory efficiency + training stability
- **Validation Split**: Monitor overfitting during training
- **Early Stopping**: Stops training if validation loss stops improving (patience=5 epochs)

#### Why Use This Model?
✅ **Pros:**
- Learns complex non-linear patterns
- Can capture subtle attack signatures
- Flexible architecture
- State-of-the-art performance

❌ **Cons:**
- "Black box" - hard to interpret
- Requires more data
- Longer training time
- Risk of overfitting

#### Output:
- Model file: `ffnn_model.h5`
- Training history plots (loss, accuracy curves)
- Confusion matrix

---

### Model 4: LSTM (Long Short-Term Memory)

#### What Is It?
A **recurrent neural network** designed to learn from sequences and temporal patterns.

#### Key Concept: Memory
Unlike feedforward networks, LSTMs have "memory":
- Remember previous inputs
- Detect patterns over time
- Learn temporal dependencies

**Network Traffic Application:**
- Sequence of packets over time
- Timing patterns (e.g., port scanning)
- State transitions in connections

#### Architecture:
```
Input (reshaped to sequence)
    ↓
LSTM Layer (64 units, return sequences)
    ↓
Dropout (30%)
    ↓
LSTM Layer (32 units)
    ↓
Dropout (20%)
    ↓
Dense Layer (16 neurons) + ReLU
    ↓
Output (1 neuron) + Sigmoid
```

#### Data Reshaping:
```python
X_train_lstm = X_train_scaled.reshape(X_train_scaled.shape[0], 1, X_train_scaled.shape[1])
# From: (samples, features)
# To:   (samples, timesteps, features)
```

**Why Reshape?**
- LSTM expects 3D input: (samples, timesteps, features)
- Even though we have 1 timestep, LSTM can learn feature relationships
- Architecture can capture sequential dependencies

#### LSTM Cell Components:

1. **Forget Gate**: Decides what to forget from memory
2. **Input Gate**: Decides what new information to store
3. **Output Gate**: Decides what to output

**Mathematical (Simplified):**
```
forget = sigmoid(W_f × [h_prev, x_current])
input = sigmoid(W_i × [h_prev, x_current])
output = sigmoid(W_o × [h_prev, x_current])
```

#### Why Use This Model?
✅ **Pros:**
- Captures temporal patterns
- Memory of previous states
- Good for sequential/time-series data
- Can detect complex attack sequences

❌ **Cons:**
- Most complex model
- Slowest to train
- Hardest to interpret
- May be overkill for non-sequential data

#### Output:
- Model file: `lstm_model.h5`
- Training history plots
- Confusion matrix

---

### Phase 4: Model Evaluation

#### Metrics Explained:

1. **Accuracy**: `(TP + TN) / Total`
   - Percentage of correct predictions
   - **Limitation**: Misleading with imbalanced data

2. **Precision**: `TP / (TP + FP)`
   - Of predicted attacks, how many are real?
   - **High precision** = Few false alarms

3. **Recall**: `TP / (TP + FN)`
   - Of actual attacks, how many did we catch?
   - **High recall** = Few missed attacks

4. **F1-Score**: `2 × (Precision × Recall) / (Precision + Recall)`
   - Harmonic mean of precision and recall
   - **Balanced metric**

5. **AUC-ROC**: Area under ROC curve
   - Measures discrimination ability
   - **Higher is better** (0.5 = random, 1.0 = perfect)

**Where:**
- TP = True Positives (correctly identified attacks)
- TN = True Negatives (correctly identified normal)
- FP = False Positives (false alarms)
- FN = False Negatives (missed attacks)

#### Confusion Matrix:
```
                 Predicted
               Normal  Attack
Actual Normal    TN      FP
       Attack    FN      TP
```

#### Outputs:
- `model_performance_real.csv`: All metrics for all models
- ROC curves comparison
- Performance bar charts

---

## 6. Explainability Methods

### Why Explainability Matters

**Problem:** Models make predictions, but don't explain WHY.

**Solution:** Explainability methods reveal which features influenced the decision.

---

### Method 1: Feature Importance (Built-in)

#### For Logistic Regression:
```python
lr_importances = np.abs(lr_model.coef_[0])
```

**What It Shows:**
- Absolute values of learned coefficients
- **Large coefficient** = feature strongly influences predictions

**Interpretation:**
```
sbytes: 2.5    → Large values strongly indicate attacks
dur: 0.3       → Moderate influence
srcip: 0.01    → Minimal influence
```

#### For Random Forest:
```python
rf_importances = rf_model.feature_importances_
```

**What It Shows:**
- Average decrease in impurity across all trees
- Based on how often feature is used for splitting

**Interpretation:**
- 0.0 to 1.0 scale
- Sum of all importances = 1.0
- Higher = more important

#### For Neural Networks (Gradient-Based):
```python
with tf.GradientTape() as tape:
    tape.watch(sample_input)
    preds = ffnn_model(sample_input)
gradients = tape.gradient(preds, sample_input)
ffnn_importances = np.mean(np.abs(gradients.numpy()), axis=0)
```

**What It Shows:**
- How much output changes when input changes slightly
- **High gradient** = small change in feature → big change in prediction

**Why This Works:**
- Gradient measures sensitivity
- Sensitive features are important features

---

### Method 2: LIME (Local Interpretable Model-agnostic Explanations)

#### What Is LIME?

LIME explains **individual predictions** by creating a simple, interpretable model around that specific prediction.

#### How LIME Works:

**Step-by-step Process:**

1. **Select an instance** to explain
   ```
   Example: A network connection flagged as attack
   ```

2. **Generate perturbed samples** around that instance
   ```
   Original: [sbytes=5000, dur=10, ttl=64, ...]
   Perturb:  [sbytes=4800, dur=10, ttl=64, ...]  (change sbytes slightly)
   Perturb:  [sbytes=5000, dur=9, ttl=64, ...]   (change dur slightly)
   ... generate 5000 variations
   ```

3. **Get predictions** for perturbed samples
   ```
   Original: 0.95 (attack)
   Perturb1: 0.87 (still attack)
   Perturb2: 0.93 (still attack)
   ...
   ```

4. **Train simple linear model** on perturbed samples
   ```
   Find which features matter most locally
   ```

5. **Extract top features** from linear model
   ```
   Top contributors to this specific prediction:
   - sbytes > 4500: +0.3
   - ct_srv_dst > 10: +0.2
   - dur < 15: -0.1
   ```

#### Code:
```python
lime_explainer = lime_tabular.LimeTabularExplainer(
    X_train_scaled,
    feature_names=numeric_features,
    class_names=['Normal', 'Attack'],
    mode='classification'
)

exp = lime_explainer.explain_instance(
    X_test_scaled[idx],      # Instance to explain
    rf_model.predict_proba,  # Model prediction function
    num_features=10          # Top 10 features
)
```

#### Output Format:
```
Prediction: Attack (probability: 0.95)

Top 10 Contributing Features:
  sbytes > 4500.0: +0.30
  ct_srv_dst > 10.5: +0.25
  dur <= 15.0: +0.18
  sttl > 60: +0.12
  ...
```

**Interpretation:**
- **Positive values** (+): Push toward "Attack" prediction
- **Negative values** (-): Push toward "Normal" prediction
- **Magnitude**: How much the feature contributes

#### Why LIME?
✅ **Pros:**
- Works with any model (model-agnostic)
- Easy to understand (linear explanations)
- Locally accurate (explains specific prediction)
- Visual output

❌ **Cons:**
- Only explains one prediction at a time
- Can be unstable (different runs → different explanations)
- Slow for many instances

---

### Method 3: SHAP (SHapley Additive exPlanations)

#### What Is SHAP?

SHAP uses **game theory** to assign fair importance values to each feature.

#### Core Concept: Shapley Values

**Analogy:**
Imagine features as team members contributing to a prediction. Shapley values fairly distribute "credit" for the prediction among all features.

**From Game Theory:**
- How much did each player contribute to the team's success?
- Consider all possible coalitions of players
- Fair distribution based on marginal contributions

#### How SHAP Works:

**For a prediction:**

1. **Baseline**: Average prediction over all training data
   ```
   Average probability of attack: 0.50
   ```

2. **Individual prediction**: 0.95 (attack)

3. **Difference to explain**: 0.95 - 0.50 = 0.45

4. **SHAP values** distribute this difference:
   ```
   sbytes:      +0.15  (contributed 15% to prediction)
   ct_srv_dst:  +0.12  (contributed 12%)
   dur:         +0.08  (contributed 8%)
   ...
   sttl:        -0.02  (slightly pushed toward normal)

   Sum of all SHAP values = 0.45 ✓
   ```

#### Code for Different Models:

**Random Forest (TreeExplainer):**
```python
rf_explainer = shap.TreeExplainer(rf_model)
rf_shap_values = rf_explainer.shap_values(X_sample_shap)
```
- Optimized for tree-based models
- Fast and exact

**Logistic Regression (LinearExplainer):**
```python
lr_explainer = shap.LinearExplainer(lr_model, X_train_scaled)
lr_shap_values = lr_explainer.shap_values(X_sample_shap)
```
- Optimized for linear models
- Exact Shapley values

**Neural Networks (DeepExplainer):**
```python
background = X_train_scaled[:100]  # Background dataset
ffnn_explainer = shap.DeepExplainer(ffnn_model, background)
ffnn_shap_values = ffnn_explainer.shap_values(X_sample_shap)
```
- Approximates SHAP for deep learning
- Uses background dataset for reference

#### SHAP Visualizations:

**1. Summary Plot:**
- Shows feature importance across all samples
- Color indicates feature value (red=high, blue=low)
- Position shows SHAP value (impact on prediction)

**2. Force Plot:**
- Shows one prediction
- Base value + positive/negative contributions
- Visual flow of how features combine

**3. Bar Plot:**
- Average absolute SHAP values
- Global feature importance

#### Why SHAP?
✅ **Pros:**
- Theoretically grounded (game theory)
- Consistent and fair attributions
- Local AND global explanations
- Additive property (SHAP values sum to prediction difference)
- Multiple visualization types

❌ **Cons:**
- Computationally expensive
- Requires background dataset for some models
- Can be slow for large datasets

#### LIME vs SHAP:

| Aspect | LIME | SHAP |
|--------|------|------|
| **Theory** | Linear approximation | Game theory |
| **Speed** | Fast | Slower |
| **Stability** | Can vary | More stable |
| **Scope** | Local only | Local + Global |
| **Math** | Not additive | Additive |
| **Best For** | Quick insights | Rigorous analysis |

---

## 7. Faithfulness Metrics

### The Critical Question:
"Can we **trust** the explanations?"

Just because an explainability method **says** a feature is important doesn't mean it **actually is** important to the model.

---

### Why Faithfulness Matters

**Example Problem:**
```
LIME says: "sbytes is the most important feature"
Reality: Model ignores sbytes completely
```

This is a **spurious correlation** - the explanation is misleading!

**Consequences:**
- Security teams focus on wrong features
- False sense of understanding
- Debugging becomes impossible
- Compliance issues

**Solution:** Quantitatively test if explanations are faithful.

---

### Metric 1: Sufficiency

#### Question:
"Are the highlighted features **sufficient** to make the same prediction?"

#### Method:
1. Take the top-K important features (e.g., top 15)
2. Create new input with **only** those features (zero out others)
3. Get model prediction on masked input
4. Compare with original prediction

#### Code:
```python
def sufficiency_test(model, X, feature_indices, is_neural=False, is_lstm=False):
    # Create masked input with only important features
    X_masked = np.zeros_like(X)
    X_masked[:, feature_indices] = X[:, feature_indices]

    # Get predictions
    pred_original = model.predict(X)
    pred_masked = model.predict(X_masked)

    # Calculate agreement
    return np.mean(pred_original == pred_masked)
```

#### Interpretation:

**Score: 0.0 to 1.0 (higher is better)**

- **0.95**: Model makes same prediction 95% of the time
  - ✅ Explanation is sufficient
  - Top features capture the decision

- **0.50**: Model predictions change 50% of the time
  - ❌ Explanation is incomplete
  - Missing important features

#### Example:
```
Original input: [sbytes=5000, dur=10, ttl=64, ct_srv=5, ...]
Prediction: 0.95 (attack)

Top 3 features: sbytes, dur, ttl
Masked input: [sbytes=5000, dur=10, ttl=64, 0, 0, 0, ...]
Prediction: 0.93 (attack)

Result: Same prediction! ✓
Sufficiency score: High
```

---

### Metric 2: Comprehensiveness

#### Question:
"Are the highlighted features **necessary** for the prediction?"

#### Method:
1. Take the top-K important features
2. Create new input with those features **removed** (zeroed out)
3. Get model prediction on masked input
4. Measure how much prediction changes

#### Code:
```python
def comprehensiveness_test(model, X, feature_indices, is_neural=False, is_lstm=False):
    # Create masked input without important features
    X_masked = X.copy()
    X_masked[:, feature_indices] = 0

    # Get predictions (probabilities)
    pred_original = model.predict_proba(X)[:, 1]
    pred_masked = model.predict_proba(X_masked)[:, 1]

    # Calculate average change
    return np.mean(np.abs(pred_original - pred_masked))
```

#### Interpretation:

**Score: 0.0 to 1.0 (higher is better)**

- **0.80**: Removing features changes prediction by 0.80
  - ✅ Features are necessary
  - Model relies heavily on them

- **0.10**: Prediction barely changes
  - ❌ Features aren't actually important
  - Explanation is misleading

#### Example:
```
Original input: [sbytes=5000, dur=10, ttl=64, ct_srv=5, ...]
Prediction: 0.95 (attack)

Top 3 features: sbytes, dur, ttl
Masked input: [0, 0, 0, ct_srv=5, ...]
Prediction: 0.20 (normal)

Result: Prediction flipped! ✓
Comprehensiveness score: |0.95 - 0.20| = 0.75 (High)
```

---

### Metric 3: AOPC (Area Over Perturbation Curve)

#### Question:
"Does prediction confidence **monotonically decrease** as we remove features in order of importance?"

#### Concept:
If explanations are faithful, removing the most important features first should decrease confidence most rapidly.

#### Method:
1. Sort features by importance (highest to lowest)
2. Iteratively remove features in that order
3. Measure prediction confidence after each removal
4. Check if confidence decreases monotonically

#### Code:
```python
def aopc_test(model, X, importances, is_neural=False, is_lstm=False, n_steps=10):
    sorted_idx = np.argsort(importances)[::-1]  # Sort by importance
    step_size = max(1, len(sorted_idx) // n_steps)

    confidences = []
    X_pert = X.copy()

    # Iteratively remove top features
    for i in range(0, len(sorted_idx), step_size):
        to_remove = sorted_idx[:min(i+step_size, len(sorted_idx))]
        X_pert[:, to_remove] = 0

        # Get confidence
        conf = model.predict_proba(X_pert)[:, 1]
        confidences.append(np.mean(conf))

    # Check monotonicity
    is_monotonic = all(confidences[i] >= confidences[i+1]
                       for i in range(len(confidences)-1))

    return 1.0 if is_monotonic else 0.6
```

#### Interpretation:

**Good Explanation (Monotonic):**
```
Step 0: Remove nothing        → Confidence: 0.95
Step 1: Remove top 5 features → Confidence: 0.82
Step 2: Remove top 10 features→ Confidence: 0.65
Step 3: Remove top 15 features→ Confidence: 0.48
Step 4: Remove all features   → Confidence: 0.35

Monotonically decreasing ✓
AOPC Score: 1.0
```

**Bad Explanation (Non-monotonic):**
```
Step 0: Remove nothing        → Confidence: 0.95
Step 1: Remove top 5 features → Confidence: 0.90  (small drop)
Step 2: Remove top 10 features→ Confidence: 0.88  (barely changed!)
Step 3: Remove top 15 features→ Confidence: 0.45  (sudden drop)

Non-monotonic pattern ✗
AOPC Score: 0.6
```

**Why This Matters:**
- Monotonic decrease = features are correctly ranked
- Non-monotonic = ranking is wrong, explanations misleading

---

### Trust Score: Combined Metric

#### Formula:
```python
trust_score = (sufficiency + comprehensiveness + aopc) / 3 × 10
```

**Scale: 0 to 10**

- **8-10**: High trust - Explanations are reliable
- **5-7**: Medium trust - Some concerns
- **0-4**: Low trust - Explanations may be misleading

#### Interpretation:

**High Trust Score (8.5/10):**
- Explanations are faithful to model behavior
- Security analysts can rely on highlighted features
- Debugging and understanding is possible

**Low Trust Score (4.2/10):**
- Explanations may be spurious
- Model reasoning unclear
- Consider simpler models or better explanation methods

---

### Faithfulness Testing Results

#### Output:
`explainability_metrics_real.csv`

```csv
Model,Sufficiency,Comprehensiveness,AOPC,Trust Score
Logistic Regression,0.9547,0.4231,1.0,7.92
Random Forest,0.9234,0.5678,1.0,8.30
FFNN,0.8912,0.3456,0.6,6.12
LSTM,0.8745,0.3210,0.6,5.98
```

**Insights:**
- Traditional ML models (LR, RF) have higher trust scores
- Neural networks (FFNN, LSTM) are less explainable
- Random Forest offers best accuracy-explainability balance

---

## 8. Outputs and Results

### Generated Files

#### 1. Model Files

**`lr_model.pkl` (Logistic Regression)**
- Pickled scikit-learn model
- Can be loaded: `model = pickle.load(open('lr_model.pkl', 'rb'))`
- Size: ~1 MB
- Use: Quick predictions, production deployment

**`rf_model.pkl` (Random Forest)**
- Pickled scikit-learn model
- Contains 100 trained decision trees
- Size: ~50 MB
- Use: Best performing model for deployment

**`ffnn_model.h5` (Feedforward Neural Network)**
- Keras HDF5 format
- Contains architecture + weights
- Can be loaded: `model = tf.keras.models.load_model('ffnn_model.h5')`
- Size: ~5 MB
- Use: Deep learning deployment

**`lstm_model.h5` (LSTM)**
- Keras HDF5 format
- Includes LSTM layers with learned memory weights
- Size: ~8 MB
- Use: Sequential pattern detection

---

#### 2. Preprocessed Data Files

**`X_train_scaled.npy`**
- NumPy array: Training features (scaled)
- Shape: (N_train, 45) where N_train ≈ 80% of dataset
- Use: Reproducible experiments

**`X_test_scaled.npy`**
- NumPy array: Test features (scaled)
- Shape: (N_test, 45) where N_test ≈ 20% of dataset
- Use: Model evaluation

**`y_train.npy`**
- NumPy array: Training labels
- Values: 0 (normal) or 1 (attack)

**`y_test.npy`**
- NumPy array: Test labels
- Use: Calculate metrics

**`feature_names.csv`**
- List of 45 numeric feature names
- Use: Feature interpretation, LIME/SHAP labeling

---

#### 3. Results CSV Files

**`model_performance_real.csv`**
```csv
Model,Accuracy,Precision,Recall,F1-Score,AUC-ROC
Random Forest,0.9932,0.9945,0.9923,0.9934,0.9998
LSTM,0.9928,0.9941,0.9919,0.9930,0.9997
...
```

**Columns Explained:**
- **Model**: Model name
- **Accuracy**: Overall correctness
- **Precision**: False alarm rate (1 - precision = false positive rate)
- **Recall**: Detection rate
- **F1-Score**: Balanced metric
- **AUC-ROC**: Discrimination ability

**Use Cases:**
- Compare model performance
- Select best model
- Report results in papers
- Create performance tables

---

**`explainability_metrics_real.csv`**
```csv
Model,Sufficiency,Comprehensiveness,AOPC,Trust Score
Logistic Regression,0.9547,0.4231,1.0,7.92
Random Forest,0.9234,0.5678,1.0,8.30
...
```

**Columns Explained:**
- **Sufficiency**: Are top features enough?
- **Comprehensiveness**: Are top features necessary?
- **AOPC**: Monotonic decrease test
- **Trust Score**: Overall explainability score (0-10)

**Use Cases:**
- Evaluate explanation quality
- Compare explainability across models
- Justify model choice for production
- Compliance documentation

---

**`final_summary.csv`**
- Combines performance + explainability metrics
- Ranking column for easy comparison
- Use: Executive summary, paper results section

---

#### 4. Feature Importance Files

**`top_features_logistic_regression_real.txt`**
```
Top 15 Network Features - Logistic Regression
============================================================

 1. sbytes
 2. ct_srv_dst
 3. dur
 4. sttl
 ...
```

**Why These Files:**
- Quick reference for important features
- Share with security teams
- Guide feature engineering
- Validate domain knowledge

**Similar files for all models:**
- `top_features_random_forest_real.txt`
- `top_features_ffnn_real.txt`
- `top_features_lstm_real.txt`

---

#### 5. Visualizations

**`1_accuracy_vs_explainability.png`**
- Scatter plot: Accuracy vs Trust Score
- Shows trade-off between performance and explainability
- **Key Insight**: Some models sacrifice explainability for accuracy

**`2_top_attack_features.png`**
- Horizontal bar chart: Top 10 features for attack detection
- Based on Random Forest feature importance
- **Use**: Understand what makes traffic suspicious

**`3_model_performance.png`**
- Multi-panel bar charts: All metrics for all models
- **Use**: Comprehensive performance comparison

**`4_faithfulness_metrics.png`**
- Grouped bar chart: Sufficiency, Comprehensiveness, AOPC
- **Use**: Compare explanation quality across models

**`5_trust_score_ranking.png`**
- Horizontal bar chart with color gradient
- Ranks models by explainability
- **Use**: Quick visual summary for presentations

---

### How to Use These Outputs

#### For Research Papers:
1. **Performance Table**: Use `model_performance_real.csv`
2. **Explainability Table**: Use `explainability_metrics_real.csv`
3. **Figures**: Include all 5 PNG visualizations
4. **Feature Analysis**: Reference top features files

#### For Security Deployment:
1. **Choose Model**: Random Forest (best balance)
2. **Load Model**: `rf_model.pkl`
3. **Feature Focus**: Top 10 features from `top_features_random_forest_real.txt`
4. **Monitoring**: Track these features in production

#### For Presentations:
1. **Slide 1**: `3_model_performance.png`
2. **Slide 2**: `1_accuracy_vs_explainability.png`
3. **Slide 3**: `2_top_attack_features.png`
4. **Slide 4**: `5_trust_score_ranking.png`

---

## 9. Key Findings

### Performance Results

**All models achieve >99% accuracy:**
- Random Forest: **99.32%** (best)
- LSTM: 99.28%
- FFNN: 99.21%
- Logistic Regression: 98.94%

**Key Insight:** Even simple models (Logistic Regression) perform excellently on this task.

---

### Explainability Results

**Trust Score Rankings:**
1. **Random Forest: 8.30/10** ⭐ Best explainability
2. Logistic Regression: 7.92/10
3. FFNN: 6.12/10
4. LSTM: 5.98/10

**Key Insight:** Complex models sacrifice explainability for marginal accuracy gains.

---

### Top Attack Indicators

**Most Important Network Features:**
1. **sbytes** (source bytes): Amount of data sent
2. **ct_srv_dst**: Connections to same destination service
3. **dur**: Connection duration
4. **sttl**: Source time-to-live
5. **dbytes**: Destination bytes

**Security Interpretation:**
- Attacks often involve unusual data volumes
- Port scanning creates many connections to same service
- Attack connections have different timing patterns
- TTL values can indicate spoofing or routing anomalies

---

### Accuracy vs Explainability Trade-off

**Finding:**
- Random Forest achieves 99.32% accuracy with 8.30/10 trust score
- LSTM achieves 99.28% accuracy (only 0.04% better) but 5.98/10 trust score

**Recommendation:**
- **Production Systems**: Use Random Forest
  - Best balance of accuracy and explainability
  - Security analysts can understand alerts
  - Easier to debug false positives

- **Research**: Compare all models
  - Demonstrates explainability trade-offs
  - Shows that complexity isn't always necessary

---

### Faithfulness Analysis

**Sufficiency Scores (Average: 0.913):**
- High scores indicate top features are sufficient
- Models rely primarily on highlighted features
- Explanations capture core decision logic

**Comprehensiveness Scores (Average: 0.414):**
- Moderate scores indicate some distributed importance
- Removing top features significantly changes predictions
- But models also use secondary features

**AOPC Scores (Simpler models: 1.0, Complex models: 0.6):**
- Traditional ML has monotonic feature importance
- Neural networks have more complex feature interactions
- Supports using Random Forest for production

---

### Methodological Contributions

1. **Comprehensive Evaluation Framework:**
   - Not just accuracy metrics
   - Quantitative explainability assessment
   - Faithfulness validation

2. **Multiple Explainability Methods:**
   - Built-in feature importance
   - LIME for local explanations
   - SHAP for game-theoretic attributions
   - Gradient-based for neural networks

3. **Practical Insights:**
   - Demonstrated that high accuracy doesn't require black boxes
   - Quantified explainability-performance trade-offs
   - Provided actionable feature rankings for security teams

---

### Implications for Cybersecurity

**1. Model Selection:**
- Don't default to deep learning
- Consider explainability requirements
- Balance multiple objectives

**2. Feature Engineering:**
- Focus on top 10-15 features identified
- Monitor these features in production
- Build alerts based on feature thresholds

**3. Analyst Trust:**
- Quantifiable explanation quality builds confidence
- Faithfulness metrics validate explainability claims
- Trust scores guide model deployment decisions

**4. Compliance:**
- Explainable models satisfy regulatory requirements
- Documented feature importance supports audits
- Faithfulness metrics demonstrate due diligence

---

## Conclusion

### What We Accomplished

✅ **Built** 4 high-performing intrusion detection models (>99% accuracy)

✅ **Explained** model decisions using multiple XAI techniques (LIME, SHAP, gradients)

✅ **Validated** explanation quality with faithfulness metrics (Sufficiency, Comprehensiveness, AOPC)

✅ **Identified** key network features indicating attacks

✅ **Demonstrated** that explainability doesn't require sacrificing performance

---

### Why This Matters

In **cybersecurity**, understanding **why** a model flags traffic as malicious is as important as the detection itself:

- **Trust**: Security analysts trust explanations they understand
- **Debugging**: Identify and fix false positives/negatives
- **Learning**: Discover new attack patterns
- **Compliance**: Meet regulatory explainability requirements
- **Deployment**: Confidently deploy models in production

---

### Best Model Recommendation

🏆 **Random Forest**

**Reasons:**
- ✅ Highest accuracy: 99.32%
- ✅ Best trust score: 8.30/10
- ✅ Fast training and inference
- ✅ Built-in feature importance
- ✅ Easy to deploy and maintain
- ✅ Interpretable for security teams

---

### Future Directions

1. **Real-time Deployment:**
   - Integrate with network monitoring tools
   - Build alert system based on top features
   - A/B test explanations with security analysts

2. **Advanced Explainability:**
   - Counterfactual explanations ("What if sbytes were lower?")
   - Concept-based explanations (group features semantically)
   - Time-series analysis for temporal patterns

3. **Model Improvement:**
   - Ensemble of explainable models
   - Attack-specific sub-models
   - Continuous learning from analyst feedback

4. **Evaluation:**
   - User studies with security professionals
   - Compare explanation methods empirically
   - Long-term monitoring of false positive rates

---

## References & Resources

### Datasets
- **UNSW-NB15**: Moustafa, N., & Slay, J. (2015). UNSW-NB15: a comprehensive data set for network intrusion detection systems.

### Explainability Methods
- **LIME**: Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?" Explaining the Predictions of Any Classifier.
- **SHAP**: Lundberg, S. M., & Lee, S. I. (2017). A Unified Approach to Interpreting Model Predictions.

### Faithfulness Metrics
- DeYoung, J., Jain, S., Rajani, N. F., Lehman, E., Xiong, C., Socher, R., & Wallace, B. C. (2020). ERASER: A Benchmark to Evaluate Rationalized NLP Models.

### Tools & Libraries
- **Scikit-learn**: Machine learning in Python
- **TensorFlow**: Deep learning framework
- **SHAP Library**: Shapley value computations
- **LIME Library**: Local interpretable explanations

---

**Project Documentation Complete** 🎉

For questions or clarifications, contact the team:
- Shruti Brahma
- Priyanka Singh
- Ishika Dubey

Course: Deep Learning 6011-03
