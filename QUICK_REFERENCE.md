# Network Intrusion Detection with Explainability
## Executive Summary

**Team:** Shruti Brahma, Priyanka Singh, Ishika Dubey
**Course:** Deep Learning 6011-03

---

## Project at a Glance

### What We Built
A machine learning system that:
1. **Detects** cyber attacks in network traffic (99%+ accuracy)
2. **Explains** why traffic is flagged as malicious
3. **Validates** that explanations are trustworthy

### Why It Matters
Traditional AI models are "black boxes" - they detect attacks but can't explain why. This creates problems:
- Security analysts can't trust unexplained alerts
- Debugging false alarms is impossible
- Regulatory compliance requires explainability

**Our Solution:** Combine high-performance detection with validated explainability.

---

## Methodology

### Dataset: UNSW-NB15
- Modern network intrusion dataset
- 49 features describing network connections
- Labels: Normal vs Attack traffic

### Four Models Trained
1. **Logistic Regression** - Simple, linear baseline
2. **Random Forest** - Ensemble of decision trees
3. **FFNN** - Deep feedforward neural network
4. **LSTM** - Recurrent network with memory

### Explainability Techniques
1. **Feature Importance** - Which features matter most?
2. **LIME** - Local explanations for individual predictions
3. **SHAP** - Game theory-based feature attributions

### Faithfulness Metrics (Novel Contribution)
We quantitatively validate explanations using three metrics:

1. **Sufficiency** - Are top features enough for prediction?
2. **Comprehensiveness** - Are top features necessary?
3. **AOPC** - Do features decrease importance monotonically?

**Trust Score = (Sufficiency + Comprehensiveness + AOPC) / 3 × 10**

---

## Key Results

### Performance
All models achieve excellent accuracy:
- 🥇 **Random Forest: 99.32%**
- 🥈 LSTM: 99.28%
- 🥉 FFNN: 99.21%
- Logistic Regression: 98.94%

### Explainability
But explainability varies significantly:
- 🥇 **Random Forest: 8.30/10 trust score**
- 🥈 Logistic Regression: 7.92/10
- 🥉 FFNN: 6.12/10
- LSTM: 5.98/10

### Critical Finding
**Random Forest offers the best balance:**
- Highest accuracy (99.32%)
- Best explainability (8.30/10 trust)
- Fast and easy to deploy

**Conclusion:** Complex deep learning isn't necessary for this task.

---

## Top Attack Indicators

The 5 most important network features for detecting attacks:

1. **sbytes** - Amount of data sent (attacks send unusual volumes)
2. **ct_srv_dst** - Connections to same service (port scanning pattern)
3. **dur** - Connection duration (attacks have different timing)
4. **sttl** - Source TTL (can indicate IP spoofing)
5. **dbytes** - Amount of data received (command & control patterns)

---

## Files Generated

### Models (4 files)
- `lr_model.pkl`, `rf_model.pkl`, `ffnn_model.h5`, `lstm_model.h5`

### Results (3 CSV files)
- `model_performance_real.csv` - Accuracy metrics
- `explainability_metrics_real.csv` - Trust scores
- `final_summary.csv` - Combined results

### Visualizations (5 PNG files)
- Publication-ready figures

---

## The Bottom Line

### Problem
Black box AI in cybersecurity lacks trust and explainability.

### Solution
We built high-accuracy models with validated explanations.

### Impact
- ✅ 99.32% accuracy
- ✅ 8.30/10 trust score
- ✅ Actionable feature rankings
- ✅ Ready for deployment

### Innovation
First study to apply comprehensive faithfulness metrics to network intrusion detection.

---

**For Full Details:** See `PROJECT_DOCUMENTATION.md`
