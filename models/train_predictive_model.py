"""
ML Predictive Model: Predict Future High-Risk Pincodes
Random Forest + XGBoost Ensemble
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, 
                            roc_curve, accuracy_score, precision_recall_fscore_support)
from xgboost import XGBClassifier
import joblib
import json
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("ML PREDICTIVE MODEL TRAINING")
print("Predicting Future High-Risk Pincodes for Aadhaar Updates")
print("="*70)

# Step 1: Load and Prepare Data
print("\n[1/7] Loading data and preparing features...")
features = pd.read_csv('../outputs/results/features_with_risk_scores.csv')
print(f" Loaded {len(features)} pincodes with {features.shape[1]} features")

# Create binary target variable
features['future_high_risk'] = (features['risk_category'].isin(['High', 'Critical'])).astype(int)
print(f" Target distribution: {features['future_high_risk'].value_counts().to_dict()}")

# Select feature columns (exclude identifiers and target-related)
exclude_cols = ['state', 'district', 'pincode', 'risk_category', 'future_high_risk', 
                'state_normalized', 'district_normalized']
feature_cols = [col for col in features.columns if col not in exclude_cols]

# Remove non-numeric columns
X_temp = features[feature_cols]
numeric_cols = X_temp.select_dtypes(include=[np.number]).columns.tolist()
feature_cols = numeric_cols
print(f" Using {len(feature_cols)} numeric features for prediction")

# Prepare X and y
X = features[feature_cols].fillna(0)
y = features['future_high_risk']

print(f"\nClass Balance:")
print(f"  Low/Medium Risk (0): {(y==0).sum()} ({(y==0).sum()/len(y)*100:.1f}%)")
print(f"  High/Critical Risk (1): {(y==1).sum()} ({(y==1).sum()/len(y)*100:.1f}%)")

# Step 2: Feature Selection
print("\n[2/7] Analyzing feature importance...")

# Quick feature importance using Random Forest
rf_quick = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf_quick.fit(X, y)

# Get feature importance
feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': rf_quick.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\nTop 10 Most Important Features:")
for idx, row in feature_importance.head(10).iterrows():
    print(f"  {row['feature']}: {row['importance']:.4f}")

# Select top 25 features
top_features = feature_importance.head(25)['feature'].tolist()
X_selected = X[top_features]

print(f"\n Selected top {len(top_features)} features for final model")

# Visualize feature importance
fig, ax = plt.subplots(figsize=(12, 8))
top_20 = feature_importance.head(20)
colors = plt.cm.viridis(np.linspace(0, 1, len(top_20)))
bars = ax.barh(range(len(top_20)), top_20['importance'], color=colors, edgecolor='black')
ax.set_yticks(range(len(top_20)))
ax.set_yticklabels(top_20['feature'], fontsize=9)
ax.set_xlabel('Importance Score', fontsize=12)
ax.set_title('Top 20 Feature Importance for Risk Prediction', fontsize=14, fontweight='bold')
ax.invert_yaxis()
ax.grid(True, alpha=0.3, axis='x')

for i, (idx, row) in enumerate(top_20.iterrows()):
    ax.text(row['importance'], i, f" {row['importance']:.3f}", va='center', fontsize=8)

plt.tight_layout()
plt.savefig('../outputs/figures/feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print(" Saved: feature_importance.png")

# Step 3: Train-Test Split
print("\n[3/7] Splitting data for training and testing...")
X_train, X_test, y_train, y_test = train_test_split(
    X_selected, y, test_size=0.2, random_state=42, stratify=y
)
print(f" Training set: {len(X_train)} samples")
print(f" Test set: {len(X_test)} samples")

# Step 4: Train Models
print("\n[4/7] Training machine learning models...")

# Random Forest with optimized parameters
print("  Training Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1,
    verbose=0
)
rf_model.fit(X_train, y_train)
print("   Random Forest trained")

# XGBoost with optimized parameters
print("  Training XGBoost...")
xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=10,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=(y_train==0).sum()/(y_train==1).sum(),  # Handle imbalance
    random_state=42,
    n_jobs=-1,
    verbosity=0
)
xgb_model.fit(X_train, y_train)
print("   XGBoost trained")

# Ensemble Voting Classifier
print("  Creating ensemble model...")
ensemble_model = VotingClassifier(
    estimators=[('rf', rf_model), ('xgb', xgb_model)],
    voting='soft',
    n_jobs=-1
)
ensemble_model.fit(X_train, y_train)
print("   Ensemble model created")

# Step 5: Model Evaluation
print("\n[5/7] Evaluating model performance...")

models = {
    'Random Forest': rf_model,
    'XGBoost': xgb_model,
    'Ensemble': ensemble_model
}

results = {}

for name, model in models.items():
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    results[name] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc
    }
    
    print(f"\n{name} Performance:")
    print(f"  Accuracy:  {accuracy:.3f}")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall:    {recall:.3f}")
    print(f"  F1 Score:  {f1:.3f}")
    print(f"  ROC-AUC:   {roc_auc:.3f}")

# Choose best model (highest F1 score)
best_model_name = max(results, key=lambda k: results[k]['f1_score'])
best_model = models[best_model_name]
print(f"\n🏆 Best Model: {best_model_name} (F1: {results[best_model_name]['f1_score']:.3f})")

# Step 6: Generate Visualizations
print("\n[6/7] Creating evaluation visualizations...")

# Confusion Matrix
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, (name, model) in enumerate(models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=['Low/Medium', 'High/Critical'],
                yticklabels=['Low/Medium', 'High/Critical'])
    axes[idx].set_title(f'{name}\nAccuracy: {results[name]["accuracy"]:.3f}', fontweight='bold')
    axes[idx].set_ylabel('Actual')
    axes[idx].set_xlabel('Predicted')

plt.tight_layout()
plt.savefig('../outputs/figures/confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print(" Saved: confusion_matrix.png")

# ROC Curves
fig, ax = plt.subplots(figsize=(10, 8))

for name, model in models.items():
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    auc = results[name]['roc_auc']
    ax.plot(fpr, tpr, linewidth=2, label=f'{name} (AUC = {auc:.3f})')

ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../outputs/figures/roc_curve.png', dpi=300, bbox_inches='tight')
plt.close()
print(" Saved: roc_curve.png")

# Model comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

metrics_df = pd.DataFrame(results).T
metrics_plot = metrics_df[['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']]

# Bar chart
metrics_plot.plot(kind='bar', ax=axes[0], color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'],
                  edgecolor='black', width=0.7)
axes[0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Score', fontsize=12)
axes[0].set_xlabel('Model', fontsize=12)
axes[0].set_xticklabels(metrics_plot.index, rotation=0)
axes[0].legend(title='Metrics', bbox_to_anchor=(1.05, 1), loc='upper left')
axes[0].grid(True, alpha=0.3, axis='y')
axes[0].set_ylim([0, 1])

# Add values on bars
for container in axes[0].containers:
    axes[0].bar_label(container, fmt='%.2f', fontsize=8)

# Heatmap
sns.heatmap(metrics_plot, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[1], 
            cbar_kws={'label': 'Score'}, vmin=0, vmax=1)
axes[1].set_title('Performance Metrics Heatmap', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Metric', fontsize=12)
axes[1].set_ylabel('Model', fontsize=12)

plt.tight_layout()
plt.savefig('../outputs/figures/model_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print(" Saved: model_comparison.png")

# Step 7: Generate Predictions
print("\n[7/7] Generating predictions for all pincodes...")

# Predict on full dataset
features['risk_probability'] = best_model.predict_proba(X_selected)[:, 1]
features['predicted_risk_category'] = best_model.predict(X_selected)
features['predicted_risk_label'] = features['predicted_risk_category'].map({
    0: 'Low/Medium Risk',
    1: 'High/Critical Risk'
})

# Create risk tiers based on probability
def assign_risk_tier(prob):
    if prob >= 0.8:
        return 'Critical'
    elif prob >= 0.6:
        return 'High'
    elif prob >= 0.4:
        return 'Medium'
    else:
        return 'Low'

features['predicted_risk_tier'] = features['risk_probability'].apply(assign_risk_tier)

print(f"\nPredicted Risk Distribution:")
print(features['predicted_risk_tier'].value_counts())

# Export predictions
predictions_export = features[[
    'state', 'district', 'pincode', 'risk_score', 'risk_category',
    'risk_probability', 'predicted_risk_tier', 'total_enrol_5_17', 
    'child_update_gap', 'child_combined_update_rate'
]].sort_values('risk_probability', ascending=False)

predictions_export.to_csv('../outputs/results/predicted_future_risks.csv', index=False)
print(f" Saved: predicted_future_risks.csv ({len(predictions_export)} pincodes)")

# Export top 50 likely to become high-risk (currently not high-risk but high probability)
emerging_risks = features[
    (features['risk_category'].isin(['Low', 'Medium'])) & 
    (features['risk_probability'] >= 0.5)
].sort_values('risk_probability', ascending=False).head(50)

emerging_export = emerging_risks[[
    'state', 'district', 'pincode', 'risk_score', 'risk_category',
    'risk_probability', 'predicted_risk_tier', 'total_enrol_5_17', 'child_update_gap'
]]

emerging_export.to_csv('../outputs/results/emerging_high_risk_pincodes.csv', index=False)
print(f" Saved: emerging_high_risk_pincodes.csv ({len(emerging_export)} pincodes)")

# Save models
joblib.dump(rf_model, '../outputs/models/model_random_forest.pkl')
joblib.dump(xgb_model, '../outputs/models/model_xgboost.pkl')
joblib.dump(best_model, '../outputs/models/model_best.pkl')
joblib.dump(top_features, '../outputs/models/selected_features.pkl')
print(f" Saved: All models exported to outputs/models/")

# Save metrics
with open('../outputs/results/model_performance_metrics.json', 'w') as f:
    json.dump(results, f, indent=2)
print(" Saved: model_performance_metrics.json")

# Create summary visualization
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Top 20 emerging risks
top_emerging = emerging_export.head(20)
colors_emerging = plt.cm.Reds(top_emerging['risk_probability'])
axes[0, 0].barh(range(len(top_emerging)), top_emerging['risk_probability'], 
                color=colors_emerging, edgecolor='black')
axes[0, 0].set_yticks(range(len(top_emerging)))
axes[0, 0].set_yticklabels([f"{row['state'][:10]}, {row['district'][:15]}" 
                            for _, row in top_emerging.iterrows()], fontsize=8)
axes[0, 0].set_xlabel('Risk Probability', fontsize=11)
axes[0, 0].set_title('Top 20 Emerging High-Risk Pincodes\n(Currently Low/Medium, Predicted High)', 
                     fontsize=12, fontweight='bold')
axes[0, 0].invert_yaxis()
axes[0, 0].grid(True, alpha=0.3, axis='x')

# Risk tier distribution
tier_counts = features['predicted_risk_tier'].value_counts()
colors_pie = ['#d62728', '#ff7f0e', '#ffcc00', '#2ca02c']
wedges, texts, autotexts = axes[0, 1].pie(
    tier_counts.values,
    labels=tier_counts.index,
    autopct='%1.1f%%',
    colors=colors_pie,
    startangle=90,
    textprops={'fontsize': 11, 'fontweight': 'bold'}
)
axes[0, 1].set_title('Predicted Risk Tier Distribution\n(All Pincodes)', fontsize=12, fontweight='bold')

# Probability distribution
axes[1, 0].hist(features['risk_probability'], bins=50, color='#1f77b4', alpha=0.7, edgecolor='black')
axes[1, 0].axvline(0.5, color='red', linestyle='--', linewidth=2, label='Decision Threshold')
axes[1, 0].set_xlabel('Risk Probability', fontsize=11)
axes[1, 0].set_ylabel('Number of Pincodes', fontsize=11)
axes[1, 0].set_title('Risk Probability Distribution', fontsize=12, fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Current vs Predicted risk categories
comparison = pd.crosstab(features['risk_category'], features['predicted_risk_tier'], 
                        normalize='index') * 100
sns.heatmap(comparison, annot=True, fmt='.1f', cmap='YlOrRd', ax=axes[1, 1],
            cbar_kws={'label': 'Percentage'})
axes[1, 1].set_title('Current vs Predicted Risk Categories (%)', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Predicted Risk Tier', fontsize=11)
axes[1, 1].set_ylabel('Current Risk Category', fontsize=11)

plt.tight_layout()
plt.savefig('../outputs/figures/ml_prediction_summary.png', dpi=300, bbox_inches='tight')
plt.close()
print(" Saved: ml_prediction_summary.png")

print("\n" + "="*70)
print(" ML MODEL TRAINING COMPLETE!")
print("="*70)
print(f"\nBest Model: {best_model_name}")
print(f"  F1 Score: {results[best_model_name]['f1_score']:.3f}")
print(f"  ROC-AUC:  {results[best_model_name]['roc_auc']:.3f}")
print(f"\nKey Insights:")
print(f"  • {len(emerging_export)} pincodes identified as emerging risks")
print(f"  • Top risk indicator: {feature_importance.iloc[0]['feature']}")
print(f"  • Model can predict high-risk zones with {results[best_model_name]['precision']:.1%} precision")
print(f"\nOutputs saved to:")
print(f"  • outputs/figures/ (4 visualization files)")
print(f"  • outputs/results/ (3 prediction CSV files)")
print(f"  • outputs/models/ (4 model pickle files)")
print("="*70)

