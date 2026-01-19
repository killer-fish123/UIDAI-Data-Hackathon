"""
Complete Aadhaar Hackathon Analysis Pipeline
Runs all analysis steps and generates final report
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

# Add utils to path
sys.path.append('../utils')

from data_loader import AadhaarDataLoader
from feature_engineer import AadhaarFeatureEngine
from visualizations import AadhaarVisualizer, create_executive_summary_plot

print("="*70)
print("DIGITAL DIVIDE PREDICTOR - COMPLETE ANALYSIS")
print("Aadhaar Hackathon - Government of India")
print("="*70)

# Step 1: Load Data
print("\n[1/7] Loading datasets...")
loader = AadhaarDataLoader()
enrolment = loader.load_enrolment_data()
demographic = loader.load_demographic_data()
biometric = loader.load_biometric_data()

# Step 2: Clean Data
print("\n[2/7] Cleaning data...")
enrolment_clean = loader.clean_data(enrolment)
demographic_clean = loader.clean_data(demographic)
biometric_clean = loader.clean_data(biometric)

# Save cleaned data
enrolment_clean.to_csv('../outputs/results/enrolment_clean.csv', index=False)
demographic_clean.to_csv('../outputs/results/demographic_clean.csv', index=False)
biometric_clean.to_csv('../outputs/results/biometric_clean.csv', index=False)
print(" Cleaned data saved")

# Step 3: Feature Engineering
print("\n[3/7] Creating features...")
feature_engineer = AadhaarFeatureEngine()
features_df = feature_engineer.create_all_features(enrolment_clean, demographic_clean, biometric_clean)

# Filter active pincodes
active_pincodes = features_df[features_df['total_enrol_5_17'] >= 100].copy()
print(f" Analyzing {len(active_pincodes):,} active pincodes")

# Step 4: Calculate Risk Scores
print("\n[4/7] Calculating risk scores...")
active_pincodes['risk_score'] = (
    (1 - active_pincodes['child_combined_update_rate'].clip(upper=1.0)) * 40 +
    (active_pincodes['child_update_gap_pct'].clip(upper=100) / 100) * 30 +
    (active_pincodes['inactive_bio_flag'] * 20) +
    ((active_pincodes['state_avg_child_update_rate'] - active_pincodes['child_combined_update_rate']).clip(lower=0) * 10)
).clip(lower=0, upper=100)

active_pincodes['risk_category'] = pd.cut(
    active_pincodes['risk_score'],
    bins=[0, 30, 50, 70, 100],
    labels=['Low', 'Medium', 'High', 'Critical']
)

# Step 5: Identify High-Risk Zones
print("\n[5/7] Identifying high-risk zones...")
high_risk = active_pincodes[active_pincodes['risk_category'].isin(['High', 'Critical'])].copy()
high_risk = high_risk.sort_values('risk_score', ascending=False)

print(f"🚨 HIGH-RISK PINCODES: {len(high_risk):,}")
print(f"   Affected Children: {high_risk['total_enrol_5_17'].sum():,.0f}")

# Save results
active_pincodes.to_csv('../outputs/results/features_with_risk_scores.csv', index=False)
high_risk.to_csv('../outputs/results/high_risk_pincodes_prioritized.csv', index=False)

# Step 6: Create Visualizations
print("\n[6/7] Generating visualizations...")
visualizer = AadhaarVisualizer()

# Create executive summary
top_states = high_risk.groupby('state')['total_enrol_5_17'].sum().sort_values(ascending=False).head(5).index.tolist()
create_executive_summary_plot(
    high_risk_count=len(high_risk),
    affected_population=int(high_risk['total_enrol_5_17'].sum()),
    top_states=top_states,
    save_path='../outputs/figures/executive_summary.png'
)
print(" Executive summary created")

# State-level analysis
state_risk = active_pincodes.groupby('state').agg({
    'risk_score': 'mean',
    'total_enrol_5_17': 'sum',
    'child_update_gap': 'sum'
}).sort_values('risk_score', ascending=False)

state_risk.to_csv('../outputs/results/state_level_risk_summary.csv')

# Step 7: Generate Summary Stats
print("\n[7/7] Generating final statistics...")

total_children = features_df['total_enrol_5_17'].sum()
total_demo_updates = features_df['total_demo_5_17'].sum()
total_bio_updates = features_df['total_bio_5_17'].sum()
avg_updates = (total_demo_updates + total_bio_updates) / 2
lifecycle_gap = total_children - avg_updates
gap_percentage = (lifecycle_gap / total_children) * 100

summary_stats = {
    'total_children_enrolled': int(total_children),
    'total_demo_updates': int(total_demo_updates),
    'total_bio_updates': int(total_bio_updates),
    'lifecycle_gap': int(lifecycle_gap),
    'gap_percentage': float(gap_percentage),
    'high_risk_pincodes': len(high_risk),
    'affected_population': int(high_risk['total_enrol_5_17'].sum()),
    'critical_pincodes': len(active_pincodes[active_pincodes['risk_category'] == 'Critical']),
    'avg_risk_score': float(active_pincodes['risk_score'].mean()),
    'top_5_states': top_states
}

import json
with open('../outputs/results/summary_statistics.json', 'w') as f:
    json.dump(summary_stats, f, indent=2)

print("\n" + "="*70)
print("ANALYSIS COMPLETE!")
print("="*70)
print(f"\n KEY FINDINGS:")
print(f"   • Lifecycle Gap: {lifecycle_gap/1e6:.2f} Million children")
print(f"   • Gap Percentage: {gap_percentage:.1f}%")
print(f"   • High-Risk Pincodes: {len(high_risk):,}")
print(f"   • Affected Children: {high_risk['total_enrol_5_17'].sum()/1e6:.2f} Million")
print(f"   • Top Risk States: {', '.join(top_states[:3])}")
print(f"\n All outputs saved to: ../outputs/")
print("="*70)

