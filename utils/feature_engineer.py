"""
Feature Engineering for Aadhaar Risk Prediction
Creates features for predictive modeling and analysis
"""

import pandas as pd
import numpy as np
from typing import Tuple, List
from datetime import datetime, timedelta


class AadhaarFeatureEngine:
    """Generate features for risk prediction"""
    
    def __init__(self):
        """Initialize feature engineer"""
        self.reference_date = datetime(2026, 1, 17)  # Current date
    
    def create_unified_dataset(
        self, 
        enrolment: pd.DataFrame,
        demographic: pd.DataFrame,
        biometric: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Create unified dataset by aggregating and joining all three sources
        
        Args:
            enrolment: Enrolment DataFrame
            demographic: Demographic updates DataFrame
            biometric: Biometric updates DataFrame
            
        Returns:
            Unified DataFrame with all features
        """
        print("Creating unified dataset...")
        
        # Aggregate enrolment by pincode
        enrol_agg = enrolment.groupby(['state', 'district', 'pincode']).agg({
            'age_0_5': 'sum',
            'age_5_17': 'sum',
            'age_18_greater': 'sum',
            'date': ['min', 'max', 'count']
        }).reset_index()
        
        enrol_agg.columns = [
            'state', 'district', 'pincode',
            'total_enrol_0_5', 'total_enrol_5_17', 'total_enrol_18_plus',
            'first_enrol_date', 'last_enrol_date', 'enrol_days_count'
        ]
        
        # Aggregate demographic updates by pincode
        demo_agg = demographic.groupby(['state', 'district', 'pincode']).agg({
            'demo_age_5_17': 'sum',
            'demo_age_17_': 'sum',
            'date': ['min', 'max', 'count']
        }).reset_index()
        
        demo_agg.columns = [
            'state', 'district', 'pincode',
            'total_demo_5_17', 'total_demo_17_plus',
            'first_demo_date', 'last_demo_date', 'demo_days_count'
        ]
        
        # Aggregate biometric updates by pincode
        bio_agg = biometric.groupby(['state', 'district', 'pincode']).agg({
            'bio_age_5_17': 'sum',
            'bio_age_17_': 'sum',
            'date': ['min', 'max', 'count']
        }).reset_index()
        
        bio_agg.columns = [
            'state', 'district', 'pincode',
            'total_bio_5_17', 'total_bio_17_plus',
            'first_bio_date', 'last_bio_date', 'bio_days_count'
        ]
        
        # Merge all datasets
        unified = enrol_agg.merge(
            demo_agg, on=['state', 'district', 'pincode'], how='outer'
        ).merge(
            bio_agg, on=['state', 'district', 'pincode'], how='outer'
        )
        
        # Fill NaN values
        unified = unified.fillna(0)
        
        print(f"✓ Created unified dataset with {len(unified):,} pincodes")
        return unified
    
    def create_update_rate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate update rates as ratios of updates to enrolments
        
        Args:
            df: Unified DataFrame
            
        Returns:
            DataFrame with update rate features
        """
        print("Creating update rate features...")
        
        # Child update rates (5-17 age group)
        df['child_demo_rate'] = np.where(
            df['total_enrol_5_17'] > 0,
            df['total_demo_5_17'] / df['total_enrol_5_17'],
            0
        )
        
        df['child_bio_rate'] = np.where(
            df['total_enrol_5_17'] > 0,
            df['total_bio_5_17'] / df['total_enrol_5_17'],
            0
        )
        
        df['child_combined_update_rate'] = np.where(
            df['total_enrol_5_17'] > 0,
            (df['total_demo_5_17'] + df['total_bio_5_17']) / (2 * df['total_enrol_5_17']),
            0
        )
        
        # Adult update rates (18+ age group)
        df['adult_demo_rate'] = np.where(
            df['total_enrol_18_plus'] > 0,
            df['total_demo_17_plus'] / df['total_enrol_18_plus'],
            0
        )
        
        df['adult_bio_rate'] = np.where(
            df['total_enrol_18_plus'] > 0,
            df['total_bio_17_plus'] / df['total_enrol_18_plus'],
            0
        )
        
        df['adult_combined_update_rate'] = np.where(
            df['total_enrol_18_plus'] > 0,
            (df['total_demo_17_plus'] + df['total_bio_17_plus']) / (2 * df['total_enrol_18_plus']),
            0
        )
        
        # Overall update rate
        total_enrol = df['total_enrol_5_17'] + df['total_enrol_18_plus']
        total_updates = df['total_demo_5_17'] + df['total_demo_17_plus'] + \
                       df['total_bio_5_17'] + df['total_bio_17_plus']
        
        df['overall_update_rate'] = np.where(
            total_enrol > 0,
            total_updates / (2 * total_enrol),
            0
        )
        
        # Cap rates at reasonable maximum (some may exceed 1.0 due to multiple updates)
        rate_cols = [col for col in df.columns if 'rate' in col]
        df[rate_cols] = df[rate_cols].clip(upper=2.0)
        
        return df
    
    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create time-based features
        
        Args:
            df: Unified DataFrame
            
        Returns:
            DataFrame with temporal features
        """
        print("Creating temporal features...")
        
        # Days since last activity
        df['days_since_last_enrol'] = (
            self.reference_date - pd.to_datetime(df['last_enrol_date'])
        ).dt.days
        
        df['days_since_last_demo'] = (
            self.reference_date - pd.to_datetime(df['last_demo_date'])
        ).dt.days
        
        df['days_since_last_bio'] = (
            self.reference_date - pd.to_datetime(df['last_bio_date'])
        ).dt.days
        
        # Activity duration
        df['enrol_duration_days'] = (
            pd.to_datetime(df['last_enrol_date']) - pd.to_datetime(df['first_enrol_date'])
        ).dt.days
        
        # Activity frequency (activity per day)
        df['enrol_frequency'] = np.where(
            df['enrol_duration_days'] > 0,
            df['enrol_days_count'] / df['enrol_duration_days'],
            0
        )
        
        # Replace infinite values
        df = df.replace([np.inf, -np.inf], 0)
        
        return df
    
    def create_geographic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create geographic/categorical features
        
        Args:
            df: Unified DataFrame
            
        Returns:
            DataFrame with geographic features
        """
        print("Creating geographic features...")
        
        # Urban classification (simple heuristic based on pincode patterns)
        # Metro areas: Bangalore (560xxx), Delhi (110xxx), Mumbai (400xxx), etc.
        metro_prefixes = ['110', '400', '560', '600', '700', '201', '122']
        df['is_metro'] = df['pincode'].astype(str).str[:3].isin(metro_prefixes).astype(int)
        
        # Total enrolment volume (proxy for population)
        df['total_enrolments'] = (
            df['total_enrol_0_5'] + 
            df['total_enrol_5_17'] + 
            df['total_enrol_18_plus']
        )
        
        # State-level aggregates (for normalization)
        state_stats = df.groupby('state').agg({
            'total_enrolments': 'sum',
            'child_combined_update_rate': 'mean'
        }).rename(columns={
            'total_enrolments': 'state_total_enrolments',
            'child_combined_update_rate': 'state_avg_child_update_rate'
        })
        
        df = df.merge(state_stats, on='state', how='left')
        
        # Pincode's share of state enrolments
        df['pincode_state_share'] = np.where(
            df['state_total_enrolments'] > 0,
            df['total_enrolments'] / df['state_total_enrolments'],
            0
        )
        
        return df
    
    def create_risk_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create risk indicator features
        
        Args:
            df: Unified DataFrame with all features
            
        Returns:
            DataFrame with risk indicators
        """
        print("Creating risk indicators...")
        
        # Low update rate flag
        df['low_child_update_flag'] = (df['child_combined_update_rate'] < 0.4).astype(int)
        df['low_adult_update_flag'] = (df['adult_combined_update_rate'] < 0.3).astype(int)
        
        # Inactive flag (no recent updates)
        df['inactive_demo_flag'] = (df['days_since_last_demo'] > 365).astype(int)
        df['inactive_bio_flag'] = (df['days_since_last_bio'] > 365).astype(int)
        
        # High volume, low update (risky combination)
        df['high_vol_low_update'] = (
            (df['total_enrolments'] > df['total_enrolments'].quantile(0.75)) &
            (df['child_combined_update_rate'] < 0.4)
        ).astype(int)
        
        # Gap score: Expected updates - Actual updates
        df['child_update_gap'] = df['total_enrol_5_17'] - (
            df['total_demo_5_17'] + df['total_bio_5_17']
        )
        df['child_update_gap'] = df['child_update_gap'].clip(lower=0)
        
        # Percentage gap
        df['child_update_gap_pct'] = np.where(
            df['total_enrol_5_17'] > 0,
            (df['child_update_gap'] / df['total_enrol_5_17']) * 100,
            0
        )
        
        return df
    
    def create_all_features(
        self,
        enrolment: pd.DataFrame,
        demographic: pd.DataFrame,
        biometric: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Create complete feature set
        
        Args:
            enrolment: Enrolment DataFrame
            demographic: Demographic updates DataFrame
            biometric: Biometric updates DataFrame
            
        Returns:
            Complete feature DataFrame
        """
        # Create unified dataset
        unified = self.create_unified_dataset(enrolment, demographic, biometric)
        
        # Add all feature groups
        unified = self.create_update_rate_features(unified)
        unified = self.create_temporal_features(unified)
        unified = self.create_geographic_features(unified)
        unified = self.create_risk_indicators(unified)
        
        print(f"✓ Feature engineering complete: {unified.shape[1]} features created")
        return unified
    
    @staticmethod
    def get_feature_importance_names() -> List[str]:
        """Return list of key features for modeling"""
        return [
            'child_combined_update_rate',
            'adult_combined_update_rate',
            'total_enrolments',
            'days_since_last_bio',
            'days_since_last_demo',
            'is_metro',
            'pincode_state_share',
            'child_update_gap_pct',
            'enrol_frequency',
            'state_avg_child_update_rate'
        ]


if __name__ == "__main__":
    print("Feature engineering module loaded successfully")
