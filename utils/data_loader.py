"""
Data Loading Utilities for Aadhaar Analysis
Handles loading and preprocessing of enrolment, demographic, and biometric datasets
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
import glob
from tqdm import tqdm


class AadhaarDataLoader:
    """Load and preprocess Aadhaar datasets"""
    
    def __init__(self, base_path: str = ".."):
        """
        Initialize data loader
        
        Args:
            base_path: Base directory containing dataset folders
        """
        self.base_path = Path(base_path)
        self.enrolment_path = self.base_path / "data" / "api_data_aadhar_enrolment"
        self.demographic_path = self.base_path / "data" / "api_data_aadhar_demographic"
        self.biometric_path = self.base_path / "data" / "api_data_aadhar_biometric"
        
    def load_enrolment_data(self) -> pd.DataFrame:
        """
        Load all enrolment CSV files and concatenate
        
        Returns:
            DataFrame with columns: date, state, district, pincode, age_0_5, age_5_17, age_18_greater
        """
        print("Loading enrolment data...")
        csv_files = glob.glob(str(self.enrolment_path / "*.csv"))
        
        dfs = []
        for file in tqdm(csv_files, desc="Enrolment files"):
            df = pd.read_csv(file)
            dfs.append(df)
        
        combined = pd.concat(dfs, ignore_index=True)
        combined = self._preprocess_dates(combined)
        
        print(f" Loaded {len(combined):,} enrolment records")
        return combined
    
    def load_demographic_data(self) -> pd.DataFrame:
        """
        Load all demographic update CSV files and concatenate
        
        Returns:
            DataFrame with columns: date, state, district, pincode, demo_age_5_17, demo_age_17_
        """
        print("Loading demographic update data...")
        csv_files = glob.glob(str(self.demographic_path / "*.csv"))
        
        dfs = []
        for file in tqdm(csv_files, desc="Demographic files"):
            df = pd.read_csv(file)
            dfs.append(df)
        
        combined = pd.concat(dfs, ignore_index=True)
        combined = self._preprocess_dates(combined)
        
        print(f" Loaded {len(combined):,} demographic update records")
        return combined
    
    def load_biometric_data(self) -> pd.DataFrame:
        """
        Load all biometric update CSV files and concatenate
        
        Returns:
            DataFrame with columns: date, state, district, pincode, bio_age_5_17, bio_age_17_
        """
        print("Loading biometric update data...")
        csv_files = glob.glob(str(self.biometric_path / "*.csv"))
        
        dfs = []
        for file in tqdm(csv_files, desc="Biometric files"):
            df = pd.read_csv(file)
            dfs.append(df)
        
        combined = pd.concat(dfs, ignore_index=True)
        combined = self._preprocess_dates(combined)
        
        print(f" Loaded {len(combined):,} biometric update records")
        return combined
    
    def load_all_datasets(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load all three datasets
        
        Returns:
            Tuple of (enrolment_df, demographic_df, biometric_df)
        """
        enrolment = self.load_enrolment_data()
        demographic = self.load_demographic_data()
        biometric = self.load_biometric_data()
        
        return enrolment, demographic, biometric
    
    def _preprocess_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert date strings to datetime objects
        
        Args:
            df: DataFrame with 'date' column in DD-MM-YYYY format
            
        Returns:
            DataFrame with datetime 'date' column
        """
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y', errors='coerce')
        return df
    
    @staticmethod
    def clean_data(df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean dataset: handle missing values, remove duplicates, fix data types
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        # Remove duplicates
        df = df.drop_duplicates()
        
        # Handle missing values in geographic columns
        df = df.dropna(subset=['state', 'district'])
        
        # Convert pincode to string (preserve leading zeros)
        if 'pincode' in df.columns:
            df['pincode'] = df['pincode'].astype(str).str.zfill(6)
        
        # Fill missing counts with 0
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(0)
        
        # Standardize state names (remove extra spaces, capitalize)
        if 'state' in df.columns:
            df['state'] = df['state'].str.strip().str.title()
        if 'district' in df.columns:
            df['district'] = df['district'].str.strip().str.title()
        
        return df
    
    @staticmethod
    def get_data_summary(df: pd.DataFrame, name: str = "Dataset") -> Dict:
        """
        Generate summary statistics for a dataset
        
        Args:
            df: DataFrame to summarize
            name: Name of the dataset
            
        Returns:
            Dictionary with summary statistics
        """
        summary = {
            'name': name,
            'total_records': len(df),
            'unique_states': df['state'].nunique() if 'state' in df.columns else 0,
            'unique_districts': df['district'].nunique() if 'district' in df.columns else 0,
            'unique_pincodes': df['pincode'].nunique() if 'pincode' in df.columns else 0,
            'date_range': (df['date'].min(), df['date'].max()) if 'date' in df.columns else None,
            'missing_values': df.isnull().sum().to_dict(),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2
        }
        return summary
    
    @staticmethod
    def aggregate_by_location(df: pd.DataFrame, level: str = 'state') -> pd.DataFrame:
        """
        Aggregate data by geographic level
        
        Args:
            df: DataFrame with geographic columns
            level: Aggregation level ('state', 'district', or 'pincode')
            
        Returns:
            Aggregated DataFrame
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if level == 'state':
            group_cols = ['state']
        elif level == 'district':
            group_cols = ['state', 'district']
        else:  # pincode
            group_cols = ['state', 'district', 'pincode']
        
        return df.groupby(group_cols)[numeric_cols].sum().reset_index()


def quick_load_sample(n_rows: int = 10000) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Quick load sample data for testing
    
    Args:
        n_rows: Number of rows to load from each dataset
        
    Returns:
        Tuple of sample dataframes
    """
    loader = AadhaarDataLoader()
    
    # Load only first file with limited rows
    enrol = pd.read_csv(
        loader.enrolment_path / "api_data_aadhar_enrolment_0_500000.csv",
        nrows=n_rows
    )
    demo = pd.read_csv(
        loader.demographic_path / "api_data_aadhar_demographic_0_500000.csv",
        nrows=n_rows
    )
    bio = pd.read_csv(
        loader.biometric_path / "api_data_aadhar_biometric_0_500000.csv",
        nrows=n_rows
    )
    
    # Preprocess dates
    loader_instance = AadhaarDataLoader()
    enrol = loader_instance._preprocess_dates(enrol)
    demo = loader_instance._preprocess_dates(demo)
    bio = loader_instance._preprocess_dates(bio)
    
    return enrol, demo, bio


if __name__ == "__main__":
    # Test the loader
    loader = AadhaarDataLoader()
    enrolment, demographic, biometric = loader.load_all_datasets()
    
    print("\n=== Data Summary ===")
    print(loader.get_data_summary(enrolment, "Enrolment"))
    print(loader.get_data_summary(demographic, "Demographic"))
    print(loader.get_data_summary(biometric, "Biometric"))
