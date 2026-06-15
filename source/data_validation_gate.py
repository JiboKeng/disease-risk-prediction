
import os
import yaml
import pandas as pd
from source.log import logger

class DataQualityGate:
    """
    Acts as a runtime checkpoint. Inspects the final preprocessed artifact
    to ensure it meets strict mathematical and structural criteria before training.
    """
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        self.artifact_path = os.path.join(
        self.config['paths']['processed_data_path'])
        self.gate_rules = self.config.get('validation_gate', {})

    def execute_quality_checks(self) -> bool:
        """Runs all validation rules. Returns True if passed, raises Exception if failed."""
        logger.info("Initializing Runtime Data Quality Gate...")

        # Rule 1: Check Artifact Existence
        if not os.path.exists(self.artifact_path):
            logger.error(f"Data Gate Failure: Processed artifact missing at expected path location: {self.artifact_path}")
            raise FileNotFoundError(f"Processed data artifact not found at: {self.artifact_path}")

        df = pd.read_csv(self.artifact_path)
        # Rule 2: Check for Empty Payload
        if df.empty:
            logger.error("Data Gate Failure: The processed dataset is completely empty.")
            raise ValueError("Data Validation Error: Empty DataFrame.")

        # Rule 3: Column Count Verification
        expected_cols = self.gate_rules['expected_column_count']
        if len(df.columns) != expected_cols:
            logger.error(f"Data Gate Failure: Expected {expected_cols} columns, found {len(df.columns)}.")
            raise ValueError("Data Validation Error: Structural column mismatch.")

        # Rule 4: Data Quality Check Parameter (Missing Values)
        max_missing = self.gate_rules['max_allowable_missing_pct']
        total_missing_pct = (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100
        if total_missing_pct > max_missing:
            logger.error(f"Data Gate Failure: Missing data ({total_missing_pct:.2f}%) exceeds allowable threshold ({max_missing}%).")
            raise ValueError("Data Validation Error: Imputation phase failed to clean matrix.")

       # Rule 5: Target Variable Distribution & Bias Check
        target_col = self.gate_rules['target_column']
        if target_col not in df.columns:
            logger.error(f"Data Gate Failure: Target column '{target_col}' is missing.")
            raise KeyError("Data Validation Error: Target column not found.")

        if self.gate_rules['require_binary_target']:
            unique_classes = df[target_col].nunique()
            class_proportions = df[target_col].value_counts(normalize=True) * 100
            minority_pct = class_proportions.min()
            majority_pct = class_proportions.max()
            
            # Precaution 1: Monolithic Target (Critical Failure)
            if unique_classes < 2:
                logger.error("Data Gate Failure: Target column contains only ONE class. The model cannot learn.")
                raise ValueError("Data Validation Error: Monolithic target distribution.")
            
            # Precaution 2: Severe Class Imbalance (Warning & Strategy Injection)
            elif minority_pct < self.gate_rules['imbalance_warning_threshold']:
                logger.warning(
                    f"DATA BIAS ALERT: Severe class imbalance detected. "
                    f"Majority Class: {majority_pct:.1f}%, Minority Class: {minority_pct:.1f}%."
                )
                logger.warning(
                    "RECOMMENDED COMBAT STRATEGIES FOR DOWNSTREAM PIPELINE:\n"
                    "1. Metrics: DO NOT use Accuracy. It will be misleading. Optimize for ROC-AUC (Area Under the Curve), Precision, or Recall instead.\n"
                    "2. Sampling: Implement SMOTE (Synthetic Minority Over-sampling Technique) in your pipeline to synthetically generate minority class records.\n"
                    "3. Validation: Use Stratified K-Fold Cross-Validation to ensure all training splits maintain this exact class ratio."
                )
            
            # Precaution 3: Healthy Distribution (Pass)
            else:
                logger.info(
                    f"Target Distribution Check Passed (Healthy): "
                    f"Class 0 ({class_proportions.get(0, 0):.1f}%), Class 1 ({class_proportions.get(1, 0):.1f}%)"
                )
        return True

if __name__ == "__main__":
    gate = DataQualityGate()
    gate.execute_quality_checks()