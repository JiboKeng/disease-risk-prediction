
import os
import yaml
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') # Prevents GUI popups blocking the terminal
import matplotlib.pyplot as plt
import seaborn as sns
from source.log import logger

class AutomatedEDA:
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        self.plots_dir = self.config['paths']['plots_dir']
        os.makedirs(self.plots_dir, exist_ok=True)

    def enforce_impossible_bounds(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clips or drops values that are biologically impossible based on config."""
        bounds = self.config['preprocessing']['impossible_bounds']
        for col, limits in bounds.items():
            if col in df.columns:
                lower, upper = limits.get('lower'), limits.get('upper')
                # Count violations before clipping
                violations = df[(df[col] < lower) | (df[col] > upper)].shape[0]
                if violations > 0:
                    logger.warning(f"[{col}] Found {violations} totally impossible states. Enforcing bounds: {lower} to {upper}.")
                    df[col] = df[col].clip(lower=lower, upper=upper)
        return df

    def assess_data_quality(self, df: pd.DataFrame):
        """Analyzes missing values, skewness, outliers, and determines processing strategies."""
        logger.info("Initiating Automated Quality & Distribution Assessment...")
        insights = {"columns_to_drop": [], "imputation_strategy": {}}

        # 1. Missing value percentafes
        threshold = self.config['preprocessing']['drop_threshold_percent']
        missing_pct = (df.isnull().sum() / len(df)) * 100
        for col, pct in missing_pct.items():
            if pct > threshold:
                logger.warning(f"Feature '{col}' exceeds missing threshold ({pct:.1f}%). Flagging for drop.")
                insights["columns_to_drop"].append(col)

        # 2. Skewness & Outlier 
        num_features = self.config['preprocessing']['numerical_features']
        for col in df.columns:
            if col in insights["columns_to_drop"]:
                continue

            if col in num_features:
                # Log Skewness
                skew_val = df[col].skew()
                logger.info(f"[{col}] Distribution Skewness: {skew_val:.2f}")

                # IQR Outlier Detection
                Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
                IQR = Q3 - Q1
                outliers = df[(df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR))]
                
                # Rule: Outliers + High Skew (>1 or <-1) = Median Imputation
                if len(outliers) > 0 or abs(skew_val) > 1.0:
                    insights["imputation_strategy"][col] = "median"
                else:
                    insights["imputation_strategy"][col] = "mean"
            
            elif col in self.config['preprocessing']['categorical_features']:
                insights["imputation_strategy"][col] = "mode"

        # Save findings back to config
        self.config['eda_insights'] = insights
        with open(self.config_path, "w") as f:
            yaml.dump(self.config, f, default_flow_style=False)
        logger.info("EDA Insights successfully committed to config.yaml.")

    def generate_univariate_analysis(self, df: pd.DataFrame):
        """Generates individual distributions (Histograms for Num, Countplots for Cat)."""
        logger.info("Generating Univariate Visualizations...")
        num_features = [f for f in self.config['preprocessing']['numerical_features'] if f in df.columns]
        
        if num_features:
            plt.figure(figsize=(15, 6))
            for i, col in enumerate(num_features, 1):
                plt.subplot(1, len(num_features), i)
                sns.histplot(df[col], kde=True, color='skyblue')
                plt.title(f'{col} (Skew: {df[col].skew():.2f})')
            plt.tight_layout()
            plt.savefig(os.path.join(self.plots_dir, "univariate_numerical.png"))
            plt.close()

    def generate_bivariate_analysis(self, df: pd.DataFrame):
        """Generates relationship plots against the Target variable."""
        logger.info("Generating Bivariate Visualizations against Target...")
        num_features = [f for f in self.config['preprocessing']['numerical_features'] if f in df.columns]
        target = "target"

        if target in df.columns and num_features:
            plt.figure(figsize=(15, 6))
            for i, col in enumerate(num_features, 1):
                plt.subplot(1, len(num_features), i)
                sns.scatterplot(x=df[target], y=df[col], hue=df[target], palette='Set2')
                plt.title(f'{col} vs Target')
            plt.tight_layout()
            plt.savefig(os.path.join(self.plots_dir, "bivariate_target_relationships.png"))
            plt.close()