import os
import yaml
import pandas as pd
import numpy as np
from source.database import DatabaseManager
from source.log import logger
from source.eda_engine import AutomatedEDA

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder

class ClinicalDataProcessor:
    """
    Object-Oriented Preprocessing Engine.
    Coordinates database extraction, strict type enforcement, automated EDA rules,
    and dynamic imputation without hardcoded variables.
    """
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self._load_config()
        self.db = DatabaseManager()
        self.eda = AutomatedEDA(config_path)
        
        # Ensure output dir exists for the final processed artifact
        self.artifacts_dir = self.config['paths']['artifacts_dir']
        os.makedirs(self.artifacts_dir, exist_ok=True)

        self.processed_data_path = self.config['paths']['processed_data_path']
    
    def _load_config(self):
        """Loads or reloads the YAML configuration state."""
        with open(self.config_path, "r") as f:
            self.config = yaml.safe_load(f)

    def build_preprocessing_transformer(self) -> ColumnTransformer:
        """
         designs a ColumnTransformer mapping scaling transformations to 
        numeric distributions and isolated encoding techniques to distinct categoricals.
        """
        self._load_config() # Refresh state
        cfg_pre = self.config['preprocessing_two']
        
        raw_num_features = cfg_pre['features']['numerical']
        raw_cat_features = cfg_pre['features']['categorical']
        
        encoding_cfg = self.config.get('encoding', {})
        default_method = encoding_cfg.get('default_method', 'label')
        overrides = encoding_cfg.get('overrides', {})
        
        # Explicitly drop 'ca' and 'thal' from the expected transformer targets
        num_features = [col for col in raw_num_features if col not in ['ca', 'thal']]
        cat_features = [col for col in raw_cat_features if col not in ['ca', 'thal']]
        
        onehot_cols = []
        ordinal_cols = []
        
        for col in cat_features:
            strategy = overrides.get(col, default_method)
            if strategy == "onehot":
                onehot_cols.append(col)
            else:
                ordinal_cols.append(col)
                
        logger.info(f"Assembling ColumnTransformer paths. One-Hot features: {onehot_cols} | Ordinal encoded: {ordinal_cols}")
        
        numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
        transformers = [('num', numeric_transformer, num_features)]
        
        if onehot_cols:
            transformers.append(('cat_onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False), onehot_cols))
        if ordinal_cols:
            transformers.append(('cat_ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), ordinal_cols))
            
        return ColumnTransformer(transformers=transformers, remainder='drop')

    def fetch_and_standardize(self) -> pd.DataFrame:
        """
        Extracts SQL data, maps columns, and enforces types BEFORE any math is done.
        This guarantees that placeholders (-9) do not drag down means or skew distributions.
        """
        logger.info("Initiating Preprocessing Pipeline Orchestration...")
        cfg = self.config['preprocessing']
        
        #  Secure Query via SQLAlchemy connection 
        logger.info("Extracting raw data from SQLdb...")
        df = self.db.query_to_df(cfg['read_query'])
        
        if df.empty:
            logger.error("SQL extraction returned an empty DataFrame. Halting pipeline.")
            raise ValueError("No data found in target database table.")

        # mapping Placeholders First, to make the folliwing actions possible
        placeholders = cfg['placeholder_values']
        df.replace(placeholders, np.nan, inplace=True)
        logger.info(f"Neutralized placeholder targets: {placeholders}")
        

        #  data type changes
        dtypes = cfg['data_types']
        for col, expected_type in dtypes.items():
            if col in df.columns:
                if expected_type == 'float64' or expected_type == 'int64':
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                else:
                    df[col] = df[col].astype(expected_type)
                    
        # 5. Handle Exact Duplicates
        initial_shape = df.shape[0]
        df.drop_duplicates(inplace=True)
        if initial_shape != df.shape[0]:
            logger.info(f"Purged {initial_shape - df.shape[0]} identical duplicate records from matrix.")
        
        # Convert 0-4 scale to Binary: 0 = No Pathology, 1 = Pathology
        df['target'] = df['target'].apply(lambda x: 0 if x == 0 else 1)

        return df

    def clean_and_impute(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Executes domain clipping and dynamic imputation based on rules calculated 
        by the AutomatedEDA engine.
        """
        # 6. Trigger Automated EDA (Self-Diagnosis & Artifact Generation)
        logger.info("Triggering Automated EDA Engine for live diagnostic telemetry...")
        df = self.eda.enforce_impossible_bounds(df)
        self.eda.generate_univariate_analysis(df)
        self.eda.generate_bivariate_analysis(df)
        self.eda.assess_data_quality(df)
        
        # 7. Reload Config to ingest the newly written EDA rules
        self._load_config()
        insights = self.config.get('eda_insights', {})
        cols_to_drop = insights.get('columns_to_drop', [])
        strategies = insights.get('imputation_strategy', {})

        # 8. Dynamic Feature Truncation
        if cols_to_drop:
            df.drop(columns=cols_to_drop, errors='ignore', inplace=True)
            logger.warning(f"Truncated columns violating 50% missing threshold: {cols_to_drop}")
        
        # 9. Dynamic Imputation Execution
        logger.info("Executing dynamic imputation strategies based on skew/outlier presence...")
        for col, strategy in strategies.items():
            if col not in df.columns or df[col].isnull().sum() == 0:
                continue
                
            if strategy == "median":
                val = df[col].median()
            elif strategy == "mean":
                val = df[col].mean()
            elif strategy == "mode":
                val = df[col].mode()[0]
                
            df[col] = df[col].fillna(val)
            logger.info(f"Resolved NaN values in [{col}] using {strategy} strategy.")

        return df
    
    def engineer_clinical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transforms continuous metrics into high-yield categorical risk metrics.
        Maps ST-depression thresholds and blood pressure variants directly to ordinal spaces.
        """
        logger.info("Executing clinical feature engineering step...")
        
        if 'oldpeak' in df.columns:
            df['oldpeak_ordinal'] = pd.cut(df['oldpeak'], 
                                           bins=[-float('inf'), 0.5, 1.5, float('inf')], 
                                           labels=[0, 1, 2]).astype(int)
            logger.info("Successfully calculated 3-stage severity maps: [oldpeak_ordinal]")
        else:
            logger.warning("st_depression feature missing. Skipping calculation for oldpeak_ordinal.")

        if 'trestbps' in df.columns:
            df['bp_ordinal'] = pd.cut(df['trestbps'], 
                                      bins=[0, 120, 140, 300], 
                                      labels=[0, 1, 2], 
                                      right=False).astype(int)
            logger.info("Successfully engineered 3-stage diagnostic brackets: [bp_ordinal]")
        else:
            logger.warning("resting_blood_pressure feature missing. Skipping calculation for bp_ordinal.")
            
        return df

if __name__ == "__main__":
    try:
        processor = ClinicalDataProcessor(config_path="config.yaml")
 
        standardized_df = processor.fetch_and_standardize()     
     
        imputed_df = processor.clean_and_impute(standardized_df)
        
        final_clean_df = processor.engineer_clinical_features(imputed_df)
                   
        # Fetch the complete destination target file path directly from configuration
        output_path = processor.config['paths']['processed_data_path']

        # Ensuring folders are built out before file creation
        parent_dir = os.path.dirname(output_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        import os
        print("Preprocessing is using artifact path:", os.path.abspath(output_path))

        final_clean_df.to_csv(output_path, index=False)
        logger.info(f"SUCCESS: Preprocessing complete. Target validation matrix saved directly to: {output_path}")
        
    except Exception as e:
        logger.critical(f"CRITICAL: Preprocessing pipeline failed. Reason: {str(e)}", exc_info=True)
        raise e