import os
import yaml
import joblib
import pandas as pd
import numpy as np

import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Imported explicitly from notebook architecture mappings
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from source.log import logger
from source.cleaning_and_more_preprocessing import ClinicalDataProcessor

class ExperimentManager:
    """
    Enterprise Model Training Engine.
    Imports preprocessing steps directly from the external cleaning framework,
    applies scaling pipelines dynamically to distance-sensitive models (KNN),
    and aggregates unified metric dictionaries directly to custom MLflow servers.
    """
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self._load_config()
        
        self.data_path = self.config['paths']['processed_data_path']
        self.models_dir = self.config['paths']['models_dir']
        os.makedirs(self.models_dir, exist_ok=True)
        
        # Instantiate processor
        self.processor = ClinicalDataProcessor(config_path)
        
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(self.config['mlflow_settings']['experiment_name'])
        
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    def _load_config(self):
        with open(self.config_path, "r") as f:
            self.config = yaml.safe_load(f)

    def prepare_data_splits(self, test_size: float = 0.2, random_state: int = 42):
        """Loads clean analytical data frames and isolates stratified matrices."""
        logger.info(f"Extracting analytical targets from storage array: {self.data_path}")
        if not os.path.exists(self.data_path):
            logger.error(f"Processed analytical matrix missing at target path: {self.data_path}")
            raise FileNotFoundError(f"Missing resource artifact: {self.data_path}")

        df = pd.read_csv(self.data_path)
        
        # Load config mappings
        feature_cfg = self.config['preprocessing_two']['features']
        target_col = feature_cfg['target']
        
        configured_features = feature_cfg['numerical'] + feature_cfg['categorical']

        feature_cols = [col for col in configured_features if col not in ['ca', 'thal']]
        
        # Double-checking that every remaining feature actually exists in the CSV columns
        feature_cols = [col for col in feature_cols if col in df.columns]
        
        X = df[feature_cols]
        y = df[target_col].astype(int)

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        logger.info(f"Data partitioning completed. Training rows: {self.X_train.shape[0]} | Test rows: {self.X_test.shape[0]}")

    def run_experiment_suite(self):
        """Runs hyperparameter validation splits and logs optimized batch dicts to MLflow."""
        if self.X_train is None:
            raise ValueError("Training vectors uninitialized. Execute prepare_data_splits() first.")

        # Import functional transformer out of clean script directly
        base_preprocessor = self.processor.build_preprocessing_transformer()

        model_mapping = {
            'knn': KNeighborsClassifier(),
            'decision_tree': DecisionTreeClassifier(),
            'random_forest': RandomForestClassifier(),
            'xgboost': XGBClassifier()
        }

        metrics_cfg = self.config.get('evaluation_metrics', {})
        registry = self.config.get('model_registry', {})

        # Map metrics into scikit-learn scoring dictionary format for tracking
        scoring_metrics = {str(key): str(val) for key, val in metrics_cfg.items()}
        if not scoring_metrics:
            logger.warning("No metrics found in configuration root. Defaulting to 'f1'.")
            scoring_metrics = {'f1': 'f1'}

        for model_key, raw_model in model_mapping.items():
            if model_key not in registry:
                continue

            logger.info(f"Initializing hyperparameter grid optimization rules for: [{model_key}]")
            raw_grid = registry[model_key]
            param_grid = {f"model_step__{k}": v for k, v in raw_grid.items()}

            # Apply conditional design step: scale only for distance-dependent estimators (KNN)
            if model_key == 'knn':
                logger.info("Distance-sensitive algorithm detected [KNN]. Nesting StandardScaler within the preprocessor execution lane.")
                execution_preprocessor = Pipeline(steps=[
                    ('imported_features', base_preprocessor),
                    ('feature_scaling', StandardScaler())
                ])
            else:
                execution_preprocessor = base_preprocessor

            # Assemble clean Pipeline
            full_pipeline = Pipeline(steps=[
                ('preprocessing_step', execution_preprocessor),
                ('model_step', raw_model)
            ])

            cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            grid_search = GridSearchCV(
                estimator=full_pipeline, param_grid=param_grid, cv=cv_strategy, scoring='f1', n_jobs=-1
            )

            with mlflow.start_run(run_name=f"Clinical_Run_{model_key}"):
                logger.info(f"Executing optimization fit iterations for {model_key}...")
                grid_search.fit(self.X_train, self.y_train)
                
                best_pipeline = grid_search.best_estimator_
                clean_params = {k.replace("model_step__", ""): v for k, v in grid_search.best_params_.items()}
                
                # Metadata configuration parameters
                mlflow.log_params(clean_params)
                mlflow.log_param("base_estimator_type", model_key)
                mlflow.log_param("is_scaled", True if model_key == 'knn' else False)

                # Inference Evaluation
                y_pred = best_pipeline.predict(self.X_test)
                metrics_payload = {}
                
                if "accuracy" in metrics_cfg:
                    metrics_payload["accuracy"] = float(accuracy_score(self.y_test, y_pred))
                if "precision" in metrics_cfg:
                    metrics_payload["precision"] = float(precision_score(self.y_test, y_pred, zero_division=0))
                if "recall" in metrics_cfg:
                    metrics_payload["recall"] = float(recall_score(self.y_test, y_pred, zero_division=0))
                if "f1" in metrics_cfg:
                    metrics_payload["f1_score"] = float(f1_score(self.y_test, y_pred, zero_division=0))

                # Direct metric batch payload operation to MLflow tracking layer
                logger.info(f"[{model_key.upper()}] Performance metrics: {metrics_payload}")
                mlflow.log_metrics(metrics_payload)

                # Track serialized models directly within MLflow artifacts
                mlflow.sklearn.log_model(best_pipeline, artifact_path=f"model_{model_key}")
                
                # PRECAUTIONARY SAFEGUARD: Ensure serialization directory exists right before saving
                os.makedirs(self.models_dir, exist_ok=True)
                
                # Persistent local binary archiving
                target_save_path = os.path.join(self.models_dir, f"{model_key}_optimized_pipeline.joblib")
                joblib.dump(best_pipeline, target_save_path)
                logger.info(f"Pipeline structural asset [{model_key}] successfully saved to: {target_save_path}")