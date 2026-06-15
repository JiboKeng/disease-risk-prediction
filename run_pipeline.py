import os
import yaml
import time
import pandas as pd
from source.log import logger
from source.etl import UCIHeartDiseaseETL
from source.cleaning_and_more_preprocessing import ClinicalDataProcessor
from source.data_validation_gate import DataQualityGate
from source.train import ExperimentManager # Uncomment when ready for training

def run_entire_pipeline(config_path: str = "config.yaml"):
    try:
        logger.info(" STARTING END-TO-END CLINICAL PIPELINE ")
        
        # 0. Load configurations to map paths securely
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        target_file_path = config['paths']['processed_data_path']
        
        etl_engine = UCIHeartDiseaseETL()
        etl_engine.execute_pipeline()
        
        #  Preprocessing & Feature Engineering Layer
        processor = ClinicalDataProcessor(config_path=config_path)
        standardized_df = processor.fetch_and_standardize()
        imputed_df = processor.clean_and_impute(standardized_df)
        final_clean_df = processor.engineer_clinical_features(imputed_df)
        
        logger.info(f"Writing fully processed matrix to path: {target_file_path}")
        os.makedirs(os.path.dirname(target_file_path), exist_ok=True)
        final_clean_df.to_csv(target_file_path, index=False)
        
        # Give Windows filesystem half a second to completely flush the file stream so paths get updated and can be used
        time.sleep(0.5)
        
        gatekeeper = DataQualityGate(config_path=config_path)
        gatekeeper.execute_quality_checks()  # Will now pass cleanly!
        
        logger.info("Initializing hyperparameter tuning and model optimization sweeps...")
        trainer = ExperimentManager(config_path=config_path)
        trainer.prepare_data_splits()
        trainer.run_experiment_suite()
        
        logger.info(" PIPELINE EXECUTED SUCCESSFULLY ")
        
    except Exception as e:
        logger.critical(f"PIPELINE HALTED CRITICALLY: {str(e)}", exc_info=True)
        raise e

if __name__ == "__main__":
    run_entire_pipeline()