
import os
import zipfile
import yaml
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from datetime import datetime
from source.log import logger
from source.database import DatabaseManager

class FileStreamReader(ABC):
    """Abstract Base Class establishing contract for multi-format stream parsing."""
    @abstractmethod
    def extract_text(self, file_path: str) -> str:
        pass

class RawDataFileReader(FileStreamReader):
    """Handles raw flat text inputs (.data, .txt) securely bypassing corrupted blocks."""
    def extract_text(self, file_path: str) -> str:
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
                return file.read().replace('\n', ' ')
        except Exception as e:
            logger.error(f"Failed to read raw text file path [{file_path}]: {str(e)}")
            raise e

class CompressedZipReader(FileStreamReader):
    """Dynamically decompresses ZIP archives in-memory without polluting disk storage."""
    def extract_text(self, file_path: str) -> str:
        try:
            with zipfile.ZipFile(file_path, 'r') as zipped:
                # Find the internal target data stream file
                target = [f for f in zipped.namelist() if f.endswith('.data') or f.endswith('.txt')][0]
                with zipped.open(target) as file:
                    return file.read().decode('utf-8').replace('\n', ' ')
        except IndexError:
            logger.error(f"Zip archive contains no valid clinical payload (.data/.txt) inside: {file_path}")
            raise FileNotFoundError(f"No parsing target found inside zip file: {file_path}")
        except Exception as e:
            logger.error(f"In-memory extraction crash encountered inside zip stream [{file_path}]: {str(e)}")
            raise e

class UCIHeartDiseaseETL:
    def __init__(self, config_path: str = "config.yaml"):
        # Load declarative configuration manual parameters
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.config_path = config_path
        self.db_manager = DatabaseManager()
        self.expected_cols = self.config['etl']['expected_column_count']
        self.error_records_log = [] # State cleanly encapsulated within instance boundaries

    def _get_reader(self, file_path: str) -> FileStreamReader:
        """Factory pattern selector determining stream parsing strategies dynamically."""
        if file_path.endswith('.zip'): 
            return CompressedZipReader()
        return RawDataFileReader()

    def update_config_insights(self, total_rows: int, total_errors: int):
        """Saves derived metric insights directly back to config.yaml safely."""
        try:
            self.config['etl_insights']['last_pipeline_run'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            self.config['etl_insights']['records_ingested'] = total_rows
            self.config['etl_insights']['anomalies_logged'] = total_errors
            
            with open(self.config_path, "w") as f:
                yaml.dump(self.config, f, default_flow_style=False)
            logger.info("Operational run-time insights successfully synced to config.yaml manual.")
        except Exception as e:
            logger.error(f"Failed to write derived metrics to configuration layer: {str(e)}")

    def parse_and_accumulate(self, directory: str, filename: str) -> pd.DataFrame:
        """Parses multi-row records based on the standard 'name' termination token."""
        full_path = os.path.join(directory, filename)
        
        if not os.path.exists(full_path):
            logger.warning(f"Target intake clinical source file missing from raw array: {full_path}")
            return pd.DataFrame()

        try:
            reader = self._get_reader(full_path)
            raw_chunks = reader.extract_text(full_path).split('name')
            valid_rows = []
            
            for index, block in enumerate(raw_chunks):
                values = block.strip().split()
                if not values: 
                    continue
                values.append('name') # Add back matching token pattern signature
                
                # Defensive Guard: Validate column length matches raw expected layout profile
                if len(values) == self.expected_cols:
                    valid_rows.append(values)
                else:
                    self.error_records_log.append({
                        "file": filename, 
                        "chunk_index": index, 
                        "observed_len": len(values)
                    })
                    
            df = pd.DataFrame(valid_rows)
            if not df.empty: 
                df['source_dataset_filename'] = filename
                logger.info(f"Successfully processed {len(df)} structured records from target: {filename}")
            return df
            
        except Exception as e:
            logger.error(f"[INGESTION PITFALL] Critical stream failure reading file '{filename}': {str(e)}")
            return pd.DataFrame()

    def execute_pipeline(self):
        """Runs the complete ingestion pipeline and commits data into your raw database tables."""
        logger.info("Initializing multi-source extraction workflow...")
        
        # Verify active database health before executing parsing tasks
        if not self.db_manager.execute_health_check():
            logger.error("Database host connection failed. Pipeline aborted.")
            raise ConnectionError("Target relational warehouse database is offline.")

        data_directory = self.config['paths']['raw_data_dir']
        targets = self.config['etl']['targets']
        extracted_frames = []
        
        for file_target in targets:
            df_slice = self.parse_and_accumulate(data_directory, file_target)
            if not df_slice.empty:
                extracted_frames.append(df_slice)
                
        if not extracted_frames:
            logger.error("Pipeline failure: 0 records cleared raw verification boundaries.")
            raise RuntimeError("Zero valid datasets ingested from target source pool.")

        # Unifuing all parsed source chunks into a single raw master matrix
        master_df = pd.concat(extracted_frames, ignore_index=True)
        
        # Log out structural anomalies observed across broken raw data
        if self.error_records_log:
            logger.warning(f"Caught {len(self.error_records_log)} raw structural line anomalies. Reference logged.")
            for failure in self.error_records_log[:3]: # Log out first few failure items as warnings
                logger.warning(f"Anomaly sample -> File: {failure['file']}, Row Index: {failure['chunk_index']}, Columns Found: {failure['observed_len']}")

        try:
            # Leverage our optimized connection-pooled SQLAlchemy engine
            engine = self.db_manager.fetch_sqlalchemy_engine()
            destination_table = self.config['database']['target_table']
            chunk_batch_size = self.config['database']['batch_size']
            
            logger.info(f"Streaming {len(master_df)} raw parsed diagnostic entries directly into MySQL table: '{destination_table}'")
            
            # Streaming clean multi-row entries down to MySQL and to artifacts dir
            master_df.to_excel(r'C:\Users\JIBO\data_science_projects\disease_risk_prediction_project\artifacts\raw_extract.xlsx',
                               index=False,
                               engine='openpyxl')
            master_df.to_sql(
                name=destination_table, 
                con=engine, 
                if_exists='replace', 
                index=False,
                chunksize=chunk_batch_size
            )
            logger.info("[SUCCESS] Pipeline data sync layer committed beautifully.")
            
            # Update configuration file with live run insights for downstream steps
            self.update_config_insights(total_rows=len(master_df), total_errors=len(self.error_records_log))
            
        except Exception as e:
            logger.error(f"[DATABASE LOAD CRASH] Failed to stream master matrix to MySQL: {str(e)}")
            raise e

if __name__ == "__main__":
    pipeline = UCIHeartDiseaseETL()
    pipeline.execute_pipeline()