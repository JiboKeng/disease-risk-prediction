# source/database.py
import os
import pymysql
import pandas as pd
from sqlalchemy import create_engine, text
from source.log import logger
from dotenv import load_dotenv

load_dotenv()

class DatabaseManager:
    """
    Enterprise Database Orchestration Interface.
    Manages schemas, maps SQLAlchemy connection pools securely, and 
    safely handles contextual query streams directly to pandas objects.
    """
    def __init__(self):
        self.user = os.getenv("DB_USER")
        self.password = os.getenv("DB_PASSWORD")
        self.host = os.getenv("DB_HOST", "127.0.0.1")
        self.port = int(os.getenv("DB_PORT", 3306))
        self.db_name = os.getenv("DB_NAME", "masterdata_sql")
        
        # FIX: Define the engine placeholder attribute on instantiation
        self.engine = None
        
        # Automatically instantiate and bind the engine for downstream usage
        self.engine = self.fetch_sqlalchemy_engine()
        
    def execute_health_check(self) -> bool:
        """Verifies connection status and builds target schema if missing."""
        try:
            logger.info(f"Triggering database health verification at {self.host}:{self.port}")
            connection = pymysql.connect(
                host=self.host,
                user=self.user,
                password=self.password,
                port=self.port
            )
            cursor = connection.cursor()
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS {self.db_name};")
            cursor.close()
            connection.close()
            logger.info(f"[HEALTH CHECK PASSED] Schema target '{self.db_name}' is online.")
            
            # Precautionary checkpoint: verify engine binding remains valid
            if self.engine is None:
                self.engine = self.fetch_sqlalchemy_engine()
                
            return True
        except Exception as e:
            logger.error(f"[HEALTH CHECK FAILED] Engine cannot establish communication path: {str(e)}")
            return False

    def fetch_sqlalchemy_engine(self, driver_type: str = "mysql+pymysql"):
        """Constructs an isolated connection thread engine for high-speed writes."""
        try:
            # Mask password inside logging outputs to prevent credentials leaks
            logger.info(f"Compiling URI mapping string using driver: {driver_type}")
            connection_uri = f"{driver_type}://{self.user}:{self.password}@{self.host}:{self.port}/{self.db_name}"
            
            # Configure a resilient pool size to survive heavy training or extraction sweeps
            engine = create_engine(
                connection_uri,
                pool_size=10,
                max_overflow=20,
                pool_recycle=3600
            )
            return engine
        except Exception as e:
            logger.error(f"Failed to compile SQLAlchemy Engine route mapping: {str(e)}")
            raise e

    def query_to_df(self, sql_query: str) -> pd.DataFrame:
        """Robustly pull data into a DataFrame and auto-close connection."""
        try:
            # Dynamic recovery safeguard if engine somehow dropped out of state memory
            if self.engine is None:
                logger.warning("SQLAlchemy engine context missing during stream. Regenerating connection path pool.")
                self.engine = self.fetch_sqlalchemy_engine()
                
            logger.info(f"Streaming record queries directly from schema target table space...")
            with self.engine.connect() as conn:
                df = pd.read_sql(text(sql_query), conn)
            return df
        except Exception as e:
            logger.error(f"Query Pitfall: Failed to execute [{sql_query}]. Error: {str(e)}")
            raise e