from pydantic_settings import SettingsConfigDict , BaseSettings
from pathlib import Path

PROJECT_ROOT = Path(__name__).resolve().parents[1]

class Settings(BaseSettings):
    
    MODEL_NAME : str = "BiLSTM"
    PAPER_TITLE : str = "BENCHMARKING LIGHT GBM AND B I LSTM FOR SENTIMENT ANALYSIS ON INDONESIAN E-COMMERCE REVIEWS"

    HIDDEN_SIZE : int
    EMBEDDING_DIM : int
    DROPOUT : float
    BATCH_SIZE : int
    EPOCHS : int
    LR : float

    SEED : int = 42

    DATA_PATH : str
    TRAIN_SPLIT : str
    VALIDATION_SPLIT : str
    TEST_SPLIT : str


    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

def get_settings():
    return Settings()