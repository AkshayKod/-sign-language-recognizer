import os
import yaml
from typing import Dict, Any, List

DEFAULT_CONFIG_PATH = os.path.join("config", "default_config.yaml")

class Config:
    """Central configuration manager for Sign Language Alphabet Recognizer."""
    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        self.config_path = config_path
        self._raw_config: Dict[str, Any] = {}
        self.load_config()

    def load_config(self):
        """Loads YAML configuration file."""
        if os.path.exists(self.config_path):
            with open(self.config_path, "r", encoding="utf-8") as f:
                self._raw_config = yaml.safe_load(f) or {}
        else:
            self._raw_config = {}

    def get(self, section: str, key: str, default: Any = None) -> Any:
        """Retrieves a configuration value safely."""
        return self._raw_config.get(section, {}).get(key, default)

    @property
    def system(self) -> Dict[str, Any]:
        return self._raw_config.get("system", {})

    @property
    def data(self) -> Dict[str, Any]:
        return self._raw_config.get("data", {})

    @property
    def cleaning(self) -> Dict[str, Any]:
        return self._raw_config.get("cleaning", {})

    @property
    def preprocessing(self) -> Dict[str, Any]:
        return self._raw_config.get("preprocessing", {})

    @property
    def augmentation(self) -> Dict[str, Any]:
        return self._raw_config.get("augmentation", {})

    @property
    def models(self) -> Dict[str, Any]:
        return self._raw_config.get("models", {})

    @property
    def training(self) -> Dict[str, Any]:
        return self._raw_config.get("training", {})

    @property
    def inference(self) -> Dict[str, Any]:
        return self._raw_config.get("inference", {})

# Singleton instance
cfg = Config()
