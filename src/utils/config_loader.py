"""
Configuration Loader
"""
import json
import os


def load_config(config_path='configs/config.json'):
    """Load configuration from JSON file"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r') as f:
        config = json.load(f)

    return config


def get_label_mapping(config):
    """Get label mapping for classes"""
    # For binary: NonViolence=0, Violence=1
    return {cls: idx for idx, cls in enumerate(config['classes'])}