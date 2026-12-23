from typing import Type
from .base import Dataset

DATASET_REGISTRY = {}

def register_dataset(name: str):
    def decorator(cls: Type[Dataset]):
        if name in DATASET_REGISTRY:
            raise ValueError(f"Dataset '{name}' is already registered.")
        DATASET_REGISTRY[name] = cls
    return decorator

def get_dataset(name: str) -> Type[Dataset]:
    """
    Retrieves a Dataset class from the registry by its name.
    """
    if name not in DATASET_REGISTRY:
        available = list(DATASET_REGISTRY.keys())
        raise ValueError(f"Dataset '{name}' not found. Available datasets are: {available}")
    return DATASET_REGISTRY[name]