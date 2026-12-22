import yaml
from typing import Any, Tuple, Dict, List

class Config:
    def __init__(self, config_dict: dict):
        """Recursively convert dictionary entries to attributes."""
        for key, value in config_dict.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)

    @classmethod
    def build_from_yaml_file(cls, filepath: str) -> 'Config':
        """Build a configuration object from a YAML file."""
        with open(filepath, 'r', encoding='utf-8') as file:
            data = yaml.safe_load(file) or {}
            return cls(data)

    def to_dict(self) -> Dict:
        """Recursively convert this configuration to a dictionary."""
        result = {}
        for key in self.keys():
            value = getattr(self, key)
            if isinstance(value, Config):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result

    def to_yaml_file(self, filepath: str):
        """Write this configuration to a YAML file."""
        with open(filepath, 'w', encoding='utf-8') as file:
            yaml.safe_dump(
                self.to_dict(),
                file,
                default_flow_style=False,
                allow_unicode=True,
                sort_keys=False
            )

    def keys(self) -> List[str]:
        """Return public keys at the current level."""
        return [key for key in vars(self) if not key.startswith('_')]

    def values(self) -> List[Any]:
        """Return public values at the current level."""
        return [getattr(self, key) for key in self.keys()]

    def items(self) -> List[Tuple[str, Any]]:
        """Return public key-value pairs at the current level."""
        return [(key, getattr(self, key)) for key in self.keys()]

    def __getitem__(self, key: str) -> Any:
        """Support dictionary-style access."""
        return getattr(self, key)

    def __repr__(self) -> str:
        """Return a concise representation of the configuration."""
        return f"<Config: {self.keys()}>"

    def pop(self, key: str, default_var: Any = None):
        """pop out the key-value item from the config.

        Args:
            key (str): key name.
            default_var (Any): default value to pop.

        Returns:
            Any: value to pop.
        """
        return vars(self).pop(key, default_var)

    def get(self, key: str, default_var: Any = None):
        """Retrieve the key-value item from the config.

        Args:
            key (str): key name.
            default_var (Any): default value to pop.

        Returns:
            Any: value to get.
        """
        return vars(self).get(key, default_var)

    def set(self, key: str, var_to_set: Any):
        """Set the key-value item from the config.

        Args:
            key (str): key name.
            var_to_set (Any): default value to pop.

        Returns:
            Any: value to get.
        """
        vars(self)[key] = var_to_set

