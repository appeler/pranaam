"""The path returned by the model loader is available for introspection."""

from pathlib import Path
from typing import get_type_hints

from pranaam.base import Base


def test_model_path_annotation() -> None:
    assert get_type_hints(Base.load_model_data)["return"] is Path
