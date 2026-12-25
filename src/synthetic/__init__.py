"""The planted hierarchy: the ground truth every pooling strategy is scored against.

Import the generator from its module (``from src.synthetic.generate import
build_dataset``); it is not re-exported here so ``python -m src.synthetic.generate``
runs without a runpy double-import warning.
"""

from src.synthetic.hierarchy import PlantedTruth, plant_hierarchy

__all__ = ["PlantedTruth", "plant_hierarchy"]
