"""Image operation handlers grouped by course chapter.

Importing this package registers every handler in ``registry.HANDLERS``.
"""

from operations import arithmetic, color, filters, geometry, histogram_ops, intensity, morphology, segmentation  # noqa: F401
from operations.registry import HANDLERS, LUTS, Context, OperationResult

__all__ = ["HANDLERS", "LUTS", "Context", "OperationResult"]
