"""Image operation handlers grouped by course chapter.

Importing this package registers every handler in ``registry.HANDLERS``.
"""

from operations import (  # noqa: F401
    arithmetic, color, document, filters, geometry, histogram_ops, intensity, morphology, restoration, segmentation,
)
from operations.registry import HANDLERS, LUTS, Context, OperationResult

__all__ = ["HANDLERS", "LUTS", "Context", "OperationResult"]
