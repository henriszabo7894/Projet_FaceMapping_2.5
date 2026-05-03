# coding: utf-8
# pylint: disable=wrong-import-position
"""InsightFace: A Face Analysis Toolkit."""
from __future__ import absolute_import

try:
    #import mxnet as mx
    import onnxruntime
except ImportError:
    raise ImportError(
        "Unable to import dependency onnxruntime. "
    )

__version__ = '0.7.3'

from .......liveportrait_src.src.utils.dependencies.insightface import model_zoo
from .......liveportrait_src.src.utils.dependencies.insightface import utils
from .......liveportrait_src.src.utils.dependencies.insightface import app
from .......liveportrait_src.src.utils.dependencies.insightface import data

