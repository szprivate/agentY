"""Compatibility import for the shared Worlds implementation."""
import sys
from agenty_core.tools import worlds

sys.modules[__name__] = worlds
