"""Offline pipeline for the museum guide retrieval engine.

Embeds gallery images with MobileCLIP, packs them into the binary index
format consumed by the C++ engine, exports the image encoder to Core ML,
and evaluates retrieval accuracy.
"""

__version__ = "1.0.0"
