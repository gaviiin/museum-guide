"""MobileCLIP embedding helpers. Torch is imported lazily so the rest of
the pipeline works without ML dependencies installed."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class ImageEmbedder:
    """Wraps a MobileCLIP checkpoint for batch image/text embedding.

    Requires `torch` and Apple's `mobileclip` package
    (https://github.com/apple/ml-mobileclip). Download checkpoints with
    scripts/download_models.sh.
    """

    def __init__(self, model_name: str = "mobileclip_s2",
                 checkpoint: str = "checkpoints/mobileclip_s2.pt",
                 device: str = "cpu"):
        import mobileclip
        import torch

        self._torch = torch
        self.device = device
        self.model, _, self.preprocess = mobileclip.create_model_and_transforms(
            model_name, pretrained=checkpoint)
        self.model = self.model.to(device).eval()
        self.tokenizer = mobileclip.get_tokenizer(model_name)

    def embed_images(self, paths: list[str | Path],
                     batch_size: int = 32) -> np.ndarray:
        from PIL import Image

        torch = self._torch
        out = []
        with torch.no_grad():
            for start in range(0, len(paths), batch_size):
                batch = [
                    self.preprocess(Image.open(p).convert("RGB"))
                    for p in paths[start:start + batch_size]
                ]
                x = torch.stack(batch).to(self.device)
                feats = self.model.encode_image(x)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                out.append(feats.cpu().numpy().astype(np.float32))
        return np.concatenate(out) if out else np.zeros((0, 0), np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        torch = self._torch
        with torch.no_grad():
            tokens = self.tokenizer(texts).to(self.device)
            feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)
