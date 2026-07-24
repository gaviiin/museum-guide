"""Export the MobileCLIP image encoder to Core ML for on-device use.

Produces an .mlpackage with image input "image" and L2-normalized output
"embedding", FP16 weights, targeting the Neural Engine.

Usage:
    python -m museum_guide.export_coreml \
        --model mobileclip_s2 --checkpoint checkpoints/mobileclip_s2.pt \
        --out build/MobileCLIPImageEncoder.mlpackage
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mobileclip_s2")
    ap.add_argument("--checkpoint", default="checkpoints/mobileclip_s2.pt")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--image-size", type=int, default=256)
    args = ap.parse_args(argv)

    import coremltools as ct
    import mobileclip
    import torch

    model, _, _ = mobileclip.create_model_and_transforms(
        args.model, pretrained=args.checkpoint)
    model.eval()

    class ImageEncoder(torch.nn.Module):
        def __init__(self, clip):
            super().__init__()
            self.clip = clip

        def forward(self, image):
            feats = self.clip.encode_image(image)
            return feats / feats.norm(dim=-1, keepdim=True)

    encoder = ImageEncoder(model)
    example = torch.rand(1, 3, args.image_size, args.image_size)
    traced = torch.jit.trace(encoder, example)

    # MobileCLIP preprocessing is resize + center-crop + scale to [0, 1]
    mlmodel = ct.convert(
        traced,
        inputs=[ct.ImageType(name="image",
                             shape=example.shape,
                             scale=1.0 / 255.0,
                             color_layout=ct.colorlayout.RGB)],
        outputs=[ct.TensorType(name="embedding")],
        minimum_deployment_target=ct.target.iOS16,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(args.out))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
