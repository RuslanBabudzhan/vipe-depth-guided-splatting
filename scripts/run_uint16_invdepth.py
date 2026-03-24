import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from depth_anything_v2.dpt import DepthAnythingV2


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def iter_image_paths(img_path: str) -> list[Path]:
    p = Path(img_path)

    if p.is_file():
        if p.suffix.lower() == ".txt":
            with p.open("r", encoding="utf-8") as f:
                items = [Path(line.strip()) for line in f if line.strip()]
            return items
        return [p]

    return sorted(
        q for q in p.rglob("*")
        if q.is_file() and q.suffix.lower() in IMG_EXTS
    )


def build_model(checkpoint_path: str, encoder: str, device: str) -> DepthAnythingV2:
    model_configs = {
        "vits": {"encoder": "vits", "features": 64,  "out_channels": [48, 96, 192, 384]},
        "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
        "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
        "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
    }

    model = DepthAnythingV2(**model_configs[encoder])
    state = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state)
    return model.to(device).eval()


def to_uint16_affine(x: np.ndarray, reserve_zero: bool = True) -> np.ndarray:
    """
    Convert an arbitrary float inverse-depth map to uint16 with an affine map.
    This keeps the depth compatible with gaussian-splatting’s rescaling in `make_depth_scale.py`. 

    Output range:
      reserve_zero=True  -> [1, 65535]
      reserve_zero=False -> [0, 65535]
    """
    x = np.asarray(x, dtype=np.float32)

    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros(x.shape, dtype=np.uint16)

    vals = x[finite]
    x_min = float(vals.min())
    x_max = float(vals.max())

    out = np.zeros(x.shape, dtype=np.uint16)

    if x_max - x_min < 1e-12:
        fill = 1 if reserve_zero else 0
        out[finite] = fill
        return out

    y = (x - x_min) / (x_max - x_min)

    if reserve_zero:
        y = y * 65534.0 + 1.0
    else:
        y = y * 65535.0

    y = np.clip(np.rint(y), 0, 65535).astype(np.uint16)
    out[finite] = y[finite]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Depth Anything V2 predictions as single-channel uint16 inverse-depth PNGs"
    )
    parser.add_argument("--img-path", type=str, required=True)
    parser.add_argument("--checkpoint-path", type=str, required=True)
    parser.add_argument("--input-size", type=int, default=518)
    parser.add_argument("--outdir", type=str, required=True)
    parser.add_argument(
        "--encoder",
        type=str,
        default="vitl",
        choices=["vits", "vitb", "vitl", "vitg"],
    )
    parser.add_argument(
        "--keep-structure",
        action="store_true",
        help="Preserve relative subdirectory structure under outdir",
    )
    parser.add_argument(
        "--reserve-zero",
        action="store_true",
        help="Map valid pixels to [1, 65535] instead of [0, 65535]",
    )
    args = parser.parse_args()

    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    model = build_model(args.checkpoint_path, args.encoder, device)
    paths = iter_image_paths(args.img_path)

    if not paths:
        raise FileNotFoundError(f"No images found under: {args.img_path}")

    root = Path(args.img_path)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for i, path in enumerate(paths, 1):
            print(f"[{i}/{len(paths)}] {path}")

            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                print(f"  skip: failed to read image")
                continue

            # For the standard relative DA2 model this output is already inverse-depth-like.
            inv_depth = model.infer_image(image, args.input_size).astype(np.float32)

            # Save as single-channel uint16 PNG.
            inv_depth_u16 = to_uint16_affine(inv_depth, reserve_zero=args.reserve_zero)

            if args.keep_structure and root.is_dir():
                rel = path.relative_to(root).with_suffix(".png")
                dst = outdir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
            else:
                dst = outdir / f"{path.stem}.png"

            ok = cv2.imwrite(str(dst), inv_depth_u16)
            if not ok:
                raise IOError(f"Failed to write: {dst}")


if __name__ == "__main__":
    main()