import argparse
from pathlib import Path


PREFIX = "images/"


def patch_images_txt(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    lines = path.read_text(encoding="utf-8").splitlines(True)
    out: list[str] = []
    patched = 0

    for line in lines:
        if line.startswith("#") or not line.strip():
            out.append(line)
            continue

        parts = line.rstrip("\n").split()

        # COLMAP image entry line
        # IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
        if len(parts) >= 10 and parts[-1].startswith(PREFIX):
            parts[-1] = parts[-1][len(PREFIX):]
            out.append(" ".join(parts) + "\n")
            patched += 1
        else:
            out.append(line)

    path.write_text("".join(out), encoding="utf-8")
    return patched


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Patch COLMAP images.txt in place by stripping 'images/' prefix from image names."
    )
    parser.add_argument("images_txt", type=Path, help="Path to COLMAP images.txt")
    args = parser.parse_args()

    patched = patch_images_txt(args.images_txt)
    print(f"Patched {patched} entries in {args.images_txt}")


if __name__ == "__main__":
    main()