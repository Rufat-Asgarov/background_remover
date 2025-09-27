#!/usr/bin/env python3
"""
Background Remover (CLI)

Features
- Remove background using rembg (U^2-Net / ISNet models via ONNXRuntime).
- Output transparent PNGs (default) or composite the subject over:
  - a solid color (e.g., #FFFFFF),
  - a blurred version of the original background,
  - a replacement background image.
- Batch process folders (with --recursive).
- Optional feathering for softer edges.

Usage
-----
python bgremove.py input.jpg -o output.png
python bgremove.py input_folder -o out_folder/ --recursive
python bgremove.py img.jpg -o out.png --bg-color "#1e1e1e"
python bgremove.py img.jpg -o out.png --bg-blur 12
python bgremove.py img.jpg -o out.png --bg-image backdrop.jpg --fit fill
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, Tuple
import io

from PIL import Image, ImageFilter, ImageOps

try:
    from rembg import remove, new_session
except Exception as e:
    print("This tool requires 'rembg'. Install with: pip install rembg", file=sys.stderr)
    raise


def parse_hex_color(s: str) -> Tuple[int, int, int]:
    s = s.strip()
    if s.startswith("#"):
        s = s[1:]
    if len(s) == 6:
        r = int(s[0:2], 16)
        g = int(s[2:4], 16)
        b = int(s[4:6], 16)
        return (r, g, b)
    raise ValueError("Invalid hex color. Use #RRGGBB")


def load_bg_image(path: Path, size: Tuple[int, int], fit_mode: str) -> Image.Image:
    """Load background image and size it to match the foreground canvas. fit=contain (letterbox), fill=cover (center-crop)."""
    bg = Image.open(path).convert("RGB")
    if fit_mode == "fit":
        # contain
        bg = ImageOps.contain(bg, size, method=Image.LANCZOS)
        canvas = Image.new("RGB", size, (0, 0, 0))
        canvas.paste(bg, ((size[0] - bg.width)//2, (size[1] - bg.height)//2))
        return canvas
    else:
        # fill/cover
        bg = ImageOps.fit(bg, size, method=Image.LANCZOS, centering=(0.5, 0.5))
        return bg


def composite_on_background(
    fg_rgba: Image.Image,
    bg_mode: str,
    bg_color: Optional[Tuple[int, int, int]],
    bg_image_path: Optional[Path],
    blur_radius: int,
    fit_mode: str,
    original_rgb: Image.Image
) -> Image.Image:
    w, h = fg_rgba.size
    if bg_mode == "transparent":
        return fg_rgba  # keep alpha
    if bg_mode == "color":
        canvas = Image.new("RGB", (w, h), bg_color if bg_color else (255, 255, 255))
        canvas.paste(fg_rgba, (0, 0), fg_rgba.split()[-1])
        return canvas
    if bg_mode == "blur":
        blurred = original_rgb.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        blurred.paste(fg_rgba, (0, 0), fg_rgba.split()[-1])
        return blurred
    if bg_mode == "image":
        bg = load_bg_image(bg_image_path, (w, h), fit_mode=fit_mode)
        bg.paste(fg_rgba, (0, 0), fg_rgba.split()[-1])
        return bg
    raise ValueError("Unknown background mode")


def soften_alpha(im_rgba: Image.Image, radius: int) -> Image.Image:
    if radius <= 0:
        return im_rgba
    r, g, b, a = im_rgba.split()
    a = a.filter(ImageFilter.GaussianBlur(radius=radius))
    return Image.merge("RGBA", (r, g, b, a))


def process_image(
    session,
    src_path: Path,
    out_path: Path,
    bg_color: Optional[Tuple[int, int, int]],
    bg_image: Optional[Path],
    bg_blur: int,
    fit_mode: str,
    feather: int,
    keep_transparent: bool,
    overwrite: bool
):
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {out_path}. Use --overwrite to replace.")

    with Image.open(src_path) as im:
        im = im.convert("RGB")
        # Remove background → RGBA (alpha matte for subject)
        result = remove(im, session=session)
        if isinstance(result, (bytes, bytearray)):
            fg = Image.open(io.BytesIO(result)).convert("RGBA")
        else:
            fg = result.convert("RGBA")

        if feather > 0:
            fg = soften_alpha(fg, radius=feather)

        # Decide background mode
        if (bg_color is None) and (bg_image is None) and (bg_blur <= 0):
            bg_mode = "transparent"
        elif bg_color is not None:
            bg_mode = "color"
        elif bg_image is not None:
            bg_mode = "image"
        else:
            bg_mode = "blur"

        composed = composite_on_background(
            fg_rgba=fg,
            bg_mode=bg_mode,
            bg_color=bg_color,
            bg_image_path=bg_image,
            blur_radius=bg_blur,
            fit_mode=fit_mode,
            original_rgb=im
        )

        # Save (preserve alpha iff transparent mode and format supports it)
        ext = out_path.suffix.lower()
        if bg_mode == "transparent":
            # force PNG to retain alpha
            if ext not in {".png", ".webp", ".tif", ".tiff"}:
                out_path = out_path.with_suffix(".png")
            composed.save(out_path)
        else:
            if composed.mode != "RGB":
                composed = composed.convert("RGB")
            composed.save(out_path)

    return out_path


def iter_images(path: Path, recursive: bool = False):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    if path.is_file():
        yield path
    else:
        if recursive:
            for p in path.rglob("*"):
                if p.suffix.lower() in exts:
                    yield p
        else:
            for p in path.glob("*"):
                if p.suffix.lower() in exts:
                    yield p


def ensure_out_path(out_arg: str, src: Path) -> Path:
    out_path = Path(out_arg)
    # Treat as directory if it exists or ends with a separator
    if out_path.is_dir() or str(out_arg).endswith(("/", "\\")):
        out_path.mkdir(parents=True, exist_ok=True)
        return out_path / (src.stem + "_nobg.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return out_path


def main(argv=None):
    p = argparse.ArgumentParser(description="Remove image background and optionally replace it.")
    p.add_argument("input", help="Input image file or folder")
    p.add_argument("-o", "--output", required=True, help="Output file or folder")
    p.add_argument("--bg-color", help="Solid background color, e.g., #FFFFFF. If omitted, output keeps transparency.")
    p.add_argument("--bg-image", help="Path to replacement background image")
    p.add_argument("--bg-blur", type=int, default=0, help="Blur radius for background (when using original background).")
    p.add_argument("--fit", choices=["fit", "fill"], default="fill",
                   help="Sizing for --bg-image: 'fit' (contain/letterbox) or 'fill' (cover).")
    p.add_argument("--feather", type=int, default=0, help="Feather the subject edges (radius in px).")
    p.add_argument("--model", default="isnet-general-use",
                   help="rembg model name (e.g., u2net, u2netp, isnet-general-use, isnet-anime).")
    p.add_argument("--recursive", action="store_true", help="When input is a folder, process recursively.")
    p.add_argument("--overwrite", action="store_true", help="Overwrite outputs if they exist.")
    args = p.parse_args(argv)

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"Input not found: {in_path}", file=sys.stderr)
        return 2

    bg_color = None
    if args.bg_color:
        try:
            bg_color = parse_hex_color(args.bg_color)
        except Exception as e:
            print(f"Invalid --bg-color: {e}", file=sys.stderr)
            return 2

    bg_image = Path(args.bg_image) if args.bg_image else None
    if bg_image and not bg_image.exists():
        print(f"Background image not found: {bg_image}", file=sys.stderr)
        return 2

    # Initialize rembg session (downloads model on first run if needed)
    session = new_session(args.model)

    images = list(iter_images(in_path, recursive=args.recursive))
    if not images:
        print("No images found.", file=sys.stderr)
        return 3

    out_arg = args.output

    # Single file to single file
    if in_path.is_file() and (not str(out_arg).endswith(("/", "\\"))) and not Path(out_arg).is_dir():
        out_path = ensure_out_path(out_arg, in_path)
        try:
            final = process_image(
                session, in_path, out_path, bg_color, bg_image, args.bg_blur,
                fit_mode=args.fit, feather=args.feather,
                keep_transparent=(args.bg_color is None and args.bg_image is None and args.bg_blur == 0),
                overwrite=args.overwrite
            )
            print(f"Saved: {final}")
            return 0
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1

    # Otherwise treat output as directory
    out_dir = Path(out_arg)
    out_dir.mkdir(parents=True, exist_ok=True)

    errors = 0
    for src in images:
        dest = out_dir / (src.stem + "_nobg.png")
        try:
            final = process_image(
                session, src, dest, bg_color, bg_image, args.bg_blur,
                fit_mode=args.fit, feather=args.feather,
                keep_transparent=(args.bg_color is None and args.bg_image is None and args.bg_blur == 0),
                overwrite=args.overwrite
            )
            print(f"Saved: {final}")
        except Exception as e:
            errors += 1
            print(f"[{src.name}] Error: {e}", file=sys.stderr)

    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
