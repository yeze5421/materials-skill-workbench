#!/usr/bin/env python3
"""按输入顺序排图，支持精确裁边、等比例缩放、横排、竖排和网格。"""
import argparse
from itertools import accumulate
import math
import os
import sys
from pathlib import Path
import tempfile

from PIL import Image, ImageChops, ImageColor, ImageOps


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("请输入大于零的整数")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("像素数必须为零或正整数")
    return number


def content_box(image):
    """On transparent panels preserve every visible pixel, including white labels."""
    with image.getchannel("A") as alpha:
        if alpha.getextrema()[0] < 255:
            return alpha.getbbox()
    with image.convert("RGB") as opaque, ImageChops.invert(opaque) as nonwhite:
        return nonwhite.getbbox()


def fitted_size(size, width, height, max_side):
    w, h = size
    if width is not None:
        return width, max(1, round(h * width / w))
    if height is not None:
        return max(1, round(w * height / h)), height
    if max_side is not None and max(w, h) > max_side:
        ratio = max_side / max(w, h)
        return max(1, round(w * ratio)), max(1, round(h * ratio))
    return size


def physical_dpi(raw):
    density = raw.info.get("dpi")
    if raw.format == "JPEG" and raw.info.get("jfif_unit") not in (1, 2):
        # Pillow may invent 72 dpi for a JPEG carrying EXIF orientation alone.
        exif = raw.getexif()
        unit = exif.get(296)
        if unit not in (2, 3) or 282 not in exif or 283 not in exif:
            return None
        try:
            factor = 2.54 if unit == 3 else 1.0
            density = (float(exif[282]) * factor, float(exif[283]) * factor)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            return None
    if not density or any(not math.isfinite(axis) or axis <= 0 for axis in density):
        return None
    return density


def plan_tile(path, crop, trim, width, height, max_side):
    """Measure oriented coordinates first so only one decoded tile is needed at a time."""
    with Image.open(path) as raw:
        if raw.format not in {"PNG", "JPEG"}:
            raise ValueError(f"输入文件须为 PNG 或 JPEG：{path}")
        density = physical_dpi(raw)
        w, h = raw.size
        if raw.getexif().get(274) in (5, 6, 7, 8):
            w, h = h, w
            if density:
                density = density[::-1]
        left, top, right, bottom = crop
        box = (left, top, w - right, h - bottom)
        if box[2] <= left or box[3] <= top:
            raise ValueError(f"裁边超出图像范围：{path.name}（{w} × {h} 像素）")
        if trim:
            with ImageOps.exif_transpose(raw) as oriented, oriented.crop(box) as clipped:
                with clipped.convert("RGBA") as rgba:
                    bounds = content_box(rgba)
            # All-white or all-transparent inputs retain their (explicitly cropped) size.
            if bounds is not None:
                x0, y0, x1, y1 = bounds
                box = left + x0, top + y0, left + x1, top + y1
    size = fitted_size((box[2] - box[0], box[3] - box[1]), width, height, max_side)
    return (box, size), density


def read_tile(path, box, size):
    with Image.open(path) as raw, ImageOps.exif_transpose(raw) as oriented:
        with oriented.crop(box) as region:
            tile = region.convert("RGBA")
    if tile.size == size:
        return tile
    with tile:
        return tile.resize(size, Image.Resampling.LANCZOS)


def output_density(dpi, densities, png):
    if dpi is not None:
        result = (dpi, dpi)
    else:
        result = densities[0]
        # PNG stores integer pixels per meter; 299.9994 and 300 dpi agree.
        if result is None or any(tag is None or any(abs(a - b) > .025 for a, b in zip(result, tag))
                                 for tag in densities):
            return {}
    if png:
        representable = all(1 <= round(axis / .0254) < 2**32 for axis in result)
    else:
        representable = all(1 <= round(axis) <= 65535 for axis in result)
    if not representable:
        raise ValueError("指定的 DPI 超出输出格式可表达的范围。")
    return {"dpi": result}


def save_canvas(canvas, output, png, density):
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
            temp_path = Path(stream.name)
            if png:
                canvas.save(stream, format="PNG", **density)
            else:
                canvas.save(stream, format="JPEG", quality=95, subsampling=0, **density)
        os.replace(temp_path, output)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def stitch(paths, output, layout, cols, gap, max_side, *, trim=False,
           crop=(0, 0, 0, 0), width=None, height=None, background=None, margin=0, dpi=None):
    suffix = output.suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("输出文件须使用 .png、.jpg 或 .jpeg 后缀")
    if gap < 0 or margin < 0 or any(edge < 0 for edge in crop):
        raise ValueError("间隔、外边距和裁剪像素数须大于或等于零")
    png = suffix == ".png"
    background = background or ("transparent" if png else "white")
    color = (0, 0, 0, 0) if background.lower() == "transparent" else ImageColor.getcolor(background, "RGBA")
    if not png and color[3] < 255:
        raise ValueError("JPEG 需要不透明底色，例如 --background white。透明输出请选 PNG。")
    if output.exists() and any(path.samefile(output) for path in paths):
        raise ValueError(f"请另取输出文件名，当前输出文件与输入相同：{output}")
    plans, densities = zip(*(plan_tile(path, crop, trim, width, height, max_side) for path in paths))
    density = output_density(dpi, densities, png)
    columns = {"row": len(paths), "column": 1, "grid": min(cols, len(paths))}[layout]
    rows = (len(paths) + columns - 1) // columns
    widths, heights = [0] * columns, [0] * rows
    for index, (_, (w, h)) in enumerate(plans):
        row, col = divmod(index, columns)
        widths[col] = max(widths[col], w)
        heights[row] = max(heights[row], h)

    x_offsets = list(accumulate((w + gap for w in widths), initial=margin))
    y_offsets = list(accumulate((h + gap for h in heights), initial=margin))
    canvas_size = (x_offsets[-1] - gap + margin, y_offsets[-1] - gap + margin)
    with Image.new("RGBA" if png else "RGB", canvas_size, color if png else color[:3]) as canvas:
        for index, (path, (box, size)) in enumerate(zip(paths, plans)):
            row, col = divmod(index, columns)
            x = x_offsets[col] + (widths[col] - size[0]) // 2
            y = y_offsets[row] + (heights[row] - size[1]) // 2
            with read_tile(path, box, size) as tile:
                if png:
                    canvas.alpha_composite(tile, (x, y))
                else:
                    canvas.paste(tile, (x, y), tile)
        save_canvas(canvas, output, png, density)
    return canvas_size


def find_input():
    tool = Path(__file__).resolve().parent
    folders = [Path.cwd(), tool]
    if tool.name == "stitch_images":
        folders.append(tool.parent)
    for folder in folders:
        candidate = folder / "INPUT"
        if candidate.is_file():
            return candidate
    raise ValueError("找不到 INPUT。请将 INPUT 放在任务目录中并从该目录运行，或用 --config 指定。")


def config_arguments(path):
    """Validate TOML values before reusing the command-line value and range checks."""
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib
        except ImportError as exc:
            raise ValueError("读取 INPUT 需要 Python 3.11+，或在 Python 3.10 中安装 tomli。") from exc

    with path.open("r", encoding="utf-8-sig") as stream:
        section = tomllib.loads(stream.read()).get("stitch")
    if not isinstance(section, dict):
        raise ValueError(f"{path} 中需要 [stitch] 配置段。")
    scalar_types = {"layout": str, "cols": int, "gap": int, "margin": int, "background": str,
                    "dpi": int, "width": int, "height": int, "max_side": int}
    unknown = set(section) - {"images", "output", "trim", "crop", *scalar_types}
    if unknown:
        raise ValueError(f"[stitch] 包含未知设置：{', '.join(sorted(unknown))}")
    images = section.get("images")
    if not isinstance(images, list) or not images:
        raise ValueError("[stitch].images 需要一个非空的图片路径列表。")

    def file_path(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("[stitch].images 和 output 中的文件路径必须是非空字符串。")
        try:
            return str(path.absolute().parent / Path(value).expanduser())
        except RuntimeError as exc:
            raise ValueError(f"无法展开路径：{value}") from exc

    argv = [file_path(item) for item in images]
    argv.extend(["--output", file_path(section.get("output"))])
    for key, expected in scalar_types.items():
        if key not in section:
            continue
        value = section[key]
        if type(value) is not expected or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"[stitch].{key} 需要{'整数' if expected is int else '非空字符串'}。")
        argv.append(f"--{key.replace('_', '-')}={value}")
    trim = section.get("trim", False)
    if type(trim) is not bool:
        raise ValueError("[stitch].trim 需要 true 或 false。")
    if trim:
        argv.append("--trim")
    if "crop" in section:
        crop = section["crop"]
        if not isinstance(crop, list) or len(crop) != 4 or any(type(edge) is not int for edge in crop):
            raise ValueError("[stitch].crop 需要四个整数，顺序为左、上、右、下。")
        argv.extend(["--crop", *map(str, crop)])
    return argv


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="直接运行读取任务 INPUT，也可用 --config 路径/INPUT，或直接传图片名和选项。",
    )
    parser.add_argument("--config", type=Path, help="单独指定含 [stitch] 段的 TOML 文件")
    parser.add_argument("images", nargs="*", type=Path, metavar="IMAGE", help="按排列顺序列出 PNG/JPEG 路径")
    parser.add_argument("-o", "--output", type=Path, help="输出 PNG 或 JPEG 文件名")
    parser.add_argument("--layout", choices=("row", "column", "grid"), default="row", help="横排（默认）、竖排或网格")
    parser.add_argument("--cols", type=positive_int, default=2, help="网格列数，默认 2")
    parser.add_argument("--gap", type=nonnegative_int, default=0, help="相邻图片的间距（像素）")
    parser.add_argument("--margin", type=nonnegative_int, default=0, help="整张拼图的四周留白（像素）")
    parser.add_argument("--background", metavar="COLOR", help="画布底色，如 white、'#eeeeee' 或 transparent；PNG 默认透明，JPEG 默认白色")
    parser.add_argument("--crop", nargs=4, type=nonnegative_int, default=(0, 0, 0, 0),
                        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"), help="对每张原图依次从左、上、右、下裁去指定像素")
    parser.add_argument("--trim", action="store_true", help="自动裁去透明边或不透明图的纯白边，保留浅色细线")
    parser.add_argument("--dpi", type=positive_int, help="写入输出文件的印刷 DPI，保持相同像素；默认沿用各输入图共同的 DPI")
    sizing = parser.add_mutually_exclusive_group()
    sizing.add_argument("--width", type=positive_int, metavar="PX", help="把每张图等比例缩放到同一宽度")
    sizing.add_argument("--height", type=positive_int, metavar="PX", help="把每张图等比例缩放到同一高度")
    sizing.add_argument("--max-side", type=positive_int, metavar="PX", help="限制每张图的最长边，只缩小")
    args = parser.parse_args()
    try:
        if args.config is not None:
            tokens = sys.argv[1:]
            explicit_file_only = (len(tokens) == 2 and tokens[0] == "--config"
                                  or len(tokens) == 1 and tokens[0].startswith("--config="))
            if not explicit_file_only:
                parser.error("--config 请单独使用；显式传入图片和选项时省略 --config。")
            args = parser.parse_args(config_arguments(args.config.expanduser()))
        elif len(sys.argv) == 1:
            args = parser.parse_args(config_arguments(find_input()))
        if not args.images or args.output is None:
            parser.error("直接传参时请至少给出一张图片，并用 -o 指定输出。")
        w, h = stitch(args.images, args.output, args.layout, args.cols, args.gap, args.max_side,
                      trim=args.trim, crop=args.crop, width=args.width, height=args.height,
                      background=args.background, margin=args.margin, dpi=args.dpi)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        parser.exit(2, f"拼图失败：{exc}\n")
    print(f"{args.output}  ({w} × {h} px)")


if __name__ == "__main__":
    main()
