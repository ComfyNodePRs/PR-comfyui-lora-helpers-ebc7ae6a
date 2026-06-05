import io
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_fonts(size_hdr=13, size_lbl=11):
    return (
        ImageFont.load_default(size=size_hdr),
        ImageFont.load_default(size=size_lbl),
    )


def _jpeg_compress(pil_img, quality):
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).copy()


def _wrap(text, font, max_px, draw):
    """Word-wrap on spaces. For prompts."""
    words = text.split()
    lines, cur = [], ""
    for word in words:
        candidate = (cur + " " + word).strip()
        if draw.textlength(candidate, font=font) <= max_px:
            cur = candidate
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines or [text]


def _wrap_lora(text, font, max_px, draw):
    """
    Wrap LoRA checkpoint names which typically have no spaces.
    Treats underscores and hyphens as soft break opportunities,
    falling back to a hard pixel-width break if no delimiter is found.
    """
    if draw.textlength(text, font=font) <= max_px:
        return [text]

    lines = []
    remaining = text
    while remaining:
        if draw.textlength(remaining, font=font) <= max_px:
            lines.append(remaining)
            break

        # Find the rightmost _ or - that still fits within max_px
        best = 0
        for i, ch in enumerate(remaining):
            if draw.textlength(remaining[:i + 1], font=font) > max_px:
                break
            if ch in "_-":
                best = i + 1  # break after the delimiter

        if best == 0:
            # No delimiter found — hard break at the last character that fits
            for i in range(len(remaining), 0, -1):
                if draw.textlength(remaining[:i], font=font) <= max_px:
                    best = i
                    break
            if best == 0:
                best = 1  # absolute fallback: at least one character

        lines.append(remaining[:best])
        remaining = remaining[best:]

    return lines or [text]


class XYGridAssembler:
    """
    Responsibility: grid layout only.

    Takes a flat IMAGE batch (row-major order) and renders it as a labelled
    XY grid with column headers along the top and row headers on the left.

    Column header height auto-sizes to the tallest label.
    Row labels wrap on spaces, underscores, and hyphens as needed.

    Designed to receive the four outputs of KleinLoRAXYSampler directly,
    but works with any IMAGE batch + label strings.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "columns": ("INT", {"default": 1, "min": 1, "max": 50}),
                "x_labels": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "one column label per line",
                }),
                "y_labels": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "one row label per line",
                }),
                "jpeg_compress": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "Compress each cell and the final grid to JPEG before output. "
                        "Significantly reduces memory and file size for large grids. "
                        "Resolution stays the same; only quality is reduced."
                    ),
                }),
                "jpeg_quality": ("INT", {
                    "default": 85, "min": 1, "max": 100, "step": 1,
                    "tooltip": "JPEG quality (1–100). 85 is a good balance of size vs quality. Only used when JPEG compress is enabled.",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("grid",)
    FUNCTION = "assemble"
    CATEGORY = "lora-helpers/klein"

    def assemble(self, images, columns, x_labels, y_labels, jpeg_compress, jpeg_quality):
        col_labels = [lbl.strip() for lbl in x_labels.strip().splitlines() if lbl.strip()]
        row_labels = [lbl.strip() for lbl in y_labels.strip().splitlines() if lbl.strip()]

        n, img_h, img_w, _ = images.shape
        n_cols = columns
        n_rows = (n + n_cols - 1) // n_cols

        PAD = 4
        LINE_H_HDR = 16
        LINE_H_LBL = 14
        LABEL_W = 230
        BG = (18, 18, 18)
        FG = (230, 230, 230)
        ACCENT = (100, 140, 200)

        font_hdr, font_lbl = _load_fonts()

        # Measure labels upfront on a throw-away draw to auto-size LABEL_H.
        tmp = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        max_col_lines = max(
            (len(_wrap(lbl, font_hdr, img_w - 8, tmp)) for lbl in col_labels),
            default=1,
        )
        LABEL_H = max_col_lines * LINE_H_HDR + PAD * 2

        canvas_w = LABEL_W + PAD + n_cols * (img_w + PAD)
        canvas_h = LABEL_H + PAD + n_rows * (img_h + PAD)

        canvas = Image.new("RGB", (canvas_w, canvas_h), color=BG)
        draw = ImageDraw.Draw(canvas)

        draw.line([(LABEL_W, 0), (LABEL_W, canvas_h)], fill=ACCENT, width=1)
        draw.line([(0, LABEL_H), (canvas_w, LABEL_H)], fill=ACCENT, width=1)

        # Column headers (prompts) — wrap on spaces
        for c_idx in range(n_cols):
            label = col_labels[c_idx] if c_idx < len(col_labels) else f"col {c_idx}"
            cx = LABEL_W + PAD + c_idx * (img_w + PAD) + img_w // 2
            lines = _wrap(label, font_hdr, img_w - 8, draw)
            y0 = LABEL_H // 2 - (len(lines) * LINE_H_HDR) // 2
            for i, line in enumerate(lines):
                draw.text((cx, y0 + i * LINE_H_HDR), line, fill=FG, font=font_hdr, anchor="mm")

        # Row headers (LoRA names) + images
        for idx in range(n):
            r = idx // n_cols
            c = idx % n_cols
            y_base = LABEL_H + PAD + r * (img_h + PAD)
            x = LABEL_W + PAD + c * (img_w + PAD)

            if c == 0:
                label = row_labels[r] if r < len(row_labels) else f"row {r}"
                lines = _wrap_lora(label, font_lbl, LABEL_W - 12, draw)
                y0 = y_base + img_h // 2 - (len(lines) * LINE_H_LBL) // 2
                for i, line in enumerate(lines):
                    draw.text(
                        (LABEL_W // 2, y0 + i * LINE_H_LBL),
                        line, fill=FG, font=font_lbl, anchor="mm",
                    )

            img_np = (images[idx].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            cell = Image.fromarray(img_np)
            if jpeg_compress:
                cell = _jpeg_compress(cell, jpeg_quality)
            canvas.paste(cell, (x, y_base))

        if jpeg_compress:
            canvas = _jpeg_compress(canvas, jpeg_quality)

        grid = np.array(canvas).astype(np.float32) / 255.0
        return (torch.from_numpy(grid).unsqueeze(0),)


# ---------------------------------------------------------------------------
# Mappings
# ---------------------------------------------------------------------------

XY_GRID_CLASS_MAPPINGS = {
    "XYGridAssembler": XYGridAssembler,
}

XY_GRID_NAME_MAPPINGS = {
    "XYGridAssembler": "XY Grid Assembler",
}
