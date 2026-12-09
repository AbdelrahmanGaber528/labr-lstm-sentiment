"""Rough PNG preview of every slide + text-overflow check (no PowerPoint/LibreOffice on this machine).

    .venv/Scripts/python.exe deliverables/preview_pptx.py deck.pptx out_dir

Draws rectangles, pictures, text boxes (wrapped with the real Windows font metrics) and tables.
Prints OVERFLOW when wrapped text is taller than its box (outlined in red in the PNG).
"""

import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Emu

DPI = 96
FONTS = {("Calibri", False): "calibri.ttf", ("Calibri", True): "calibrib.ttf",
         ("Cambria", False): "cambria.ttc", ("Cambria", True): "cambriab.ttf"}


def px(emu) -> int:
    return int(Emu(emu).inches * DPI)


def font(name, bold, size_pt):
    f = FONTS.get((name or "Calibri", bool(bold)), "calibri.ttf")
    return ImageFont.truetype(f"C:/Windows/Fonts/{f}", max(1, int(size_pt * DPI / 72)))


def wrap(draw, words, fnt, width):
    lines, cur = [], ""
    for w in words.split(" "):
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=fnt) <= width or not cur:
            cur = t
        else:
            lines.append(cur); cur = w
    lines.append(cur)
    return lines


def draw_text_frame(draw, tf, x, y, w, h, name):
    cy, overflow = y, False
    for p in tf.paragraphs:
        runs = p.runs
        if not runs:
            continue
        r0 = runs[0]
        size = r0.font.size.pt if r0.font.size else 18
        fnt = font(r0.font.name, r0.font.bold, size)
        text = "".join(r.text for r in runs)
        color = tuple(r0.font.color.rgb) if r0.font.color and r0.font.color.type is not None else (0, 0, 0)
        indent = 18 if p._p.pPr is not None and p._p.pPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}buChar") is not None else 0
        for line in wrap(draw, text, fnt, w - indent):
            lw = draw.textlength(line, font=fnt)
            lx = x + indent
            if p.alignment is not None and int(p.alignment) == 2:  # center
                lx = x + (w - lw) / 2
            elif p.alignment is not None and int(p.alignment) == 3:  # right
                lx = x + w - lw
            if indent:
                draw.text((x, cy), "•", font=fnt, fill=color)
            draw.text((lx, cy), line, font=fnt, fill=color)
            cy += size * DPI / 72 * 1.2
        cy += (p.space_after.pt if p.space_after else 0) * DPI / 72
    if cy - y > h + 2:
        overflow = True
        draw.rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=3)
        print(f"  OVERFLOW in {name}: needs {cy - y:.0f}px, box {h:.0f}px  [{tf.text[:50]!r}]")
    return overflow


def render(path: Path, out: Path) -> None:
    prs = Presentation(path)
    W, H = px(prs.slide_width), px(prs.slide_height)
    out.mkdir(parents=True, exist_ok=True)
    for i, slide in enumerate(prs.slides, 1):
        img = Image.new("RGB", (W, H), "white")
        draw = ImageDraw.Draw(img)
        print(f"slide {i}")
        for shp in slide.shapes:
            x, y, w, h = px(shp.left), px(shp.top), px(shp.width), px(shp.height)
            if x + w > W + 2 or y + h > H + 2 or x < 0 or y < 0:
                print(f"  OFF-SLIDE {shp.shape_type} {shp.name} at ({x},{y},{w},{h})")
            if shp.shape_type == 13:  # picture
                pic = Image.open(io.BytesIO(shp.image.blob)).convert("RGB").resize((max(1, w), max(1, h)))
                img.paste(pic, (x, y))
            elif shp.has_text_frame and shp.shape_type == 1:  # autoshape
                fill = shp.fill.fore_color.rgb if shp.fill.type == 1 else None
                draw.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=tuple(fill) if fill else None)
            if shp.has_text_frame and shp.text_frame.text.strip():
                draw_text_frame(draw, shp.text_frame, x, y, w, h, shp.name)
            if shp.has_table:
                cy = y
                for r_i, row in enumerate(shp.table.rows):
                    cx, rh = x, px(row.height)
                    for c_i, cell in enumerate(row.cells):
                        cw = px(shp.table.columns[c_i].width)
                        fill = tuple(cell.fill.fore_color.rgb) if cell.fill.type == 1 else (255, 255, 255)
                        draw.rectangle([cx, cy, cx + cw, cy + rh], fill=fill, outline=(200, 200, 200))
                        run = cell.text_frame.paragraphs[0].runs[0]
                        fnt = font(run.font.name, run.font.bold, run.font.size.pt)
                        lines = wrap(draw, cell.text, fnt, cw - 12)
                        if len(lines) > 1:
                            print(f"  TABLE CELL WRAPS r{r_i}c{c_i}: {cell.text!r}")
                        draw.text((cx + 6, cy + 4), lines[0], font=fnt, fill=tuple(run.font.color.rgb))
                        cx += cw
                    cy += rh
                if cy > H:
                    print("  TABLE OFF-SLIDE")
        img.save(out / f"slide-{i:02d}.png")


if __name__ == "__main__":
    render(Path(sys.argv[1]), Path(sys.argv[2]))
