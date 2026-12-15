from PIL import Image, ImageDraw, ImageFont
import os
os.makedirs("static", exist_ok=True)
def icon(size, maskable=False):
    S = size * 4
    if maskable:
        im = Image.new("RGBA", (S, S), (31, 122, 90, 255)); d = ImageDraw.Draw(im)
    else:
        im = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        d.rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * 0.22), fill=(31, 122, 90, 255))
    pad = S * 0.24 if maskable else S * 0.16
    x0, y0, x1, y1 = pad, pad + S * 0.04, S - pad, S - pad - S * 0.12
    d.rounded_rectangle([x0, y0, x1, y1], radius=int(S * 0.06), fill=(255, 255, 255, 255))
    cx, cy = (x0 + x1) / 2 - S * 0.07, (y0 + y1) / 2
    r = (y1 - y0) * 0.28
    d.polygon([(cx - r * 0.6, cy - r), (cx - r * 0.6, cy + r), (cx + r, cy)], fill=(31, 122, 90, 255))
    bx0, by0, bx1, by1 = S * 0.50, S * 0.50, S - pad + S * 0.04, S - pad + S * 0.02
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=int(S * 0.06), fill=(255, 196, 61, 255))
    try:
        f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", int((by1 - by0) * 0.55))
    except Exception:
        f = ImageFont.load_default()
    tw = d.textlength("UZ", font=f)
    d.text(((bx0 + bx1) / 2 - tw / 2, (by0 + by1) / 2 - (by1 - by0) * 0.33), "UZ", font=f, fill=(27, 31, 42, 255))
    return im.resize((size, size), Image.LANCZOS)
for s in (192, 512):
    icon(s).save(f"static/icon-{s}.png")
    icon(s, True).save(f"static/maskable-{s}.png")
print("icons ready")
