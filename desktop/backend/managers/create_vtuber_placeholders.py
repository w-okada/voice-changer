import os
from PIL import Image, ImageDraw


def _hex_rgba(hex_str, alpha=255):
    clean = hex_str.lstrip('#')
    return (int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16), alpha)


def create_stylized_character_png(
    filename,
    *,
    hair_color,
    hair_dark,
    eye_color,
    skin_color='#fce8df',
    outfit_color='#1b1d26',
    accent_color='#f472b6',
    hair_style='long',
    eye_style='standard',
    outfit_style='sailor',
    horns=False,
):
    """Draw a clean 512x512 transparent stylized anime bust PNG for the desktop roster."""
    images_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'images')
    os.makedirs(images_dir, exist_ok=True)
    filepath = os.path.join(images_dir, filename)

    img = Image.new('RGBA', (512, 512), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    hair = _hex_rgba(hair_color)
    hdark = _hex_rgba(hair_dark)
    eye = _hex_rgba(eye_color)
    skin = _hex_rgba(skin_color)
    outfit = _hex_rgba(outfit_color)
    accent = _hex_rgba(accent_color)
    white = (250, 248, 252, 255)
    outline = (60, 32, 48, 255)

    cx, cy = 256, 224

    # Back hair silhouette
    if hair_style == 'twintails':
        d.ellipse((74, 148, 178, 412), fill=hair, outline=hdark, width=3)
        d.ellipse((334, 148, 438, 412), fill=hair, outline=hdark, width=3)
        d.ellipse((150, 148, 186, 176), fill=outfit)
        d.ellipse((326, 148, 362, 176), fill=outfit)
    elif hair_style == 'bob':
        d.ellipse((154, 118, 358, 336), fill=hdark)
    elif hair_style == 'hime':
        d.rectangle((154, 210, 358, 495), fill=hdark)
        d.ellipse((154, 116, 358, 336), fill=hdark)
    else:
        d.ellipse((154, 118, 358, 360), fill=hdark)
        d.ellipse((134, 210, 206, 470), fill=hdark)
        d.ellipse((306, 210, 378, 470), fill=hdark)

    # Shoulders & Outfit
    d.ellipse((128, 338, 384, 560), fill=outfit)
    if outfit_style == 'suit':
        d.polygon([(208, 344), (304, 344), (256, 466)], fill=white)
        d.polygon([(248, 352), (264, 352), (272, 480), (256, 502), (240, 480)], fill=(20, 21, 28, 255))
    elif outfit_style == 'scarf':
        d.polygon([(216, 344), (296, 344), (256, 444)], fill=white)
        d.rectangle((274, 360, 314, 490), fill=(153, 27, 27, 255))
        d.rounded_rectangle((176, 316, 336, 386), radius=24, fill=accent, outline=(90, 14, 14, 255), width=3)
    elif outfit_style == 'choker':
        d.chord((190, 326, 322, 410), 0, 180, fill=skin)
    elif outfit_style == 'shinobi':
        d.polygon([(180, 320), (332, 320), (356, 404), (156, 404)], fill=accent)
        d.line([(256, 342), (256, 512)], fill=white, width=5)
    else:
        d.polygon([(192, 346), (256, 412), (320, 346)], fill=white)
        d.polygon([(242, 396), (270, 396), (264, 448), (248, 448)], fill=accent)

    # Neck
    d.rectangle((236, 294, 276, 356), fill=skin)
    if outfit_style == 'scarf':
        d.rounded_rectangle((176, 316, 336, 382), radius=24, fill=accent)
    elif outfit_style == 'choker':
        d.rectangle((232, 318, 280, 334), fill=(16, 14, 22, 255))
        d.line([(256, 334), (256, 366)], fill=(226, 232, 240, 255), width=4)
        d.line([(246, 346), (266, 346)], fill=(226, 232, 240, 255), width=4)

    # Head / face
    d.ellipse((cx - 88, cy - 94, cx + 88, cy + 98), fill=skin, outline=outline, width=3)

    # Eyes
    for side in (-1, 1):
        ex = cx + side * 34
        ey = cy - 8
        d.ellipse((ex - 19, ey - 22, ex + 19, ey + 22), fill=white, outline=outline, width=3)
        d.ellipse((ex - 12, ey - 12, ex + 12, ey + 14), fill=eye)
        if eye_style == 'ringed':
            d.ellipse((ex - 8, ey - 8, ex + 8, ey + 10), outline=(120, 26, 12, 255), width=2)
            d.ellipse((ex - 3, ey - 2, ex + 3, ey + 4), fill=(90, 20, 8, 255))
        elif eye_style == 'cross':
            d.line([(ex - 8, ey + 1), (ex + 8, ey + 1)], fill=(153, 27, 27, 255), width=3)
            d.line([(ex, ey - 7), (ex, ey + 9)], fill=(153, 27, 27, 255), width=3)
        elif eye_style == 'pearl':
            d.ellipse((ex - 6, ey - 6, ex + 6, ey + 6), outline=white, width=2)
        else:
            d.ellipse((ex - 5, ey - 4, ex + 5, ey + 6), fill=(36, 16, 46, 255))
        d.ellipse((ex - 7, ey - 9, ex - 2, ey - 4), fill=white)

    # Mouth
    d.arc((cx - 16, cy + 36, cx + 16, cy + 58), 15, 165, fill=(190, 65, 105, 255), width=3)

    # Bangs & side locks
    d.chord((cx - 96, cy - 106, cx + 96, cy + 28), 180, 360, fill=hair, outline=hdark, width=2)
    if hair_style == 'hime':
        d.rectangle((cx - 72, cy - 66, cx + 72, cy - 34), fill=hair)
    for side in (-1, 1):
        lx = cx + side * 80
        d.ellipse((lx - 18, cy - 36, lx + 18, cy + 102), fill=hair, outline=hdark, width=2)

    if hair_style == 'braid':
        for i in range(6):
            bx = cx + 62 - i * 3
            by = cy + 96 + i * 24
            d.ellipse((bx - 16, by - 14, bx + 16, by + 14), fill=hair, outline=hdark, width=2)

    if horns:
        for side in (-1, 1):
            hx = cx + side * 44
            hy = cy - 92
            d.polygon(
                [(hx - side * 12, hy + 12), (hx + side * 26, hy - 56), (hx + side * 16, hy + 16)],
                fill=accent,
                outline=(80, 12, 12, 255),
            )

    img.save(filepath)
    print(f"Created character asset: {filepath}")


ROSTER = [
    ('Makima_ChainsawMan.png', dict(hair_color='#d9655b', hair_dark='#9e3c36', eye_color='#e8a832', outfit_color='#1b1d26', accent_color='#14151c', hair_style='braid', eye_style='ringed', outfit_style='suit')),
    ('Power_ChainsawMan.png', dict(hair_color='#f4c4ba', hair_dark='#c68a7f', eye_color='#f09e2e', outfit_color='#1e2433', accent_color='#dc2626', hair_style='long', eye_style='cross', outfit_style='suit', horns=True)),
    ('Hinata_Naruto.png', dict(hair_color='#252c4a', hair_dark='#131729', eye_color='#dcd2f4', outfit_color='#c4b5dc', accent_color='#ede7f6', hair_style='hime', eye_style='pearl', outfit_style='shinobi')),
    ('Mikasa_AOT.png', dict(hair_color='#20242e', hair_dark='#101218', eye_color='#64748b', outfit_color='#8b6f4e', accent_color='#b91c1c', hair_style='bob', eye_style='standard', outfit_style='scarf')),
    ('Misa_DeathNote.png', dict(hair_color='#f3cf68', hair_dark='#bf9130', eye_color='#d49a38', outfit_color='#16141b', accent_color='#e11d48', hair_style='twintails', eye_style='standard', outfit_style='choker')),
    ('HuTao_GenshinImpact.png', dict(hair_color='#4a312c', hair_dark='#2b1a17', eye_color='#e11d48', outfit_color='#231920', accent_color='#dc2626', hair_style='twintails', eye_style='standard', outfit_style='sailor')),
    ('Yinlin_WutheringWaves.png', dict(hair_color='#b91c1c', hair_dark='#7f1d1d', eye_color='#34d399', outfit_color='#18141e', accent_color='#f43f5e', hair_style='long', eye_style='standard', outfit_style='choker')),
    ('Gawr_Gura.png', dict(hair_color='#e2e8f0', hair_dark='#94a3b8', eye_color='#38bdf8', outfit_color='#1e3a8a', accent_color='#60a5fa', hair_style='bob', eye_style='standard', outfit_style='shinobi')),
    ('Houshou_Marine.png', dict(hair_color='#9f1239', hair_dark='#5c0a21', eye_color='#f59e0b', outfit_color='#1c1917', accent_color='#dc2626', hair_style='twintails', eye_style='standard', outfit_style='suit')),
]


if __name__ == "__main__":
    for fname, cfg in ROSTER:
        create_stylized_character_png(fname, **cfg)
