"""線文字(輪郭用)のマスクを作って glyphs.json に保存する。

    python build_glyphs.py                       # 既定のフォントを自動検出
    python build_glyphs.py --font C:\\Windows\\Fonts\\msgothic.ttc   # ニコニコの表示に近いフォントで作り直す

各文字を「全角1文字分のセル(24 x 29.6 px = medium)」に描き、16x16 の濃さ(0..1)へ縮小して保存します。
ニコニコ側のフォント(MS PGothic / Simsun 等)とは字形が少し違うので、手元に MS ゴシックなどが
あるならそれを --font で指定して作り直すと、輪郭の合い方が実際の見え方に近づきます。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

GS = 16
CELL_W, CELL_H = 24.0, 29.6          # medium の全角1文字
# 輪郭に使う線文字。JIS/MS ゴシック系で表示できるものだけに絞っている。
STROKES = "／＼｜―ー￣＿─│┌┐└┘├┤┬┴┼╱╲ノヽ丿乀、〃′″´｀¨˜‐"
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msgothic.ttc", r"C:\Windows\Fonts\YuGothM.ttc", r"C:\Windows\Fonts\meiryo.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
]


def find_font(path=None):
    for p in ([path] if path else []) + FONT_CANDIDATES:
        if p and Path(p).exists():
            return p
    sys.exit("日本語フォントが見つかりません。--font でフォントファイルを指定してください。")


def render(ch, font, S=4):
    W, H = round(CELL_W * S), round(CELL_H * S)
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).text((W / 2, H / 2), ch, fill=255, font=font, anchor="mm")
    return np.asarray(im.resize((GS, GS), Image.BOX), np.float32) / 255.0   # 縦横を 16x16 に正規化


def build(font_path, out):
    S = 4
    font = ImageFont.truetype(font_path, round(CELL_W * S))
    notdef = render("\uffff", font)
    chars, masks = [], []
    for ch in dict.fromkeys(STROKES):
        m = render(ch, font)
        if m.sum() < 3 or np.abs(m - notdef).sum() < 1:      # 空・豆腐(未収録)は除外
            continue
        if any(np.abs(m - o).sum() < 6 for o in masks):      # ほぼ同じ字形は1つだけ
            continue
        chars.append(ch)
        masks.append(m)
    data = {"gs": GS, "font": Path(font_path).name,
            "glyphs": {c: [round(float(v), 3) for v in m.ravel()] for c, m in zip(chars, masks)}}
    Path(out).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"{len(chars)} 文字を保存: {out}  (font: {Path(font_path).name})")
    print("".join(chars))


if __name__ == "__main__":
    try:                                     # Windows のコンソール(cp932)で表示できない文字があっても落ちないように
        sys.stdout.reconfigure(errors="replace")
    except Exception:  # noqa
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--font")
    ap.add_argument("--out", default=str(Path(__file__).with_name("glyphs.json")))
    a = ap.parse_args()
    build(find_font(a.font), a.out)
