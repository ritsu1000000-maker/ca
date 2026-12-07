"""画像 -> ニコニコ動画コメントアート(CA) 変換コア。
元ツール「CAのジェダイ Ver.1.00」の仕様を踏襲:
  * 1文字 = 8x8ドット、73文字 x 40行 (+ 行末2文字) を1文字ずつ照合
  * 使用文字: ▁▂▃▅▆▇ / ▏▎▍▌▋▊▉ / █ / ◢◣◤◥ / 全角スペース
  * 元画像は 横:縦 = 82:59 の枠に収める
"""
import base64
import io

import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps

COLS, ROWS = 73, 40          # 文字数 x 行数
MAX_ROWS = 48                # 元ツールの最大投稿数
FRAME_W, FRAME_H = 82, 59    # 元画像の推奨アスペクト比
FW_SP = "　"
NBSP = " "
HW_SP = " "

# 照合順(元ツールと同じ。同点なら先のものを採用)
_BLOCK_A = "▁▂▃▅▆▇"   # 下から 1,2,3,5,6,7 /8
_BLOCK_B = "▏▎▍▌▋▊▉"  # 左から 1..7 /8


def _glyph_table():
    g = []
    full = np.ones((8, 8), bool)
    g.append(("█", full))
    for k, ch in zip((1, 2, 3, 5, 6, 7), _BLOCK_A):
        m = np.zeros((8, 8), bool); m[8 - k:, :] = True; g.append((ch, m))
    for k, ch in enumerate(_BLOCK_B, 1):
        m = np.zeros((8, 8), bool); m[:, :k] = True; g.append((ch, m))
    r, c = np.indices((8, 8))
    g.append(("◢", (r + c) >= 7))
    g.append(("◣", c <= r))
    g.append(("◤", (r + c) <= 7))
    g.append(("◥", c >= r))
    g.append((FW_SP, np.zeros((8, 8), bool)))
    return g


GLYPHS = _glyph_table()
GLYPH_MASK = {ch: m for ch, m in GLYPHS}
_STACK = np.stack([m for _, m in GLYPHS])            # (19,8,8)
_CHARS = [ch for ch, _ in GLYPHS]

COLORS = ["white", "red", "pink", "orange", "yellow", "green", "cyan", "blue", "purple", "black"]
# 色名 -> 目安のRGB(自動割り当てとプレビュー用。実際の色合いは動画側で決まる)
COLOR_RGB = {"white": (255, 255, 255), "red": (255, 0, 0), "pink": (255, 128, 128), "orange": (255, 192, 0),
             "yellow": (255, 255, 0), "green": (0, 255, 0), "cyan": (0, 255, 255), "blue": (0, 0, 255),
             "purple": (192, 64, 255), "black": (0, 0, 0)}
# プレミアム会員色(末尾 2)の目安RGB。プレミアム会員は通常の10色に加えてこの10色も使える
COLOR_RGB2 = {"white": (204, 204, 153), "red": (204, 0, 51), "pink": (255, 51, 204), "orange": (255, 102, 0),
              "yellow": (153, 153, 0), "green": (0, 204, 102), "cyan": (0, 204, 204), "blue": (51, 102, 255),
              "purple": (102, 51, 204), "black": (102, 102, 102)}


def palette(premium=False):
    """使える色名の一覧(プレミアムなら white2 などを足す)"""
    return COLORS + ([c + "2" for c in COLORS] if premium else [])


def color_rgb(name):
    """色名(red / red2)の目安RGB"""
    if name.endswith("2") and name[:-1] in COLOR_RGB2:
        return COLOR_RGB2[name[:-1]]
    return COLOR_RGB.get(name, (255, 255, 255))


def to_rgb(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.alpha_composite(img)
        img = bg
    return img.convert("RGB")


def to_gray(img: Image.Image, mode: str, invert: bool) -> Image.Image:
    if mode == "color":   # 白以外の色がある部分を「描く部分」とする
        r, gch, b = img.split()
        g = ImageChops.darker(ImageChops.darker(r, gch), b)
    else:
        g = img.convert("L")
    if mode == "photo":   # 写真 -> 輪郭線(白地に黒線)
        g = ImageOps.autocontrast(g)
        edge = g.filter(ImageFilter.GaussianBlur(1.2)).filter(ImageFilter.FIND_EDGES)
        edge = ImageOps.autocontrast(edge, cutoff=2)
        g = ImageOps.invert(edge)
    if invert:
        g = ImageOps.invert(g)
    return g


def fit_frame(g: Image.Image, fill=255, rows=ROWS, cols=COLS) -> Image.Image:
    """82:59 の白い枠に全体が収まるよう配置し、73x40 区画 x 8ドットへ縮小。"""
    scale = 10
    fw, fh = FRAME_W * scale, FRAME_H * scale
    r = min(fw / g.width, fh / g.height)
    nw, nh = max(1, round(g.width * r)), max(1, round(g.height * r))
    frame = Image.new(g.mode, (fw, fh), fill)
    frame.paste(g.resize((nw, nh), Image.LANCZOS), ((fw - nw) // 2, (fh - nh) // 2))
    return frame.resize((cols * 8, rows * 8), Image.BOX)


_PALETTE = np.array([COLOR_RGB[n] for n in COLORS], float)


def nearest_color(rgb, premium=False):
    return min(palette(premium), key=lambda n: sum((a - b) ** 2 for a, b in zip(color_rgb(n), rgb)))


def convert(img: Image.Image, threshold=128, mode="line", invert=False, rows=ROWS, premium=False):
    """戻り値: 40行 x 73文字 の文字グリッド(list[list[str]])"""
    img = to_rgb(img)
    cols = max(1, round(COLS * rows / ROWS))               # セルの縦横比を保つ
    small = np.asarray(fit_frame(to_gray(img, mode, invert), 255, rows, cols))
    black = small < threshold                              # (320,584)
    rgb = np.asarray(fit_frame(img, (255, 255, 255), rows, cols)).astype(float)
    m4 = black.reshape(rows, 8, cols, 8).transpose(0, 2, 1, 3)            # (40,73,8,8)
    rgb5 = rgb.reshape(rows, 8, cols, 8, 3).transpose(0, 2, 1, 3, 4)      # (40,73,8,8,3)
    cnt = m4.sum(axis=(2, 3))
    cell_rgb = (rgb5 * m4[..., None]).sum(axis=(2, 3)) / np.maximum(cnt, 1)[..., None]
    cell_rgb[cnt == 0] = np.nan                                           # 描く画素なし
    names = palette(premium)
    pal = np.array([color_rgb(n) for n in names], float)
    row_colors = []
    for i in range(rows):
        m = black[i * 8:(i + 1) * 8]
        if m.any():
            px = rgb[i * 8:(i + 1) * 8][m]                       # 描く画素のRGB
            d = ((px[:, None, :] - pal[None]) ** 2).sum(axis=2)
            votes = np.bincount(d.argmin(axis=1), minlength=len(names))
            row_colors.append(names[int(votes.argmax())])        # 行内で最も多い色
        else:
            row_colors.append(None)
    cells = black.reshape(rows, 8, cols, 8).transpose(0, 2, 1, 3)  # (40,73,8,8)
    # 不一致ピクセル数 (40,73,19)
    diff = (cells[:, :, None, :, :] != _STACK[None, None]).sum(axis=(3, 4))
    best = diff.argmin(axis=2)                             # 最初の最小を採用
    return [[_CHARS[best[i, j]] for j in range(cols)] for i in range(rows)], row_colors, cell_rgb


def grid_to_rows(grid, span=None):
    """元ツール同様に行末を付け、上下の空行を除去して 1行=1コメント の文字列にする。"""
    rows = []
    nrows, ncols = len(grid), len(grid[0])
    for i in range(1, nrows + 1):
        row = list(grid[i - 1])
        row.append(HW_SP if i % 2 == 0 else NBSP)
        row.append(NBSP)
        rows.append(row)

    def blank(r):
        return all(c in (FW_SP, HW_SP, NBSP) for c in r)

    if span:                                   # 重ねレイヤー用: 上下の範囲を他レイヤーと揃える
        first, last = span
        return ["".join(rows[i]) for i in range(first, last + 1)], first
    idx = [i for i in range(nrows) if not blank(rows[i])]
    if not idx:
        return [], 0
    return ["".join(rows[i]) for i in range(idx[0], idx[-1] + 1)], idx[0]


def build_command(position="ue", color="white", premium=False, size="big", font="mincho"):
    """color は red / red2 のような色名そのまま(プレミアム色は名前に 2 が付いている)。"""
    if position not in ("ue", "shita"):
        position = "ue"
    if color not in palette(True):
        color = "white"
    parts = [position, color]
    if size in ("big", "medium", "small"):
        parts.append(size)
    if font in ("mincho", "gothic"):
        parts.append(font)
    return " ".join(parts)


def split_layers(grid, cell_rgb, col_a=None, col_b=None, premium=False):
    """文字ごとの色(画像の色)で2レイヤーに分ける。もう一方の色の文字は全角スペースにする。"""
    nrows, ncols = len(grid), len(grid[0])
    ink = [[grid[i][j] != FW_SP and not np.isnan(cell_rgb[i, j, 0]) for j in range(ncols)] for i in range(nrows)]
    near = {}
    for i in range(nrows):
        for j in range(ncols):
            if ink[i][j]:
                near[(i, j)] = nearest_color(cell_rgb[i, j], premium)
    if not col_a or not col_b:
        votes = {}
        for c in near.values():
            votes[c] = votes.get(c, 0) + 1
        rank = sorted(votes, key=lambda c: -votes[c])
        col_a = col_a or (rank[0] if rank else "white")
        col_b = col_b or next((c for c in rank if c != col_a), "black" if col_a == "white" else "white")
    ga = [[FW_SP] * ncols for _ in range(nrows)]
    gb = [[FW_SP] * ncols for _ in range(nrows)]
    for (i, j) in near:
        px = cell_rgb[i, j]
        da = sum((x - y) ** 2 for x, y in zip(px, color_rgb(col_a)))
        db = sum((x - y) ** 2 for x, y in zip(px, color_rgb(col_b)))
        (ga if da <= db else gb)[i][j] = grid[i][j]
    return ga, gb, col_a, col_b


def posting_order(items, position):
    """shita は下から積まれるので投稿順を逆にする(元ツールと同じ)。"""
    return list(reversed(items)) if position == "shita" else list(items)


def render_layers(layers, dark=True, scale=2):
    """layers: [(lines, color), ...] を同じ位置に重ねて表示。"""
    n = max(len(l) for l, _ in layers)
    bg = (24, 24, 28) if dark else (255, 255, 255)
    cols = len(layers[0][0][0]) - 2
    im = np.empty((max(n * 8, 8), cols * 8, 3), np.uint8)
    im[:] = bg
    for lines, color in layers:
        ink = color_rgb(color)
        for i, line in enumerate(lines):
            for j, ch in enumerate(line[:cols]):
                m = GLYPH_MASK.get(ch)
                if m is not None:
                    im[i * 8:(i + 1) * 8, j * 8:(j + 1) * 8][m] = ink
    return _encode(im, n, scale, cols)


def _encode(im, n, scale, cols):
    pic = Image.fromarray(im)
    pw = round(cols * 8 * scale * FRAME_W / COLS)               # セルの縦横比(82:59 / 73x40)
    ph = round(n * 8 * scale * FRAME_H / ROWS) if n else 8
    pic = pic.resize((pw, max(ph, 8)), Image.NEAREST)
    buf = io.BytesIO(); pic.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def render_preview(lines, colors=None, dark=True, scale=2):
    """コメント文字列からシミュレート画像(PNG, base64)を作る。colors: 行ごとの色名。"""
    cols = len(lines[0]) - 2 if lines else COLS
    w, h = cols * 8, len(lines) * 8
    bg = (24, 24, 28) if dark else (255, 255, 255)
    im = np.empty((max(h, 8), w, 3), np.uint8)
    im[:] = bg
    for i, line in enumerate(lines):
        name = (colors[i] if colors and i < len(colors) else "white") or "white"
        ink = color_rgb(name)
        for j, ch in enumerate(line[:cols]):
            m = GLYPH_MASK.get(ch)
            if m is not None:
                im[i * 8:(i + 1) * 8, j * 8:(j + 1) * 8][m] = ink
    return _encode(im, len(lines), scale, cols)
