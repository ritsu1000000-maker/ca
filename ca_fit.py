"""高精度エンジン: 残差(ゲイン)駆動の多重重ね。

従来(ca_multi の legacy)は「画素を一番近い色に1回だけ振り分け」て文字へ当てはめていた。
ここでは参照CAのやり方に近づけるため、次のように作る:

  1. 画面と同じ縦横比(1文字 = cw x lh px)で画像を 1文字 = 16x16 のドットに落とす(歪みなし)
  2. 半透明(不透明度 alpha)の色を何枚も重ねたときの「見える色」を計算し、
     今の見た目と元画像との色差(Lab)が一番減る色・文字を1層ずつ選ぶ(貪欲法)
     → 白を赤の上に重ねて肌色、のような色重ねが自動で出てくる
  3. 文字は ▁▂▃▅▆▇█ ▏▎▍▌▋▊▉ ◢◣◤◥ に加えて線文字(／＼ノ 等)も候補にし、
     「その文字を置くと色差がどれだけ減るか」の合計が最大のものを選ぶ → 細い輪郭線が再現できる
  4. 最後の層は黒(輪郭)を優先 → 参照CAのように最上層に黒い細線が乗る

参照CA(赤髪)のスクリーンショットを画素単位で解析して分かったこと(v2 で反映):
  * 塗りは完全に不透明(肌 = 241,222,214 が一様で背景が透けない) → 不透明度の目安は 1.0
  * 色は標準の色名ではなくカラーコード(#RRGGBB, プレミアム)で、肌・サーモン髪・角の茶・
    暗いえんじの線・薄紫など絵の色そのもの → 画像から k-means で色を作る(custom_colors)
  * 文字には暗い縁取り(約0.5文字ドット)が付き、行の境目には必ず暗い横線が出る
    → 合成と文字選びの両方で縁取りを計算に入れる(outline)。細かい切れ端は縁取りで
      暗く汚れるので自然に避けられ、線文字は輪郭の位置に合いやすくなる
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

import ca_core as core

STRAIGHT_TOL = 0.03
RECT_CHARS = set("█▁▂▃▄▅▆▇▏▎▍▌▋▊▉▐▀▔―ー＿￣｜│─")   # 形が1つの長方形の字
GS = 16                       # 1文字あたりのドット数(縦横とも)
FW_SP = core.FW_SP
VIEW_BG = (55, 61, 70)        # 動画の背景として想定する色(暗い灰色)

# プレミアム会員色(末尾 2)の目安RGB
COLOR_RGB2 = core.COLOR_RGB2


def color_table(premium):
    t = dict(core.COLOR_RGB)
    if premium:
        t.update({k + "2": v for k, v in COLOR_RGB2.items()})
    return t


def is_code(name):
    return isinstance(name, str) and name.startswith("#") and len(name) == 7


def rgb_of(name):
    """色名(white, red2 …)またはカラーコード(#RRGGBB)のRGB"""
    if is_code(name):
        return tuple(int(name[i:i + 2], 16) for i in (1, 3, 5))
    return color_table(True)[name]


def to_code(rgb):
    c = "#" + "".join(f"{int(round(min(255, max(0, v)))):02X}" for v in rgb)
    # 真っ黒(#000000)だけは縁取りが白になり、黒い面が白い格子に見える。#010101 なら縁取りも黒で目立たない
    return "#010101" if c == "#000000" else c


# ---------------------------------------------------------------- 縁取り
# ニコニコのコメントは文字ごとに暗い縁取りが付く(参照CAで実測: 縁の外側が約半分の濃さで暗くなり、
# 塗りの縁と行の上下端も暗くなる)。OUT_K = 外側の暗さ, IN_K = 塗りの縁の暗さ
OUT_K, IN_K = 0.55, 0.45          # 既定の(理想化した)字形用
# ブラウザで測った実フォントの字形を使うときの値。実際の描画(線幅2.8・不透明度0.4の縁を塗りの前に描く)に合わせる。
# 縁は塗りの外側に約1.4px(=約0.8ドット)出るだけで、塗りの内側は暗くならない。
OUT_K_REAL, IN_K_REAL = 0.33, 0.0


def _erode(m, top_bottom_open=True):
    """4近傍の最小値。左右はつながる前提(同じ行で隣の文字と続く)、上下は行の端なので外とみなす。"""
    e = m.copy()
    e[:, 1:] = np.minimum(e[:, 1:], m[:, :-1]); e[:, :-1] = np.minimum(e[:, :-1], m[:, 1:])
    e[1:] = np.minimum(e[1:], m[:-1]); e[:-1] = np.minimum(e[:-1], m[1:])
    if top_bottom_open:
        e[0] = 0; e[-1] = 0
    return e


def _dilate(m):
    d = m.copy()
    d[:, 1:] = np.maximum(d[:, 1:], m[:, :-1]); d[:, :-1] = np.maximum(d[:, :-1], m[:, 1:])
    d[1:] = np.maximum(d[1:], m[:-1]); d[:-1] = np.maximum(d[:-1], m[1:])
    return d


def rings(m, rows):
    """塗りマスク(rows*GS, W) -> (塗りの縁, 外側の縁)。行ごと(=1行のテキスト)に計算する。"""
    ring = np.zeros_like(m); outer = np.zeros_like(m)
    for i in range(rows):
        sl = slice(i * GS, (i + 1) * GS)
        mi = m[sl]
        ring[sl] = mi - _erode(mi)
        outer[sl] = _dilate(mi) - mi
    return ring, outer


def _apply(cv, fill, ring, outer, rgb, alpha, ok, ik):
    """1層を重ねる: 外側の縁で暗く → 塗る → 塗りの縁を暗く"""
    cv = np.array(cv, np.float32)                        # コピー(元は書き換えない)。float32 で計算を軽く
    if ok:
        cv *= (1 - ok * outer[..., None]).astype(np.float32)
    f = (fill[..., None] * alpha).astype(np.float32)
    cv *= 1 - f
    cv += np.asarray(rgb, np.float32) * f
    if ik:
        cv *= (1 - ik * ring[..., None]).astype(np.float32)
    return cv


# ---------------------------------------------------------------- 文字のマスク
def _block_masks():
    r, c = np.indices((GS, GS))
    out = [("█", np.ones((GS, GS), np.float32))]
    for k, ch in zip((1, 2, 3, 5, 6, 7), "▁▂▃▅▆▇"):
        m = np.zeros((GS, GS), np.float32); m[GS - 2 * k:, :] = 1; out.append((ch, m))
    for k, ch in enumerate("▏▎▍▌▋▊▉", 1):
        m = np.zeros((GS, GS), np.float32); m[:, :2 * k] = 1; out.append((ch, m))
    s = r + c

    def tri(strict, edge):
        return np.where(strict, 1.0, np.where(edge, 0.5, 0.0)).astype(np.float32)
    out.append(("◢", tri(s > GS - 1, s == GS - 1)))
    out.append(("◣", tri(c < r, c == r)))
    out.append(("◤", tri(s < GS - 1, s == GS - 1)))
    out.append(("◥", tri(c > r, c == r)))
    return out


def _load_strokes():
    p = Path(__file__).with_name("glyphs.json")
    if not p.exists():
        return []
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return [(ch, np.array(v, np.float32).reshape(GS, GS)) for ch, v in d["glyphs"].items()]
    except Exception:  # noqa
        return []


_BLOCKS = _block_masks()
_STROKES = _load_strokes()
MASK_OF = {ch: m for ch, m in _BLOCKS + _STROKES}
_DEFAULT = (_BLOCKS, _STROKES)
BLOCK_CHARS = "█▁▂▃▅▆▇▏▎▍▌▋▊▉◢◣◤◥"
BROWSER_GLYPHS = Path(__file__).with_name("glyphs_browser.json")
_ALLOWED = set(BLOCK_CHARS + "／＼｜―ー￣＿─│┌┐└┘├┤┬┴┼╱╲ノヽ丿乀、〃′″´｀¨˜‐")


def edge_k():
    """(外側の縁の暗さ, 塗りの縁の暗さ)。実フォントの字形を使っているときは実際の描画に合わせた値。"""
    return (OUT_K, IN_K) if _BLOCKS is _DEFAULT[0] else (OUT_K_REAL, IN_K_REAL)


def save_browser_glyphs(d):
    """ブラウザ(index.html の captureGlyphs)が実フォントで測った字形を保存する。"""
    out = {}
    for font, sizes in (d.get("data") or {}).items():
        if font not in ("defont", "gothic", "mincho") or not isinstance(sizes, dict):
            continue
        for size, glyphs in sizes.items():
            if size not in ("big", "medium", "small") or not isinstance(glyphs, dict):
                continue
            g = {}
            for ch, v in glyphs.items():
                if ch in _ALLOWED and isinstance(v, list) and len(v) == GS * GS:
                    a = np.clip(np.array(v, np.float32), 0, 1)
                    if a.sum() >= 3:                               # 空(フォントに無い文字)は除く
                        g[ch] = [round(float(x), 3) for x in a]
            out.setdefault(font, {})[size] = g
    if not out:
        return {"ok": False}
    BROWSER_GLYPHS.write_text(json.dumps({"gs": GS, "ua": str(d.get("ua", ""))[:300], "fonts": out},
                                         ensure_ascii=False), encoding="utf-8")
    return {"ok": True, "fonts": {f: {z: len(g) for z, g in v.items()} for f, v in out.items()}}


def use_glyphs(font="defont", size="medium"):
    """照合に使う字形を切り替える。ブラウザで測った字形(実フォント)があればそれ、無ければ既定の形。
    戻り値: 使った字形の出どころ"""
    global _BLOCKS, _STROKES, MASK_OF
    font = font if font in ("gothic", "mincho") else "defont"
    _BLOCKS, _STROKES = _DEFAULT
    src = "default"
    try:
        g = json.loads(BROWSER_GLYPHS.read_text(encoding="utf-8"))["fonts"][font][size]
        if "█" in g:
            blocks, strokes, seen = [], [], []
            for ch in BLOCK_CHARS:
                if ch in g:
                    blocks.append((ch, np.array(g[ch], np.float32).reshape(GS, GS)))
            for ch, v in g.items():
                if ch in BLOCK_CHARS:
                    continue
                m = np.array(v, np.float32).reshape(GS, GS)
                if any(np.abs(m - o).sum() < 6 for o in seen):     # ほぼ同じ形は1つだけ
                    continue
                seen.append(m); strokes.append((ch, m))
            _BLOCKS, _STROKES = blocks, strokes
            src = f"browser:{font}/{size}"
    except Exception:  # noqa  ファイルが無い・壊れている → 既定の形
        pass
    MASK_OF = {ch: m for ch, m in _BLOCKS + _STROKES}
    return src


# 点のように小さい文字。色差はわずかに減るが、画面では「ゴミ」に見えて絵が読みにくくなるので塗りには使わない
SPECK = set("、〃′″´｀¨˜‐'`,.･･")


def _items(strokes):
    return [(c, m) for c, m in _BLOCKS + (_STROKES if strokes else []) if c not in SPECK]


def bank(strokes=True):
    items = _items(strokes)
    chars = [c for c, _ in items]
    M = np.stack([m.ravel() for _, m in items])          # (G, 256)
    return chars, M


def bank_rings(strokes=True):
    """文字ごとの(芯, 塗りの縁, 外側の縁)。セルの左右は隣とつながる前提(█が並んでも縁は出ない)。"""
    items = _items(strokes)
    core_, ring_, out_ = [], [], []
    for _, m in items:
        pad = np.pad(m, ((0, 0), (1, 1)), mode="edge")      # 左右は隣の文字が同じ形で続くとみなす
        r = (pad - _erode(pad))[:, 1:-1]
        o = np.maximum(0, (_dilate(np.pad(m, ((0, 0), (1, 1))))[:, 1:-1]) - m)
        core_.append((m - r).ravel()); ring_.append(r.ravel()); out_.append(o.ravel())
    return np.stack(core_), np.stack(ring_), np.stack(out_)


# ---------------------------------------------------------------- 色空間
_M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_WP = np.array([0.95047, 1.0, 1.08883])


_LIN_STEP = 8                                            # 0..255 を 1/8 刻みで表引き(色差への影響は 0.05 未満)
_LIN = (lambda c: np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92))(
    np.arange(255 * _LIN_STEP + 1) / (255.0 * _LIN_STEP)).astype(np.float32)
_MW = (_M / _WP[:, None]).T.astype(np.float32)


def rgb2lab(a):
    a = np.asarray(a)
    c = _LIN[np.clip(np.rint(a * _LIN_STEP), 0, 255 * _LIN_STEP).astype(np.int32)]   # sRGB → 線形(表引き)
    xyz = c @ _MW
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    out = np.empty(f.shape, np.float64)
    out[..., 0] = 116 * f[..., 1] - 16
    out[..., 1] = 500 * (f[..., 0] - f[..., 1])
    out[..., 2] = 200 * (f[..., 1] - f[..., 2])
    return out


# ---------------------------------------------------------------- 画像の準備
def auto_bg_mask(rgb, bg_level=240, thr=16.0, step=10.0, maxside=900):
    """「空など白以外も外す」の背景マスク(元画像の解像度で計算。縮めると輪郭線が薄れて、空から肌や服へ漏れるため)。
    上・左・右の縁から、縁の色(2辺以上に出る色)か白に近く、となりのドットと色がなだらかにつながる所だけ広げる。
    輪郭線や色の境目(色差 step 以上)はまたがない。下の縁からは広げない(体や服が下で切れていることが多い)。"""
    k = min(1.0, maxside / max(rgb.size))
    im = rgb.resize((max(1, round(rgb.width * k)), max(1, round(rgb.height * k))), Image.LANCZOS) if k < 1 else rgb
    a = np.asarray(im).astype(np.float64)
    lab = rgb2lab(a)
    d = _like_border(a, im, thr=thr, dist=True)
    near = (a.min(axis=2) >= bg_level) | (d < thr)
    dv = np.sqrt(((lab[1:] - lab[:-1]) ** 2).sum(axis=2)) < step
    dh = np.sqrt(((lab[:, 1:] - lab[:, :-1]) ** 2).sum(axis=2)) < step
    bg = np.zeros_like(near)
    bg[0, :], bg[:, 0], bg[:, -1] = near[0, :], near[:, 0], near[:, -1]
    while True:
        g = bg.copy()
        g[1:] |= bg[:-1] & dv; g[:-1] |= bg[1:] & dv
        g[:, 1:] |= bg[:, :-1] & dh; g[:, :-1] |= bg[:, 1:] & dh
        g &= near
        if (g == bg).all():
            break
        bg = g
    bg = _drop_soft_blobs(bg, lab)
    # 輪郭のまわりの、空の色と線の色が混ざったにじみ(1〜2ドット)も背景にする。濃い輪郭線そのものは残る
    soft = (d < thr * 2) | (a.min(axis=2) >= bg_level - 25)
    for _ in range(2):
        g = bg.copy()
        g[1:] |= bg[:-1]; g[:-1] |= bg[1:]; g[:, 1:] |= bg[:, :-1]; g[:, :-1] |= bg[:, 1:]
        bg = bg | (g & soft)
    return bg


SOFT_EDGE = 8.0          # 塊のふちの色の変わり方(Lab・2ドット)がこれより小さいと、ぼんやりした背景(星雲・光・ぼけ)と見なす


def _components(fg):
    """4方向につながった塊に番号を付ける。戻り値: (番号の配列, 塊の数)"""
    from collections import deque
    H, W = fg.shape
    lab = np.full((H, W), -1, np.int32)
    n = 0
    for y, x in zip(*np.nonzero(fg)):
        if lab[y, x] >= 0:
            continue
        q = deque([(y, x)])
        lab[y, x] = n
        while q:
            cy, cx = q.popleft()
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < H and 0 <= nx < W and fg[ny, nx] and lab[ny, nx] < 0:
                    lab[ny, nx] = n
                    q.append((ny, nx))
        n += 1
    return lab, n


def _drop_soft_blobs(bg, lab):
    """背景を外したあとに残った塊のうち、ふちがぼんやりしている物(星雲や光、ぼけた背景)を背景にする。
    主役(人物・動物・文字)はふちがくっきりしている(例: 猫 61・文字 50〜100、星雲 1)。"""
    fg = ~bg
    if not fg.any():
        return bg
    g = np.zeros(bg.shape)
    H, W = bg.shape
    for dy, dx in ((2, 0), (0, 2)):
        d = np.sqrt(((lab[dy:, dx:] - lab[:H - dy, :W - dx]) ** 2).sum(axis=2))
        g[:H - dy, :W - dx] = np.maximum(g[:H - dy, :W - dx], d)
        g[dy:, dx:] = np.maximum(g[dy:, dx:], d)
    comp, n = _components(fg)
    edge = np.zeros_like(fg)
    edge[1:] |= bg[:-1]; edge[:-1] |= bg[1:]; edge[:, 1:] |= bg[:, :-1]; edge[:, :-1] |= bg[:, 1:]
    edge &= fg
    ce, ge = comp[edge], g[edge]
    out = bg.copy()
    for i in range(n):
        v = ge[ce == i]
        if len(v) and np.median(v) < SOFT_EDGE:
            out |= comp == i
    if out.all():                                        # 全部消えるなら外さない
        return bg
    return out


DARK_AS_VIDEO = 40      # 「背景あり」で、これより暗い所は描かない(動画の黒い背景がそのまま見える。黒のコメントは縁取りが白く格子に見えるため)


def frame_padding(size, box, frame_size):
    """縦横比を合わせるために足した余白(画像の外)だけ True のマスク。「背景あり」用。"""
    out = np.ones((frame_size[1], frame_size[0]), bool)
    x0, y0 = box
    out[y0:y0 + size[1], x0:x0 + size[0]] = False
    return out


def fit_mask(mask, size, box, frame_size):
    """元画像の解像度の背景マスクを、縮めた画像の置き場所(box)に合わせて frame の大きさにする。余白は背景。"""
    m = Image.fromarray((mask * 255).astype(np.uint8)).resize(size, Image.BOX)
    out = np.ones((frame_size[1], frame_size[0]), bool)
    x0, y0 = box
    out[y0:y0 + size[1], x0:x0 + size[0]] = np.asarray(m) >= 128
    return out


def _auto_background(near, box):
    """「空など白以外も外す」用。画像の上・左・右の縁から広げる(下の縁からは広げない)。
    人物の体や服は画像の下の縁で切れていることが多く、下から広げると白い服が雲とつながって消えるため。
    画像の外の余白(縦横比の違いで足した白)は背景。"""
    x0, y0, w, h = box
    sub = near[y0:y0 + h, x0:x0 + w]
    bg = np.zeros_like(sub)
    bg[0, :], bg[:, 0], bg[:, -1] = sub[0, :], sub[:, 0], sub[:, -1]
    while True:
        g = bg.copy()
        g[1:] |= bg[:-1]; g[:-1] |= bg[1:]; g[:, 1:] |= bg[:, :-1]; g[:, :-1] |= bg[:, 1:]
        g &= sub
        if (g == bg).all():
            break
        bg = g
    out = np.ones_like(near)
    out[y0:y0 + h, x0:x0 + w] = bg
    return out


def _flood_background(near):
    """画像の縁とつながっている『ほぼ白』だけを背景にする(内側の白は絵の一部として残す)。"""
    bg = np.zeros_like(near)
    bg[0, :], bg[-1, :], bg[:, 0], bg[:, -1] = near[0, :], near[-1, :], near[:, 0], near[:, -1]
    while True:                                          # 縁から4近傍に広げる(変化がなくなるまで)
        g = bg.copy()
        g[1:] |= bg[:-1]; g[:-1] |= bg[1:]; g[:, 1:] |= bg[:, :-1]; g[:, :-1] |= bg[:, 1:]
        g &= near
        if (g == bg).all():
            return bg
        bg = g


def _like_border(a, small, k=8, thr=16.0, dist=False):
    """画像の縁(上・左・右)の色を k 色にまとめ、どれかに近い(ΔE < thr)ドットを返す。
    下の縁は人物の体が切れていることが多いので使わない。"""
    s = np.asarray(small).astype(np.float64)
    sides = [s[0], s[:, 0], s[:, -1]]
    edge = np.concatenate(sides)
    lab_e = rgb2lab(edge[None])[0]
    cen = _kmeans_lab(lab_e, np.ones(len(lab_e)), k)
    # 2つ以上の辺に出てくる色だけを背景の色とする(上の辺に掛かった髪などを空と間違えない)
    keep = []
    for c in cen:
        n = sum(np.mean(np.sqrt(((rgb2lab(sd[None])[0] - c) ** 2).sum(axis=1)) < thr) >= 0.05 for sd in sides)
        if n >= 2:
            keep.append(c)
    cen = keep
    lab = rgb2lab(a)
    d = np.full(a.shape[:2], 1e9)
    for c in cen:
        d = np.minimum(d, np.sqrt(((lab - c) ** 2).sum(axis=2)))
    return d if dist else d < thr


def prepare_target(img, rows, cols, cw, lh, bg_level=240, bg_mode="edge", view_bg=VIEW_BG, dark_level=100):
    """画面の縦横比どおりに画像を収め、(rows*GS, cols*GS) のドット画像と背景マスクを返す。"""
    rgb = core.to_rgb(img)
    fx, fy = cols * GS, rows * GS
    px_w, px_h = cols * cw, rows * lh                    # 画面上のpx(縦横比の基準)
    k = min(px_w / rgb.width, px_h / rgb.height)
    nw, nh = max(1, round(rgb.width * k / px_w * fx)), max(1, round(rgb.height * k / px_h * fy))
    nw, nh = min(nw, fx), min(nh, fy)
    small = rgb.resize((nw, nh), Image.LANCZOS)
    frame = Image.new("RGB", (fx, fy), (255, 255, 255))
    frame.paste(small, ((fx - nw) // 2, (fy - nh) // 2))
    a = np.asarray(frame).astype(np.float64)
    near = a.min(axis=2) >= bg_level
    if bg_mode == "auto":                                # 空など白以外の背景も外す: 画像の縁の色に近く、縁とつながっている所
        bg = fit_mask(auto_bg_mask(rgb, bg_level), (nw, nh), ((fx - nw) // 2, (fy - nh) // 2), (fx, fy))
    elif bg_mode == "none":                              # 背景あり: 画像全体を描く(余白だけ外す)
        bg = frame_padding((nw, nh), ((fx - nw) // 2, (fy - nh) // 2), (fx, fy)) | (a.max(axis=2) < DARK_AS_VIDEO)
    else:
        bg = near if bg_mode == "all" else _flood_background(near)
    target = a.copy()
    target[bg] = view_bg
    # 細い黒線は縮小で薄れるので、3倍の解像度で「ブロック内の最暗」を取って線の位置を残す
    big = Image.new("RGB", (fx * 3, fy * 3), (255, 255, 255))
    big.paste(rgb.resize((nw * 3, nh * 3), Image.LANCZOS), (((fx - nw) // 2) * 3, ((fy - nh) // 2) * 3))
    lum = np.asarray(big).astype(float).max(axis=2)          # 最も明るいチャンネルで見る(濃い青などを線と間違えない)
    dark = ((lum < dark_level).reshape(fy, 3, fx, 3).mean(axis=(1, 3)) >= 0.34) & ~bg   # 3x3のうち3割以上が暗い所
    return target, bg, dark


# ---------------------------------------------------------------- 合成
def _cells(a):
    """(rows*GS, cols*GS[, ...]) -> (rows*cols, GS*GS)"""
    rows, cols = a.shape[0] // GS, a.shape[1] // GS
    return a.reshape(rows, GS, cols, GS).transpose(0, 2, 1, 3).reshape(rows * cols, GS * GS)


def _uncells(c, rows, cols):
    return c.reshape(rows, cols, GS, GS).transpose(0, 2, 1, 3).reshape(rows * GS, cols * GS)


def grid_mask(grid, rows, cols):
    out = np.zeros((rows * cols, GS * GS), np.float32)
    for i in range(rows):
        for j in range(cols):
            m = MASK_OF.get(grid[i][j])
            if m is not None:
                out[i * cols + j] = m.ravel()
    return _uncells(out, rows, cols)


def composite(layers, rows, cols, alpha, premium=False, view_bg=VIEW_BG, outline=1.0):
    """layers: [(色名 or #RRGGBB, grid), ...] を下から順に重ねた見た目(rows*GS, cols*GS, 3)。
    outline: 縁取りの強さ(0 = 縁取りなしの旧来の見積もり)"""
    cv = np.empty((rows * GS, cols * GS, 3), np.float64)
    cv[:] = view_bg
    for name, grid in layers:
        m = (np.asarray(grid, np.float64) if isinstance(grid, np.ndarray)      # 自由配置の線(マスクそのもの)
             else grid_mask(grid, rows, cols).astype(np.float64))
        ring, outer = rings(m, rows)
        ok, ik = edge_k()
        cv = _apply(cv, m, ring, outer, rgb_of(name), alpha, ok * outline, ik * outline)
    return cv


def measure(canvas, target):
    d = np.sqrt(((rgb2lab(canvas) - rgb2lab(target)) ** 2).sum(axis=2))
    return {"deltaE": round(float(d.mean()), 2), "match": round(float((d < 20).mean() * 100), 1)}


# ---------------------------------------------------------------- 本体
def _column_budget(rows, cols, fixed, limit):
    """1コメント(limit文字)に収めるため、各列に置ける文字数(行数)の上限。"""
    kmax = np.zeros(cols, int)
    for j in range(cols):
        s = 2 * j + 1                                    # 幅1の短冊 a+b
        lead = max(0, s - cols)
        extra = cols - 2 * j if s < cols else 0            # 左側の短冊: 最終行に cols - 2a 個の空白
        kmax[j] = max(0, (limit - (fixed - 1) - extra) // (lead + 1))
    return kmax


def _subset_colors(stack_rgb, alpha, view_bg):
    """色を下から重ねたとき、使う層の組(2^K通り)ごとの見える色。index の bit i = i番目の層を使う。"""
    cols = np.array([view_bg], float)
    for c in stack_rgb:
        cols = np.concatenate([cols, alpha * np.array(c, float) + (1 - alpha) * cols])
    return cols


def _search_stack(hist_rgb, hist_w, k, names, tbl, alpha, view_bg, top=(), beam=14, cover=0.0, min_gain=0.15):
    """重ねた見える色が元画像の色(ヒストグラム)に最も近くなる色の並びをビームサーチで探す。"""
    hl = rgb2lab(hist_rgb)
    topc = [tbl[n] for n in top]

    def err(names_):
        cols = _subset_colors([tbl[n] for n in names_] + topc, alpha, view_bg)
        d = np.sqrt(((hl[:, None, :] - rgb2lab(cols)[None]) ** 2).sum(axis=2))
        d[:, 0] += cover                                 # 組0 = 何も描かない(絵の部分が透ける)
        d = d.min(axis=1)
        return float((d * hist_w).sum())
    beams = [((), err(()))]
    for _ in range(k):
        cand = [(b + (n,), err(b + (n,))) for b, _ in beams for n in names]
        cand.sort(key=lambda t: t[1])
        if beams[0][0] and beams[0][1] - cand[0][1] < min_gain:   # 色を足してもほぼ良くならない(平らな絵)→ 層を増やさない
            break
        seen, beams = set(), []
        for c in cand:
            if c[0] not in seen:
                seen.add(c[0]); beams.append(c)
            if len(beams) >= beam:
                break
    return list(beams[0][0]) + list(top)


def _inpaint(img, hole, bg):
    """hole の画素を、周りの(hole でも背景でもない)画素の平均色で埋める。穴が大きければ範囲を広げて繰り返す。"""
    out = img.copy()
    ok = ~hole & ~bg
    todo = hole & ~bg
    for r in (2, 4, 8, 16):
        if not todo.any():
            break
        w = _boxsum(ok.astype(float), r)
        num = np.stack([_boxsum(img[..., c] * ok, r) for c in range(3)], axis=-1)
        fill = todo & (w > 0)
        out[fill] = num[fill] / w[fill][:, None]
        todo &= ~fill
    return out


def _boxsum(a, r):
    c = np.cumsum(np.cumsum(np.pad(a, ((1, 0), (1, 0))), axis=0), axis=1)
    H, W = a.shape
    y0 = np.clip(np.arange(H) - r, 0, H); y1 = np.clip(np.arange(H) + r + 1, 0, H)
    x0 = np.clip(np.arange(W) - r, 0, W); x1 = np.clip(np.arange(W) + r + 1, 0, W)
    return c[y1][:, x1] - c[y0][:, x1] - c[y1][:, x0] + c[y0][:, x0]


def saliency_weight(tlab, bg, gain=3.0):
    """目・口・ハイライトのように「周りと色が大きく違う小さな所」ほど重い重み(1..1+gain)。
    面積だけで色や文字を決めると、こうした小さいけれど大事な所が髪や肌の色に飲まれて消える。"""
    r = GS                                               # 1マスくらいの範囲の平均色と比べる
    fg = (~bg).astype(float)
    n = np.maximum(_boxsum(fg, r), 1)
    mean = np.stack([_boxsum(tlab[..., c] * fg, r) / n for c in range(3)], axis=-1)
    sal = np.sqrt(((tlab - mean) ** 2).sum(axis=2))
    w = 1 + gain * np.clip((sal - 8) / 30, 0, 1)
    w[bg] = 1
    return w


def _kmeans_lab(lab, w, k, iters=12, seed=0):
    """重み付き k-means (Lab)。戻り値: 中心(k,3)"""
    rng = np.random.default_rng(seed)
    k = max(1, min(k, len(lab)))
    c = [lab[np.argmax(w)]]
    for _ in range(1, k):                                   # k-means++ の初期値
        d = np.min(((lab[:, None] - np.array(c)[None]) ** 2).sum(axis=2), axis=1) * w
        c.append(lab[rng.choice(len(lab), p=d / d.sum())] if d.sum() > 0 else lab[rng.integers(len(lab))])
    c = np.array(c, float)
    for _ in range(iters):
        a = ((lab[:, None] - c[None]) ** 2).sum(axis=2).argmin(axis=1)
        for j in range(k):
            sel = a == j
            if sel.any():
                c[j] = (lab[sel] * w[sel, None]).sum(axis=0) / w[sel].sum()
    return c


def lab2rgb(lab):
    lab = np.asarray(lab, float)
    fy = (lab[..., 0] + 16) / 116
    fx, fz = fy + lab[..., 1] / 500, fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f > 0.206893, f ** 3, (f - 16 / 116) / 7.787) * _WP
    c = xyz @ np.linalg.inv(_M).T
    c = np.where(c > 0.0031308, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055, 12.92 * c)
    return np.clip(c * 255, 0, 255)


def _code_candidates(hist_rgb, hist_w, n, alpha, view_bg):
    """画像の色から、コメントの色(カラーコード)の候補を作る。
    不透明度 alpha で背景に重ねたとき元の色になるよう逆算する(alpha=1 ならそのまま)。"""
    lab = _kmeans_lab(rgb2lab(hist_rgb), hist_w.astype(float), n)
    a = ((rgb2lab(hist_rgb)[:, None] - lab[None]) ** 2).sum(axis=2).argmin(axis=1)
    wt = np.array([hist_w[a == j].sum() for j in range(len(lab))], float)
    keep = []                                             # ほぼ同じ色(色差6未満)は1色にまとめる。平らな面が何層にも分かれて継ぎ目が出ないように
    for j in np.argsort(-wt):
        if all(((lab[j] - lab[k]) ** 2).sum() >= 36 for k in keep):
            keep.append(j)
    # 濃い色と白の間の色で面積の小さいものは、縁のにじみ(アンチエイリアス)なので候補にしない
    rgbk = lab2rgb(lab[keep]); wk = wt[keep]; tot = max(wk.sum(), 1e-9); ok_ = []
    for j, c in enumerate(rgbk):
        mix = False
        for q, (p, wp) in enumerate(zip(rgbk, wk)):
            v = 255.0 - p
            if q == j or v.max() <= 120 or wp <= wk[j]:
                continue
            t = float(np.clip((c - p) @ v / (v @ v), 0, 1))
            mix |= 0.1 < t < 0.9 and np.abs(p + t * v - c).max() < 8 and wk[j] < 0.04 * tot
        ok_.append(not mix)
    cen = rgbk[np.array(ok_, bool)]
    need = (cen - (1 - alpha) * np.asarray(view_bg, float)) / max(alpha, 1e-6)
    return list(dict.fromkeys(to_code(c) for c in need))


def _stack_canvas(L, start=0, base=None, shape=None, view_bg=VIEW_BG, alpha=1.0, ok=0.0, ik=0.0):
    """L: [(fill, ring, outer, rgb), ...] を start 番目から重ねる"""
    if base is None:
        cv = np.empty(shape + (3,)); cv[:] = view_bg
    else:
        cv = base.copy()
    for fill, ring, outer, rgb in L[start:]:
        cv = _apply(cv, fill, ring, outer, rgb, alpha, ok, ik)
    return cv


def _reorder_opaque(stack, rgbs, pick, n_free):
    """不透明なら『一番上に使った層』の色だけが見える。見える面積の大きい色ほど下の層にする
    (大きな面を先に塗り、上の層で細部を描く)。pick のビットも並べ替える。"""
    K = len(stack)
    vis = np.where(pick > 0, np.floor(np.log2(np.maximum(pick, 1))).astype(int), -1)
    area = [int((vis == i).sum()) for i in range(n_free)]
    order = sorted(range(n_free), key=lambda i: -area[i]) + list(range(n_free, K))
    pos = np.zeros(K, int); pos[order] = np.arange(K)
    newpick = np.where(vis >= 0, np.left_shift(1, pos[np.maximum(vis, 0)]), 0).astype(np.int64)
    return [stack[i] for i in order], [rgbs[i] for i in order], newpick


def fit_layers(img, rows, cols, cw, lh, nlayers=6, alpha=0.8, premium=False, bg_level=240, bg_mode="edge",
               strokes=True, outline=True, palette=None, fixed=None, limit=None, view_bg=VIEW_BG,
               custom_colors=False, edge=1.0, sweeps=2, line_layers=1, grid_lines=True, budget_mult=1,
               saliency=True, cover=None):
    """custom_colors: カラーコード(#RRGGBB)で色を画像から作る / edge: 縁取りの強さ(0で無視)
    line_layers: 輪郭(暗い線)の層の数。2以上にすると1マスに ／ と ＼ のような線文字を重ねて描ける
    cover: 絵の部分を何も描かずに(透けて動画が見える状態で)残したときの罰(色差の単位)。
           使える色が少ないと、暗い髪などは「描かない(背景の灰色)」がいちばん近く見えて穴になるため。
           既定: 決まった色(10色/20色)だけのとき 40、カラーコードのとき 0(色を絵から作るので穴になりにくい)"""
    if cover is None:
        cover = 0.0 if custom_colors else 40.0
    nlayers = min(nlayers, 10)                           # 2^層 通りの組を調べるので上限を設ける
    target, bg, dark_map = prepare_target(img, rows, cols, cw, lh, bg_level, bg_mode, view_bg)
    target_orig = target
    if not grid_lines:                                   # 細い線は自由配置の層が描く → 塗りは線の下を周りの色で埋めた絵に合わせる
        d = dark_map.astype(float)
        thick = _boxsum(d, 1) / 9 > 0.85                 # 太い暗い所(目・黒髪)は塗りで描くので残す
        thick = _boxsum(thick.astype(float), 2) > 0
        dark_map_thin = dark_map & ~thick
        target = _inpaint(target, _dilate(dark_map_thin.astype(float)) > 0, bg)
    else:
        dark_map_thin = dark_map
    tlab = rgb2lab(target)
    W = saliency_weight(tlab, bg) if saliency else np.ones(bg.shape)
    ok, ik = (k * edge for k in edge_k())
    # 塗りの色は「線以外」の画素から作る(暗い線は輪郭層が受け持つ。混ぜると顔が暗い塊で塗られる)
    fill_px = ~bg & ~dark_map_thin if (outline and (~bg & ~dark_map_thin).sum() > 0.2 * (~bg).sum()) else ~bg
    fg = target[fill_px]
    if len(fg):
        q = (fg // 12).astype(int)
        keys, inv, cnt0 = np.unique(q, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        sums = np.zeros((len(keys), 3)); np.add.at(sums, inv, fg)
        hist_rgb = sums / cnt0[:, None]
        cnt = np.zeros(len(keys)); np.add.at(cnt, inv, W[fill_px])   # 目立つ所の色ほど多く数える
    else:
        hist_rgb, cnt = np.zeros((1, 3)), np.ones(1)
    order_h = np.argsort(-cnt)
    hist_rgb, cnt = hist_rgb[order_h], cnt[order_h]
    if custom_colors:
        names = _code_candidates(hist_rgb[:256], cnt[:256], max(12, 2 * nlayers), alpha, view_bg)
        tbl = {n: rgb_of(n) for n in names}
        dark = []
        if outline and dark_map.any():                   # 輪郭の色 = 元絵の暗い線の平均色(真っ黒でなく、えんじ等)
            dk = to_code((target_orig[dark_map].mean(axis=0) - (1 - alpha) * np.asarray(view_bg)) / max(alpha, 1e-6))
            tbl[dk] = rgb_of(dk)
            dark = [dk]
        names = list(tbl)
    else:
        tbl = color_table(premium)
        names = [n for n in tbl if (not palette or n.rstrip("2") in palette or n in palette)]
        dark = [n for n in names if n.rstrip("2") == "black"]
    top = (dark[0],) if (outline and grid_lines and dark and nlayers >= 2) else ()   # grid_lines=False: 線は自由配置(ca_lines)で描く
    # カラーコードを使わないときは、黒も塗りに使えるようにする(暗い髪・しっぽなどを塗る色がほかにないため)
    free = [n for n in names if n not in top or not custom_colors]
    if bg_mode == "none":                                # 背景あり: 暗い背景を black で塗ると白い縁取りが格子に見える。暗い所は動画の背景に任せる
        free = [n for n in free if n != "black"] or free
    # 1) 色の並び(下から)を決める。色重ねで出せる色が元画像に最も近くなるように
    stack = _search_stack(hist_rgb[:64], cnt[:64] / max(1, cnt[:64].sum()), nlayers - len(top), free, tbl, alpha,
                          view_bg, top, cover=cover)
    K = len(stack)
    rgbs = [tbl[n] for n in stack]
    # 2) 各ドットが使う層の組を決める(背景ドットは何も使わない)
    sub = _subset_colors(rgbs, alpha, view_bg)
    sl = rgb2lab(sub)
    flat = tlab.reshape(-1, 3)                           # メモリを食わないよう分割して最も近い組を選ぶ
    s2 = (sl ** 2).sum(axis=1)
    pick = np.empty(len(flat), np.int64)
    fgf = (~bg).reshape(-1)
    for a0 in range(0, len(flat), 4000):
        t = flat[a0:a0 + 4000]
        d = (t ** 2).sum(axis=1)[:, None] - 2 * t @ sl.T + s2[None]
        d[:, 0] += cover ** 2 * fgf[a0:a0 + 4000]        # 組0 = 何も描かない。絵の部分では選びにくくする
        pick[a0:a0 + 4000] = d.argmin(axis=1)
    pick = pick.reshape(tlab.shape[:2])
    pick[bg] = 0
    if alpha >= 0.99 and K - len(top) > 1:
        stack, rgbs, pick = _reorder_opaque(stack, rgbs, pick, K - len(top))
    ideal = [((pick >> i) & 1).astype(np.float64) for i in range(K)]
    if top:                                              # 黒の最上層は、元絵の暗い線の位置そのものから始める
        ideal[K - 1] = dark_map.astype(np.float64)
        for _ in range(max(1, int(line_layers)) - 1):    # 輪郭の追加層(前の輪郭層が描けなかった線を受け持つ)
            stack.append(top[0]); rgbs.append(rgbs[K - 1]); ideal.append(np.zeros(bg.shape))
        K = len(stack)
    first_line = K - max(1, int(line_layers)) if top else K
    D = dark_map.copy()
    D[1:] |= dark_map[:-1]; D[:-1] |= dark_map[1:]; D[:, 1:] |= dark_map[:, :-1]; D[:, :-1] |= dark_map[:, 1:]
    chars, _ = bank(strokes)
    Mc, Mr, Mo = (x.astype(np.float32) for x in bank_rings(strokes))
    kmax = _column_budget(rows, cols, fixed, limit) * budget_mult if (fixed and limit) else None   # budget_mult: 1列を何コメントまで使ってよいか
    zero = np.zeros(bg.shape, np.float32)

    solid = chars.index("█") if "█" in chars else None
    rect = np.array([c in RECT_CHARS for c in chars])   # 四角い字(█ ▌ ▃ ― など)

    def straight(m):
        """マスの中の形が縦か横にまっすぐな縁だけでできているか(四角い絵の縁)"""
        c = _cells(m).reshape(-1, GS, GS)
        dv = np.abs(c - c.mean(axis=1, keepdims=True)).mean(axis=(1, 2))
        dh = np.abs(c - c.mean(axis=2, keepdims=True)).mean(axis=(1, 2))
        return (np.minimum(dv, dh) < STRAIGHT_TOL).reshape(rows, cols)
    thin = (Mc + Mr).mean(axis=1) <= 0.3                 # 輪郭層に使う細い文字(線文字・▁▂▏▎ など)。█ や ◢ で暗い塊を作らない

    def select(g_fill, g_ring, g_out, only_thin=False, square=None):
        sc = (_cells(g_fill).astype(np.float32) @ Mc.T + _cells(g_ring).astype(np.float32) @ Mr.T
              + _cells(g_out).astype(np.float32) @ Mo.T)
        if only_thin:
            sc = np.where(thin[None], sc, -np.inf)
        if square is not None:                           # 縦横まっすぐな縁のマスは ◢ などの斜めの字を使わない(四角は四角く)
            sc = np.where(square.reshape(-1, 1) & ~rect[None], -np.inf, sc)
        idx = sc.argmax(axis=1)
        best = np.where(sc[np.arange(len(idx)), idx] > 0, sc[np.arange(len(idx)), idx], 0.0).reshape(rows, cols)
        idx = idx.reshape(rows, cols)
        if kmax is not None:
            for j in range(cols):
                col = best[:, j]
                if (col > 0).sum() > kmax[j]:
                    keep = list(np.argsort(-col)[:kmax[j]]) if kmax[j] > 0 else []
                    z = np.zeros(rows, bool); z[keep] = True
                    best[:, j] = np.where(z, col, 0.0)
        return idx, best

    def to_grid(idx, best):
        return [[chars[idx[i, j]] if best[i, j] > 0 else FW_SP for j in range(cols)] for i in range(rows)]

    def maps(grid):
        m = grid_mask(grid, rows, cols).astype(np.float32)
        r_, o_ = rings(m, rows)
        return (m, r_.astype(np.float32), o_.astype(np.float32))

    vb = np.asarray(view_bg, np.float32)
    fgm = ~bg

    def err(cv):
        e = ((rgb2lab(cv) - tlab) ** 2).sum(axis=2)
        if cover:                                        # 絵の部分が透けている(動画の背景色のまま)なら罰を足す
            e = e + cover ** 2 * (fgm & (np.abs(cv - vb).sum(axis=2) < 3))
        return e * W

    # 3) 層ごとに文字へ当てはめる。2周目以降は他の層の「実際の文字」(縁取り込み)を前提に直す(座標降下)
    grids = [None] * K
    L = [(m, zero, zero, c) for m, c in zip(ideal, rgbs)]
    sw = dict(view_bg=view_bg, alpha=alpha, ok=ok, ik=ik)
    for sweep in range(max(1, sweeps)):
        for i in range(K):
            base = _stack_canvas(L[:i], shape=bg.shape, **sw)
            ci = np.array(rgbs[i], float)
            on = base * (1 - alpha) + ci * alpha
            e_off = err(_stack_canvas(L, start=i + 1, base=base, **sw))
            g_fill = e_off - err(_stack_canvas(L, start=i + 1, base=on, **sw))
            if edge:
                g_ring = e_off - err(_stack_canvas(L, start=i + 1, base=on * (1 - ik), **sw))
                g_out = e_off - err(_stack_canvas(L, start=i + 1, base=base * (1 - ok), **sw))
            else:
                g_ring, g_out = g_fill, zero
            if i >= first_line:                          # 輪郭層: 線の1ドット隣までは許して、元の線の位置に文字を合わせる
                cov = np.zeros(bg.shape, bool)           # ほかの輪郭層がもう描いた線は数えない(重複させない)
                for t in range(first_line, K):
                    if t != i and grids[t] is not None:
                        cov |= L[t][0] > 0.3
                g = np.where(dark_map & ~cov, 2.0, np.where(dark_map | D, -0.2, -0.8))
                g_fill, g_ring, g_out = g, g, zero
            idx, best = select(g_fill, g_ring, g_out, only_thin=i >= first_line,
                               square=straight(ideal[i]) if i < first_line else None)
            if i < first_line and solid is not None:      # 中まで塗りつぶす所は █ にそろえる(□ のような字で縁を作らない)
                cov = _cells(ideal[i]).mean(axis=1).reshape(rows, cols)
                idx = np.where((cov >= 0.9) & (best > 0), solid, idx)
            grids[i] = to_grid(idx, best)
            L[i] = maps(grids[i]) + (rgbs[i],)
    layers = [(n, g) for n, g in zip(stack, grids) if any(c != FW_SP for r in g for c in r)]
    canvas = composite(layers, rows, cols, alpha, premium, view_bg, edge)
    return {"layers": layers, "target": target_orig, "bg": bg, "canvas": canvas, "dark": dark_map,
            "line_color": dark[0] if dark else None, "weight": W}


def render_png(canvas, rows, cols, cw, lh, scale=2):
    import base64
    import io
    pic = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    pic = pic.resize((round(cols * cw * scale), round(rows * lh * scale)), Image.BILINEAR)
    buf = io.BytesIO(); pic.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
