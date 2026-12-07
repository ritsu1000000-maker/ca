"""コメントアート・エディター(static/editor.html)のサーバー側。

マス目(高精細CAと同じ: 1行 W 文字・R 行)に色を塗った絵を、色ごとのコメント(投稿者コメント)にする。
並べ方は ca_hires と同じ(█ と全角空白・1行目の印・最終行で幅をそろえる)なので、位置の合い方も同じ。
"""
import io
import re

import numpy as np

import ca_core as core
import ca_hires

MAX_W = 132          # これより多いと niconicomments で上下の位置がずれた(ca_multi.HIRES_MAX_W と同じ)
MIN_W = 16


def info(size="medium", W=132, full=True):
    """マス目の大きさ。rows: 画面に入る行数、cell_w/cell_h: 1マスの横・縦(画面 384 の高さに対する大きさ)"""
    W = max(MIN_W, min(MAX_W, int(W)))
    g = ca_hires.geometry(size, W, full)
    return {"cols": W, "rows": g["rows"], "cell_w": g["cell_w"], "cell_h": g["cell_h"], "size": size, "full": bool(full)}


def _valid_color(c, premium):
    if re.fullmatch(r"#[0-9a-fA-F]{6}", c or ""):
        return premium
    return c in core.palette(premium)


def export(cells, colors, size="medium", W=132, full=True, limit=1023, premium=False):
    """cells: 行ごとの色番号(-1 = 何も描かない)。colors: 色番号 → 色名 / #カラーコード。
    戻り値: 色ごとの層(面積の大きい色から = 下の層) と コメントの一覧。"""
    g = ca_hires.geometry(size, int(W), full)
    R, Wc = g["rows"], g["cols"]
    a = np.full((R, Wc), -1, np.int32)
    src = np.asarray(cells, dtype=np.int32)
    if src.ndim == 2 and src.size:
        h, w = min(R, src.shape[0]), min(Wc, src.shape[1])
        a[:h, :w] = src[:h, :w]
    area = [(a == i).sum() for i in range(len(colors))]
    bad = [c for i, c in enumerate(colors) if area[i] and (c == "black" or not _valid_color(c, premium))]
    if bad:
        raise ValueError(f"使えない色があります: {', '.join(bad)}(カラーコードとプレミアム色はプレミアム会員だけ。black は使えません)")
    layers, comments = [], []
    for i in sorted(range(len(colors)), key=lambda i: -area[i]):
        if area[i] == 0:
            continue
        packed = ca_hires._pack(a == i, g, int(limit))
        cmd = f"shita {colors[i]} {size} gothic ender {'full' if full else ''}".strip()
        layers.append({"color": colors[i], "command": cmd, "count": len(packed),
                       "chars": [p["chars"] for p in packed]})
        comments += [{"command": cmd, "comment": p["text"]} for p in packed]
    return {"layers": layers, "comments": comments, "count": len(comments), "rows": R, "cols": Wc}


_SIZE_RE = re.compile(r"(?<!\S)(big|medium|small)(?!\S)")


def _color_of(command):
    for t in command.split():
        if re.fullmatch(r"#[0-9a-fA-F]{6}", t):
            return t.lower()
        if t in core.palette(True):
            return t
    return "white"


def parse(items):
    """投稿者コメントのJSON(このツールの高精細CA)をマス目に戻す。
    items: [{"command", "comment"}, …]。█ を塗ったマス、全角空白を空きとして読む。"""
    rows, colors, out_size, W = [], [], None, 0
    layers = []
    for it in items:
        text = (it.get("comment") or "").replace("\r", "")
        cmd = it.get("command") or it.get("mail") or ""
        if ca_hires.BLOCK not in text:
            continue
        lines = text.split("\n")
        body, filler = lines[:-1], lines[-1]
        W = max(W, len(filler))
        m = _SIZE_RE.search(cmd)
        if m and not out_size:
            out_size = m.group(1)
        c = _color_of(cmd)
        if c not in colors:
            colors.append(c)
        layers.append((colors.index(c), body))
    if not layers:
        raise ValueError("このツールの高精細CA(█ を並べたコメント)が見つかりません")
    size = out_size or "medium"
    W = max(MIN_W, min(MAX_W, W))
    g = ca_hires.geometry(size, W, True)
    R = g["rows"]
    grid = np.full((R, W), -1, np.int32)
    for ci, body in layers:
        for r, line in enumerate(body[:R]):
            line = line.replace(ca_hires.TOP_MARK, "").replace(ca_hires.ZW_MARK, "")
            if not line.strip(" 　" + ca_hires.LINE_MARK):
                continue
            for x, ch in enumerate(line[:W]):
                if ch == ca_hires.BLOCK:
                    grid[r, x] = ci
    return {"cells": grid.tolist(), "colors": colors, "size": size, "cols": W, "rows": R}


def from_image(img, size="medium", W=132, ncolors=6, bg_mode="auto", premium=False, custom=False):
    """画像を高精細CAにして、そのマス目を返す(下絵・たたき台用)。"""
    W = max(MIN_W, min(MAX_W, int(W)))
    named = None if (premium and custom) else [c for c in core.palette(premium)]
    r = ca_hires.convert_hires(img, size, W, True, int(ncolors), 240, bg_mode, position="shita", named=named)
    if "error" in r:
        raise ValueError(r["error"])
    items = [{"command": L["command"], "comment": c["text"]} for L in r["layers"] for c in L["comments"]]
    if not items:
        raise ValueError("描ける部分がありませんでした(黒っぽい所は「何も描かない」扱いです)。背景の設定を変えるか、別の画像を試してください")
    return parse(items)
