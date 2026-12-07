"""高さ固定・多重重ね方式。
画像の解析(しゃみ子ちゃんの例)と wiki の仕様から:
  * ender 付き medium で 14 行以上の複数行コメントは「高さ完全固定」(画面に13行)。
    ue/shita/naka の積み上げに関係なく、同じ位置に何枚でも重なる。
  * 色ごとに層(レイヤー)を分け、各層を 1 コメント 75 文字(改行も1文字)に収まるよう
    縦長の短冊に分割して投稿する。
  * コメントは画面中央揃え・各行は左揃え。短冊の横位置は全角スペースで調整する。
"""
import base64
import io

import numpy as np
from PIL import Image

import ca_core as core
import ca_fit
import ca_lines

FW_SP, NBSP = core.FW_SP, core.NBSP
SCREEN_H, W43, W169 = 384, 512, 683
# 画面内の行数 / 固定に必要な行数(ender使用時) / 全角文字幅 / 行の高さ
# HTML5プレイヤーの値(niconicomments と同じ式): 文字の大きさ big 39 / medium 27 / small 18px、
# 行の高さ = (384 - charSize) / (行数 - 1)。全角文字の幅は文字の大きさと同じ(游明朝・游ゴシック・MS Pゴシックで実測)。
# 旧値(medium 24px / 29.6px)だと full で 28列 x 27px = 756px となり、横幅上限 683px を超えて縮小され絵がずれていた。
SIZES = {
    "big":    dict(rows=8,  fixed=9,  cw=39, lh=45.24),
    "medium": dict(rows=13, fixed=14, cw=27, lh=28.93),
    "small":  dict(rows=21, fixed=22, cw=18, lh=18.04),
}


def grid_size(size, full):
    s = SIZES[size]
    return s["rows"], int((W169 if full else W43) // s["cw"])


def clamp_rows(screen_rows, use_rows):
    """使う行数(1..画面の行数)。画面の行数より多くは使えない。"""
    return screen_rows if not use_rows else max(1, min(screen_rows, int(use_rows)))


def analyze_reference(img):
    """参照CAのスクリーンショットから行数を推定する。
    行の境目に出る黒い横線の間隔(=1行の高さ)から、画面の高さ/行の高さ で行数を出し、近いサイズを選ぶ。"""
    rgb = np.asarray(core.to_rgb(img)).astype(int)
    H, W = rgb.shape[:2]
    dark = rgb.sum(axis=2) < 150
    cnt = dark.sum(axis=1)
    ys = [y for y in range(H) if cnt[y] >= 0.2 * W]       # 画面幅の2割以上が黒い行 = 行の境目の線
    cl = []
    for y in ys:                             # 連続する行を1本にまとめる
        if cl and y - cl[-1][-1] <= 2:
            cl[-1].append(y)
        else:
            cl.append([y])
    centers = [sum(c) / len(c) for c in cl]
    if len(centers) < 3:
        return {"ok": False, "error": "行の境目の横線が見つかりません(黒い横線が見える画像で試してください)"}
    diffs = [b - a for a, b in zip(centers, centers[1:])]
    unit = min(d for d in diffs if d > 8)
    pitches = [d / max(1, round(d / unit)) for d in diffs if d > 8]   # 線が抜けた所は整数分割
    pitch = float(np.median(pitches))
    rows = int(round(H / pitch))
    size = min(SIZES, key=lambda k: abs(SIZES[k]["rows"] - rows))
    return {"ok": True, "rows": rows, "pitch": round(pitch, 1), "height": H, "size": size,
            "size_rows": SIZES[size]["rows"], "lines_found": len(centers)}


def classify(img, rows, cols, bg_level, ncolors, palette=None, premium=False):
    """画素ごとに最も近いニコニコの色へ分類し、色ごとの2値マスク(rows*8 x cols*8)を返す。"""
    s = SIZES_CELL = None  # noqa
    rgb = core.to_rgb(img)
    # 4:3(または16:9)の枠に収める。縦横比はセル寸法で決まる
    fw, fh = cols * 8, rows * 8
    r = min(fw / rgb.width, fh / rgb.height)
    nw, nh = max(1, round(rgb.width * r)), max(1, round(rgb.height * r))
    frame = Image.new("RGB", (fw, fh), (255, 255, 255))
    frame.paste(rgb.resize((nw, nh), Image.LANCZOS), ((fw - nw) // 2, (fh - nh) // 2))
    a = np.asarray(frame).astype(float)
    ink = a.min(axis=2) < bg_level                                  # 背景(ほぼ白)以外
    pal_names = palette or core.palette(premium)
    pal = np.array([core.color_rgb(n) for n in pal_names], float)
    d = ((a[:, :, None, :] - pal[None, None]) ** 2).sum(axis=3)     # (H,W,K)
    idx = d.argmin(axis=2)
    if not palette:                                                 # 自動: 面積の大きい色を ncolors 色
        votes = np.bincount(idx[ink], minlength=len(pal_names))
        top = [i for i in np.argsort(-votes) if votes[i] > 0][:ncolors]
        pal_names = [pal_names[i] for i in top]
        pal = pal[top]
        d = ((a[:, :, None, :] - pal[None, None]) ** 2).sum(axis=3)
        idx = d.argmin(axis=2)
    return pal_names, [(ink & (idx == k)) for k in range(len(pal_names))]


def mask_to_grid(mask, rows, cols):
    cells = mask.reshape(rows, 8, cols, 8).transpose(0, 2, 1, 3)
    diff = (cells[:, :, None] != core._STACK[None, None]).sum(axis=(3, 4))
    best = diff.argmin(axis=2)
    return [[core._CHARS[best[i, j]] for j in range(cols)] for i in range(rows)]


HIRES_MAX_W = 132       # 1行の文字数の上限。niconicomments で確かめると 136 列以上では絵の上下の位置がずれた
                        # (120〜132 列は合う)。そのため列数を増やして枠を使い切るのはやめている
HIRES_FILL = [False]
NAKA_LIMIT = [0]       # naka のときの1コメントの最大文字数
NAKA = [False]          # naka(流れる)コメントで作っているか。_convert_multi が設定する


NAKA_WIDE = 1.55        # 幅をそろえる行の長さ(列数の倍)。MS PGothic では全角スペースが 0.66、￣ や ／ が 1.0 の幅なので、絵の行より必ず長くなるように


def _build_naka(grid, a, b, cols, fixed):
    """naka 用。流れるコメントは「横幅(ピクセル)」で速さが決まるので、全部のコメントの横幅を完全に同じにして一緒に流す。
    文字の幅はフォントで変わる(◢ と全角スペースと ￣ の幅が違う)ので、絵の行で幅を合わせると環境によってずれる。
    そこで、どのコメントにも「全角スペースだけの同じ長さの行」を1行入れ、それを一番長い行にする。
    同じ文字列なので、どの環境でも全コメントの横幅が同じになる。各行は左揃えなので、先頭に a 列ぶんの空白を置く。"""
    rows = len(grid)
    lines = []
    for r in range(rows):
        t = "".join(grid[r][a:b]).rstrip(FW_SP)
        lines.append((FW_SP * a + t) if t else "")
    lines += [""] * (fixed - rows)
    wide = FW_SP * (int(cols * NAKA_WIDE) + 1) + BRAILLE_SP   # 末尾の見えない字で、後ろの空白が削られないようにする
    if NAKA_LIMIT[0] and NAKA_LIMIT[0] < len(wide) + fixed + guard_max(fixed):
        # 1コメントの字数が少なくて幅の行が入らない(75字など): 一番長い行を cols 列まで空白で伸ばす(フォントによっては少しずれる)
        k = max(range(rows), key=lambda i: len(lines[i]))
        if lines[k] and len(lines[k]) < cols:
            lines[k] += FW_SP * (cols - len(lines[k]))
        if not lines[-1]:
            lines[-1] = NBSP
        return guard_text(chr(10).join(lines))
    if fixed > rows:
        lines[-1] = wide                                 # 絵の下の空いている行に置く(高さは変わらない)
    else:
        lines.append(wide)
    return guard_text(chr(10).join(lines))


def build_comment(grid, a, b, cols, fixed):
    """列 a..b-1 の短冊を1コメントの文字列にする(中央揃え・各行左揃えの補正込み)。"""
    if NAKA[0]:
        return _build_naka(grid, a, b, cols, fixed)
    s = a + b
    rows = len(grid)
    lines = []
    lead = max(0, s - cols)                # 中央より右の短冊は各行の先頭に空白が要る(幅 = 2b - cols)
    for r in range(rows):
        t = "".join(grid[r][a:b]).rstrip(FW_SP)
        lines.append((FW_SP * lead + t) if t else "")
    lines += [""] * (fixed - rows)
    if s < cols:                           # 中央より左の短冊は、画面外の最終行で幅を cols - 2a にして左端を a 列目に合わせる
        lines[-1] = FW_SP * (cols - 2 * a)  # (旧: cols - a - b だと (b-a)/2 列だけ右にずれていた)
    if not lines[-1]:
        lines[-1] = NBSP                   # 末尾の空行が削られて行数が減らないように
    return guard_text("\n".join(lines))    # 空白を削られても・空行を詰められても崩れない印を入れる(字数はこれで数える)


def _only_rows(grid, keep):
    keep = set(keep)
    return [row if i in keep else [FW_SP] * len(row) for i, row in enumerate(grid)]


def _emit(grid, rows_, a, b, cols, fixed):
    """行を分けたコメント。コメントは中央揃えなので、右端は「選んだ行で実際に文字がある一番右の列」に合わせる
    (短冊の右端 b のままだと、そこまで文字がない組ではコメントが狭くなり、右へずれて描かれる)"""
    bc = 1 + max(k for r in rows_ for k in range(a, b) if grid[r][k] != FW_SP)
    txt = build_comment(_only_rows(grid, rows_), a, bc, cols, fixed)
    return {"text": txt, "chars": len(txt), "a": a, "b": bc, "rows": list(rows_)}


def pack_layer(grid, cols, fixed, limit, split=True):
    """色の層を、文字数制限に収まる短冊コメントへ分割する(貪欲法)。
    split: 1コメントに入らない列は、行を分けて複数コメントにする(False なら切り捨て)。"""
    rows = len(grid)
    ink_cols = [any(grid[r][j] != FW_SP for r in range(rows)) for j in range(cols)]
    out, dropped, j, dcols = [], 0, 0, []
    while j < cols:
        if not ink_cols[j]:
            j += 1
            continue
        best = None
        for b in range(j + 1, cols + 1):
            # 右端は字のある列にする。中央より右の短冊は「一番長い行が b まで届く」前提で幅を決めているので、
            # b に字がないとコメントが狭くなり、中央寄せで別の位置に描かれる(赤い字が髪の上に出た不具合)
            if not ink_cols[b - 1]:
                continue
            txt = build_comment(grid, j, b, cols, fixed)
            if len(txt) <= limit:
                best = (b, txt)
        if best is None:                   # 全行を1コメントに入れると制限を超える(中央から遠い右側など)
            if not split:
                dropped += sum(1 for r in range(rows) if grid[r][j] != FW_SP)
                dcols.append(j)
                j += 1
                continue
            # 行を何組かに分けて、複数のコメントで置く(切り捨てない)。右側は行ごとに先頭の空白が要るので幅も絞る
            b = min(cols, max(j + 1, (limit - (fixed - 1) + cols) // 2))
            while b > j + 1 and not ink_cols[b - 1]:
                b -= 1
            while b > j + 1 and not any(len(build_comment(_only_rows(grid, [r]), j, b, cols, fixed)) <= limit
                                        for r in range(rows) if any(c != FW_SP for c in grid[r][j:b])):
                b -= 1
            cur = []
            for r in range(rows):
                if all(c == FW_SP for c in grid[r][j:b]):
                    continue
                if len(build_comment(_only_rows(grid, cur + [r]), j, b, cols, fixed)) <= limit:
                    cur.append(r)
                    continue
                if cur:
                    out.append(_emit(grid, cur, j, b, cols, fixed))
                cur = [r]
                if len(build_comment(_only_rows(grid, cur), j, b, cols, fixed)) > limit:   # 1行でも入らない
                    dropped += sum(1 for c in grid[r][j:b] if c != FW_SP)
                    for k in range(j, b):
                        grid[r][k] = FW_SP
                    cur = []
            if cur:
                out.append(_emit(grid, cur, j, b, cols, fixed))
            j = b
            continue
        b, txt = best
        while b > j + 1 and not ink_cols[b - 1]:
            t2 = build_comment(grid, j, b - 1, cols, fixed)
            if len(t2) > limit:                # 右端を詰めると左側の短冊になり、幅をそろえる行が付いて長くなることがある
                break
            b, txt = b - 1, t2
        out.append({"text": txt, "chars": len(txt), "a": j, "b": b})
        j = b
    return out, dropped, dcols


def render(layers, rows, cols, size, full, scale=2):
    s = SIZES[size]
    im = np.empty((rows * 8, cols * 8, 3), np.uint8)
    im[:] = (55, 61, 70)
    for color, grid in layers:
        ink = core.COLOR_RGB[color.rstrip("2")]
        for i in range(rows):
            for j in range(cols):
                m = core.GLYPH_MASK.get(grid[i][j])
                if m is not None and m.any():
                    blk = im[i * 8:(i + 1) * 8, j * 8:(j + 1) * 8]
                    blk[m] = (0.75 * np.array(ink) + 0.25 * blk[m]).astype(np.uint8) if color != "black" else (30, 10, 20)
    pic = Image.fromarray(im).resize((round(cols * s["cw"] * scale), round(rows * s["lh"] * scale)), Image.NEAREST)
    buf = io.BytesIO(); pic.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


BRAILLE_SP = "\u2800"   # 点字の空白(見えない字)。空白(スペース・改行)として扱われないので、削られたり詰められたりしない
ZW_SP = "\u200b"        # 幅0の字


def guard_max(fixed):
    """guard_text が1コメントに足す字数の上限(先頭1 + 空行3つごとに1 + 末尾の改行2つと1字)"""
    return 4 + fixed // 3 + 1


def guard_text(text):
    """投稿・取り込みでコメントの空白が削られたり、続いた空行が詰められたりしても崩れないようにする。
    - 先頭の行が空なら見えない字を置く(位置は変わらない)。空白で始まるなら前に幅0の字を置く
    - 空行が3つ続く所には見えない字を置く(空行が詰められると絵が上にずれ、高さが足りず重ならなくなって散らばる)
    - 最後に空行と見えない字の行を足す(幅をそろえる全角スペースの行が末尾でなくなり、高さにも余裕ができる)
    何度かけても同じ結果になる。"""
    if text.endswith("\n" + BRAILLE_SP):                 # もう印が入っている(元のコメントは見えない字では終わらない)
        return text
    ws = " \u3000\u00a0\t"
    lines = text.split("\n")
    if lines[-1] == NBSP:
        lines[-1] = ""
    if not lines[0].strip(ws):
        lines[0] = BRAILLE_SP
    elif lines[0][0] in ws:
        lines[0] = ZW_SP + lines[0]
    lines += ["", BRAILLE_SP]
    run = 0
    for k, l in enumerate(lines):
        if l == "":
            run += 1
            if run >= 3:
                lines[k], run = BRAILLE_SP, 0
        else:
            run = 0
    return "\n".join(lines)


MAX_ON_SCREEN = 40      # ニコニコで1画面に同時に出せるコメント数。超えると古いものから消える(投稿者コメントも同じ)


def _ink(text):
    return sum(1 for ch in text if ch not in "\n 　 ⠀​")


def trim_strips(layers, grids, keep):
    """短冊コメントを、中身(字のあるマス)が少ないものから外して keep 個にする。外した所はプレビューからも消す。"""
    allc = [(_ink(c["text"]), li, ci) for li, L in enumerate(layers) for ci, c in enumerate(L["comments"])]
    drop = sorted(allc)[:max(0, len(allc) - keep)]
    gone = {(li, ci) for _, li, ci in drop}
    for _, li, ci in drop:
        c, g = layers[li]["comments"][ci], grids[li]
        for r in c.get("rows", range(len(g))):
            for k in range(c["a"], c["b"]):
                g[r][k] = FW_SP
    for li, L in enumerate(layers):
        L["comments"] = [c for ci, c in enumerate(L["comments"]) if (li, ci) not in gone]
    return len(drop)


def convert_multi(img, size="medium", full=False, bg_level=240, ncolors=4, palette=None, limit=75,
                  engine="fit", alpha=0.8, strokes=True, bg_mode="edge", premium=False, use_rows=None,
                  custom_colors=False, edge=1.0, line_layers=1, font="defont", free_lines=24, detail=16, hires_w=132,
                  position="ue", replace=False, thrift=1.0, max_comments=MAX_ON_SCREEN):
    max_comments = max(0, int(max_comments or 0))
    if engine == "hires":                                # 高精細CAは ca_hires が印を入れている。色数を減らして件数に収める
        import ca_hires

        def fit_colors(W, n):
            while True:
                r = _convert_multi(img, size, full, bg_level, n, palette, limit, engine, alpha, strokes, bg_mode, premium,
                                   use_rows, custom_colors, edge, line_layers, font, free_lines, detail, W, position,
                                   replace, thrift)
                total = sum(len(L["comments"]) for L in r["layers"])
                if not max_comments or total <= max_comments or n <= 1:
                    return r, total, n
                n = min(n, len(r["layers"])) - 1                 # 実際に使った色の数から減らす

        r, total, n = fit_colors(hires_w, max(1, ncolors))
        w_used = hires_w
        if max_comments and total <= max_comments and HIRES_FILL[0]:
            # 40件の枠が余っていたら、1行の文字数を増やして(マスを細かくして)枠を使い切る。
            # 細かさと色数の釣り合いは、同じ物差し(いちばん細かいマス目)で比べて良い方を選ぶ
            r["_cv"] = r.pop("_canvas")
            best = (ca_hires.fair_score(img, r["_cv"], size, full, bg_level, bg_mode)["deltaE"], r, total, n, hires_w)
            def trial(W, n):
                nonlocal best
                r2 = _convert_multi(img, size, full, bg_level, n, palette, limit, engine, alpha, strokes, bg_mode, premium,
                                    use_rows, custom_colors, edge, line_layers, font, free_lines, detail, W, position,
                                    replace, thrift)                     # 色の数はそのまま(減らすと粗くなる)
                t2, n2 = sum(len(L["comments"]) for L in r2["layers"]), n
                if t2 > max_comments:
                    return False, n2
                r2["_cv"] = r2.pop("_canvas")
                sc = ca_hires.fair_score(img, r2["_cv"], size, full, bg_level, bg_mode)["deltaE"]
                # 枠を使って細かくする方を優先: 再現度がほぼ同じ(差 0.5 未満)なら1行の文字数が多い方
                if sc < best[0] - 0.5 or (sc < best[0] + 0.5 and W > best[4]):
                    best = (sc, r2, t2, n2, W)
                return True, n2

            lo, hi = hires_w, None
            while lo < HIRES_MAX_W:                          # 15% ずつ広げて、枠を超えたら間を二分探索
                W = min(HIRES_MAX_W, int(lo * 1.15) + 1)
                ok, n = trial(W, n)
                if not ok:
                    hi = W
                    break
                lo = W
            while hi is not None and hi - lo > 2:
                mid = (lo + hi) // 2
                ok, n = trial(mid, n)
                lo, hi = (mid, hi) if ok else (lo, mid)
            _, r, total, n, w_used = best
        cv = r.pop("_canvas", None)
        cv = r.pop("_cv", cv)
        if cv is not None:                               # 混ぜた色はマス1つずつでは遠いので、少し離れて見たときの近さで出す
            r["score"] = ca_hires.fair_score(img, cv, size, full, bg_level, bg_mode)
        r["budget"] = {"max": max_comments, "total": total, "layers_req": ncolors, "layers_used": n,
                       "fits": not max_comments or total <= max_comments, "w_from": hires_w, "w_used": w_used}
        return r
    args = [img, size, full, bg_level, ncolors, palette, limit, engine, alpha, strokes, bg_mode, premium, use_rows,
            custom_colors, edge, line_layers, font, free_lines, detail, hires_w, position, replace, thrift, max_comments]
    r = _convert_multi(*args)
    b = r.get("budget") or {}
    bigger = {"small": "medium", "medium": "big"}.get(size)
    if engine == "fit" and max_comments and bigger and b.get("layers_used") == 1 and b.get("layers_req", 1) > 1:
        # 件数の上限のせいで1色しか入らない: 1つ大きいサイズ(行が少なく、1コメントに入る範囲が広い)でも作り、良い方を使う
        args2 = list(args); args2[1] = bigger
        r2 = _convert_multi(*args2)
        if r2["score"]["deltaE"] < r["score"]["deltaE"]:
            r2["budget"]["size_from"], r2["budget"]["size_used"] = size, bigger
            r = r2
    for L in r["layers"]:                                # 短冊(pack_layer)は印込みで字数を数えて分けてある
        for c in L["comments"]:
            c["text"] = guard_text(c["text"])
            if "chars" in c:
                c["chars"] = len(c["text"])
    return r


def _convert_multi(img, size="medium", full=False, bg_level=240, ncolors=4, palette=None, limit=75,
                   engine="fit", alpha=0.8, strokes=True, bg_mode="edge", premium=False, use_rows=None,
                   custom_colors=False, edge=1.0, line_layers=1, font="defont", free_lines=24, detail=16, hires_w=132,
                   position="ue", replace=False, thrift=1.0, max_comments=0):
    NAKA[0] = position == "naka" and engine != "hires"
    NAKA_LIMIT[0] = limit
    try:
        return _convert_multi_body(img, size, full, bg_level, ncolors, palette, limit, engine, alpha, strokes, bg_mode,
                                   premium, use_rows, custom_colors, edge, line_layers, font,
                                   0 if NAKA[0] else free_lines, 0 if NAKA[0] else detail,   # 線・細部は中央揃えで置くので naka では使わない
                                   hires_w, position, replace, thrift, max_comments)
    finally:
        NAKA[0] = False


def _convert_multi_body(img, size, full, bg_level, ncolors, palette, limit, engine, alpha, strokes, bg_mode, premium,
                        use_rows, custom_colors, edge, line_layers, font, free_lines, detail, hires_w, position,
                        replace, thrift, max_comments):
    if engine == "hires":                                # 高精細CA(投稿者コメント・臨界幅リサイズ)
        import ca_hires
        if position == "ue":                             # 画面より高いコメントの ue は位置がずれて下が切れる。shita なら上端にそろう
            position = "shita"
        return ca_hires.convert_hires(img, size, hires_w, full, ncolors, bg_level, bg_mode,
                                      font="gothic" if font == "defont" else font, position=position, replace=replace,
                                      thrift=thrift, named=None if (premium and custom_colors) else core.palette(premium))
    if engine == "fit":
        return convert_fit(img, size, full, bg_level, ncolors, palette, limit, alpha, strokes, bg_mode, premium, use_rows,
                           custom_colors, edge, line_layers, font, free_lines, detail, max_comments)
    rows, cols = grid_size(size, full)
    rows = clamp_rows(rows, use_rows)
    names, masks = classify(img, rows, cols, bg_level, ncolors, palette, premium)
    fixed = SIZES[size]["fixed"]
    layers, grids, dropped = [], [], 0
    for name, m in zip(names, masks):
        grid = mask_to_grid(m, rows, cols)
        if all(c == FW_SP for row in grid for c in row):
            continue
        comments, d, _ = pack_layer(grid, cols, fixed, limit)
        dropped += d
        layers.append({"color": name, "comments": comments})
        grids.append((name, grid))
    total = sum(len(L["comments"]) for L in layers)
    trimmed = trim_strips(layers, [g for _, g in grids], max_comments) if max_comments and total > max_comments else 0
    return {"rows": rows, "cols": cols, "fixed": fixed, "layers": layers, "dropped": dropped,
            "budget": {"max": max_comments, "total": total - trimmed, "trimmed": trimmed, "layers_req": ncolors,
                       "layers_used": len(layers), "fits": True},
            "preview": render(grids, rows, cols, size, full)}


def convert_fit(img, size, full, bg_level, nlayers, palette, limit, alpha, strokes, bg_mode, premium, use_rows=None,
                custom_colors=False, edge=1.0, line_layers=1, font="defont", free_lines=24, detail=16, max_comments=0):
    """高精度エンジン(ca_fit)。色重ね + 線文字。戻り値は legacy と同じ形 + score。
    max_comments: 全部のコメント(色の短冊 + 線 + 細部)をこの数以内にする(0 なら制限なし)。
    色の短冊が多すぎるときは色の層を減らして作り直し、残りの枠を線と細部に分ける。"""
    rows, cols = grid_size(size, full)
    rows = clamp_rows(rows, use_rows)
    s = SIZES[size]
    fixed = s["fixed"]
    glyph_src = ca_fit.use_glyphs(font, size)            # ブラウザで実フォントから測った字形があれば使う
    free = ca_lines.load_free(ca_lines.LINE_FONT, size) if (free_lines and strokes) else None   # 自由配置の線(トレースAA方式)

    def fill_pass(n):
        r = ca_fit.fit_layers(img, rows, cols, s["cw"], s["lh"], nlayers=n, alpha=alpha, premium=premium,
                              bg_level=bg_level, bg_mode=bg_mode, strokes=strokes, palette=palette,
                              fixed=fixed, limit=limit, custom_colors=custom_colors, edge=edge,
                              line_layers=line_layers, grid_lines=free is None, budget_mult=3)
        layers, final, dropped = [], [], 0
        for name, grid in r["layers"]:
            comments, d, dcols = pack_layer(grid, cols, fixed, limit)
            dropped += d
            for j in dcols:                               # 置けなかった列はプレビュー/採点からも外す
                for i in range(rows):
                    grid[i][j] = FW_SP
            layers.append({"color": name, "comments": comments})
            final.append((name, grid))
        return r, layers, final, dropped, sum(len(L["comments"]) for L in layers)

    n = max(1, nlayers)
    r, layers, final, dropped, F = fill_pass(n)
    first_n = len(layers)
    trimmed = 0
    extra = ((free_lines if free is not None else 0) + (detail or 0))
    reserve = min(max_comments // 8, extra) if max_comments else 0      # 線・細部のために空けておく枠
    while max_comments and F > max_comments - reserve and len(r["layers"]) > 1:
        k = len(r["layers"])                              # 色の層を減らして作り直す(短冊の数にほぼ比例するので一気に減らす)
        n = max(1, min(k - 1, int(k * (max_comments - reserve) / max(F, 1))))
        r, layers, final, dropped, F = fill_pass(n)
    if max_comments and F > max_comments:                 # 1色でも入りきらない: 中身の少ない短冊から外す
        trimmed = trim_strips(layers, [g for _, g in final], max(1, max_comments - reserve // 2))
        F -= trimmed
    n_used = len(layers)
    room = max_comments - F if max_comments else None    # 線・細部に使える残りの枠
    n_lines = free_lines if room is None else min(free_lines, (room + 1) // 2 if detail else room)
    line_layer = None
    if free is not None and r["line_color"] and n_lines > 0:
        dark = ca_lines.line_map(img, rows, cols, s["cw"], s["lh"], bg_level)
        dark &= ~(ca_lines.upsample(r["bg"].astype(np.uint8), dark.shape[1]) > 0)   # 外した背景(空の集中線・画像の縁など)は線にしない
        comments, fine = ca_lines.fit_free_lines(dark, rows, cols, s["cw"], fixed, limit - guard_max(fixed), free, max_comments=n_lines)
        if comments:
            line_layer = ({"color": r["line_color"], "comments": comments, "font": ca_lines.LINE_FONT},
                          (r["line_color"], ca_lines.to_grid_mask(fine, cols, s["cw"])))
    if room is not None:
        room -= len(line_layer[0]["comments"]) if line_layer else 0
        detail = min(detail or 0, room)
    dfree = ca_lines.load_free(ca_lines.LINE_FONT, size, ca_lines.BLOCK_FREE) if detail else None   # 細部は四角い文字だけ(線文字を薄い色で置くと雑音になる)
    if dfree is not None and alpha >= 0.99:               # 細部: 今の見た目から色差が一番減る色の文字を、自由な位置に足していく
        P = int(round(cols * s["cw"] * ca_lines.U))
        cur = ca_fit.composite(final + ([line_layer[1]] if line_layer else []), rows, cols, alpha, outline=edge)
        names = list(dict.fromkeys([n for n, _ in final] + ([r["line_color"]] if r["line_color"] else [])))
        accent = []
        if custom_colors:                                 # まだ色が合っていない所(目・ハイライト等)の色も細部の候補に足す
            tl, cl = ca_fit.rgb2lab(r["target"]), ca_fit.rgb2lab(cur)
            de = np.sqrt(((tl - cl) ** 2).sum(axis=2))
            bad = (de > 18) & ~r["bg"]
            if bad.sum() > 20:
                cen = ca_fit._kmeans_lab(tl[bad], de[bad] * r["weight"][bad], 6)
                accent += [c for c in (ca_fit.to_code(x) for x in ca_fit.lab2rgb(cen)) if c not in names + accent]
            # 差し色: 目立つ所(目など)にあるのに、今の色のどれとも離れている色(瞳のオレンジ等)。面積が小さくても拾う
            sal = (r["weight"] > 2.0) & ~r["bg"]
            # k-means だと小さな色(瞳のオレンジは全体の0.1%ほど)が大きな塊に混ざるので、
            # 「今の色から遠い x 目立つ」重みが一番大きい色を1つずつ選び、その近くの画素を外して繰り返す
            pl = ca_fit.rgb2lab(np.array([ca_fit.rgb_of(n) for n in names], float)[None])[0]
            dmin = np.sqrt(((tl[..., None, :] - pl[None, None]) ** 2).sum(axis=3)).min(axis=2)
            far = sal & (dmin > 16)
            px, wt = tl[far], (dmin * r["weight"])[far]
            for _ in range(12):
                if len(px) < 40 or len(accent) >= 12:
                    break
                q = np.round(px / 6).astype(int)
                keys, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
                inv = inv.ravel()
                sc = np.zeros(len(keys)); np.add.at(sc, inv, wt)
                k = int(sc.argmax())
                near = np.sqrt(((px - px[inv == k].mean(axis=0)) ** 2).sum(axis=1)) < 12
                if near.sum() < 40:                       # 1マスの1/6未満の色は目に見えないので候補から外して次へ
                    px, wt = px[~near], wt[~near]
                    continue
                c = ca_fit.to_code(ca_fit.lab2rgb((px[near] * wt[near, None]).sum(axis=0) / wt[near].sum()))
                if c not in names + accent:
                    accent.append(c)
                px, wt = px[~near], wt[~near]
        wf = ca_lines.upsample(r["weight"][..., None], P)[..., 0]
        tf = ca_lines.upsample(r["target"], P)
        dets, cvf = ca_lines.fit_free_detail(tf, ca_lines.upsample(cur, P),
                                             [(n, ca_fit.rgb_of(n)) for n in names], rows, cols, s["cw"], fixed, limit - guard_max(fixed),
                                             dfree, max_comments=detail, weight=wf)
        # 絵の色と白(背景)の間の色は、縁のにじみ(アンチエイリアス)なので差し色にしない(黒い四角の縁に灰色の点が出る)
        pal = np.array([ca_fit.rgb_of(n) for n in names], float)

        def blend(code):
            c = np.array(ca_fit.rgb_of(code), float)
            for p in pal:
                v = 255.0 - p
                t = float(np.clip((c - p) @ v / max(v @ v, 1e-6), 0, 1))
                if v.max() > 120 and 0.1 < t < 0.9 and np.abs(p + t * v - c).max() < 12:   # 暗い色と白の間だけ
                    return True
            return False
        accent = [a for a in accent if not blend(a)]
        n_acc = 10 if room is None else max(0, room - len(dets))
        if accent and n_acc:                              # 差し色は面積が小さいので別枠(色ごとに少しだけ)で置く
            for n in accent[:min(10, n_acc)]:                        # 色ごとに1コメントまで(面積の大きい色に枠を取られないように)
                more, cvf = ca_lines.fit_free_detail(tf, cvf, [(n, ca_fit.rgb_of(n))], rows, cols, s["cw"], fixed, limit - guard_max(fixed),
                                                     dfree, max_comments=1, min_gain=150.0, top_colors=1, weight=wf)
                dets += more
        for n, c, m in dets:
            layers.append({"color": n, "comments": [c], "font": ca_lines.LINE_FONT})
            final.append((n, ca_lines.to_grid_mask(m, cols, s["cw"])))
    if line_layer:                                        # 線はいちばん上
        layers.append(line_layer[0]); final.append(line_layer[1])
    canvas = ca_fit.composite(final, rows, cols, alpha, outline=edge)
    total = sum(len(L["comments"]) for L in layers)
    return {"rows": rows, "cols": cols, "fixed": fixed, "layers": layers, "dropped": dropped,
            "budget": {"max": max_comments, "total": total, "trimmed": trimmed, "layers_req": first_n,
                       "layers_used": n_used, "fits": not max_comments or total <= max_comments},
            "score": ca_fit.measure(canvas, r["target"]), "engine": "fit", "glyphs": glyph_src,
            "preview": ca_fit.render_png(canvas, rows, cols, s["cw"], s["lh"])}
