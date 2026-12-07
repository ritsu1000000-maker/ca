"""高精細CA(投稿者コメント用)。

仕組み(臨界幅リサイズ):
  ue/shita のコメントは横幅が画面幅(full なら 683)を超えると、収まるまで文字ごと縮小される。
  1行を W 文字の長さにそろえると、全コメントが同じ倍率で縮み、1文字 = 683/W の小さなマスになる。
  行の高さも同じ倍率で縮むので、画面の高さ 384 に R = 384 / 縮んだ行の高さ 行が入る。
  例: medium・ender・full で W=132 → 1マス約5.2、行の高さ約5.5 → 約70行(70行 x 132列)。
  コメントの高さを画面より高くする(余分な改行を足す)と、位置が画面の一番上に固定される。
  1コメントは投稿者コメントの上限 1024 文字(安全のため 1023 文字)まで使える。

絵の作り方:
  マス目ごとに色を1つ決め(ドット絵)、色ごとに █ を並べたコメントにする。マスが小さいので、
  通常モードのような文字の形の当てはめはせず、色の正確さと数を優先する。
"""
import base64
import io
import math

import numpy as np
from PIL import Image

import ca_core as core
import ca_fit

FW_SP, BLOCK = "　", "█"
LINE_MARK = " "          # 空行が3行以上続くと詰められる環境があるので、ときどき入れる見えない空白
TOP_MARK = "\u2800"      # 1行目の印(点字の空白)。投稿・取り込みでコメントの前後の空白が削られても消えない
ZW_MARK = "\u200b"       # 幅0の字。1行目が空白で始まるときに前に置く
STAGE_W, STAGE_FULL_W, STAGE_H = 512, 683, 384
FONT_SIZE = {"big": 39, "medium": 27, "small": 18}
CNT = {"big": (8.4, 7.8), "medium": (13.1, 11.3), "small": (21, 16.6)}   # (既定の行数, 文字の大きさの割り)


def geometry(size="medium", W=132, full=True):
    """W 文字の行を臨界幅リサイズしたときのマス(niconicomments と同じ式)。"""
    fs = FONT_SIZE[size]
    dflt, dbl = CNT[size]
    ch = STAGE_H / dbl
    lh = (STAGE_H - ch) / (dflt - 1)
    limit = STAGE_FULL_W if full else STAGE_W
    lo, hi = 1e-6, ch                                    # プレイヤーと同じ二分探索(文字の大きさを 1/1000 単位で)
    for _ in range(20):
        m = math.floor((lo + hi) / 2 * 1000) / 1000 if ch >= 1 else (lo + hi) / 2
        if math.ceil(W * fs * m / ch) <= limit:
            lo = m
        else:
            hi = m
    r = lo / ch
    cell_w, cell_h, char_h = fs * r, lh * r, lo
    rows = int(round(STAGE_H / cell_h))
    lines = max(rows + 2, int(math.ceil(rows * 1.3)))   # 画面より高くして位置を固定(参考: 70行に92行)
    return {"cols": W, "rows": rows, "lines": lines, "cell_w": cell_w, "cell_h": cell_h, "char_h": char_h,
            "scale": r, "size": size}


def _cells(img, g, bg_level, bg_mode, sub=4):
    """画像をマス目に合わせて縮め、マスごとの色と背景かどうかを返す。"""
    rgb = core.to_rgb(img)
    W, R = g["cols"], g["rows"]
    px_w, px_h = W * g["cell_w"], R * g["cell_h"]
    k = min(px_w / rgb.width, px_h / rgb.height)
    nw = max(1, min(W * sub, round(rgb.width * k / g["cell_w"] * sub)))
    nh = max(1, min(R * sub, round(rgb.height * k / g["cell_h"] * sub)))
    small = rgb.resize((nw, nh), Image.LANCZOS)
    frame = Image.new("RGB", (W * sub, R * sub), (255, 255, 255))
    frame.paste(small, ((W * sub - nw) // 2, (R * sub - nh) // 2))
    a = np.asarray(frame).astype(np.float64)
    near = a.min(axis=2) >= bg_level
    if bg_mode == "auto":
        bg = ca_fit.fit_mask(ca_fit.auto_bg_mask(rgb, bg_level), (nw, nh),
                             ((W * sub - nw) // 2, (R * sub - nh) // 2), (W * sub, R * sub))
    elif bg_mode == "none":                              # 背景あり: 画像全体を描く(余白だけ外す)
        bg = ca_fit.frame_padding((nw, nh), ((W * sub - nw) // 2, (R * sub - nh) // 2), (W * sub, R * sub)) | (a.max(axis=2) < ca_fit.DARK_AS_VIDEO)
    else:
        bg = near if bg_mode == "all" else ca_fit._flood_background(near)
    fgw = (~bg).astype(float).reshape(R, sub, W, sub)
    frac = fgw.mean(axis=(1, 3))
    col = (a.reshape(R, sub, W, sub, 3) * fgw[..., None]).sum(axis=(1, 3)) / np.maximum(fgw.sum(axis=(1, 3)), 1)[..., None]
    return col, _drop_specks(frac >= 0.5)


def _drop_specks(fg, times=2):
    """まわり8マスに絵がほとんどない、ぽつんと残ったマス(空の線の切れ端など)を消す。"""
    for _ in range(times):
        p = np.pad(fg, 1).astype(np.int8)
        n = sum(p[1 + dy:p.shape[0] - 1 + dy, 1 + dx:p.shape[1] - 1 + dx]
                for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
        fg = fg & (n >= 2)
    return fg


def _saliency(lab, fg, r=2):
    n = np.maximum(ca_fit._boxsum(fg.astype(float), r), 1)
    mean = np.stack([ca_fit._boxsum(lab[..., c] * fg, r) / n for c in range(3)], axis=-1)
    s = np.sqrt(((lab - mean) ** 2).sum(axis=2))
    return 1 + 3 * np.clip((s - 8) / 30, 0, 1)


def _palette(lab, w, k):
    """色を k 色に。目立つ所(目など)を重く数え、小さくても大事な色が混ざって消えないようにする。"""
    cen = ca_fit._kmeans_lab(lab, w, k, iters=20)
    return cen


REPLACE_OVERHEAD = len('@置換 "CA000" "" 全 コメ 完全一致') + 4   # @置換 の命令ぶんの文字(呼び出しの言葉は5文字まで)


def _economize(idx, lab, w, cen, lam):
    """コメント数を減らす。1色の1行ぶんの文字数は「その行のいちばん右のマスの位置」で決まる(左は空白で埋めるため)。
    行の右のほうにぽつんとある色のマスを、同じ行でもっと右まで描いている別の色(=文字数が増えない色)に置き換えると、
    その色のその行が短くなり文字が減る。減る文字数 x lam が、色の悪化(色差 x 目立ち度)より大きいときだけ置き換える。"""
    if lam <= 0:
        return idx
    idx = idx.copy()
    R, W = idx.shape
    K = len(cen)
    d = np.sqrt(((lab[..., None, :] - cen[None, None]) ** 2).sum(axis=3))       # (R, W, K) 色差
    xs_all = np.arange(W)
    for r in range(R):
        while True:
            row = idx[r]
            right = np.full(K, -1)
            for c in np.unique(row[row >= 0]):
                right[c] = np.nonzero(row == c)[0][-1]
            best, best_sc = None, 0.0
            for c in np.nonzero(right >= 0)[0]:
                others = [c2 for c2 in range(K) if c2 != c and right[c2] >= 0]
                if not others:
                    continue
                oc = np.array(others)
                ok = xs_all[:, None] <= right[oc][None]                            # その色なら文字が増えない所
                alt = np.where(ok, d[r][:, oc], np.inf)
                a_min, a_arg = alt.min(axis=1), oc[alt.argmin(axis=1)]
                xs = np.nonzero(row == c)[0]
                harm = (a_min[xs] - d[r, xs, c]) * w[r, xs]                         # 置き換えたときの悪化
                suf = np.cumsum(harm[::-1])[::-1]                                  # xs[j:] をまとめて置き換える悪化
                keep_right = np.concatenate([[-1], xs[:-1]])
                sc = (right[c] - keep_right) * lam - suf                           # j ごとの得
                j = int(np.argmax(sc))
                if sc[j] > best_sc and np.isfinite(sc[j]):
                    best_sc, best = sc[j], (c, xs[j:], a_arg[xs[j:]])
            if best is None:
                break
            _, xs, to = best
            idx[r, xs] = to
    return idx


def _pack(mask, g, limit, replace=False):
    """1色ぶんのマスを、limit 文字以内のコメントに分ける(上の行から順に詰める)。
    replace: @置換 の文として書く。改行は \n(2文字)になり、命令の文字も1コメントに入るので、そのぶん短く分ける"""
    R, W, n = g["rows"], g["cols"], g["lines"]
    filler = FW_SP * (W - 1) + BLOCK                     # 画面の外(最終行)。全コメントの幅を W 文字にそろえる
    row_txt = []
    for r in range(R):
        idx = np.nonzero(mask[r])[0]
        row_txt.append("" if len(idx) == 0 else "".join(BLOCK if mask[r, c] else FW_SP for c in range(idx[-1] + 1)))

    def build(rs):
        keep = set(rs)
        lines, empty = [], 0
        for r in range(n - 1):
            t = row_txt[r] if (r < R and r in keep) else ""
            if not t:
                empty += 1
                if r == 0:                               # 1行目: 空白として削られない見えない字(点字の空白)
                    t, empty = TOP_MARK, 0
                elif empty >= 3:                         # 空行が3つ続く所には見えない空白を置く
                    t, empty = LINE_MARK, 0
            else:
                empty = 0
                if r == 0:                               # 1行目が空白で始まる: 前に幅0の字(先頭の空白が削られても位置が変わらない)
                    t = ZW_MARK + t
            lines.append(t)
        lines.append(filler)
        return "\n".join(lines)

    def cost(t):
        return len(t) + (t.count("\n") + REPLACE_OVERHEAD if replace else 0)

    out, cur = [], []
    for r in range(R):
        if not row_txt[r]:
            continue
        if cur and cost(build(cur + [r])) > limit:
            out.append(cur)
            cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    res = []
    for rs in out:
        txt = build(rs)
        if cost(txt) > limit:                            # 1行でも入らない(W が大きすぎる)
            continue
        res.append({"text": txt, "chars": len(txt), "a": 0, "b": W, "rows": [rs[0], rs[-1]]})
    return res


def _named_colors(lab, fg, w, named, k, col=None, dither=False):
    """色名だけで塗る。各マスをいちばん近い色名にし、目立ち度で重みを付けた面積の大きい k 色を残して塗り直す。
    black は縁取りが白くなり、小さいマスでは白い格子に見えるので描かない(動画の背景を見せる)。
    dither: 基本色しか使えないので、近い2色を細かく混ぜて(誤差拡散)中間の色に見せる。色の層とコメントが増える。"""
    names = list(named)
    rgbs = np.array([core.color_rgb(n) for n in names], float)
    empty = [i for i, n in enumerate(names) if n == "black"]
    for i in empty:                                      # black = 描かない = 動画の背景の色
        rgbs[i] = ca_fit.VIEW_BG
    cen = ca_fit.rgb2lab(rgbs)
    d = ((lab[..., None, :] - cen[None, None]) ** 2).sum(axis=3)
    near = np.where(fg, d.argmin(axis=2), -1)
    score = np.array([w[near == i].sum() for i in range(len(names))])
    order = [i for i in np.argsort(-score) if score[i] > 0]
    if dither and col is not None:                       # 混ぜるときは、いちばん近い色にならない色も混ぜる相手として使う
        order += [i for i in _mix_rank(col, fg, rgbs, cen) if i not in order]
    keep = order[:max(1, k)]
    if dither and col is not None:
        idx = _diffuse(col, fg, rgbs, cen, keep)
    else:
        idx = np.where(fg, np.array(keep)[d[..., keep].argmin(axis=2)], -1)
    for i in empty:
        idx[idx == i] = -1
    used = sorted(set(int(v) for v in np.unique(idx) if v >= 0))
    remap = np.full(len(names), -1)
    remap[used] = np.arange(len(used))
    idx = np.where(idx >= 0, remap[np.maximum(idx, 0)], -1)
    return idx, cen[used], rgbs[used], [names[i] for i in used]


def _mix_rank(col, fg, rgbs, cen):
    """混ぜる相手として役に立つ順(各マスで2番目に近い色になる回数の多い順)。"""
    lab = ca_fit.rgb2lab(col[fg])
    d = ((lab[:, None] - cen[None]) ** 2).sum(axis=2)
    second = np.argsort(d, axis=1)[:, 1]
    cnt = np.bincount(second, minlength=len(cen))
    return [int(i) for i in np.argsort(-cnt) if cnt[i] > 0]


def _diffuse(col, fg, rgbs, cen, keep):
    """誤差拡散(Floyd-Steinberg・往復)。絵の部分(fg)の中だけで誤差を回す。"""
    R, W = fg.shape
    work = col.astype(np.float64).copy()
    pal = rgbs[keep]
    palab = cen[keep]
    keep = np.array(keep)
    idx = np.full((R, W), -1)
    for y in range(R):
        xs = range(W) if y % 2 == 0 else range(W - 1, -1, -1)
        dx = 1 if y % 2 == 0 else -1
        for x in xs:
            if not fg[y, x]:
                continue
            v = np.clip(work[y, x], 0, 255)
            lv = ca_fit.rgb2lab(v[None])[0]
            j = int(((palab - lv) ** 2).sum(axis=1).argmin())
            idx[y, x] = keep[j]
            e = (v - pal[j]) * DITHER[0]
            for ox, oy, f in ((dx, 0, 7 / 16), (-dx, 1, 3 / 16), (0, 1, 5 / 16), (dx, 1, 1 / 16)):
                xx, yy = x + ox, y + oy
                if 0 <= xx < W and yy < R and fg[yy, xx]:
                    work[yy, xx] += e * f
    return idx


DITHER = [0.75]         # 誤差拡散の強さ(1 = 全部。下げると粒が減り、色の再現は少し落ちる)
REF_W = 264            # 1行の文字数が違う結果を比べるときの物差し(いちばん細かいマス目)


def fair_score(img, canvas, size, full, bg_level, bg_mode, _cache={}):
    """マス目の細かさが違う結果を、同じ細かいマス目(REF_W 列)の元画像と比べた再現度。"""
    key = (id(img), size, full, bg_level, bg_mode)
    if key not in _cache:
        _cache.clear()
        g = geometry(size, REF_W, full)
        col, fg = _cells(img, g, bg_level, bg_mode)
        _cache[key] = (g, np.where(fg[..., None], col, ca_fit.VIEW_BG), fg)
    g, target, fg = _cache[key]
    pic = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)).resize((REF_W, g["rows"]), Image.NEAREST)
    big = np.asarray(pic).astype(np.float64)
    # 目で見たときの近さ: 少しぼかして比べる(細かく混ぜた色は、離れて見ると中間の色に見える)
    from PIL import ImageFilter
    blur = lambda a: np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5))).astype(np.float64)
    return ca_fit.measure(blur(big)[fg][None], blur(target)[fg][None])


def convert_hires(img, size="medium", W=132, full=True, ncolors=12, bg_level=240, bg_mode="edge", limit=1023,
                  font="gothic", position="shita", replace=False, thrift=1.0, named=None, dither=None):
    """named: 色名の一覧(white, red …)。渡すとカラーコードを使わず、この中の色だけで描く(プレミアムでない人用)。"""
    g = geometry(size, W, full)
    col, fg = _cells(img, g, bg_level, bg_mode)
    lab = ca_fit.rgb2lab(col)
    if not fg.any():
        return {"error": "絵の部分が見つかりません(背景の設定を確かめてください)"}
    w = _saliency(lab, fg)
    if dither is None:
        dither = bool(named)                             # 基本色だけのときは混ぜて中間の色を出す
    if named:
        idx, cen, rgbs, names = _named_colors(lab, fg, w, named, ncolors, col, dither)
    else:
        cen = _palette(lab[fg], w[fg], max(2, ncolors))
        d = ((lab[..., None, :] - cen[None, None]) ** 2).sum(axis=3)
        idx = np.where(fg, d.argmin(axis=2), -1)
        rgbs = ca_fit.lab2rgb(cen)
        names = [ca_fit.to_code(c) for c in rgbs]
    idx = _economize(idx, lab, w, cen, thrift)           # コメント数を減らす(色の悪化が小さい所だけ)
    area = [(idx == i).sum() for i in range(len(names))]
    layers, total = [], 0
    for i in sorted(range(len(names)), key=lambda i: -area[i]):   # 面積の大きい色から(下の層)
        if area[i] == 0:
            continue
        comments = _pack(idx == i, g, limit, replace)
        total += len(comments)
        layers.append({"color": names[i], "comments": comments, "font": font,
                       "command": f"{position} {names[i]} {size} {font} ender {'full' if full else ''}".strip()})
    canvas = np.empty(col.shape)
    canvas[:] = ca_fit.VIEW_BG
    for i, c in enumerate(rgbs):
        canvas[idx == i] = c
    target = np.where(fg[..., None], col, ca_fit.VIEW_BG)
    pic = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    pic = pic.resize((int(W * g["cell_w"] * 2.5), int(g["rows"] * g["cell_h"] * 2.5)), Image.NEAREST)
    buf = io.BytesIO()
    pic.save(buf, "PNG")
    return {"rows": g["rows"], "cols": W, "fixed": g["lines"], "layers": layers, "dropped": 0, "_canvas": canvas,
            "score": ca_fit.measure(canvas[fg][None], target[fg][None]), "engine": "hires", "hires": g,
            "preview": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}
