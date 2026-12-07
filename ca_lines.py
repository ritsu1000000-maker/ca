"""自由配置の線(トレースAA方式)。

参照CAを拡大すると、髪の線などは ト ー 1 リ ノ ﾉ ｌ | のような普通の文字で、しかも
27px のマス目に縛られず好きな横位置に置かれている。幅の違う文字(全角 27px、半角 7〜14px …)を
並べて位置を細かく調整する、日本語のトレースAAと同じ技法。ここではそれを自動で行う:

  * 文字の幅と形はブラウザが実フォントで測ったもの(glyphs_free.json)を使う
  * 横は 1px を 2 目盛り、縦は 1行を 16 ドットに分けた細かい画像で、元絵の線の位置を求める
  * 1行ごとに「どの文字をどの順に並べるか」を動的計画法で決める(文字数ごとの最良値)。
    行をまたいだ文字数の配分はナップサックで決め、1コメントの文字数制限に収める
  * 1コメントは画面中央揃えなので、最終行(画面外)に全角空白 k 個を置いて幅を k 文字に固定し、
    左端の位置を決める。k を変えて一番よく線を描けるものを選び、コメントを1つずつ増やす(貪欲法)
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

import ca_core as core

U = 2                                   # 1px あたりの横の目盛り数
GS = 16                                 # 1行の縦のドット数
FREE_FILE = Path(__file__).with_name("glyphs_free.json")
NBSP, FW_SP = " ", "　"
# 線として使う文字(参照CAで使われている種類に近いもの)。英字の V L や括弧[]{} は線に見えず汚くなるので使わない
LINE_CHARS = set("／＼｜―ー￣＿ノヽ丿乀〃′´｀トリ亅了フレ乙くへ人入八ハイ∠「」┐┘└┌─│〈〉（）⌒～ｌ"
                 "ﾉｰﾄﾘｲｿﾝｼﾚｸﾍｨ｢｣" "/\\|_-~^'`()<>17l")
LINE_CHARS -= set("〃′´｀'`-~^")   # 点や短いヒゲのような文字は線に見えず、散らかって見えるので使わない
LINE_CHARS -= set("ｨｲｸｼｿﾄﾍﾘﾚﾝイトハフリレ乙了入17")   # 文字(カナ・数字)として読めてしまうものも外す
LINE_CHARS -= {"\\"}   # 半角のバックスラッシュは日本語フォント(游明朝・游ゴシック)では ¥ に見えるので使わない(全角 ＼ は使う)
# 点のような文字(・ . 、 ゛)や r i ! は線に見えず雑音になるので使わない
LINE_FONT = "gothic"        # 線は游ゴシック(線の太さが一定で線らしく見える)。塗りのフォントとは別に指定する


# ---------------------------------------------------------------- 字形
def save_free(free, ua=""):
    out = {}
    for font, sizes in (free or {}).items():
        if font not in ("defont", "gothic", "mincho") or not isinstance(sizes, dict):
            continue
        for size, glyphs in sizes.items():
            if size not in ("big", "medium", "small") or not isinstance(glyphs, dict):
                continue
            g = {}
            for ch, v in glyphs.items():
                try:
                    if len(ch) != 1 or ord(ch) < 0x20:
                        continue
                    w, pad, mw, m = float(v["w"]), float(v["pad"]), int(v["mw"]), v["m"]
                    if not (0 < w < 200 and 0 <= pad < 20 and 0 <= mw < 400 and len(m) == GS * mw):
                        continue
                    g[ch] = {"w": round(w, 3), "pad": pad, "mw": mw, "m": [round(float(x), 3) for x in m]}
                except (KeyError, TypeError, ValueError):
                    continue
            out.setdefault(font, {})[size] = g
    if out:
        FREE_FILE.write_text(json.dumps({"ua": str(ua)[:300], "fonts": out}, ensure_ascii=False), encoding="utf-8")
    return {f: {z: len(g) for z, g in v.items()} for f, v in out.items()}


BLOCK_FREE = set("█▀▄▌▐■▪▬▁▂▃▅▆▇▏▎▍▋▊▉◢◣◤◥●")      # 細部(色の小さな面)用


def load_free(font, size, chars=None):
    """[(文字, 幅px, pad px, mask(16, mw)), ...] と 空白の一覧。無ければ None"""
    font = font if font in ("gothic", "mincho") else "defont"
    try:
        g = json.loads(FREE_FILE.read_text(encoding="utf-8"))["fonts"][font][size]
    except Exception:  # noqa
        return None
    ink, spaces, seen = [], [], []
    for ch, v in g.items():
        if v["mw"] and ch not in (chars or LINE_CHARS):
            continue
        if v["mw"] == 0:
            if ch in (NBSP, FW_SP):
                spaces.append((ch, v["w"]))
            continue
        m = np.clip(np.array(v["m"], np.float32).reshape(GS, v["mw"]), 0, 1)
        if m.sum() < 2:
            continue
        key = (round(v["w"] * U), m)
        if any(k == key[0] and o.shape == m.shape and np.abs(o - m).sum() < 4 for k, o in seen):
            continue                                       # ほぼ同じ形・同じ幅は1つだけ
        seen.append(key)
        ink.append((ch, v["w"], v["pad"], m))
    if len(ink) < 10 or not spaces:
        return None
    return ink, spaces


# ---------------------------------------------------------------- 線の位置
def _box(a, ry, rx):
    """箱型の平均(端は詰める)"""
    c = np.cumsum(np.cumsum(np.pad(a, ((1, 0), (1, 0))), axis=0), axis=1)
    H, W = a.shape
    y0 = np.clip(np.arange(H) - ry, 0, H); y1 = np.clip(np.arange(H) + ry + 1, 0, H)
    x0 = np.clip(np.arange(W) - rx, 0, W); x1 = np.clip(np.arange(W) + rx + 1, 0, W)
    s = c[y1][:, x1] - c[y0][:, x1] - c[y1][:, x0] + c[y0][:, x0]
    return s / ((y1 - y0)[:, None] * (x1 - x0)[None])


def line_map(img, rows, cols, cw, lh, bg_level=240, dark_level=100, rel=0.72):
    """元絵の線(暗い所・周りより暗い所)を、(rows*16, cols*cw*U) の細かい画像で返す。
    真っ黒な線だけでなく、赤い髪の中の暗い赤の線のような「周りより暗い線」も拾う。"""
    rgb = core.to_rgb(img)
    fx, fy = int(round(cols * cw * U)), rows * GS
    px_w, px_h = cols * cw, rows * lh
    k = min(px_w / rgb.width, px_h / rgb.height)
    nw, nh = max(1, round(rgb.width * k / px_w * fx)), max(1, round(rgb.height * k / px_h * fy))
    nw, nh = min(nw, fx), min(nh, fy)
    V = 3                                                  # 縦だけ3倍で測ってから縮める(細い横線を逃さない)
    big = Image.new("RGB", (fx, fy * V), (255, 255, 255))
    big.paste(rgb.resize((nw, nh * V), Image.LANCZOS), ((fx - nw) // 2, ((fy - nh) // 2) * V))
    a = np.asarray(big).astype(np.float64)
    Y = a @ np.array([0.299, 0.587, 0.114])
    local = _box(Y, 8 * V, int(cw * U * 0.6))
    near_white = a.min(axis=2) >= bg_level
    d = ((a.max(axis=2) < dark_level) | ((Y < rel * local) & (Y < 160))) & ~near_white
    d = d.reshape(fy, V, fx).mean(axis=1) >= 0.34
    # 線だけを残す: 太い暗い面(黒髪・影の塗り)は塗りの層に任せ、細い所だけを線とする
    thick = _box(d.astype(np.float64), 1, int(cw * U * 0.12)) > 0.92
    grow = _box(thick.astype(np.float64), 1, int(cw * U * 0.12)) > 0
    return d & ~grow


# ---------------------------------------------------------------- 本体
def _corr_bank(ink, n_fft):
    """各文字マスクのFFT(行ごと)。gain[x] = Σ mask[i,j] * G[i, x - pad + j] を FFT で一度に求めるため。"""
    out = []
    for ch, w, pad, m in ink:
        mm = np.zeros((GS, n_fft))
        mm[:, :m.shape[1]] = m
        out.append((ch, int(round(w * U)), int(round(pad * U)), np.conj(np.fft.rfft(mm, axis=1))))
    return out


def _row_gains(G, bank, n_fft, M):
    """G: (16, P) の得点 → 文字ごとの gain[x] (x = ペン位置, 0..P)。"""
    P = G.shape[1]
    Gp = np.zeros((GS, n_fft))
    Gp[:, M:M + P] = G
    FG = np.fft.rfft(Gp, axis=1)
    res = []
    for ch, wu, po, FM in bank:
        c = np.fft.irfft((FG * FM).sum(axis=0), n=n_fft)    # c[t] = Σ mask[i,j] G[i, t + j - M]
        res.append(c[M - po: M - po + P + 1])               # x = t + po
    return res


def _group(gains, bank, spaces):
    """同じ幅の文字をまとめ、位置ごとの最良の文字と得点にする(空白は得点0)。"""
    groups = {}
    for (ch, wu, po, _), g in zip(bank, gains):
        cur = groups.get(wu)
        if cur is None:
            groups[wu] = [g.copy(), np.full(g.shape, ch, dtype=object)]
        else:
            better = g > cur[0]
            cur[0][better] = g[better]; cur[1][better] = ch
    P1 = len(gains[0])
    for ch, w in spaces:
        wu = int(round(w * U))
        cur = groups.get(wu)
        if cur is None:
            groups[wu] = [np.zeros(P1), np.full(P1, ch, dtype=object)]
        else:
            better = 0 > cur[0]
            cur[0][better] = 0; cur[1][better] = ch
    return [(wu, v[0], v[1]) for wu, v in sorted(groups.items())]


def _row_dp(groups, s, Wu, cmax):
    """窓 [s, s+Wu] の中で、文字数 c ごとの最良の並び。戻り値: best[c], 並びを復元する関数
    (文字幅のグループ全部を1つの配列にまとめ、文字数ごとに1回の配列計算で更新する)"""
    NEG = -1e18
    gs = [(gi, wu, gv) for gi, (wu, gv, gc) in enumerate(groups) if 0 < wu <= Wu]
    if not gs or max(gv[s:s + Wu + 1].max() for _, _, gv in gs) <= 0:
        return _EMPTY_ROW(cmax)                           # この窓で得点の出る文字がない行
    ng, P1 = len(gs), Wu + 1
    p = np.arange(P1)
    src = np.empty((ng, P1), np.int64)                   # 位置 p に置く直前のペン位置 = p - 幅
    GV = np.full((ng, P1), NEG)
    for k, (gi, wu, gv) in enumerate(gs):
        src[k] = np.maximum(p - wu, 0)
        GV[k, wu:] = gv[s:s + Wu - wu + 1]
    gid = np.array([gi for gi, _, _ in gs])
    V = np.full((cmax + 1, P1), NEG)
    V[0, 0] = 0.0
    prv = np.full((cmax + 1, P1), -1, np.int64)
    gsel = np.full((cmax + 1, P1), -1, np.int64)
    cols_ = np.arange(P1)
    for c in range(cmax):
        row = V[c]
        if row.max() <= NEG / 2:
            break
        cand = row[src] + GV                             # (ng, P1)
        k = cand.argmax(axis=0)
        val = cand[k, cols_]
        ok = val > NEG / 2
        V[c + 1] = np.where(ok, val, NEG)
        prv[c + 1] = np.where(ok, src[k, cols_], -1)
        gsel[c + 1] = np.where(ok, gid[k], -1)
    best = V.max(axis=1)
    arg = V.argmax(axis=1)

    def text(c):
        p_, out = int(arg[c]), []
        while c > 0 and p_ > 0:
            gi = gsel[c, p_]
            if gi < 0:
                break
            q = int(prv[c, p_])
            out.append(groups[gi][2][s + q])
            p_, c = q, c - 1
        return "".join(reversed(out))
    return np.maximum(best, NEG), text


def _EMPTY_ROW(cmax):
    return np.zeros(cmax + 1), (lambda c: "")


def _render_row(text, glyphs, P):
    """1行の文字列を細かい画像 (16, P) に描く(行の左端 = 0)。"""
    out = np.zeros((GS, P), np.float32)
    x = 0.0
    for ch in text:
        g = glyphs.get(ch)
        if g is None:
            continue
        w, pad, m = g
        if m is not None:
            x0 = int(round((x - pad) * U))
            a, b = max(0, x0), min(P, x0 + m.shape[1])
            if b > a:
                out[:, a:b] = np.maximum(out[:, a:b], m[:, a - x0:b - x0])
        x += w
    return out


def _plan(row_groups, rows, cols, P, fw, fixed, limit, cap, step=3):
    """1コメント分の最良の配置。戻り値: (得点, k, s, 各行の文字列) または None"""
    best = None
    for k in list(range(cols, 1, -step)) + ([cols - 1] if cols > 2 else []):   # 幅 k 文字の窓(中央揃え)。位置の微調整は文字で行う
        Wu = min(int(round(k * fw * U)), P)               # 窓が画面幅より広くならないように(長いコメントで起きる)
        s = int(round((P - Wu) / 2))
        B = limit - (fixed - 1) - k                         # 改行と最終行の空白を除いた文字数
        if B <= 0:
            continue
        cmax = min(cap, B)
        per = [_row_dp(g, s, Wu, cmax) if g is not None else _EMPTY_ROW(cmax) for g in row_groups]
        # 行ごとの「c文字以下で出せる最良」をナップサックで合計 B 以内に配分
        vals = [np.maximum.accumulate(b) for b, _ in per]
        T = np.zeros(B + 1)
        choice = []
        for v in vals:
            nt = np.full(B + 1, -1e18); ch_ = np.zeros(B + 1, np.int64)
            for c in range(len(v)):
                cand = np.full(B + 1, -1e18)
                cand[c:] = T[:B + 1 - c] + v[c]
                better = cand > nt
                nt[better] = cand[better]; ch_[better] = c
            T = nt; choice.append(ch_)
        total = T[B]
        if best is None or total > best[0]:
            alloc, b = [], B
            for ch_ in reversed(choice):
                c = int(ch_[b]); alloc.append(c); b -= c
            alloc.reverse()
            texts = []
            for (bv, tf), v, c in zip(per, vals, alloc):
                c = int(np.argmax(v[:c + 1])) if c > 0 else 0   # c文字以下で最良になる文字数
                texts.append(tf(c) if c > 0 and bv[c] > 0 else "")
            best = (total, k, s, texts)
    return best


class _Bank:
    def __init__(self, font_glyphs, P):
        self.ink, self.spaces = font_glyphs
        self.P = P
        self.M = max(m.shape[1] for *_, m in self.ink) + 8
        self.n_fft = 1 << int(np.ceil(np.log2(P + 2 * self.M + 8)))
        self.bank = _corr_bank(self.ink, self.n_fft)
        self.glyphs = {ch: (w, pad, m) for ch, w, pad, m in self.ink}
        self.glyphs.update({ch: (w, 0, None) for ch, w in self.spaces})
        self.fw = next((w for ch, w in self.spaces if ch == FW_SP), 27.0)

    def groups(self, G, rows):
        # 得点が正の画素がない行は、どの文字を置いても得をしないので計算しない(None)
        return [_group(_row_gains(G[r * GS:(r + 1) * GS], self.bank, self.n_fft, self.M), self.bank, self.spaces)
                if (G[r * GS:(r + 1) * GS] > 0).any() else None
                for r in range(rows)]

    def draw(self, texts, s, shape):
        drawn = np.zeros(shape, np.float32)
        for r, t in enumerate(texts):
            if t:
                drawn[r * GS:(r + 1) * GS, s:] = np.maximum(drawn[r * GS:(r + 1) * GS, s:],
                                                            _render_row(t, self.glyphs, self.P - s))
        return drawn


def _comment(texts, k, s, rows, cols, cw, fixed, fw):
    lines = texts + [""] * (fixed - rows - 1) + [FW_SP * k]
    text = "\n".join(lines)
    a = int(s / (cw * U)); b = int(np.ceil((s + k * fw * U) / (cw * U)))
    return {"text": text, "chars": len(text), "a": a, "b": min(cols, b)}


def fit_free_lines(dark, rows, cols, cw, fixed, limit, font_glyphs, max_comments=12, min_gain=20.0, cap=24):
    """線のコメントを最大 max_comments 個作る。戻り値: (comments, 細かいマスク)"""
    P = dark.shape[1]
    bk = _Bank(font_glyphs, P)
    near = dark.copy()
    for _ in range(2):
        n2 = near.copy(); n2[:, 1:] |= near[:, :-1]; n2[:, :-1] |= near[:, 1:]; n2[1:] |= near[:-1]; n2[:-1] |= near[1:]
        near = n2
    cov = np.zeros_like(dark)
    canvas = np.zeros(dark.shape, np.float32)
    comments = []
    for _ in range(max_comments):
        G = np.where(dark & ~cov, 1.0, np.where(near, -0.3, -1.2))   # 線の上だけに置く。外れたインクは強く減点
        best = _plan(bk.groups(G, rows), rows, cols, P, bk.fw, fixed, limit, cap, step=5)
        if best is None or best[0] < min_gain:
            break
        total, k, s, texts = best
        drawn = bk.draw(texts, s, dark.shape)
        canvas = np.maximum(canvas, drawn)
        cov |= dark & (drawn > 0.3)
        comments.append(_comment(texts, k, s, rows, cols, cw, fixed, bk.fw))
    return comments, canvas


def _lab(a):
    import ca_fit
    return ca_fit.rgb2lab(a)


def upsample(grid_img, P):
    """エンジンの (rows*16, cols*16[,3]) → 細かい (rows*16, P[,3])(横を最近傍で引き伸ばす)"""
    Q = grid_img.shape[1]
    idx = np.minimum(Q - 1, (np.arange(P) * Q) // P)
    return grid_img[:, idx]


def fit_free_detail(target, canvas, palette, rows, cols, cw, fixed, limit, font_glyphs, max_comments=12,
                    min_gain=400.0, cap=20, out_k=0.33, top_colors=2, weight=None, min_px=2.0):
    """細部(目のハイライト・口・小さな色の面など)を、自由な位置に置く色付きコメントで足す。
    今の見た目と元絵との色差(ΔE)が一番減る「色 x 文字の並び」を1コメントずつ選ぶ(貪欲法)。
    target, canvas: 細かい (rows*16, P, 3)。戻り値: [(色, comment, マスク), ...], 更新後の canvas"""
    P = target.shape[1]
    bk = _Bank(font_glyphs, P)
    tl = _lab(target)
    pal = [(n, np.asarray(rgb, float)) for n, rgb in palette]
    pal_lab = [(n, rgb, _lab(rgb[None, None])[0, 0]) for n, rgb in pal]
    out = []
    cv = canvas.copy()
    for _ in range(max_comments):
        e_now = np.sqrt(((_lab(cv) - tl) ** 2).sum(axis=2))
        cands = []
        for n, rgb, lab in pal_lab:
            G = e_now - np.sqrt(((tl - lab) ** 2).sum(axis=2))
            if weight is not None:                       # 目・口など目立つ所の改善を重く見る
                G = G * weight
            cands.append((np.maximum(G, 0).sum(), n, rgb, G))
        cands.sort(key=lambda t: -t[0])
        best = None
        for _, n, rgb, G in cands[:top_colors]:
            b = _plan(bk.groups(G, rows), rows, cols, P, bk.fw, fixed, limit, cap, step=9)
            if b and (best is None or b[0] > best[0][0]):
                best = (b, n, rgb)
        if best is None or best[0][0] < min_gain:
            break
        (total, k, s, texts), n, rgb = best
        m = bk.draw(texts, s, cv.shape[:2]).astype(np.float64)
        if total / max(1.0, m.sum()) < min_px:           # ほぼ合っている面に重ねるだけ(平らな面に継ぎ目が増える)なら置かない
            break
        if out_k:                                        # 縁取り(塗りの外側が少し暗くなる)
            d = m.copy()
            d[:, 1:] = np.maximum(d[:, 1:], m[:, :-1]); d[:, :-1] = np.maximum(d[:, :-1], m[:, 1:])
            d[1:] = np.maximum(d[1:], m[:-1]); d[:-1] = np.maximum(d[:-1], m[1:])
            cv = cv * (1 - out_k * (d - m)[..., None])
        cv = cv * (1 - m[..., None]) + rgb * m[..., None]
        out.append((n, _comment(texts, k, s, rows, cols, cw, fixed, bk.fw), m))
    return out, cv


def to_grid_mask(fine, cols, cw):
    """細かいマスク (rows*16, cols*cw*U) → エンジンの (rows*16, cols*16)(横を面積で平均)"""
    P = fine.shape[1]
    Q = cols * GS
    es, ed = np.arange(P + 1) / P, np.arange(Q + 1) / Q
    R = np.maximum(0, np.minimum(es[1:, None], ed[None, 1:]) - np.maximum(es[:-1, None], ed[None, :-1]))
    R /= R.sum(axis=0, keepdims=True)
    return fine @ R
