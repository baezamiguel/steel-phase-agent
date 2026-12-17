"""Segmentation accuracy, phase-area fraction and error diagnostics. Ignored pixels never count."""
import cv2
import numpy as np
from .data import IGNORE


def confusion(pred, lab):
    v = lab != IGNORE
    p, t = pred[v].astype(bool), lab[v] == 1
    return np.array([(~p & ~t).sum(), (p & ~t).sum(), (~p & t).sum(), (p & t).sum()], float)  # tn fp fn tp


def scores(c):
    tn, fp, fn, tp = c
    def r(a, b): return float(a / b) if b else float("nan")
    iou_f, iou_m = r(tn, tn + fp + fn), r(tp, tp + fp + fn)
    return dict(miou=(iou_f + iou_m) / 2, iou_ferrite=iou_f, iou_martensite=iou_m,
                dice_martensite=r(2 * tp, 2 * tp + fp + fn), accuracy=r(tn + tp, c.sum()),
                precision=r(tp, tp + fp), recall=r(tp, tp + fn))


def near_interface(lab, r=3):
    m = (lab == 1).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(m, k) != cv2.erode(m, k)


SMALL_PX = 200  # about 0.2 square micrometres at 31.25 nm per pixel


def small_islands(lab, pred):
    """(found, total) for small labelled martensite islands; found = at least half of the pixels predicted."""
    n, cc, st, _ = cv2.connectedComponentsWithStats((lab == 1).astype(np.uint8), connectivity=8)
    if n < 2:
        return 0, 0
    hit = np.bincount(cc.ravel(), weights=pred.ravel().astype(float), minlength=n)[1:]
    area = st[1:, cv2.CC_STAT_AREA]
    s = (area < SMALL_PX) & (area >= 10)
    return int((hit[s] >= area[s] / 2).sum()), int(s.sum())


def evaluate(records, probs, thr=0.5):
    """Pooled and per-image scores. Fractions are martensite area / (martensite + ferrite) area."""
    rows, tot, eb, e, sf, sn = [], np.zeros(4), 0, 0, 0, 0
    for r, p in zip(records, probs):
        lab, pred = r["lab"], p > thr
        v = lab != IGNORE
        c = confusion(pred, lab)
        tot += c
        wrong = v & (pred != (lab == 1))
        eb += (wrong & near_interface(lab)).sum()
        e += wrong.sum()
        a, b = small_islands(lab, pred)
        sf, sn = sf + a, sn + b
        t = float((lab[v] == 1).mean())
        rows.append(dict(name=r["name"], **scores(c), frac_true=t, frac_pred=float(pred[v].mean()),
                         frac_prob=float(p[v].mean())))
    d = np.array([x["frac_pred"] - x["frac_true"] for x in rows])
    q = np.array([x["frac_prob"] - x["frac_true"] for x in rows])
    return dict(**scores(tot), frac_mae_pp=float(100 * np.abs(d).mean()), frac_bias_pp=float(100 * d.mean()),
                frac_prob_mae_pp=float(100 * np.abs(q).mean()), frac_prob_bias_pp=float(100 * q.mean()),
                small_island_recall=float(sf / sn) if sn else float('nan'), small_islands=sn,
                error_share_near_interface=float(eb / e) if e else 0.0, per_image=rows)


def paired_bootstrap(a, b, key="miou", n=10000, seed=0):
    """CI of mean(a-b) over images: a, b are per-image rows already averaged over seeds."""
    d = np.array([x[key] - y[key] for x, y in zip(a, b)])
    m = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return dict(diff=float(d.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)),
                wins=int((d > 0).sum()), n=len(d))


def _overlap_correlation(A, B, M, sa, sb):
    """Grey-level correlation over the pixels that both images really cover."""
    n, f = A.shape[0], cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    va, vb = np.zeros((n, n), np.uint8), np.zeros((n, n), np.uint8)
    va[:sa[0], :sa[1]] = 1; vb[:sb[0], :sb[1]] = 1
    v = (va & cv2.warpAffine(vb, M, (n, n), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)) > 0
    return float(np.corrcoef(A[v], cv2.warpAffine(B, M, (n, n), flags=f)[v])[0, 1]) if v.sum() > .05 * n * n else -1.0


def label_agreement(a, b):
    """Compare two labels of the same sample area, drawn on two overlapping images.

    Image b is registered to image a (shift, then affine refinement on the grey levels) and its label is carried along.
    This measures how reproducible the labels are. It is not a strict ceiling for a model: a prediction close to the
    average of two imperfect labels can agree with each of them better than they agree with each other.
    Read a pair only if image_correlation is high; otherwise the registration failed.
    """
    n = max(*a["img"].shape, *b["img"].shape)
    def pad(x, v): return cv2.copyMakeBorder(x, 0, n - x.shape[0], 0, n - x.shape[1], cv2.BORDER_CONSTANT, value=v)
    A, B = (cv2.GaussianBlur(pad(r["img"], int(r["img"].mean())), (0, 0), 1.5).astype(np.float32) for r in (a, b))
    la, lb = pad(a["lab"], IGNORE), pad(b["lab"], IGNORE)
    h = n // 2  # the shift is found at half size, where noise is lower
    w = np.outer(np.hanning(h), np.hanning(h))
    f, g = (np.fft.rfft2((x - x.mean()) * w) for x in (cv2.resize(pad(r["img"], int(r["img"].mean())), (h, h), interpolation=cv2.INTER_AREA).astype(np.float32) for r in (a, b)))
    c = f * np.conj(g)
    k = int(np.fft.irfft2(c / (np.abs(c) + 1e-9), (h, h)).argmax())
    best = None
    for dy in (2 * (k // h), 2 * (k // h - h)):
        for dx in (2 * (k % h), 2 * (k % h - h)):
            if (n - abs(dy)) * (n - abs(dx)) < .05 * n * n:
                continue
            M = np.array([[1, 0, -dx], [0, 1, -dy]], np.float32)  # position in b of a point in a
            for mode in (None, cv2.MOTION_TRANSLATION, cv2.MOTION_EUCLIDEAN, cv2.MOTION_AFFINE):  # refine step by step
                if mode is not None:
                    try:
                        M = cv2.findTransformECC(A, B, M.copy(), mode, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)[1]
                    except cv2.error:
                        continue
                cc = _overlap_correlation(A, B, M, a["img"].shape, b["img"].shape)
                if best is None or cc > best[0]:
                    best = (cc, M.copy())
    if best is None:
        return None
    cc, M = best
    wl = cv2.warpAffine(lb, M, (n, n), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)
    v = (la != IGNORE) & (wl != IGNORE)
    if v.sum() < 1000:
        return None
    s = scores(confusion(wl == 1, np.where(v, la, IGNORE)))
    return dict(a=a["name"], b=b["name"], image_correlation=round(float(cc), 3), shared_pixels=int(v.sum()), label_miou=round(s["miou"], 4),
                label_accuracy=round(s["accuracy"], 4), fraction_difference_pp=round(100 * abs(float((la[v] == 1).mean() - (wl[v] == 1).mean())), 2))
