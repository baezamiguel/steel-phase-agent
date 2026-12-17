"""Dataset access, label conversion, split and leakage audit.

Source: Medghalchi et al., Zenodo 10.5281/zenodo.11224127 (CC BY 4.0).
Two layouts are accepted:
  1. prepared benchmark: ROOT/{train,val,test}/{images,masks}/*.png
  2. the original Zenodo zip (training/{input,output}, testing/{input,output})
Labels: 0 ferrite, 1 martensite, 255 ignore (damage and off-palette pixels).
"""
import hashlib, io, json, struct, time, urllib.request, zipfile
from pathlib import Path
import cv2
import numpy as np

URL = "https://zenodo.org/records/11224127/files/Microstructure_Segmetation.zip?download=1"
PALETTE = {(62, 38, 168): 0, (20, 190, 184): 1, (249, 251, 21): 255}
IGNORE, TOL = 255, 40


def _open(url, span, tries=8):
    """One range request, repeated with growing pauses: Zenodo often answers 504 or 429 when it is busy."""
    for k in range(tries):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={span}"}), timeout=120)
            if r.status != 206:
                raise ValueError("server does not support range requests")
            return r.headers, r.read()
        except (OSError, EOFError) as e:
            if k == tries - 1:
                raise
            print(f"  download retry {k + 1}: {e}", flush=True)
            time.sleep(min(60, 5 * 2 ** k))


class RangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests (avoids the 3.7 GB download)."""

    def __init__(self, url, block=1 << 22):
        self.url, self.block, self.pos, self.cache = url, block, 0, {}
        self.size = int(_open(url, "0-0")[0]["Content-Range"].split("/")[1])

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + off
        return self.pos

    def _get(self, i):
        if i not in self.cache:
            if len(self.cache) > 16:
                self.cache.pop(next(iter(self.cache)))
            a = i * self.block
            b = min(a + self.block, self.size) - 1
            d = _open(self.url, f"{a}-{b}")[1]
            if len(d) != b - a + 1:
                d = _open(self.url, f"{a}-{b}")[1]
            self.cache[i] = d
        return self.cache[i]

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        i, o = divmod(self.pos, self.block)
        chunk = self._get(i)[o:o + n]
        buf[:len(chunk)] = chunk
        self.pos += len(chunk)
        return len(chunk)


class SubFile(io.RawIOBase):
    """Window [start, start+size) of another seekable file (a stored inner zip)."""

    def __init__(self, f, start, size):
        self.f, self.start, self.size, self.pos = f, start, size, 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + off
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        self.f.seek(self.start + self.pos)
        d = self.f.read(n)
        buf[:len(d)] = d
        self.pos += len(d)
        return len(d)


def extract_pairs(source, out):
    """Copy only the labelled pairs out of the (outer or inner) zip into OUT."""
    out = Path(out)
    raw = RangeFile(source) if str(source).startswith("http") else open(source, "rb")
    f = io.BufferedReader(raw, 1 << 20) if isinstance(raw, RangeFile) else raw
    z = zipfile.ZipFile(f)
    inner = [i for i in z.infolist() if i.filename.endswith("nnU_Net.zip")]
    if inner:
        i = inner[0]
        if i.compress_type == zipfile.ZIP_STORED:
            f.seek(i.header_offset)
            h = f.read(30)
            n, m = struct.unpack("<HH", h[26:30])
            z = zipfile.ZipFile(io.BufferedReader(SubFile(f, i.header_offset + 30 + n + m, i.file_size), 1 << 20))
        else:
            z = zipfile.ZipFile(io.BytesIO(z.read(i)))
    k = 0
    for i in z.infolist():
        p = i.filename.split("/")
        if len(p) >= 3 and p[-3] in ("training", "testing") and p[-2] in ("input", "output") and p[-1].lower().endswith(".png"):
            d = out / p[-3] / p[-2]
            d.mkdir(parents=True, exist_ok=True)
            (d / Path(p[-1]).name).write_bytes(z.read(i))
            k += 1
    if not k:
        raise RuntimeError("no labelled pairs found in the archive")
    return k


def to_label(rgb):
    """RGB colour mask (or an already-integer mask) -> {0, 1, 255}."""
    if rgb.ndim == 2:
        return np.where(np.isin(rgb, (0, 1)), rgb, IGNORE).astype(np.uint8)
    cols = np.array(list(PALETTE), np.int32)
    d = np.sqrt(((rgb[:, :, None, :].astype(np.int32) - cols) ** 2).sum(-1))
    lab = np.array(list(PALETTE.values()), np.uint8)[d.argmin(-1)]
    lab[d.min(-1) > TOL] = IGNORE
    return lab


def _read(ip, mp):
    img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
    m = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
    if img is None or m is None:
        raise OSError(f"cannot read {ip.name}")
    if m.ndim == 3:
        m = cv2.cvtColor(m[:, :, :3], cv2.COLOR_BGR2RGB)
    note = None
    if img.shape != m.shape[:2]:
        if max(abs(x - y) for x, y in zip(img.shape, m.shape)) > 4:
            raise ValueError(f"image {img.shape} and mask {m.shape[:2]} do not match")
        note = f"{ip.stem}: image {img.shape} and mask {m.shape[:2]} cropped to the common size"
        h, w = (min(x, y) for x, y in zip(img.shape, m.shape))
        img, m = img[:h, :w].copy(), m[:h, :w]
    return dict(name=ip.stem, note=note, img=img, lab=to_label(m), md5=hashlib.md5(img.tobytes()).hexdigest())


def _folder(a, b):
    masks = {p.stem: p for p in Path(b).glob("*.png")}
    out, skipped = [], []
    for p in sorted(Path(a).glob("*.png")):
        try:
            out.append(_read(p, masks[p.stem]))
            if out[-1]["note"]:
                skipped.append(out[-1]["note"])
        except KeyError:
            skipped.append(f"{p.stem}: excluded, it has no mask")
        except (OSError, ValueError) as e:
            skipped.append(f"{p.stem}: excluded, {e}")
    return out, skipped


def load(root, n_val=20, seed=0):
    """Return {'train','val','test'} lists and a manifest describing what was used."""
    root = Path(root)
    notes, overlap = [], None
    if (root / "train" / "images").exists():
        s = {}
        for k in ("train", "val", "test"):
            s[k], sk = _folder(root / k / "images", root / k / "masks")
            notes += sk
        origin = "prepared benchmark split"
    else:
        pool, sk1 = _folder(root / "training/input", root / "training/output")
        test, sk2 = _folder(root / "testing/input", root / "testing/output")
        notes += sk1 + sk2
        seen, uniq = {t["md5"]: t["name"] for t in test}, []
        for r in pool:
            if r["md5"] in seen:
                notes.append(f"dropped {r['name']}: identical image to {seen[r['md5']]}")
                continue
            seen[r["md5"]] = r["name"]
            uniq.append(r)
        # images that share sample area must stay in the same set
        pairs, null = find_overlaps(uniq + test)
        val, bad, n = [], set(), len(uniq)
        G = groups(n + len(test), pairs)
        for g in G:
            if any(i >= n for i in g):
                bad |= {i for i in g if i < n}
        notes += [f"{uniq[i]['name']}: excluded, it shares area with a test image" for i in sorted(bad)]
        for k in np.random.default_rng(seed).permutation(len(G)):
            g = G[k]
            if not (set(g) & bad or any(i >= n for i in g)) and len(val) + len(g) <= n_val:
                val += g
        s = dict(val=[uniq[i] for i in sorted(val)], train=[uniq[i] for i in range(n) if i not in bad and i not in val], test=test)
        origin = f"original Zenodo files; own split by groups of overlapping images (seed {seed})"
        overlap = dict(chance_peak=null, pairs=pairs, group_sizes=sorted((len(g) for g in G if len(g) > 1), reverse=True))
    sizes = {}
    for v in s.values():
        for r in v:
            k = "x".join(map(str, r["lab"].shape))
            sizes[k] = sizes.get(k, 0) + 1
    man = dict(origin=origin, counts={k: len(v) for k, v in s.items()}, notes=notes, sizes=sizes, overlap=overlap,
               names={k: [r["name"] for r in v] for k, v in s.items()},
               ignore_fraction={k: float(np.mean([(r["lab"] == IGNORE).mean() for r in v])) for k, v in s.items()},
               martensite_fraction={k: [round(true_fraction(r["lab"]), 4) for r in v] for k, v in s.items()})
    return s, man


def true_fraction(lab):
    v = lab != IGNORE
    return float((lab[v] == 1).mean()) if v.any() else float("nan")


def _thumb(r, size):
    return cv2.resize(r["img"], (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)


def _spec(a):
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    f = np.fft.rfft2((a - a.mean()) * w)
    return (f / (np.abs(f) + 1e-9)).astype(np.complex64)


def _match(fa, fb, a=None, b=None):
    """Phase-correlation peak; with images, also the correlation of the shared area and its size."""
    n = fa.shape[0]
    c = np.fft.irfft2(fa * np.conj(fb), (n, n))
    k = int(c.argmax())
    peak = float(c.flat[k])
    if a is None:
        return peak, 0.0, 0.0
    best = (-1.0, 0.0)
    for dy in (k // n, k // n - n):
        for dx in (k % n, k % n - n):
            p = a[max(0, dy):n + min(0, dy), max(0, dx):n + min(0, dx)]
            q = b[max(0, -dy):n + min(0, -dy), max(0, -dx):n + min(0, -dx)]
            if p.size >= 0.05 * n * n and p.std() > 0 and q.std() > 0:
                best = max(best, (float(np.corrcoef(p.ravel(), q.ravel())[0, 1]), p.size / n ** 2))
    return peak, best[0], best[1]


def find_overlaps(recs, size=256):
    """Pairs of images that share sample area.

    The chance level is the highest peak found against mirrored images, which cannot overlap. A pair counts when its
    peak is 1.5 times that level, or above that level with a correlation over 0.4 in the shared area.
    Rotated or rescaled copies are not detected.
    """
    th = [_thumb(r, size) for r in recs]
    F = [_spec(t) for t in th]
    M = [_spec(t[:, ::-1]) for t in th]
    rng, n = np.random.default_rng(0), len(recs)
    null = max(_match(F[i], M[j])[0] for i in range(n) for j in rng.choice(n, min(n, 40), replace=False) if i != j)
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            if _match(F[i], F[j])[0] > null:
                p, c, o = _match(F[i], F[j], th[i], th[j])
                if p > 1.5 * null or c > 0.4:
                    out.append(dict(a=recs[i]["name"], b=recs[j]["name"], i=i, j=j, peak=round(p, 4), correlation=round(c, 3), shared_area=round(o, 3)))
    return out, round(null, 4)


def groups(n, pairs):
    g = list(range(n))
    def root(i):
        while g[i] != i:
            i = g[i]
        return i
    for p in pairs:
        g[root(p["i"])] = root(p["j"])
    d = {}
    for i in range(n):
        d.setdefault(root(i), []).append(i)
    return list(d.values())


def audit_overlap(splits, size=256):
    """Overlaps that cross two sets of the split (there should be none)."""
    recs = [dict(r, split=k) for k, v in splits.items() for r in v]
    pairs, null = find_overlaps(recs, size)
    cross = [dict(p, sets=[recs[p["i"]]["split"], recs[p["j"]]["split"]]) for p in pairs if recs[p["i"]]["split"] != recs[p["j"]]["split"]]
    return dict(chance_peak=null, pairs_found=len(pairs), n_suspect=len(cross), crossing=cross)


def save_manifest(man, path):
    Path(path).write_text(json.dumps(man, indent=1))
