"""One experiment = one JSON config, trained on a fixed budget of training pixels."""
import ast, math, random, time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .data import IGNORE
from .metrics import evaluate, confusion, scores

SPACE = dict(
    arch=["plain_unet", "unet", "unetplusplus", "fpn", "deeplabv3plus", "custom"],
    encoder=["resnet18", "resnet34", "resnet50", "efficientnet-b0", "mit_b0"],
    pretrained=[True, False],
    loss=["ce", "dice", "ce_dice", "focal_dice", "ce_boundary", "ce_dice_boundary"],
    martensite_weight=(0.5, 4.0),
    fraction_penalty=(0.0, 2.0),
    lr=(1e-5, 1e-2),
    weight_decay=(0.0, 0.1),
    batch=[4, 8, 16],
    crop=[256, 384, 512],
    norm=["fixed", "zscore", "clahe"],
    aug_geometric=["none", "flips", "d4", "d4_scale"],
    aug_intensity=(0.0, 1.0),
    tta=[True, False],
)
B0 = dict(arch="plain_unet", encoder="resnet18", pretrained=False, loss="ce", martensite_weight=1.0,
          fraction_penalty=0.0, lr=1e-3, weight_decay=1e-4, batch=8, crop=384, norm="fixed",
          aug_geometric="flips", aug_intensity=0.0, tta=False)
MAX_SECONDS = 1500  # a run slower than this is stopped and logged as failed, in every arm
BUDGET_PX = 800 * 8 * 384 ** 2  # same for every trial of every arm: about 25 passes over 143 images


def validate(cfg):
    """Return a list of problems; an empty list means the config can run."""
    bad = [f"missing key: {k}" for k in SPACE if k not in cfg] + [f"unknown key: {k}" for k in cfg if k not in SPACE and k != "custom_code"]
    for k, s in SPACE.items():
        if k not in cfg:
            continue
        v = cfg[k]
        if isinstance(s, tuple):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not s[0] <= v <= s[1]:
                bad.append(f"{k}={v!r} must be a number in [{s[0]}, {s[1]}]")
        elif not any(type(v) is type(o) and v == o for o in s):
            bad.append(f"{k}={v!r} must be one of {s}")
    if cfg.get("encoder") == "mit_b0" and cfg.get("arch") in ("unetplusplus", "deeplabv3plus"):
        bad.append("mit_b0 only works with unet or fpn here")
    if cfg.get("arch") == "custom":
        bad += check_code(cfg.get("custom_code"))
    elif cfg.get("custom_code"):
        bad.append("custom_code is only allowed with arch='custom'")
    return bad


BANNED = {"open", "exec", "eval", "compile", "input", "globals", "locals", "vars", "getattr", "setattr", "delattr", "breakpoint",
          "load", "save", "hub", "os", "sys", "subprocess", "distributed", "multiprocessing", "jit", "package", "serialization"}


def make_custom(code):
    ns = {}
    exec(code, ns)
    return ns["Net"]()


def check_code(code):
    """Agent-written models may only import torch and math, and must map (B,1,H,W) to (B,1,H,W) logits."""
    if not isinstance(code, str) or not code.strip():
        return ["arch='custom' needs custom_code"]
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"custom_code syntax error: {e}"]
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            if any(x not in ("torch", "torch.nn", "torch.nn.functional", "math") for x in names):
                return [f"custom_code may only import torch, torch.nn, torch.nn.functional and math, not {names}"]
            if isinstance(n, ast.ImportFrom) and any(a.name in BANNED or a.name == "*" for a in n.names):
                return ["custom_code imports a name that is not allowed"]
        name = n.id if isinstance(n, ast.Name) else n.attr if isinstance(n, ast.Attribute) else None
        if name in BANNED or (name and name.startswith("__") and name != "__init__"):
            return [f"custom_code uses {name!r}, which is not allowed"]
    try:
        net = make_custom(code).eval()
        m = sum(p.numel() for p in net.parameters()) / 1e6
        if m > 60:
            return [f"custom model has {m:.0f} M parameters; the limit is 60 M"]
        with torch.no_grad():
            s = tuple(net(torch.zeros(1, 1, 256, 256)).shape)
        return [] if s == (1, 1, 256, 256) else [f"custom model returned shape {s}, expected (1, 1, 256, 256)"]
    except Exception as e:
        return [f"custom model failed: {type(e).__name__}: {str(e)[:300]}"]


class PlainUNet(nn.Module):
    def __init__(self, w=32, depth=4):
        super().__init__()
        def block(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                                              nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
        c = [w * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList(block(a, b) for a, b in zip([1] + c[:-1], c))
        self.up = nn.ModuleList(nn.ConvTranspose2d(c[i + 1], c[i], 2, 2) for i in reversed(range(depth)))
        self.dec = nn.ModuleList(block(2 * c[i], c[i]) for i in reversed(range(depth)))
        self.out = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        s = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            s.append(x)
        x = s.pop()
        for u, d in zip(self.up, self.dec):
            x = d(torch.cat([u(x), s.pop()], 1))
        return self.out(x)


def build(cfg):
    if cfg["arch"] == "plain_unet":
        return PlainUNet()
    if cfg["arch"] == "custom":
        return make_custom(cfg["custom_code"])
    import segmentation_models_pytorch as smp
    cls = dict(unet=smp.Unet, unetplusplus=smp.UnetPlusPlus, fpn=smp.FPN, deeplabv3plus=smp.DeepLabV3Plus)[cfg["arch"]]
    ch = 3 if cfg["encoder"] == "mit_b0" else 1
    net = cls(cfg["encoder"], encoder_weights="imagenet" if cfg["pretrained"] else None, in_channels=ch, classes=1)
    return net if ch == 1 else nn.Sequential(Repeat3(), net)


class Repeat3(nn.Module):
    def forward(self, x): return x.repeat(1, 3, 1, 1)


def normalise(img, how):
    if how == "clahe":
        img = cv2.createCLAHE(2.0, (8, 8)).apply(img)
    x = img.astype(np.float32) / 255
    return (x - x.mean()) / (x.std() + 1e-6) if how == "zscore" else (x - 0.45) / 0.225


def signed_distance(lab):
    m = (lab == 1).astype(np.uint8)
    d = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) - cv2.distanceTransform(m, cv2.DIST_L2, 5)
    return np.clip(d, -20, 20).astype(np.float32) / 20


def sample(rec, cfg, rng):
    """Random crop with the configured augmentation: image, label and distance map stay aligned."""
    c, g = cfg["crop"], cfg["aug_geometric"]
    H, W = rec["lab"].shape
    s = int(round(c * (rng.uniform(0.75, 1.33) if g == "d4_scale" else 1)))
    s = min(s, H, W)
    y, x = rng.integers(0, H - s + 1), rng.integers(0, W - s + 1)
    im, la, di = (rec[k][y:y + s, x:x + s] for k in ("x", "lab", "dist"))
    if s != c:
        im, di = (cv2.resize(a, (c, c), interpolation=cv2.INTER_LINEAR) for a in (im, di))
        la = cv2.resize(la, (c, c), interpolation=cv2.INTER_NEAREST)
    if g != "none":
        k = int(rng.integers(4)) if g != "flips" else 0
        fl, fu = rng.random() < .5, rng.random() < .5
        def t(a):
            a = np.rot90(a, k)
            a = a[:, ::-1] if fl else a
            return a[::-1] if fu else a
        im, la, di = t(im), t(la), t(di)
    a = cfg["aug_intensity"]
    if a > 0:
        im = im * (1 + a * rng.uniform(-.4, .4)) + a * rng.uniform(-.4, .4)
        if rng.random() < .5:
            im = cv2.GaussianBlur(np.ascontiguousarray(im, np.float32), (0, 0), 0.3 + a * rng.random())
        im = im + rng.normal(0, a * .15 * rng.random(), im.shape)
    return np.ascontiguousarray(im, np.float32), np.ascontiguousarray(la), np.ascontiguousarray(di, np.float32)


def loss_fn(z, lab, dist, cfg):
    z, v = z[:, 0].float(), (lab != IGNORE).float()
    t = (lab == 1).float()
    p, L, n = torch.sigmoid(z), cfg["loss"], v.sum().clamp(min=1)
    w = v * (1 + (cfg["martensite_weight"] - 1) * t)
    ce = F.binary_cross_entropy_with_logits(z, t, reduction="none")
    out = 0.0
    if L.startswith("ce"):
        out = out + (ce * w).sum() / w.sum().clamp(min=1)
    if "focal" in L:
        out = out + (ce * w * (1 - torch.exp(-ce)) ** 2).sum() / w.sum().clamp(min=1)
    if "dice" in L:
        out = out + 1 - (2 * (p * t * v).sum() + 1) / ((p * v).sum() + (t * v).sum() + 1)
    if "boundary" in L:
        out = out + (p * dist * v).sum() / n
    if cfg["fraction_penalty"] > 0:
        a, b, m = (p * v).sum((1, 2)), (t * v).sum((1, 2)), v.sum((1, 2)).clamp(min=1)
        out = out + cfg["fraction_penalty"] * ((a - b).abs() / m).mean()
    return out


@torch.no_grad()
def predict(net, recs, cfg, dev):
    net.eval()
    out = []
    for r in recs:
        x = r["x"] if "x" in r else normalise(r["img"], cfg["norm"])
        H, W = x.shape
        x = np.pad(x, ((0, -H % 32), (0, -W % 32)), mode="reflect")
        x = torch.from_numpy(np.ascontiguousarray(x))[None, None].to(dev)
        ps = []
        for k in range(4 if cfg["tta"] else 1):
            for f in ((0, 1) if cfg["tta"] else (0,)):
                y = torch.rot90(x, k, (2, 3))
                y = y.flip(3) if f else y
                with torch.autocast(dev, enabled=dev == "cuda"):
                    q = torch.sigmoid(net(y).float())
                ps.append(torch.rot90(q.flip(3) if f else q, -k, (2, 3)))
        out.append(torch.stack(ps).mean(0)[0, 0, :H, :W].cpu().numpy())
    return out


def run(cfg, splits, seed=0, budget_px=BUDGET_PX, on=("val",), keep=False):
    """Train once and evaluate. The last weights are used: no checkpoint is picked on validation."""
    bad = validate(cfg)
    if bad:
        raise ValueError("; ".join(bad))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(seed)
    tr = [dict(x=normalise(r["img"], cfg["norm"]), lab=r["lab"], dist=signed_distance(r["lab"]), name=r["name"])
          for r in splits["train"]]
    net = build(cfg).to(dev)
    steps = max(1, round(budget_px / (cfg["batch"] * cfg["crop"] ** 2)))
    opt = torch.optim.AdamW(net.parameters(), cfg["lr"], weight_decay=cfg["weight_decay"])
    warm = max(1, steps // 20)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i + 1) / warm, .5 * (1 + math.cos(math.pi * i / steps)) + 1e-3))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    t0, curve, order = time.time(), [], []
    net.train()
    for i in range(steps):
        while len(order) < cfg["batch"]:
            order += list(rng.permutation(len(tr)))
        b = [sample(tr[order.pop(0)], cfg, rng) for _ in range(cfg["batch"])]
        x, y, d = (torch.from_numpy(np.stack(q)).to(dev) for q in zip(*b))
        with torch.autocast(dev, enabled=dev == "cuda"):
            z = net(x[:, None])
        loss = loss_fn(z, y, d, cfg)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss became {loss.item()} at step {i}")
        if time.time() - t0 > MAX_SECONDS:
            raise RuntimeError(f"stopped after {MAX_SECONDS} s at step {i} of {steps}: model too slow")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        scaler.step(opt); scaler.update(); sch.step()
        if i % max(1, steps // 10) == 0 or i == steps - 1:
            curve.append([i, round(float(loss.detach()), 4)])
    secs = time.time() - t0
    sub = tr[:: max(1, len(tr) // 20)][:20]
    c = sum(confusion(p > .5, r["lab"]) for p, r in zip(predict(net, sub, dict(cfg, tta=False), dev), sub))
    res = dict(config=cfg, seed=seed, steps=steps, train_seconds=round(secs, 1), device=dev,
               parameters_m=round(sum(p.numel() for p in net.parameters()) / 1e6, 2),
               loss_curve=curve, train_miou=scores(c)["miou"])
    maps = {}
    for k in on:
        t1 = time.time()
        maps[k] = predict(net, splits[k], cfg, dev)
        res[k] = evaluate(splits[k], maps[k])
        res[k]["seconds_per_image"] = round((time.time() - t1) / max(1, len(splits[k])), 4)
    return (res, maps, net) if keep else res
