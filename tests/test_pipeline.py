"""End-to-end check on SYNTHETIC images with a scripted stand-in for the LLM. Not a scientific result."""
import json, sys, tempfile, zipfile, io
from pathlib import Path
from types import SimpleNamespace as NS
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent))
from steelseg import data, train, report
from steelseg.metrics import evaluate
from steelseg.study import Study
from steelseg.agent import parse_arxiv


def fake_pair(rng, n=144):
    h, w = (int(x) for x in rng.integers(120, 141, 2))  # real fields also differ in size
    f = cv2.GaussianBlur(rng.normal(size=(n, n)).astype(np.float32), (0, 0), 5)
    lab = (f > np.quantile(f, rng.uniform(.65, .85))).astype(np.uint8)
    img = np.clip(90 + 60 * lab + rng.normal(0, 22, (n, n)), 0, 255).astype(np.uint8)
    rgb = np.array([(62, 38, 168), (20, 190, 184)], np.uint8)[lab]
    rgb[:4, :4] = (249, 251, 21)
    return img[:h, :w], rgb[:h, :w]


def make_zip(path, rng):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as z:
        for part, ids in (("training", range(26)), ("testing", range(30, 37))):
            for i in ids:
                a, b = fake_pair(rng)
                for d, x in (("input", a), ("output", b[:, :, ::-1])):
                    z.writestr(f"nnU_Net/data/{part}/{d}/{i}.png", cv2.imencode(".png", x)[1].tobytes())
        z.writestr("nnU_Net/data/testing/input/Thumbs.db", b"x")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr("Microstructure_Segmetation/0_nnU_Net/nnU_Net.zip", inner.getvalue())


CODE = """import torch.nn as nn
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 16, 5, padding=2), nn.BatchNorm2d(16), nn.ReLU(), nn.Conv2d(16, 1, 5, padding=2))
    def forward(self, x): return self.f(x)
"""
ATOM = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2401.01147v3</id><title>A
 title</title><summary>Text</summary></entry></feed>"""


class FakeClient:
    """Returns scripted JSON, including one invalid proposal, to exercise the repair path."""
    def __init__(self): self.messages, self.n, self.images = self, 0, 0

    def create(self, model, max_tokens, system, messages):
        p = messages[0]["content"]
        if isinstance(p, list):
            self.images += 1
            p = p[1]["text"]
        self.n += 1
        c = dict(train.B0, arch="unet", loss="ce_dice", crop=256, batch=4, lr=1e-3 + self.n * 1e-5)
        if "Choose the LLM" in p: r = dict(routes=dict(triage="claude-haiku-5-5", propose="made-up"), why="test")
        elif "Pick the 2 to 5" in p: r = dict(cards=["L1", "L99"], query="small island recall", why="x")
        elif "What limits" in p: r = dict(diagnosis="underfit", evidence=[], avoid=[])
        elif "Problems:" in p: r = dict(hypothesis="h", cards=["L8"], predicted_val_miou=.8, config=c)
        else: r = dict(hypothesis="h", cards=["L8", "L77"], predicted_val_miou=.8, config=dict(c, crop=300) if self.n < 5 else dict(c, arch="custom", custom_code=CODE) if "claude-opus" in model and self.n > 10 else c)
        return NS(content=[NS(type="text", text="```json\n" + json.dumps(r) + "\n```")], usage=NS(input_tokens=1000, output_tokens=200))


def check_split(d):
    """Overlapping fields stay together, test overlaps are excluded, 1 px mismatches are cropped, bad masks are dropped."""
    rng = np.random.default_rng(3)
    def field(n):
        f = cv2.GaussianBlur(rng.normal(size=(n, n)).astype(np.float32), (0, 0), 6)
        lab = (f > np.quantile(f, .75)).astype(np.uint8)
        return lab, 90 + 60 * lab + 12 * cv2.GaussianBlur(rng.normal(size=(n, n)).astype(np.float32), (0, 0), 1)
    def put(part, name, lab, im, cut=0):
        im = np.clip(im + rng.normal(0, 8, im.shape), 0, 255).astype(np.uint8)
        rgb = np.array([(168, 38, 62), (184, 190, 20)], np.uint8)[lab]
        for k, x in (("input", im), ("output", rgb[cut:])):
            p = d / "ov" / part / k
            p.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p / f"{name}.png"), x)
    for i in range(30):
        lab, im = field(256)
        put("training", f"u{i}", lab, im, cut={0: 1, 1: 60}.get(i, 0))
    for i in range(4):  # four larger areas, two overlapping fields each (about a third shared)
        lab, im = field(420)
        put("training", f"p{i}a", lab[:256, :256], im[:256, :256])
        put("training" if i else "testing", f"p{i}b", lab[60:316, 120:376], im[60:316, 120:376])
    s, man = data.load(d / "ov", n_val=8)
    n = man["names"]
    assert {(p["a"], p["b"]) for p in man["overlap"]["pairs"]} == {(f"p{i}a", f"p{i}b") for i in range(4)}, man["overlap"]
    assert len(n["val"]) == 8 and n["test"] == ["p0b"] and "p0a" not in n["train"] + n["val"]
    assert all((f"p{i}a" in n["val"]) == (f"p{i}b" in n["val"]) for i in (1, 2, 3))
    assert "u0" in n["train"] + n["val"] and "u1" not in n["train"] + n["val"]
    assert data.audit_overlap(s)["n_suspect"] == 0
    print("split checks passed:", man["counts"], man["notes"])


def main():
    rng = np.random.default_rng(0)
    d = Path(tempfile.mkdtemp())
    make_zip(d / "z.zip", rng)
    assert data.extract_pairs(d / "z.zip", d / "raw") == 66
    s, man = data.load(d / "raw", n_val=5)
    assert man["counts"] == dict(val=5, train=21, test=7), man["counts"]
    assert all((r["lab"][:4, :4] == 255).all() for r in s["train"])
    e = evaluate(s["val"], [(r["lab"] == 1).astype(float) for r in s["val"]])
    assert e["miou"] == 1 and e["frac_mae_pp"] == 0
    inv = evaluate(s["val"], [(r["lab"] != 1).astype(float) for r in s["val"]])
    assert inv["miou"] == 0
    train.SPACE["crop"] = [128]  # small images here
    train.SPACE["batch"] = [4, 8]
    train.B0.update(crop=128)
    real, train.SPACE["pretrained"] = train.SPACE["pretrained"], [False]  # no weight download in the test
    FC = FakeClient()
    orig = FC.create
    def create(**k):
        r = orig(**k)
        r.content[0].text = r.content[0].text.replace('"crop": 256', '"crop": 128')
        return r
    FC.create = create
    st = Study(s, d / "out", trials=2, budget_px=40 * 4 * 128 ** 2, client=FC, manifest=man, search=lambda q: parse_arxiv(ATOM))
    (d / "out/ledger_B0.jsonl").write_text(json.dumps(dict(arm="B0", trial=0, config=train.B0, status="failed", error="old")) + "\n")
    st.human(dict(loss="ce_dice"), "test", 3)
    assert len(st.ledger("B0")) == 1 and st.ledger("B0")[0]["status"] == "ok" and st.panel("B1", 1).exists()
    st.human(dict(loss="ce_dice_boundary", fraction_penalty=.5, aug_geometric="d4_scale", aug_intensity=.5, norm="clahe", tta=True), "test", 2)
    st.agent("B2"); st.agent("B3"); st.random()
    fin = st.finalise(seeds=(1, 2))
    print(report.build(st, fin))
    assert all(len(list((d / 'out/phase_maps' / a).rglob('*.png'))) == 28 for a in fin['arms'])
    r = st.ledger("B2")[1]
    assert r["retrieved"][0]["id"] == "arXiv:2401.01147" and FC.images == 4
    b3 = st.ledger("B3")
    assert b3[1]["routes"]["propose"] == "claude-opus-5-5" and "custom" in [x["config"]["arch"] for x in b3]
    for code, ok in ((CODE, True), ("import os\n" + CODE, False), (CODE + "\nopen('x')", False), (CODE.replace("16, 1, 5", "16, 2, 5"), False)):
        assert (not train.check_code(code)) == ok
    assert r["repairs"] == 1 and r["invented_cards"] == [] and r["triaged"] == ["L1"]
    try:
        st.human(dict(lr=2e-3), "late", 1)
        raise SystemExit("trial ran after the test set was opened")
    except RuntimeError:
        pass
    assert data.audit_overlap(s, 128)["n_suspect"] == 0
    s["val"].append(dict(s["train"][0], name="copy"))
    assert data.audit_overlap(s, 128)["n_suspect"] == 1
    check_split(d)
    for arch in train.SPACE["arch"][:-1]:  # every model in the space builds and runs
        for enc in train.SPACE["encoder"]:
            c = dict(train.B0, arch=arch, encoder=enc)
            if not train.validate(c):
                import torch
                assert train.build(c).eval()(torch.zeros(1, 1, 256, 256)).shape == (1, 1, 256, 256), (arch, enc)
            if arch == "plain_unet": break
    print("\nALL CHECKS PASSED (synthetic data) ->", d / "out")


if __name__ == "__main__":
    main()
