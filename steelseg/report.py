"""Tables and figures, built only from the files written by the study."""
import json
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
from .data import IGNORE

NAMES = dict(B0="B0 baseline", B1="B1 researcher", B2="B2 one LLM", B3="B3 routed LLMs", R="Random search")
COL = dict(B0="#6b7280", B1="#b45309", B2="#1d4ed8", B3="#0f766e", R="#a3a3a3")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def error_map(p, lab):
    h, v, t = np.full((*lab.shape, 3), 235, np.uint8), lab != IGNORE, lab == 1
    h[p & t] = (20, 110, 160); h[v & p & ~t] = (200, 50, 40); h[v & ~p & t] = (240, 140, 60)
    return h


def label_map(lab):
    g = np.full((*lab.shape, 3), 235, np.uint8)
    g[lab == 1] = (20, 110, 160); g[lab == IGNORE] = (240, 200, 60)
    return g


def panel(recs, probs, rows, path, n=2):
    """SEM, label and error map of the n validation images with the lowest mean IoU."""
    out = []
    for i in np.argsort([r["miou"] for r in rows])[:n]:
        lab = recs[i]["lab"]
        out.append(np.hstack([np.repeat(recs[i]["img"][:, :, None], 3, 2), label_map(lab), error_map(probs[i] > .5, lab)]))
    w = max(o.shape[1] for o in out)  # fields differ by a few pixels in size
    out = [np.pad(o, ((0, 6), (0, w - o.shape[1]), (0, 0)), constant_values=255) for o in out]
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(out), cv2.COLOR_RGB2BGR))


def effort(study, arm):
    L = study.ledger(arm)[1:]
    f = study.out / "llm_calls.jsonl"
    calls = [c for c in map(json.loads, f.read_text().splitlines()) if c["arm"] == arm] if f.exists() else []
    return dict(human_min=sum(r.get("active_minutes", 0) for r in L), gpu_min=sum(r["wall_seconds"] for r in L) / 60,
                calls=len(calls), tok_in=sum(c["input_tokens"] for c in calls), tok_out=sum(c["output_tokens"] for c in calls),
                usd=sum(c["usd"] for c in calls), llm_min=sum(c["seconds"] for c in calls) / 60,
                failed=sum(r["status"] != "ok" for r in L), repairs=sum(r.get("repairs", 0) for r in L))


def table(study, final):
    rows = []
    for a, v in final["arms"].items():
        T = [r["test"] for r in v["runs"]]
        def ms(k): return np.mean([t[k] for t in T]), np.std([t[k] for t in T], ddof=1) if len(T) > 1 else 0.0
        rows.append(dict(arm=a, search_val=v["search_val_miou"], miou=ms("miou"), iou_m=ms("iou_martensite"), acc=ms("accuracy"),
                         frac=ms("frac_mae_pp"), bias=ms("frac_bias_pp"), frac_prob=ms("frac_prob_mae_pp"), iou_f=ms("iou_ferrite"), prec=ms("precision"), rec=ms("recall"), small=ms("small_island_recall"), **effort(study, a)))
    o = final["otsu"]
    md = ["| Arm | Val mIoU (search) | Test mIoU | Martensite IoU | Pixel accuracy | Fraction error (pp) | Fraction bias (pp) | Hands-on (min) | Search compute (min) | LLM calls | Tokens in / out | LLM cost (USD) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|",
          f"| Otsu threshold | - | {o['miou']:.3f} | {o['iou_martensite']:.3f} | {o['accuracy']:.3f} | {o['frac_mae_pp']:.2f} | {o['frac_bias_pp']:+.2f} | - | - | - | - | - |"]
    for r in rows:
        def f(k, d=3, s=""): return f"{r[k][0]:{s}.{d}f} ± {r[k][1]:.{d}f}"
        md.append(f"| {NAMES[r['arm']]} | {r['search_val']:.3f} | {f('miou')} | {f('iou_m')} | {f('acc')} | {f('frac', 2)} | {f('bias', 2, '+')} | "
                  f"{r['human_min']:.0f} | {r['gpu_min']:.0f} | {r['calls']} | {r['tok_in']:,} / {r['tok_out']:,} | {r['usd']:.3f} |")
    md += ["", "| Arm | Ferrite IoU | Martensite precision | Martensite recall | Small islands found | Fraction error from probabilities (pp) |", "|---|---|---|---|---|---|"]
    for r in rows:
        def f(k, d=3): return f"{r[k][0]:.{d}f} ± {r[k][1]:.{d}f}"
        md.append(f"| {NAMES[r['arm']]} | {f('iou_f')} | {f('prec')} | {f('rec')} | {f('small')} | {f('frac_prob', 2)} |")
    return rows, "\n".join(md)


def figures(study, final):
    out = study.out / "figures"
    out.mkdir(exist_ok=True)
    arms = list(final["arms"])
    # 1. search progress
    fig, ax = plt.subplots(figsize=(5.2, 3.4), layout="constrained")
    for a in [x for x in arms if x != "B0"]:
        y = [r["result"]["val"]["miou"] if r["status"] == "ok" else np.nan for r in study.ledger(a)]
        ax.plot(range(len(y)), np.fmax.accumulate(y), color=COL[a], lw=2, label=NAMES[a])
        ax.plot(range(len(y)), y, "o", color=COL[a], ms=4, alpha=.5)
    ax.set(xlabel="Trial (0 = shared baseline)", ylabel="Validation mean IoU")
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(out / "search.png"); plt.close(fig)
    # 2. test results per image
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.4), layout="constrained")
    for i, a in enumerate(arms):
        P = [r["test"]["per_image"] for r in final["arms"][a]["runs"]]
        m = np.mean([[x["miou"] for x in p] for p in P], 0)
        e = 100 * np.mean([[abs(x["frac_pred"] - x["frac_true"]) for x in p] for p in P], 0)
        for ax, v in zip(axs, (m, e)):
            ax.plot(i + np.linspace(-.15, .15, len(v)), v, "o", color=COL[a], ms=5, alpha=.6)
            ax.plot([i - .28, i + .28], [v.mean()] * 2, color=COL[a], lw=2.5)
    for ax, t in zip(axs, ("Test mean IoU, one dot per image", "Martensite fraction error (pp)")):
        ax.set_xticks(range(len(arms)), arms)
        ax.set_title(t, fontsize=10, loc="left")
    fig.savefig(out / "test.png"); plt.close(fig)
    # 3. phase maps
    T = study.s["test"]
    med = [np.median([x["miou"] for x in [r["test"]["per_image"][i] for r in final["arms"]["B0"]["runs"]]]) for i in range(len(T))]
    pick = [int(np.argmin(med)), int(np.argsort(med)[len(med) // 2])]
    show = [a for a in arms if (study.out / "phase_maps" / a).exists() and a != "R"]
    fig, axs = plt.subplots(len(pick), 2 + len(show), figsize=(1.75 * (2 + len(show)), 1.9 * len(pick)), layout="constrained", squeeze=False)
    for r, i in enumerate(pick):
        rec = T[i]
        axs[r, 0].imshow(rec["img"], cmap="gray")
        axs[r, 1].imshow(label_map(rec["lab"]))
        for c, a in enumerate(show):
            p = cv2.imread(str(study.out / "phase_maps" / a / f"seed{final['seeds'][0]}" / f"{rec['name']}.png"), 0) > 127
            axs[r, 2 + c].imshow(error_map(p, rec["lab"]))
        for c, n in enumerate(["SEM", "Label"] + show):
            axs[r, c].axis("off")
            if r == 0:
                axs[r, c].set_title(n, fontsize=10)
    fig.savefig(out / "maps.png"); plt.close(fig)
    return out


def build(study, final):
    rows, md = table(study, final)
    n = len(study.s["test"])
    txt = ["# Results", "", f"{n} test images; mean ± standard deviation over training seeds {final['seeds']}. pp = percentage points.", "", md, "", "## Paired difference in test mean IoU (bootstrap over images, 95% interval)", ""]
    for a, d in final["vs_B0"].items():
        d = d["miou"]
        txt.append(f"- {NAMES[a]} minus B0: {d['diff']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}], better in {d['wins']} of {d['n']} images")
    if "B3_vs_B2" in final:
        d = final["B3_vs_B2"]
        txt.append(f"- B3 minus B2: {d['diff']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}], better in {d['wins']} of {d['n']} images")
    txt += ["", "## Selected configurations", ""]
    b0 = final["arms"]["B0"]["config"]
    for a, v in final["arms"].items():
        if a != "B0":
            txt.append(f"- {NAMES[a]} (trial {v['selected_trial']}): " + (", ".join(f"{k}={x}" for k, x in v["config"].items() if x != b0.get(k) and k != "custom_code") or "kept B0"))
    (study.out / "RESULTS.md").write_text("\n".join(txt) + "\n")
    figures(study, final)
    return "\n".join(txt)
