"""The comparison: B0 baseline, B1 researcher, B2 one LLM, B3 routed LLMs, R random search.

Rules enforced here: same trial budget, same training pixels, same seed during the search; selection on
validation mean IoU only; the test set is opened once, in `finalise`, and no trial can run afterwards.
"""
import gc, json, shutil, time
from pathlib import Path
import numpy as np
import torch
from . import report, train
from .agent import LLM, arxiv, next_config
from .metrics import evaluate, paired_bootstrap

ARMS = ["B0", "B1", "B2", "B3", "R"]


class Study:
    def __init__(self, splits, out, trials=6, budget_px=train.BUDGET_PX, client=None, manifest=None, search=arxiv, blind=False, max_usd=None):
        self.s, self.out, self.n, self.px, self.client = splits, Path(out), trials, budget_px, client
        self.out.mkdir(parents=True, exist_ok=True)
        self.man, self.search, self.blind, self.max_usd = manifest or {}, search, blind, max_usd
        meta = self.out / "protocol.json"
        p = dict(trials_per_arm=trials, budget_px=budget_px, selection="validation mean IoU", search_seed=0)
        if meta.exists():
            old = json.loads(meta.read_text())
            if old != p:
                raise ValueError(f"{self.out} was started with another protocol: {old}")
        meta.write_text(json.dumps(p))

    # ---- ledger
    def ledger(self, arm):
        f = self.out / f"ledger_{arm}.jsonl"
        return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []

    def _add(self, arm, rec):
        with open(self.out / f"ledger_{arm}.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    def _trial(self, arm, cfg, **extra):
        if (self.out / "final.json").exists():
            raise RuntimeError("the test set is already open: no more trials")
        k, t = len(self.ledger(arm)), time.time()
        rec = dict(arm=arm, trial=k, config=cfg, **extra)
        try:
            res, maps, _ = train.run(cfg, self.s, 0, self.px, keep=True)
            rec.update(status="ok", result=res)
            try:
                report.panel(self.s["val"], maps["val"], res["val"]["per_image"], self.panel(arm, k))
            except Exception as e:  # a drawing problem must never cost a trained trial
                print("error-map picture not saved:", e)
            print(f"{arm} trial {k} done" if self.blind else f"{arm} trial {k}: val mIoU {rec['result']['val']['miou']:.4f}, "
                  f"fraction error {rec['result']['val']['frac_mae_pp']:.2f} pp, {rec['result']['train_seconds']:.0f} s")
        except (RuntimeError, FloatingPointError, ValueError) as e:
            rec.update(status="failed", error=str(e)[:300])
            print(f"{arm} trial {k} failed: {rec['error']}")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        rec["wall_seconds"] = round(time.time() - t, 1)
        self._add(arm, rec)
        return rec

    def start(self, arm):
        """Every arm starts from the same B0 result (trial 0, not counted in its budget)."""
        for a in ARMS:  # a failed baseline is not a result: discard it and run it again
            L = self.ledger(a)
            if L and L[0]["status"] != "ok":
                (self.out / f"ledger_{a}.jsonl").unlink()
        if not self.ledger("B0") and self._trial("B0", train.B0)["status"] != "ok":
            raise RuntimeError("the baseline failed: " + self.ledger("B0")[0]["error"])
        if arm != "B0" and not self.ledger(arm):
            self._add(arm, dict(self.ledger("B0")[0], arm=arm, note="shared B0 run"))

    def panel(self, arm, trial):
        """Picture of the two worst validation images of one trial; B1 and the agents see the same kind of picture."""
        if trial == 0:
            arm = "B0"
        (self.out / "panels").mkdir(exist_ok=True)
        return self.out / "panels" / f"{arm}_{trial}.png"

    def left(self, arm): return self.n - (len(self.ledger(arm)) - 1)

    # ---- arms
    def human(self, changes, rationale, active_minutes):
        """B1: one researcher trial. `active_minutes` is the hands-on time spent deciding it."""
        self.start("B1")
        if self.left("B1") <= 0:
            raise RuntimeError("B1 has used its trial budget")
        bad = train.validate({**train.B0, **changes})
        if bad:
            raise ValueError(bad)
        if not str(rationale).strip() or not float(active_minutes) > 0:
            raise ValueError("write the rationale and the minutes before running; no trial was used")
        if {**train.B0, **changes} in [r["config"] for r in self.ledger("B1")]:
            raise ValueError("this configuration was already tried; no trial was used")
        return self._trial("B1", {**train.B0, **changes}, rationale=rationale, active_minutes=float(active_minutes))

    def agent(self, arm):
        self.start(arm)
        llm = LLM(self.out / "llm_calls.jsonl", self.client, self.max_usd)
        c = self.man.get("counts", {})
        note = f"{c}; mean martensite fraction {np.mean(self.man['martensite_fraction']['train']):.3f}; damage pixels are ignored" if self.man else "DP800"
        while self.left(arm) > 0:
            L = self.ledger(arm)
            cfg, why = next_config(llm, arm, len(L), L, self.left(arm), train.validate, note, self.panel(arm, self.best(arm)["trial"]), self.search)
            self._trial(arm, cfg, **why)

    def random(self, seed=1):
        """R: same budget, configs drawn at random. Tells whether any reasoning helped at all."""
        self.start("R")
        while self.left("R") > 0:
            rng = np.random.default_rng([seed, len(self.ledger("R"))])
            while True:
                c = {}
                for k, v in train.SPACE.items():
                    if isinstance(v, tuple):
                        lo = max(v[0], 1e-6)
                        c[k] = float(np.exp(rng.uniform(np.log(lo), np.log(v[1])))) if k in ("lr", "weight_decay") else float(rng.uniform(*v))
                    else:
                        c[k] = v[int(rng.integers(len(v)))]
                if c["arch"] != "custom" and not train.validate(c):
                    break
            self._trial("R", c)

    def noise(self, seeds=(1, 2, 3, 4, 5)):
        """Validation scores of B0 with other seeds: how much a score moves when nothing is changed."""
        f = self.out / "noise_B0.json"
        d = json.loads(f.read_text()) if f.exists() else {}
        for s in seeds:
            if str(s) not in d:
                d[str(s)] = train.run(train.B0, self.s, s, self.px)["val"]
                f.write_text(json.dumps(d))
                print(f"B0 noise, seed {s} done")
        return d

    def best(self, arm):
        ok = [r for r in self.ledger(arm) if r["status"] == "ok"]
        return max(ok, key=lambda r: r["result"]["val"]["miou"])

    # ---- one-time test evaluation
    def finalise(self, seeds=(1, 2, 3)):
        """Retrain each arm's selected config with new seeds and evaluate once on the test set."""
        import cv2
        f, part = self.out / "final.json", self.out / "final_partial.json"
        if f.exists():
            return json.loads(f.read_text())
        arms = [a for a in ARMS if self.ledger(a)]
        for a in arms:
            if a != "B0" and self.left(a) > 0:
                raise RuntimeError(f"{a} still has {self.left(a)} trial(s) left; finish the search first")
        done = json.loads(part.read_text()) if part.exists() else {}
        for a in arms:
            cfg = self.best(a)["config"]
            for s in seeds:
                key = json.dumps([cfg, s], sort_keys=True)
                if key not in done:
                    r, maps, net = train.run(cfg, self.s, s, self.px, on=("val", "test"), keep=True)
                    r["maps_from"] = a
                    d = self.out / "phase_maps" / a / f"seed{s}"
                    d.mkdir(parents=True, exist_ok=True)
                    for rec, p in zip(self.s["test"], maps["test"]):
                        cv2.imwrite(str(d / f"{rec['name']}.png"), (p > .5).astype(np.uint8) * 255)
                        cv2.imwrite(str(d / f"{rec['name']}_prob.png"), (p * 255).round().astype(np.uint8))
                    torch.save(dict(config=cfg, seed=s, weights={k: v.half() if v.is_floating_point() else v for k, v in net.cpu().state_dict().items()}),
                               self.out / "phase_maps" / a / f"weights_seed{s}.pt")
                    done[key] = r
                    part.write_text(json.dumps(done))
                elif done[key]["maps_from"] != a:  # two arms chose the same config: same model, same maps
                    shutil.copytree(self.out / "phase_maps" / done[key]["maps_from"] / f"seed{s}",
                                    self.out / "phase_maps" / a / f"seed{s}", dirs_exist_ok=True)
                print(f"{a} seed {s}: test mIoU {done[key]['test']['miou']:.4f}")
        otsu = [(cv2.threshold(r["img"], 0, 1, cv2.THRESH_OTSU)[1]).astype(float) for r in self.s["test"]]
        res = dict(seeds=list(seeds), arms={}, otsu=evaluate(self.s["test"], otsu))
        for a in arms:
            cfg = self.best(a)["config"]
            runs = [done[json.dumps([cfg, s], sort_keys=True)] for s in seeds]
            res["arms"][a] = dict(config=cfg, selected_trial=self.best(a)["trial"], search_val_miou=self.best(a)["result"]["val"]["miou"], runs=runs)
        rows = {a: _mean_rows([r["test"]["per_image"] for r in v["runs"]]) for a, v in res["arms"].items()}
        res["vs_B0"] = {a: {k: paired_bootstrap(rows[a], rows["B0"], k) for k in ("miou",)} for a in arms if a != "B0"}
        if "B2" in rows and "B3" in rows:
            res["B3_vs_B2"] = paired_bootstrap(rows["B3"], rows["B2"])
        f.write_text(json.dumps(res))
        return res


def _mean_rows(runs):
    return [{k: (v if k == "name" else float(np.mean([r[i][k] for r in runs]))) for k, v in runs[0][i].items()} for i in range(len(runs[0]))]
