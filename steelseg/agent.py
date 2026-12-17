"""Literature-guided research agent.

Every cycle runs the same three tasks in both arms, so that only the model choice differs:
  triage    pick the literature cards relevant to the current problem
  diagnose  read the last results and say what limits the score
  propose   write the next config, with a hypothesis, cited cards and a predicted score
plus `repair` when a proposal does not pass the config validator.
The triage step also writes an arXiv query, so the literature follows the errors seen in validation.
B2 sends every task to one model. In B3 the main agent chooses the model for each task before every trial, from the
task, prices and its own record of repairs, latency and cost. That extra call is logged and paid for by B3.
"""
import base64, json, re, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from .train import SPACE

# USD per million tokens (input, output); platform.claude.com pricing page, read 2026-12-16
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
STRONG, MID, CHEAP = "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"
TASKS = ("triage", "diagnose", "propose", "repair")
DEFAULT_B3 = dict(triage=CHEAP, diagnose=MID, propose=STRONG, repair=CHEAP)
CARDS = json.loads((Path(__file__).parent.parent / "literature/cards.json").read_text())["cards"]

SYSTEM = """You are a research agent improving a deep-learning model that segments ferrite (0) and martensite (1) \
in 512x512 SEM images of DP800 steel. There are about 143 training and 20 validation images. The goal is the highest \
validation mean IoU; the error in martensite area fraction is also reported. Every trial gets the same number of training \
pixels, so bigger crops or batches mean fewer steps. You never see the test set. Single runs vary with the random seed, so \
do not read much into differences of a few thousandths. Answer with one JSON object and nothing else."""


class SpendingCap(Exception):
    pass


class LLM:
    """Thin client that records tokens, cost and latency of every call."""

    def __init__(self, log_path, client=None, max_usd=None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic(max_retries=5)
        self.client, self.log_path, self.max_usd = client, Path(log_path), max_usd

    def spent(self):
        return sum(json.loads(x)["usd"] for x in self.log_path.read_text().splitlines()) if self.log_path.exists() else 0.0

    def ask(self, arm, trial, role, model, prompt, image=None):
        for attempt in (1, 2):
            if self.max_usd and self.spent() >= self.max_usd:
                raise SpendingCap(f"spending cap of {self.max_usd} USD reached")
            t = time.time()
            r = self.client.messages.create(model=model, max_tokens=16000, system=SYSTEM,
                                            messages=[dict(role="user", content=content(prompt, image))])
            text = "".join(b.text for b in r.content if b.type == "text")
            i, o = r.usage.input_tokens, r.usage.output_tokens
            pi, po = PRICES[model]
            rec = dict(arm=arm, trial=trial, role=role, model=model, attempt=attempt, input_tokens=i, output_tokens=o,
                       usd=i * pi / 1e6 + o * po / 1e6, seconds=round(time.time() - t, 2), image=str(image) if image else None, prompt=prompt, reply=text)
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            m = re.search(r"\{.*\}", text, re.S)
            try:
                return json.loads(m.group(0))
            except (AttributeError, json.JSONDecodeError):
                prompt += "\n\nYour previous answer was not valid JSON. Return only the JSON object."
        raise RuntimeError(f"{model} gave no valid JSON for {role}")


def content(prompt, image):
    if not image or not Path(image).exists():
        return prompt
    b = base64.b64encode(Path(image).read_bytes()).decode()
    return [dict(type="image", source=dict(type="base64", media_type="image/png", data=b)), dict(type="text", text=prompt)]


def arxiv(query, n=5):
    """Search arXiv and return cards built from titles and abstracts. Returns [] if the service fails."""
    words = re.findall(r"[A-Za-z0-9]+", query or "")[:8]
    if not words:
        return []
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        dict(search_query=" AND ".join("all:" + w for w in words), max_results=n, sortBy="relevance"))
    try:
        return parse_arxiv(urllib.request.urlopen(url, timeout=30).read())
    except Exception as e:
        print("arXiv search failed:", e)
        return []


def parse_arxiv(xml):
    a, out = "{http://www.w3.org/2005/Atom}", []
    for e in ET.fromstring(xml).findall(a + "entry"):
        u = e.findtext(a + "id", "")
        if "/abs/" in u:
            i = re.sub(r"v[0-9]+$", "", u.split("/abs/")[1])
            t = lambda k: " ".join(e.findtext(a + k, "").split())
            out.append(dict(id="arXiv:" + i, title=t("title"), url="https://arxiv.org/abs/" + i, finding=t("summary")[:1200]))
    return out


def choose_models(llm, arm, trial, ledger):
    """B2: one model. B3: the main agent allocates a model to each task, with a reason."""
    if arm == "B2":
        return {k: STRONG for k in TASKS}, "single LLM"
    calls = [c for c in map(json.loads, llm.log_path.read_text().splitlines()) if c["arm"] == arm] if llm.log_path.exists() else []
    seen = {}
    for c in calls:
        s = seen.setdefault(f"{c['role']} / {c['model']}", dict(calls=0, usd=0.0, seconds=0.0, bad_json=0))
        s["calls"] += 1; s["usd"] = round(s["usd"] + c["usd"], 4); s["seconds"] = round(s["seconds"] + c["seconds"], 1)
        s["bad_json"] += c["attempt"] > 1
    past = [dict(trial=r["trial"], routes=r.get("routes"), repairs=r.get("repairs"), status=r["status"], predicted=r.get("predicted"),
                 got=round(r["result"]["val"]["miou"], 4) if r["status"] == "ok" else None) for r in ledger]
    ans = llm.ask(arm, trial, "route", MID,
                  "You lead the research agent. Choose the LLM for each task of the next trial. Tasks: triage (pick literature and write a "
                  "search query), diagnose (read numbers and error maps), propose (design the experiment, possibly writing PyTorch code), "
                  f"repair (fix an invalid config). Models with USD per million input and output tokens: {json.dumps(PRICES)}. "
                  f"Starting allocation: {json.dumps(DEFAULT_B3)}. Use record so far: {json.dumps(seen)}. Trials: {json.dumps(past)}. "
                  "Keep a cheaper model where it works; move a task up when its output failed or the search is stuck. "
                  'JSON: {"routes": {"triage": "model", "diagnose": "model", "propose": "model", "repair": "model"}, "why": "one or two sentences"}')
    got = ans.get("routes") or {}
    return {k: got[k] if got.get(k) in PRICES else DEFAULT_B3[k] for k in TASKS}, ans.get("why", "")


def history(ledger):
    out = []
    for r in ledger:
        if r["status"] != "ok":
            out.append(dict(trial=r["trial"], config=r["config"], failed=r["error"]))
            continue
        v = r["result"]["val"]
        worst = sorted(v["per_image"], key=lambda x: x["miou"])[:3]
        out.append(dict(
            trial=r["trial"], config=r["config"], val_miou=round(v["miou"], 4), train_miou=round(r["result"]["train_miou"], 4),
            iou_martensite=round(v["iou_martensite"], 4), precision=round(v["precision"], 4), recall=round(v["recall"], 4),
            fraction_error_pp=round(v["frac_mae_pp"], 2), fraction_bias_pp=round(v["frac_bias_pp"], 2),
            small_island_recall=round(v["small_island_recall"], 3),
            share_of_errors_within_3px_of_interface=round(v["error_share_near_interface"], 3),
            worst_images=[dict(miou=round(w["miou"], 3), frac_true=round(w["frac_true"], 3), frac_pred=round(w["frac_pred"], 3)) for w in worst],
            loss_curve=r["result"]["loss_curve"], train_seconds=r["result"]["train_seconds"]))
    return json.dumps(out)


def space_text():
    return json.dumps({k: (dict(min=v[0], max=v[1]) if isinstance(v, tuple) else v) for k, v in SPACE.items()})


CUSTOM = ("The fixed architectures are a convenience, not a limit. With arch='custom' add the key custom_code: Python source that defines "
          "class Net(nn.Module) with no constructor arguments, mapping a (B,1,H,W) float tensor to (B,1,H,W) logits, for H and W multiples "
          "of 32. It may import only torch, torch.nn, torch.nn.functional and math, and needs under 60 M parameters. Custom models start "
          "without pretrained weights; encoder and pretrained are then ignored but must still be present.")


def next_config(llm, arm, trial, ledger, left, validate, data_note, panel=None, search=arxiv):
    H = history(ledger)
    route, why = choose_models(llm, arm, trial, ledger)
    index = json.dumps([dict(id=c["id"], title=c["title"], finding=c["finding"]) for c in CARDS])
    tri = llm.ask(arm, trial, "triage", route["triage"],
                  f"Trials so far:\n{H}\n\nLiterature cards:\n{index}\n\nPick the 2 to 5 cards most useful for choosing the next "
                  'trial, and write one arXiv query (3 to 6 keywords) for the main problem you see. '
                  'JSON: {"cards": ["L1"], "query": "keywords", "why": "one sentence"}')
    ids = [c for c in tri.get("cards", []) if c in {x["id"] for x in CARDS}][:5]
    found = search(tri.get("query", ""))
    chosen = [c for c in CARDS if c["id"] in ids] + found
    dia = llm.ask(arm, trial, "diagnose", route["diagnose"],
                  f"Data: {data_note}\n\nTrials so far:\n{H}\n\nThe picture shows the two worst validation images of the best trial: SEM image, label "
                  "(blue martensite, yellow ignored) and errors (red: predicted martensite that is ferrite; orange: missed martensite). What limits validation mean IoU now? Consider underfitting, "
                  "overfitting, optimisation, class bias, interface errors and label noise. "
                  'JSON: {"diagnosis": "2-4 sentences", "evidence": ["numbers or image features you used"], "avoid": ["what not to repeat"]}', panel)
    ask = ('JSON: {"hypothesis": "what should change and why", "cards": ["ids you rely on"], "predicted_val_miou": 0.0, '
           '"config": {all keys of the search space}}')
    pro = llm.ask(arm, trial, "propose", route["propose"],
                  f"Data: {data_note}\n\nSearch space:\n{space_text()}\n{CUSTOM}\n\nTrials so far:\n{H}\n\nDiagnosis:\n{json.dumps(dia)}\n\n"
                  f"Relevant literature:\n{json.dumps(chosen)}\n\nYou have {left} trial(s) left including this one. Propose the next "
                  f"config; it must differ from every earlier one. {ask}")
    repairs, seen = 0, [r["config"] for r in ledger]
    while True:
        cfg = pro.get("config") or {}
        if cfg.get("arch") != "custom":
            cfg.pop("custom_code", None)
        bad = validate(cfg) or (["identical to an earlier trial"] if cfg in seen else [])
        if not bad or repairs == 2:
            break
        repairs += 1
        pro = llm.ask(arm, trial, "repair", route["repair"],
                      f"Search space:\n{space_text()}\n{CUSTOM}\n\nProposal:\n{json.dumps(pro)}\n\nProblems: {bad}\n\nFix only these problems. {ask}")
    if bad:
        raise RuntimeError(f"invalid proposal after repairs: {bad}")
    known = {c["id"] for c in CARDS + found}
    return cfg, dict(hypothesis=pro.get("hypothesis", ""), predicted=pro.get("predicted_val_miou"), diagnosis=dia.get("diagnosis", ""),
                     cards=[c for c in pro.get("cards", []) if c in known], invented_cards=[c for c in pro.get("cards", []) if c not in known],
                     triaged=ids, query=tri.get("query", ""), retrieved=[dict(id=c["id"], title=c["title"], read="abstract") for c in found],
                     routes=route, routing_reason=why, repairs=repairs)
