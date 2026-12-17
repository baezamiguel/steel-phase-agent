"""Builds steel_phase_agent.ipynb."""
import base64, io, zipfile
from pathlib import Path
import nbformat as nb
C, M = nb.v4.new_code_cell, nb.v4.new_markdown_cell
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["README.md", "requirements.txt", "literature/cards.json", "tests/test_pipeline.py", *map(str, sorted(Path("steelseg").glob("*.py")))]:
        z.write(f)
CODE = base64.b64encode(buf.getvalue()).decode()
cells = [
M("# Agent-guided phase segmentation in DP800 steel\nChallenge 1.21. Works in Kaggle and Colab.\n\n**Kaggle settings (right panel):** Accelerator *GPU T4 x2* (not P100), Internet *On*, Persistence *Files only*. Internet and GPU need a phone-verified account.\n\n**Colab:** Runtime > Change runtime type > T4 GPU.\n\nFinished trials are saved, so after a disconnection you can run the cells again from the top and the study continues where it stopped."),
M("## 1. Set up\nThe project code is packed inside this cell; nothing to upload."),
C("""import base64, io, os, subprocess, sys, zipfile
KAGGLE = os.path.exists('/kaggle/working')
if KAGGLE:
    WORK = '/kaggle/working/steel_phase_agent'
else:
    from google.colab import drive
    drive.mount('/content/drive')
    WORK = '/content/drive/MyDrive/steel_phase_agent'
TMP = '/kaggle/tmp' if KAGGLE else '/content'
HOME = f'{TMP}/steel-phase-agent'
os.makedirs(WORK, exist_ok=True); os.makedirs(HOME, exist_ok=True)
CODE = '@@CODE@@'
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(HOME)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'segmentation-models-pytorch', 'anthropic'], check=True)
os.chdir(HOME); sys.path.insert(0, HOME)
import torch
assert torch.cuda.is_available(), 'No GPU: choose T4 in the settings'
torch.nn.Conv2d(1, 1, 3).cuda()(torch.zeros(1, 1, 8, 8).cuda())  # fails on GPUs this PyTorch does not support
print(torch.cuda.get_device_name(), '| torch', torch.__version__)""".replace('@@CODE@@', CODE)),
M("## 2. Data\nReads only the labelled pairs from Zenodo (CC BY 4.0). If the organisers' prepared split is added as a Kaggle dataset with `train`, `val` and `test` folders, each with `images` and `masks`, it is found and used instead."),
C("""import json
from pathlib import Path
from steelseg import data
prepared = sorted(Path('/kaggle/input').glob('**/train/images')) if KAGGLE else []
ROOT = prepared[0].parent.parent if prepared else Path('data')
if not prepared and not any(ROOT.rglob('*.png')):
    try:
        print(data.extract_pairs(data.URL, 'data'), 'files')
    except Exception as e:
        print('Partial download failed, fetching the whole archive (3.7 GB):', e)
        subprocess.run(['wget', '-q', '-O', f'{TMP}/full.zip', data.URL], check=True)
        print(data.extract_pairs(f'{TMP}/full.zip', 'data'), 'files')
splits, man = data.load(ROOT)
RUN = Path(WORK) / 'run2'; RUN.mkdir(exist_ok=True)
data.save_manifest(man, RUN / 'data_manifest.json')
print(man['origin'], man['counts'], man['notes'])
print('image sizes:', man['sizes'])
print('mean martensite fraction:', {k: round(sum(v)/len(v), 3) for k, v in man['martensite_fraction'].items()}, '| ignored:', {k: round(v, 4) for k, v in man['ignore_fraction'].items()})
audit = data.audit_overlap(splits)
(RUN / 'overlap_audit.json').write_text(json.dumps(audit, indent=1))
print('overlapping pairs that cross sets (must be 0):', audit['n_suspect'], audit['crossing'])
ov = man['overlap']
if ov:
    print('chance level:', ov['chance_peak'], '| overlapping pairs:', len(ov['pairs']), '| group sizes:', ov['group_sizes'])
    for p in ov['pairs'][:40]: print('  ', p['a'], p['b'], 'peak', p['peak'], 'correlation', p['correlation'], 'shared', p['shared_area'])"""),
C("""import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 5, figsize=(14, 6))
for i, r in enumerate(splits['train'][:5]):
    ax[0, i].imshow(r['img'], cmap='gray'); ax[0, i].set_title(r['name'])
    ax[1, i].imshow(r['lab'], vmin=0, vmax=2)
[a.axis('off') for a in ax.flat]; plt.show()
if ov and ov['pairs']:  # check by eye: do these pairs show the same area?
    by = {r['name']: r for k in ('train', 'val') for r in splits[k]}  # test files reuse some of these names
    P = [p for p in ov['pairs'] if p['a'] in by and p['b'] in by][:6]
    fig, ax = plt.subplots(2, max(1, len(P)), figsize=(2.6 * max(2, len(P)), 5.4), squeeze=False)
    for i, p in enumerate(P):
        for j, k in enumerate('ab'):
            ax[j, i].imshow(by[p[k]]['img'], cmap='gray'); ax[j, i].set_title(p[k]); ax[j, i].axis('off')
    plt.show()"""),
M("## 3. Baseline (B0)\nThe time printed here, multiplied by the number of trials, tells you how long the rest will take. Choose `TRIALS` before going on: it cannot change afterwards."),
C("""from steelseg.study import Study
TRIALS = 6
st = Study(splits, RUN, trials=TRIALS, manifest=man)
st.start('B0')
sec = st.ledger('B0')[0]['wall_seconds']
print(f'About {sec/60:.1f} min per B0-sized run; {4*TRIALS} search trials + 15 final runs = roughly {(4*TRIALS+15)*sec/3600:.1f} h. Larger models take longer.')"""),
C("if os.environ.get('KAGGLE_KERNEL_RUN_TYPE') == 'Batch':\n    raise SystemExit('Stopped on purpose: B1 needs a person and the agents cost money. Use the interactive session.')"),
M("## 4. Researcher (B1): do this before looking at any agent result\nChange the options yourself, write why, and enter the minutes you spent deciding. The second cell holds the first trial, repeated because the split changed; edit it for the next ones. Run it once per trial, `TRIALS` times in total. Run the first cell again whenever you want to see the updated results and the error maps of your best trial."),
C("""from steelseg.train import SPACE, B0
for k, v in SPACE.items(): print(f'{k:20s} {str(B0[k]):12s} options: {v}')
from steelseg.agent import history
for r in json.loads(history(st.ledger('B1') or st.ledger('B0'))): print({k: r[k] for k in r if k not in ('config', 'loss_curve')})
from IPython.display import Image, display
display(Image(str(st.panel('B1', st.best('B1')['trial'] if st.ledger('B1') else 0))))"""),
C("""st.human(
    # changes always start from B0, not from your previous trial
    changes=dict(arch='unet', encoder='resnet34', pretrained=True),
    rationale='Using a pretrained resnet34 encoder to extract better multiscale features from 143 DP800 SEM images.',
    active_minutes=3,
);"""),
M("## 5. Agents (B2, B3) and random search (R)\nKaggle: *Add-ons > Secrets*. Colab: key icon on the left. Add a secret called `ANTHROPIC_API_KEY`. Never paste it into a cell."),
C("""if KAGGLE:
    from kaggle_secrets import UserSecretsClient
    os.environ['ANTHROPIC_API_KEY'] = UserSecretsClient().get_secret('ANTHROPIC_API_KEY')
else:
    from google.colab import userdata
    os.environ['ANTHROPIC_API_KEY'] = userdata.get('ANTHROPIC_API_KEY')
st.agent('B2')
st.agent('B3')"""),
C("st.random()"),
M("## 6. Final test: run once, when every search is finished"),
C("""from steelseg import report
final = st.finalise(seeds=(1, 2, 3))
from IPython.display import Markdown, Image, display
display(Markdown(report.build(st, final)))
for f in ('search', 'test', 'maps'): display(Image(str(RUN / 'figures' / f'{f}.png')))"""),
M("## 7. Download everything\nIn Kaggle the file also appears in the Output panel on the right."),
C("""import shutil
z = shutil.make_archive(f"{'/kaggle/working' if KAGGLE else TMP}/results_run2", 'zip', RUN)
if KAGGLE:
    from IPython.display import FileLink
    os.chdir('/kaggle/working'); display(FileLink('results_run2.zip'))
else:
    from google.colab import files
    files.download(z)"""),
]
n = nb.v4.new_notebook(cells=cells, metadata=dict(accelerator="GPU", colab=dict(gpuType="T4", provenance=[]), kernelspec=dict(name="python3", display_name="Python 3")))
nb.validate(n); nb.write(n, "steel_phase_agent.ipynb")

# ---- unattended version: everything that does not need a person
code = [c for c in cells if c.cell_type == "code"]
night = [
M("# Overnight run: agents (B2, B3) and random search\n**Settings:** GPU T4 x2, Internet On, secret `ANTHROPIC_API_KEY` attached.\n\n1. Run the first two code cells and check that they say OK.\n2. *Save Version > Save & Run All (Commit)*. You can then close the browser.\n\nScores are hidden on purpose: the researcher arm (B1) has to be done without seeing them. Do not open `run2` before finishing B1."),
code[0],
C("""MAX_USD = 8   # the agents stop when the logged cost reaches this
KEY = False
try:
    if KAGGLE:
        from kaggle_secrets import UserSecretsClient
        os.environ['ANTHROPIC_API_KEY'] = UserSecretsClient().get_secret('ANTHROPIC_API_KEY')
    else:
        from google.colab import userdata
        os.environ['ANTHROPIC_API_KEY'] = userdata.get('ANTHROPIC_API_KEY')
    import anthropic
    from steelseg.agent import PRICES
    for m in PRICES:
        r = anthropic.Anthropic().messages.create(model=m, max_tokens=2000, messages=[dict(role='user', content='Reply with OK')])
        print(m, 'OK')
    KEY = True
except Exception as e:
    print('AGENTS WILL NOT RUN:', type(e).__name__, str(e)[:300])"""),
code[1], code[2],
C("""import shutil, time, traceback
from steelseg.study import Study
from steelseg.agent import SpendingCap
n = man['counts']
assert n['test'] == 7 and n['val'] >= 15 and n['train'] >= 110 and audit['n_suspect'] == 0, f'check the split first: {n}'
st = Study(splits, RUN, trials=6, manifest=man, blind=True, max_usd=MAX_USD)
st.start('B0')

def keep_trying(f, name, tries=4):
    for k in range(tries):
        try:
            f(); print(name, 'finished'); return True
        except SpendingCap as e:
            print(name, e); return False
        except Exception:
            print(name, 'stopped:', traceback.format_exc()[-700:]); time.sleep(60 * k + 5)
    return False

if KEY:
    keep_trying(lambda: st.agent('B2'), 'B2')
    keep_trying(lambda: st.agent('B3'), 'B3')"""),
C("""keep_trying(st.random, 'R')
keep_trying(st.noise, 'noise')
for k in (2, 3):  # two more random searches: free, and they show how lucky a search can be
    d = RUN / f'random{k}'; d.mkdir(exist_ok=True)
    if not (d / 'ledger_B0.jsonl').exists(): shutil.copy(RUN / 'ledger_B0.jsonl', d)
    s2 = Study(splits, d, trials=6, manifest=man, blind=True)
    keep_trying(lambda: s2.random(seed=k), f'R{k}')"""),
C("""z = shutil.make_archive(f"{'/kaggle/working' if KAGGLE else WORK}/overnight", 'zip', RUN)
f = RUN / 'llm_calls.jsonl'
print('LLM cost: %.2f USD' % (sum(json.loads(x)['usd'] for x in f.read_text().splitlines()) if f.exists() else 0))
print({a: len(st.ledger(a)) - 1 for a in ('B2', 'B3', 'R')}, 'trials done; send overnight.zip')"""),
]
n = nb.v4.new_notebook(cells=night, metadata=n.metadata)
nb.validate(n); nb.write(n, "overnight.ipynb")

# ---- last stage: merge the unattended results with B1, test once, measure label consistency
NIGHT = Path("results")
if NIGHT.exists():
    b2 = io.BytesIO()
    with zipfile.ZipFile(b2, "w", zipfile.ZIP_LZMA) as z:
        for f in ["ledger_B0.jsonl", "ledger_B1.jsonl", "ledger_B2.jsonl", "ledger_B3.jsonl", "ledger_R.jsonl", "llm_calls.jsonl", "noise_B0.json", "data_manifest.json",
                  "random2/ledger_R.jsonl", "random3/ledger_R.jsonl"]:
            z.write(NIGHT / f, f)
    last = [
M("# Final test\nB1, B2, B3 and the random searches are packed in this notebook. Settings: GPU T4 x2, Internet On. Then *Save Version > Save & Run All (Commit)*; the browser can be closed. No API key is needed."),
code[0], code[1],
C("""import shutil
from steelseg.study import Study
night = Path(TMP) / 'night'
zipfile.ZipFile(io.BytesIO(base64.b64decode('@@NIGHT@@'))).extractall(night)
b1 = [json.loads(x) for x in (night / 'ledger_B1.jsonl').read_text().splitlines()]
assert len(b1) == 7, f'B1 has {len(b1) - 1} of 6 trials: finish it first'
assert json.loads((night / 'data_manifest.json').read_text())['names'] == man['names'], 'the split is not the same: stop and ask'
for f in night.rglob('*'):
    if f.is_file() and f.name != 'data_manifest.json':
        d = RUN / f.relative_to(night); d.parent.mkdir(parents=True, exist_ok=True); shutil.copy(f, d)
st = Study(splits, RUN, trials=6, manifest=man)
print({a: len(st.ledger(a)) - 1 for a in ('B1', 'B2', 'B3', 'R')}, 'trials')""".replace("@@NIGHT@@", base64.b64encode(b2.getvalue()).decode())),
M("## How well do the labels agree with themselves?\nSome images show the same area. Comparing their two labels tells how consistent the annotation is."),
C("""from steelseg.metrics import label_agreement
by = {r['name']: r for k in ('train', 'val') for r in splits[k]}  # test files reuse some of these names
lab = [label_agreement(by[p['a']], by[p['b']]) for p in man['overlap']['pairs'] if p['a'] in by and p['b'] in by]
lab = [x for x in lab if x]
(RUN / 'label_agreement.json').write_text(json.dumps(lab, indent=1))
for x in lab: print(x)"""),
M("## Final test (once)\nFive new seeds for each selected model."),
C("""from steelseg import report
final = st.finalise(seeds=(1, 2, 3, 4, 5))
from IPython.display import Markdown, Image, display
display(Markdown(report.build(st, final)))
for f in ('search', 'test', 'maps'): display(Image(str(RUN / 'figures' / f'{f}.png')))"""),
C("""out = Path('/kaggle/working' if KAGGLE else TMP) / 'final_results.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in RUN.rglob('*'):
        if f.is_file() and f.suffix != '.pt': z.write(f, f.relative_to(RUN))
    for r in splits['test']:  # test images and labels, for the figures
        import cv2
        for k in ('img', 'lab'): z.writestr(f"test_data/{r['name']}_{k}.png", cv2.imencode('.png', r[k])[1].tobytes())
print(out, round(out.stat().st_size / 1e6, 1), 'MB')
if KAGGLE:
    from IPython.display import FileLink
    os.chdir('/kaggle/working'); display(FileLink('final_results.zip'))"""),
]
    n = nb.v4.new_notebook(cells=last, metadata=n.metadata)
    nb.validate(n); nb.write(n, "final.ipynb")

# ---- small CPU notebook: label consistency only
setup = code[0].source
i = setup.index("import torch\nassert"); setup = setup[:i] + "print('ready')"
pairs = [
M("# Label consistency\nNo GPU needed. Internet On. *Save Version > Save & Run All (Commit)*, then download `pairs_results.zip` from Output."),
C(setup), code[1],
C("""import cv2
from steelseg.metrics import label_agreement
by = {r['name']: r for k in ('train', 'val') for r in splits[k]}  # test files reuse some of these names
P = man['overlap']['pairs']
lab = []
for p in P:
    try:
        x = label_agreement(by[p['a']], by[p['b']])
    except Exception as e:
        x = None; print(p['a'], p['b'], 'failed:', e)
    if x: lab.append(x); print(x)
out = Path('/kaggle/working' if KAGGLE else TMP) / 'pairs_results.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    z.writestr('label_agreement.json', json.dumps(lab, indent=1))
    for n in sorted({p[k] for p in P for k in 'ab'}):
        for k in ('img', 'lab'): z.writestr(f'{n}_{k}.png', cv2.imencode('.png', by[n][k])[1].tobytes())
print('done', round(out.stat().st_size / 1e6, 1), 'MB')"""),
]
n = nb.v4.new_notebook(cells=pairs, metadata=dict(kernelspec=n.metadata["kernelspec"]))
nb.validate(n); nb.write(n, "pairs.ipynb")
