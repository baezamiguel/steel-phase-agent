# Can a research agent design a better steel segmentation model, and at what cost?

Microscopy Hackathon 3, Challenge 1.21 (Agent-Guided Model Design and Optimization for Phase Segmentation in Multiphase Steels).

**Team:** Miguel Baeza Sánchez, Carmen Vidal Amorós, Jesús Ortiz Perona, José Francisco Cánovas Cerezo, Luís Álvarez Mira, Jorge Reig Calatayud (University of Alicante)

**Answer:** on seven test images, our six-person team and both agents reached the same level, and all beat the baseline. Routing tasks to cheaper LLMs cut the agent cost by 47%. Two separate labels of the same steel area agree with each other at only 0.832 mean IoU, so label quality now matters more than the network.

| Arm | Test mean IoU | Martensite fraction error (points) | LLM cost |
|---|---|---|---|
| B0 plain U-Net | 0.857 ± 0.007 | 2.3 ± 0.4 | - |
| Random search | 0.857 ± 0.003 | 3.5 ± 0.4 | - |
| B1 our team | 0.886 ± 0.001 | 1.5 ± 0.2 | - |
| B2 one LLM | 0.883 ± 0.002 | 1.8 ± 0.2 | 0.60 USD |
| B3 routed LLMs | 0.879 ± 0.001 | 2.0 ± 0.1 | 0.32 USD |

Mean ± standard deviation over five training seeds. The two-page summary is [summary.pdf](summary.pdf); full results are in [results/RESULTS.md](results/RESULTS.md).

## What is compared

| Arm | Who decides the next experiment |
|---|---|
| B0 | Nobody: plain U-Net, cross-entropy, flips |
| B1 | Our six-person team, which logs a reason and the meeting minutes for each trial |
| B2 | An agent that uses one LLM (Claude Opus 5.5) for every task |
| B3 | The same agent, but before each trial it chooses Haiku 5.5, Sonnet 5.5 or Opus 5.5 for each task, using prices and its own record of repairs, latency and cost. The call that makes this choice counts towards B3's cost |
| R | Random search over the same options, to check whether reasoning helps at all |

B1, B2, B3 and R start from the same B0 run and get the same number of trials, training pixels and options.

## How one agent trial works

1. **Triage:** choose 2 to 5 of the 16 literature cards in `literature/cards.json`, found with the Valency MCP, and write an arXiv query for the main problem seen so far. Only abstracts are read, and the log says so.
2. **Diagnose:** read validation scores, the train/validation gap, fraction bias, recall of small martensite islands, the share of errors near phase boundaries, and a picture of the two worst error maps.
3. **Propose:** write a hypothesis, the references it relies on, a predicted score and a config. The agent can pick a standard architecture or write its own PyTorch model.
4. **Check:** a validator rejects invalid or repeated configs and tests any agent-written model before training. Citations that match no retrieved reference are dropped and recorded.
5. **Train and log:** every prompt, reply, token count, cost and latency is saved in `llm_calls.jsonl`.

## Safeguards

- Selection uses validation mean IoU only. The last weights are used, so no checkpoint is picked on validation.
- The test set is opened once, at the end. The code refuses further trials after that.
- Each selected config is retrained with five new seeds before testing.
- Damage and unrecognised mask colours are ignored in training and scoring.
- Images that share sample area are found by registration and kept in the same set. We found 10 such pairs in the original training files.

## Run it

Open `steel_phase_agent.ipynb` in Kaggle (GPU T4 x2, internet on) or Google Colab (T4). The notebook contains the code. Agent arms need an Anthropic API key, stored as the notebook secret `ANTHROPIC_API_KEY`.

Check the code locally, without data or API key:

```
pip install -r requirements.txt
python tests/test_pipeline.py
```

We ran three notebooks in order: `overnight.ipynb` (B0, B2, B3, random search), `steel_phase_agent.ipynb` (B1) and `final.ipynb` (test). `pairs.ipynb` compares the labels of overlapping images. Zenodo can be slow; downloads retry on their own.

## Output files

These are in `results/`. Trained weights are not included because of their size; the notebooks recreate them.

| File | Content |
|---|---|
| `RESULTS.md` | Main table, paired differences, selected configs |
| `figures/` | Search progress, test results per image, phase maps |
| `phase_maps/` | Binary map and martensite probability per arm, seed and test image |
| `label_agreement.json` | Agreement between the two labels of each overlapping pair; read only pairs with image correlation above 0.95 |
| `ledger_*.jsonl` | Every trial: config, reasoning, scores, time |
| `llm_calls.jsonl` | Every LLM call |
| `data_manifest.json`, `overlap_audit.json` | Images in each split, notes, overlap audit |

## Data

Medghalchi et al., Zenodo [10.5281/zenodo.11224127](https://zenodo.org/records/11224127), CC BY 4.0; paper: [10.1016/j.matdes.2024.113031](https://doi.org/10.1016/j.matdes.2024.113031). If the organisers' prepared split is in `data/{train,val,test}/{images,masks}`, it is used as is. Otherwise the code builds its own split from the original files and says so in the manifest.

## Limitations

- Seven test images can only resolve large differences.
- The agents' live arXiv search returned nothing in 10 of 12 queries because it required every keyword, so they relied mostly on the prepared literature cards.
- B3 could change its model allocation before each trial but kept the starting one throughout.
- Each agent arm is one search trajectory. Another run could choose differently.
- Agent-written models start without pretrained weights and can only change the network, not the training loop.
- Random search uses the standard architectures only.
- The martensite fraction is a two-dimensional area fraction from one dataset and does not show generalisation to other steels.
- B1 depends on our team's experience.

## AI use

The code and documentation were written with Claude. The agent arms call Claude models at run time.
