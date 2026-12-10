# GovTech Match: lo que la startup pide vs. lo que tu ciudad tiene

An open-model agent for the [GovTech Match AI Hackathon](https://www.kaggle.com/competitions/gov-tech-match-ai-hackaton) by Red de Innovación Local (RIL). A municipal official describes a problem in everyday words; the agent fills an institutional profile from the 8 questions RIL uses in its own readiness surveys, searches RIL's GovTech directory (plus the web), and shows, for each candidate startup, **what the startup itself says it needs** next to **what the city has**: met, missing, or still to verify. Then it gives next steps and a short plain-Spanish summary in which every sentence must cite a numbered fact.

Built by Touko Ursin with AI agents (Claude).

## Run it
The agent is a Kaggle notebook: [kaggle.com/code/toukoursin/govtech-match-startup-vs-city-fit](https://www.kaggle.com/code/toukoursin/govtech-match-startup-vs-city-fit).
1. Open it, click **Copy & Edit**.
2. Settings: accelerator **GPU T4 x2**, **Internet on**. The competition data and the model (Gemma 4 12B-it, Kaggle Models) are already attached.
3. **Run All** (about 35 minutes, most of it the 41-case check in section 17; set `EVALUAR = False` to skip it).
4. Section 18 is the test cell: type your query, edit the `perfil` dictionary, run the cell.

No API keys. Web access uses plain HTTP and the keyless `ddgs` package; `USAR_WEB = False` turns all web calls off.

## What is in this repo
- `notebook/govtech-match.ipynb`: the agent (the same file as on Kaggle).
- `spikes/`: the small Kaggle kernels used while building it (data exploration, label building, model speed test, retrieval tests, a CPU test with a fake model, the ranking experiment). Each folder has `main.py` and `kernel-metadata.json` and can be pushed with `kaggle kernels push -p spikes/<name>`.

## How it decides
- **Requirements only in the startup's own words**: sentences from its DesafIA application (technical requirements, data access, integrations, users, minimum conditions), its directory entry, or its live website. A startup that wrote nothing gets questions to ask, not invented requirements.
- **Profile**: 8 questions aligned with RIL's CIIAR survey (127 governments) and RIL's AI readiness index (51 governments). Unknown answers are filled with the most common real answer and marked *por verificar*.
- **Ranking**: 0.6 × relevance (Gemma reads the top 15 candidates from BM25 + multilingual-e5 search) + 0.4 × fit − 0.08 × gaps. Deterministic, greedy decoding.
- **One answer away**: the agent changes each profile answer alone, reports which change would change the first choice, and checks that the order comes back when the answer goes back.
- **Receipts**: the summary sentences must cite a numbered fact; sentences without a valid citation, or with a number not in the cited fact, are dropped and counted.

## Results of the published run
- 41 real cases from RIL's public GovTech Connect news and RIL's example PDF (the city's problem, written without the startup's name, and the startup the city chose).
- 25 cases with the startup in the directory: the agent puts it in its top 3 in **52%** (bootstrap 95% CI 32–72%), keyword search (BM25) in 36% (16–56%). Difference +16 points, CI 0 to +32: not yet a sure gain with 25 cases. The ranking variant was chosen on these same cases; there is no separate test set.
- 16 cases with the startup outside the directory: the keyless web search found 0 from Kaggle in the published run.
- One query takes 36–48 s on 2 × T4.

## Known problems (fixes on branch `v4`, not yet run on Kaggle)
- Some quoted "requirements" are not requirements: section headings, website menus or ad copy caught by the keyword rules. v4 adds a Gemma check that keeps only real requirements of the topic.
- A few companies appear twice under different names (e.g. CreekVision and Creek IA SAS). v4 joins entries by web domain.
- The keyless web search often returns nothing from Kaggle, and the no-solution case does not say so. v4 adds more search backends and says when the search came back empty.
- The profile is filled in a Python dictionary. v4 adds `preguntar_perfil()`, which asks the 8 questions one by one.

## Licence
Code: Apache 2.0 (see LICENSE). Data: RIL hackathon datasets, CC BY-NC-SA, read from Kaggle and not redistributed here.