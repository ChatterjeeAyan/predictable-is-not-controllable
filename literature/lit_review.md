# Literature study: action-conditioned, reconstruction-free JEPA world models on graphs with node-set interventions

Compiled 2026-12-22. Sources: arXiv export API (`id_list` and `search_query`), Crossref REST API, PubMed E-utilities (abstracts for two journal papers whose Crossref record has none).

**Scope of the notes.** Every summary in Section 3 is written **from the abstract only** (arXiv abstract, Crossref/PubMed abstract). No full texts were read. Where a statement in the existing draft depends on full-text content, it is flagged in Section 1.2. Raw API responses are cached in `work/lit/raw/` (arXiv) and `work/lit/raw_crossref/`; parsed abstracts for all 120 arXiv papers looked at in detail are in `work/lit/abstracts.json`; scripts are in `work/lit_scripts/`.

---

## 1. Verification of the existing `references.bib` (22 entries)

Method: arXiv entries were fetched by `id_list` and title and full author list compared character by character. DOI entries were resolved via `https://api.crossref.org/works/<doi>`.

### 1.1 Verification table

| key | identifier | status | notes (what the API returned) |
|---|---|---|---|
| maes2026lewm | arXiv:2603.19312 | OK | Title and 5 authors match (v3). |
| terver2025jepawm | arXiv:2512.24497 | OK | Title and 5 authors match (v4). |
| liu2026ajepa | arXiv:2609.31161 | OK | Title and 3 authors match. |
| vakalis2026gap | arXiv:2608.29998 | OK | Title matches. **Single author** (Donna Vakalis): the related-work text says "\citet{vakalis2026gap} point out"; this should be "points out". |
| li2026dygwm | arXiv:2610.19364 | OK | Title and all 9 authors match. |
| schutz2026gdm | arXiv:2609.28670 | OK | Title and 3 authors match. |
| li2026beliefgraph | arXiv:2610.05409 | OK | Title and 4 authors match. |
| yang2026worldasgraph | arXiv:2609.38927 | OK | Title and 6 authors match. |
| miao2026vclmu | arXiv:2610.04475 | OK | Title and 6 authors match. |
| nam2026cjepa | arXiv:2602.11389 | OK | Title and 5 authors match (v2). |
| assran2025vjepa2 | arXiv:2506.09985 | OK | Title matches; first three authors (Mido Assran, Adrien Bardes, David Fan) match, 30 authors in total, so "and others" is fine. |
| skenderi2023graphjepa | arXiv:2309.16014 | OK (venue can be added) | Title and 4 authors match. arXiv comment: "Accepted in Transactions of Machine Learning Research (TMLR)". Added as a `note` in the new bib. |
| sanchez2020gns | arXiv:2002.09405 | OK (venue can be added) | Title and 6 authors match. arXiv comment: "Accepted at ICML 2020". |
| klindt2026when | arXiv:2605.26379 | OK (venue can be added) | Title and 3 authors match. arXiv comment: "NeurIPS 2026 camera-ready". |
| assran2023ijepa | arXiv:2301.08243 | OK, but published version exists | Title and 8 authors match. Crossref: published at CVPR 2023, pp. 15619–15629, DOI 10.1109/cvpr52729.2023.01499. The new bib uses the CVPR record. |
| balestriero2025lejepa | arXiv:2511.08544 | OK | Title and 2 authors match. |
| zhou2024dinowm | arXiv:2411.04983 | OK | Title and 4 authors match. |
| roohani2024gears | 10.1038/s41587-023-01905-6 | OK (minor) | Crossref: same title/authors, Nature Biotechnology 42(6):927–935. Online 2023-08-17; volume year 2024. Issue number 6 can be added. |
| piccoli2026polymer | 10.1039/d5dd00308c | OK | Crossref: Digital Discovery 5(2):819–834, 2026; 3 authors match. A preprint also exists (arXiv:2506.18194, same title with capitalised "Joint Embedding Predictive Architecture"). |
| norman2019exploring | 10.1126/science.aax4438 | OK (minor) | Crossref: Science 365(6455):786–793, 2019; 8 authors (Norman, Horlbeck, Replogle, Ge, Xu, Jost, Gilbert, Weissman). Issue 6455 can be added. |
| ahlmann2025deep | 10.1038/s41592-025-02772-6 | OK | Crossref: Nature Methods 22(8):1657–1661, 2025; 3 authors match. |
| lecun2022path | (OpenReview) | NOT MACHINE-VERIFIABLE | OpenReview returned a browser-challenge page to the API; the item is not in Crossref. The challenge was not bypassed. The metadata is kept as is but should be checked by hand (expected: OpenReview id BZ5a1r-kVsf, version 0.9.2, 2022-06-27). |

**Bottom line:** no entry has a wrong ID, a wrong title or a wrong author list. Four entries can be upgraded with venue information (I-JEPA → CVPR 2023 with DOI; Graph-JEPA → TMLR; GNS → ICML 2020; Klindt et al. → NeurIPS 2026). One entry (LeCun 2022) could not be verified automatically.

### 1.2 Checks of claims in `sec_related.tex` against the abstracts

These are statements in the draft that the abstracts do not support directly. They may be correct from the full text, but as written they go beyond what was read.

| draft statement | what the abstract says | suggestion |
|---|---|---|
| "GDM ... reconstructs its inputs" | Abstract: "a sparse recurrent adjacency matrix ... together with a recurrent state-space architecture for modelling stochastic transitions". It does not mention a reconstruction/decoder loss. | Either check the full text or say "a recurrent state-space model over graph observations". |
| "BeliefGraph-JEPA ... uses a fixed driver graph" | Abstract: latent-effect states "are rolled forward under future drivers and routed through a graph to target-specific nodes". "Fixed" is not stated; the actions are *future drivers / exogenous forcings* of a multi-target time series, not interventions on graph nodes. | Write "routes the effect of future drivers through a graph to target nodes in a time series". |
| "World-as-Graph and Causal-JEPA treat objects as nodes" | WAG: "constructs time-varying latent graphs from object-centric slots". C-JEPA: object-level latent masking; the abstract does not mention a graph. | "World-as-Graph builds latent graphs over object slots; Causal-JEPA masks object-level latents". |
| "VCLMU models perturbation responses ... with a reconstruction loss" | Abstract: perturbations are "actions on these latent states" that "induce mechanism-specific stochastic transitions before decoding the resulting transcriptional response". No loss named. | "decodes the predicted latent transition back to expression". |
| Ahlmann-Eltze et al.: "an additive baseline that sums single-gene effects" | Abstract: "compared five foundation models and two other deep learning models against deliberately simple baselines ... None outperformed the baselines." The additive definition is not in the abstract. | Fine if confirmed in the full text (it is the well-known setup), but it is not verifiable from the abstract. |
| "To our knowledge, none of these combines a reconstruction-free objective, collapse regularisation, node-set actions on a graph state and planning in latent space." | Still true after this search, but several new papers cover large parts of it (Do-JEPA, EpiMind, Invariance-Is-Not-Enough, Sobal et al. 2022, Gulati & Nemenman 2026, Song & Cai 2026). See Section 4. | Add these and say which part each one already covers. |

---

## 2. Search log

All queries went to `https://export.arxiv.org/api/query` with `sortBy=relevance`, `max_results` 25–50 and ≥3 s between calls. "Total hits" is arXiv's `opensearch:totalResults`. Queries are grouped by the themes (a)–(g) of the brief; groups are in the order they were run. 133 distinct queries. In addition: 9 Crossref bibliographic queries (found: CPA, scGPT, Systema, Replogle 2022, Csendes 2025, Rubinstein 1999 CEM, I-JEPA at CVPR 2023, Schölkopf et al. 2021 in Proc. IEEE; not found: LeCun 2022), 13 Crossref DOI look-ups, 2 PubMed look-ups (scGPT, Replogle abstracts).

Theme mapping: queries 1–16 (a) JEPA foundations/theory; 17–27 (b) world models/planning; 28–38 (c) graph JEPA/SSL; 39–52 (d) graph world models/simulators; 53–60 (e) interventions/causal; 61–73 (f) perturbation prediction; 74–94 (g) distractors/nuisance and reconstruction vs. JEPA theory; 95–133 follow-up queries (graph + action + intervention combinations, SIGReg sensitivity, Balestriero/Klindt author searches, Perturb-seq world models). The numbering below is the order of execution.

Note on coverage: the arXiv API matches words, not concepts. Searches combining "graph", "intervention"/"clamp", "action-conditioned" and "JEPA" returned 0–4 hits each (queries 95–133), and none of those hits was a JEPA world model with node-set interventions. Papers only on bioRxiv, OpenReview or conference sites without an arXiv version are not covered, except the biology papers found through Crossref.

| # | arXiv query (search_query, sortBy=relevance) | total hits | returned |
|---|---|---|---|
| 1 | `all:"joint-embedding predictive architecture"` | 423 | 40 |
| 2 | `abs:JEPA AND abs:collapse` | 104 | 40 |
| 3 | `abs:JEPA AND abs:reconstruction AND abs:noisy` | 11 | 11 |
| 4 | `ti:"How JEPA Avoids Noisy Features"` | 1 | 1 |
| 5 | `abs:JEPA AND abs:"implicit bias"` | 1 | 1 |
| 6 | `ti:LeJEPA` | 12 | 12 |
| 7 | `abs:SIGReg` | 58 | 40 |
| 8 | `ti:VICReg` | 8 | 8 |
| 9 | `ti:"Bootstrap your own latent"` | 2 | 2 |
| 10 | `ti:V-JEPA` | 19 | 19 |
| 11 | `abs:JEPA AND abs:theory AND abs:identifiab*` | 0 | 0 |
| 12 | `ti:"V-JEPA" AND ti:features AND ti:video` | 1 | 1 |
| 13 | `abs:JEPA AND abs:identifiability` | 87 | 40 |
| 14 | `abs:"self-distillation" AND abs:noisy AND abs:features AND abs:linear` | 3 | 3 |
| 15 | `abs:JEPA AND abs:"slow features"` | 3 | 3 |
| 16 | `ti:"Revisiting Feature Prediction for Learning Visual Representations from Video"` | 1 | 1 |
| 17 | `ti:"Planning with latent dynamics models"` | 1 | 1 |
| 18 | `abs:JEPA AND abs:"world model" AND abs:planning` | 174 | 40 |
| 19 | `abs:"latent world model" AND abs:distractor*` | 6 | 6 |
| 20 | `ti:"TD-MPC2"` | 1 | 1 |
| 21 | `ti:"Temporal Difference Learning for Model Predictive Control"` | 1 | 1 |
| 22 | `ti:"Mastering Diverse Domains through World Models"` | 1 | 1 |
| 23 | `abs:"world model" AND abs:reconstruction-free` | 79 | 40 |
| 24 | `abs:JEPA AND abs:"world model" AND abs:generalization AND abs:theory` | 4 | 4 |
| 25 | `abs:JEPA AND abs:planner AND abs:"world model"` | 53 | 40 |
| 26 | `ti:"Do-JEPA"` | 1 | 1 |
| 27 | `abs:JEPA AND abs:intervention` | 30 | 30 |
| 28 | `abs:JEPA AND abs:graph` | 36 | 36 |
| 29 | `ti:JEPA AND ti:graph` | 5 | 5 |
| 30 | `ti:NodeJEPA` | 1 | 1 |
| 31 | `abs:JEPA AND abs:"graph neural network" AND abs:collapse` | 0 | 0 |
| 32 | `abs:JEPA AND abs:hypergraph` | 0 | 0 |
| 33 | `abs:JEPA AND abs:molecular AND abs:graph` | 3 | 3 |
| 34 | `abs:JEPA AND abs:"single-cell"` | 5 | 5 |
| 35 | `abs:JEPA AND abs:spiking AND abs:graph` | 1 | 1 |
| 36 | `ti:"Bootstrapped Representation Learning on Graphs"` | 0 | 0 |
| 37 | `ti:GraphMAE` | 3 | 3 |
| 38 | `ti:"Large-Scale Representation Learning on Graphs via Bootstrapping"` | 1 | 1 |
| 39 | `abs:"graph world model"` | 8 | 8 |
| 40 | `ti:"graph world model" OR ti:"graph world models"` | 12 | 12 |
| 41 | `abs:"world model" AND abs:"graph neural network" AND abs:action*` | 3 | 3 |
| 42 | `ti:"Graph Networks as Learnable Physics Engines for Inference and Control"` | 1 | 1 |
| 43 | `ti:"Interaction Networks for Learning about Objects, Relations and Physics"` | 1 | 1 |
| 44 | `ti:"Contrastive Learning of Structured World Models"` | 1 | 1 |
| 45 | `ti:"Learning Mesh-Based Simulation with Graph Networks"` | 1 | 1 |
| 46 | `ti:"Neural Dynamics on Complex Networks"` | 1 | 1 |
| 47 | `abs:"network dynamics" AND abs:"graph neural" AND abs:learn* AND abs:control` | 4 | 4 |
| 48 | `abs:"control of network dynamics" AND abs:neural` | 4 | 4 |
| 49 | `ti:"Graph Neural Ordinary Differential Equations"` | 6 | 6 |
| 50 | `abs:"dynamics on networks" AND abs:"neural ODE"` | 4 | 4 |
| 51 | `abs:"graph" AND abs:"world model" AND abs:JEPA AND abs:node*` | 3 | 3 |
| 52 | `abs:"gene regulatory network" AND abs:"world model"` | 1 | 1 |
| 53 | `abs:"causal representation learning" AND abs:interventions AND abs:identifiab*` | 0 | 0 |
| 54 | `ti:"Interventional Causal Representation Learning"` | 1 | 1 |
| 55 | `ti:"Toward Causal Representation Learning"` | 3 | 3 |
| 56 | `abs:"world model" AND abs:"interventions" AND abs:graph AND abs:latent` | 9 | 9 |
| 57 | `abs:"action-conditioned" AND abs:identifiab* AND abs:latent` | 0 | 0 |
| 58 | `ti:"Weakly supervised causal representation learning"` | 1 | 1 |
| 59 | `ti:"Learning Latent Causal Graphs via Mixture Oracles" OR ti:"CITRIS"` | 3 | 3 |
| 60 | `abs:"do-operator" AND abs:"world model"` | 0 | 0 |
| 61 | `ti:"Predicting cellular responses to complex perturbations in high-throughput screens"` | 0 | 0 |
| 62 | `ti:scGPT` | 2 | 2 |
| 63 | `abs:perturbation AND abs:"linear baseline" AND abs:single-cell` | 0 | 0 |
| 64 | `abs:"perturbation prediction" AND abs:benchmark AND abs:single-cell` | 14 | 14 |
| 65 | `abs:"virtual cell" AND abs:perturbation AND abs:"world model"` | 5 | 5 |
| 66 | `abs:Perturb-seq AND abs:"graph neural network" AND abs:prediction` | 3 | 3 |
| 67 | `abs:"genetic perturbation" AND abs:"additive" AND abs:baseline` | 3 | 3 |
| 68 | `ti:"compositional perturbation autoencoder" OR ti:"Learning interpretable cellular responses to complex perturbations"` | 0 | 0 |
| 69 | `abs:perturbation AND abs:"simple baselines" AND abs:"foundation models" AND abs:expression` | 0 | 0 |
| 70 | `abs:"perturbation" AND abs:"mean baseline" AND abs:transcriptom*` | 2 | 2 |
| 71 | `abs:GEARS AND abs:perturbation AND abs:baseline` | 6 | 6 |
| 72 | `abs:"Norman" AND abs:perturbation AND abs:combinatorial` | 0 | 0 |
| 73 | `ti:"PertEval-scFM" OR ti:"Systema"` | 0 | 0 |
| 74 | `ti:"Denoised MDPs"` | 1 | 1 |
| 75 | `abs:"task-irrelevant" AND abs:"world model" AND abs:reconstruction` | 9 | 9 |
| 76 | `abs:distractors AND abs:"model-based reinforcement learning" AND abs:reconstruction` | 6 | 6 |
| 77 | `ti:"Learning Invariant Representations for Reinforcement Learning without Reconstruction"` | 1 | 1 |
| 78 | `ti:"Learning Task Informed Abstractions"` | 1 | 1 |
| 79 | `ti:"Iso-Dream"` | 1 | 1 |
| 80 | `ti:"Dreaming: Model-based Reinforcement Learning by Latent Imagination without Reconstruction"` | 1 | 1 |
| 81 | `abs:"Noisy TV" OR abs:"noisy-TV"` | 10 | 10 |
| 82 | `ti:"Learning by Reconstruction Produces Uninformative Features For Perception"` | 1 | 1 |
| 83 | `abs:reconstruction AND abs:"uninformative features"` | 1 | 1 |
| 84 | `ti:"Understanding self-predictive learning for reinforcement learning"` | 1 | 1 |
| 85 | `ti:"Bridging State and History Representations: Understanding Self-Predictive RL"` | 1 | 1 |
| 86 | `ti:"Learning and Leveraging World Models in Visual Representation Learning"` | 1 | 1 |
| 87 | `abs:"joint embedding" AND abs:reconstruction AND abs:"noise" AND abs:theory AND abs:linear` | 0 | 0 |
| 88 | `abs:"self-predictive" AND abs:"distractors"` | 2 | 2 |
| 89 | `abs:JEPA AND abs:MAE AND abs:"noisy"` | 0 | 0 |
| 90 | `ti:"Data-Efficient Reinforcement Learning with Self-Predictive Representations"` | 1 | 1 |
| 91 | `ti:"Dream to Control"` | 2 | 2 |
| 92 | `ti:"Learning Latent Dynamics for Planning from Pixels"` | 1 | 1 |
| 93 | `abs:JEPA AND abs:distractor*` | 12 | 12 |
| 94 | `abs:"latent world model" AND abs:"nuisance"` | 3 | 3 |
| 95 | `abs:"world model" AND abs:graph AND abs:intervention* AND abs:node*` | 0 | 0 |
| 96 | `abs:JEPA AND abs:perturbation AND abs:gene` | 4 | 4 |
| 97 | `abs:JEPA AND abs:"temporally correlated"` | 3 | 3 |
| 98 | `abs:JEPA AND abs:noise AND abs:predictable` | 50 | 25 |
| 99 | `abs:"latent" AND abs:planning AND abs:"graph neural network" AND abs:"model predictive control"` | 1 | 1 |
| 100 | `abs:"cross-entropy method" AND abs:"latent" AND abs:graph AND abs:dynamics` | 0 | 0 |
| 101 | `abs:"epidemic" AND abs:"graph" AND abs:"world model"` | 2 | 2 |
| 102 | `abs:"network" AND abs:"node intervention*" AND abs:"learned dynamics"` | 0 | 0 |
| 103 | `abs:"causal" AND abs:"graph neural network" AND abs:interventions AND abs:dynamics AND abs:simulat*` | 0 | 0 |
| 104 | `abs:"self-supervised" AND abs:"graph" AND abs:dynamics AND abs:"joint embedding"` | 1 | 1 |
| 105 | `abs:JEPA AND abs:"time series" AND abs:"world model" AND abs:action*` | 3 | 3 |
| 106 | `abs:"world model" AND abs:"gene" AND abs:perturbation AND abs:latent AND abs:action*` | 2 | 2 |
| 107 | `abs:JEPA AND abs:"Gaussian" AND abs:"world model" AND abs:"collapse"` | 10 | 10 |
| 108 | `abs:JEPA AND abs:graph AND abs:dynamics` | 8 | 8 |
| 109 | `au:Balestriero AND abs:"world model"` | 24 | 24 |
| 110 | `au:Klindt AND abs:JEPA` | 3 | 3 |
| 111 | `abs:"latent planning" AND abs:graph AND abs:"world model" AND abs:node` | 0 | 0 |
| 112 | `abs:"perturbation" AND abs:"world model" AND abs:"gene regulatory"` | 0 | 0 |
| 113 | `abs:"intervention" AND abs:"latent world model" AND abs:effect` | 2 | 2 |
| 114 | `abs:"JEPA" AND abs:"reconstruction" AND abs:"controlled" AND abs:"world model"` | 33 | 30 |
| 115 | `abs:"reconstruction" AND abs:"latent prediction" AND abs:"world model" AND abs:comparison` | 0 | 0 |
| 116 | `abs:"world model" AND abs:"linear identifiability"` | 3 | 3 |
| 117 | `abs:"action-conditioned" AND abs:graph AND abs:JEPA` | 4 | 4 |
| 118 | `abs:"action-conditioned" AND abs:"graph neural network" AND abs:"world model"` | 1 | 1 |
| 119 | `abs:"clamp*" AND abs:"graph neural network" AND abs:dynamics AND abs:intervention*` | 0 | 0 |
| 120 | `abs:"interventions" AND abs:"graph neural network" AND abs:"gene regulatory" AND abs:dynamics AND abs:predict*` | 0 | 0 |
| 121 | `abs:"Kuramoto" AND abs:"neural" AND abs:control AND abs:learned` | 13 | 13 |
| 122 | `abs:"world model" AND abs:"power grid" AND abs:graph` | 0 | 0 |
| 123 | `abs:"latent dynamics" AND abs:"graph" AND abs:"self-supervised" AND abs:"without reconstruction"` | 0 | 0 |
| 124 | `abs:SIGReg AND abs:"world model" AND abs:hyperparameter` | 0 | 0 |
| 125 | `abs:"intervention fidelity" OR abs:"effect error" AND abs:"world model"` | 11 | 11 |
| 126 | `abs:"perturbation" AND abs:"latent space" AND abs:"Perturb-seq" AND abs:additive` | 0 | 0 |
| 127 | `abs:"world model" AND abs:"Perturb-seq"` | 1 | 1 |
| 128 | `abs:JEPA AND abs:CRISPR` | 0 | 0 |
| 129 | `abs:JEPA AND abs:"gene regulatory"` | 0 | 0 |
| 130 | `abs:JEPA AND abs:"network control"` | 1 | 1 |
| 131 | `abs:"world model" AND abs:"genetic perturbation*" AND abs:graph` | 1 | 1 |
| 132 | `abs:"latent world model" AND abs:"graph-structured" AND abs:action*` | 0 | 0 |
| 133 | `abs:JEPA AND abs:"node-level" AND abs:dynamics` | 0 | 0 |

---

## 3. Per-paper notes (all summaries ABSTRACT-BASED)

Format: **bib key** · identifier · *exact title* · authors · first-version date · venue (as stated by arXiv `journal_ref`/comment, or Crossref). **S:** summary from the abstract. **R:** how it relates to our study. Keys are those in `references_verified.bib`. ★ = one of the closest works (Section 4).

### 3.A JEPA foundations, objectives and theory

1. **assran2023ijepa** · arXiv:2301.08243 / DOI 10.1109/cvpr52729.2023.01499 · *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* · M. Assran, Q. Duval, I. Misra and others · 2023-01 · CVPR 2023.
   S: I-JEPA predicts the representations of several target blocks from one context block of the same image, without hand-made augmentations. Masking choices (large target blocks, spatially spread context) are key. Scales well with ViTs.
   R: Original JEPA instantiation; background citation for "predict embeddings, not inputs".
2. **bardes2024vjepa** · arXiv:2404.08471 · *Revisiting Feature Prediction for Learning Visual Representations from Video* · A. Bardes, Q. Garrido, J. Ponce and others · 2024-02.
   S: V-JEPA trains video models only with a feature-prediction objective, with no pretrained image encoder, text, negatives or reconstruction. Frozen-backbone results are strong on motion and appearance tasks.
   R: Background; feature prediction as a stand-alone objective in time.
3. **assran2025vjepa2** · arXiv:2506.09985 · *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning* · M. Assran, A. Bardes, D. Fan and others · 2025-06.
   S: Pretrains an action-free video JEPA on >1M hours of video, then post-trains an action-conditioned latent world model (V-JEPA 2-AC) on <62 h of robot video. It plans pick-and-place zero-shot on Franka arms from image goals.
   R: Large-scale action-conditioned JEPA planning; pixels, not graphs.
4. **balestriero2025lejepa** · arXiv:2511.08544 · *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics* · R. Balestriero, Y. LeCun · 2025-11.
   S: Argues the isotropic Gaussian is the optimal embedding distribution for minimising downstream risk and introduces SIGReg (Sketched Isotropic Gaussian Regularization) to enforce it. JEPA loss + SIGReg has a single trade-off hyperparameter, is linear in time/memory and is claimed stable across hyperparameters and architectures without stop-gradient or teacher–student.
   R: Source of our anti-collapse regulariser; the claimed hyperparameter stability is what our SIGReg-weight sweep tests on graphs.
5. **balestriero2025gaussian** · arXiv:2510.05949 · *Gaussian Embeddings: How JEPAs Secretly Learn Your Data Density* · R. Balestriero, N. Ballas, M. Rabbat, Y. LeCun · 2025-10.
   S: Shows the anti-collapse term of a JEPA provably estimates the data density, computable in closed form from the Jacobian (JEPA-SCORE).
   R: Theory of what the anti-collapse term does; possible tool for out-of-distribution detection of interventions (not used by us).
6. **littwin2024jepa** · arXiv:2407.03475 · *How JEPA Avoids Noisy Features: The Implicit Bias of Deep Linear Self Distillation Networks* · E. Littwin, O. Saremi, M. Advani and others · 2024-07 · technical report.
   S: In deep linear models, JEPA (self-distillation) and MAE learn similar features, but JEPA is biased toward "high-influence" features, i.e. features with large regression coefficients. Motivated by the observation that JEPA prioritises abstract over fine-grained, unpredictable features.
   R: Main theoretical support for hypothesis (i): JEPA de-prioritises low-predictability (noisy) channels. Note the bias is about influence/regression coefficient, which a temporally correlated nuisance channel can have.
7. **sobal2022jepa** ★ · arXiv:2211.10831 · *Joint Embedding Predictive Architectures Focus on Slow Features* · V. Sobal, J. S, S. Jalagam, N. Carion, K. Cho, Y. LeCun · 2022-11 · NeurIPS 2022 SSL workshop (per arXiv comment).
   S: Offline, reward-free comparison of JEPA (VICReg, SimCLR objectives) with a reconstruction model on a moving-dot environment with background distractors. JEPA is on par or better when distractor noise changes every step, but fails when the noise is fixed; a theoretical explanation is given.
   R: Direct precedent for our iid vs. temporally correlated nuisance result, in pixels and without actions on a graph. Our finding should be presented as a confirmation/extension of this.
8. **gulati2026contrast** ★ · arXiv:2606.07770 · *Contrast encodes inductive bias: separating slow noise from dynamics in predictive representation learning* · P. Gulati, I. Nemenman · 2026-06 · NeurIPS 2026 (per arXiv comment).
   S: When noise is roughly constant within a trajectory, contrastive predictive (JEPA-style) objectives encode the noise instead of the dynamical latents, and more data does not help. The failure is attributed to sampling negatives across trajectories; sampling negatives within a trajectory removes the shortcut.
   R: Strong support for hypothesis (i) (predictable/slow nuisance is captured). Their remedy concerns contrastive negatives; whether SIGReg, which also acts on the batch distribution, has the same failure is an open question our nuisance experiment speaks to.
9. **potapov2026reconstruction** ★ · arXiv:2603.14131 · *Is the reconstruction loss culprit? An attempt to outperform JEPA* · A. Potapov, O. Shcherbakov, I. Kravchenko · 2026-03.
   S: Controlled comparison of JEPA and autoencoders on a linear dynamical "TV-series" system with known latent state and one noise parameter. JEPA first looks more noise-robust, but autoencoder failures are traced to objective asymmetries and bottleneck/component selection (checked with PCA). A gated predictive autoencoder matches or beats JEPA.
   R: Important caution for our reconstruction-vs-JEPA comparison: differences can come from bottleneck and component selection, not reconstruction per se. Our "identical model with reconstruction" design should state how it controls for this.
10. **balestriero2024learning** · arXiv:2402.11337 · *Learning by Reconstruction Produces Uninformative Features For Perception* · R. Balestriero, Y. LeCun · 2024-02.
    S: Reconstruction allocates capacity to the subspace explaining most pixel variance, which is uninformative for perception (TinyImageNet: top-90%-variance subspace gives 45% accuracy, bottom 20% gives 55%). Some denoising strategies (masking) help, others (additive Gaussian noise) provably do not.
    R: Support for hypothesis (ii): reconstruction spends capacity on high-variance channels regardless of task relevance, which is what a high-variance nuisance channel exploits.
11. **bardes2022vicreg** · arXiv:2105.04906 · *VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning* · A. Bardes, J. Ponce, Y. LeCun · 2021-05 · ICLR 2022 (per arXiv comment).
    S: Avoids collapse with an explicit per-dimension variance term plus covariance decorrelation.
    R: Alternative anti-collapse regulariser; natural ablation against SIGReg.
12. **grill2020byol** · arXiv:2006.07733 · *Bootstrap your own latent: A new approach to self-supervised Learning* · J.-B. Grill, F. Strub, F. Altché and others · 2020-06.
    S: Online network predicts an EMA target network's representation of another view; no negatives.
    R: EMA/stop-gradient route to avoiding collapse, which our SIGReg setup does without.
13. **tang2022understanding** · arXiv:2212.03319 · *Understanding Self-Predictive Learning for Reinforcement Learning* · Y. Tang, Z. D. Guo, P. H. Richemond and others · 2022-12.
    S: Trivial constant representations minimise self-prediction error; faster predictor optimisation and semi-gradient updates prevent collapse. In an idealised setting, self-predictive learning performs a spectral decomposition of the transition matrix.
    R: Collapse theory for latent self-prediction in RL; motivates explicit regularisation.
14. **ni2024bridging** · arXiv:2401.08898 · *Bridging State and History Representations: Understanding Self-Predictive RL* · T. Ni, B. Eysenbach, E. Seyedsalehi and others · 2024-01 · ICLR 2024 (per arXiv comment).
    S: Many state/history abstraction methods share a self-predictive idea; gives theory for stop-gradient and a minimalist algorithm, validated on MDPs with distractors and POMDPs.
    R: Self-predictive (decoder-free) representations in MDPs with distractors; RL counterpart to our nuisance study.
15. **garrido2024iwm** · arXiv:2403.00504 · *Learning and Leveraging World Models in Visual Representation Learning* · Q. Garrido, M. Assran, N. Ballas, A. Bardes, L. Najman, Y. LeCun · 2024-03.
    S: Image World Models predict the effect of photometric transformations in latent space; conditioning, prediction difficulty and capacity matter, and the level of abstraction (invariant vs. equivariant) can be controlled.
    R: "Action" = transformation applied to input; conceptual precursor to action-conditioned latent prediction.
16. **yu2025auxiliary** · arXiv:2509.12249 · *Why and How Auxiliary Tasks Improve JEPA Representations* · J. Yu, S. Chen, M. Liu and others · 2025-09.
    S: Proves a "No Unhealthy Representation Collapse" theorem: in deterministic MDPs, zero latent-transition and auxiliary losses force non-equivalent observations to distinct latents.
    R: Theory for which distinctions an action-conditioned JEPA keeps; relevant to whether nuisance channels are kept or dropped.
17. **demelocosta2026drive** · arXiv:2610.02344 · *Drive vs. Decay: On the Training Dynamics of Joint-Embedding Predictive Architectures* · J. L. De Melo Costa, S. W. Ahn, F. Popineau, A. Rimmel, B.-L. Doan · 2026-10 · NeurIPS 2026 (per arXiv comment).
    S: Linearising JEPA dynamics around collapse gives per-mode drive/decay ratios that predict a phase boundary between collapse and non-collapse, confirmed on >800 Tabular-JEPA configurations.
    R: Theory for collapse sensitivity to hyperparameters (claim iii).
18. **das2026lejepa** · arXiv:2611.31216 · *LeJEPA Features Are Not Isotropic, and Should Not Be* · R. Das, P. Chaudhari · 2026-11.
    S: Shows SIGReg in practice does not achieve isotropy, and that the alignment term conflicts with SIGReg by coupling magnitude and direction. Proposes PolarReg.
    R: Direct evidence that SIGReg's effect depends on its interaction with the prediction loss — relevant to our SIGReg-weight sweep.
19. **wu2026visreg** · arXiv:2606.02572 · *VISReg: Variance-Invariance-Sketching Regularization for JEPA training* · H. Wu, R. Balestriero, M. Levine · 2026-06.
    S: Says SIGReg lacks flexibility and suffers from vanishing gradients under collapse; replaces covariance in VICReg with a sliced-Wasserstein sketching term.
    R: Names a specific SIGReg failure mode (vanishing gradients near collapse) we can check for at low SIGReg weight.
20. **zimmermann2025kerjepa** · arXiv:2512.19605 · *KerJEPA: Kernel Discrepancies for Euclidean Self-Supervised Learning* · E. Zimmermann, H. Wiltzer, J. Szeto, D. Alvarez-Melis, L. Mackey · 2025-12.
    S: Shows SIGReg's Epps–Pulley test approximates a sliced MMD to a Gaussian, and generalises to other kernels/priors for better stability.
    R: Interpretation of SIGReg as a kernel discrepancy; possible regulariser ablation.
21. **zhao2026subjepa** · arXiv:2605.09241 · *Sub-JEPA: Subspace Gaussian Regularization for Stable End-to-End World Models* · K. Zhao, D. Nie, Y. Lin and others · 2026-05.
    S: Argues an isotropic Gaussian prior in the ambient space is too strong a bias; applying Gaussian constraints in random subspaces beats LeWM on four control tasks.
    R: Evidence that the SIGReg strength/geometry trades off stability and flexibility in world models (claim iii).
22. **demirel2026lambdajepa** · arXiv:2609.35288 · *$λ$-JEPA Spectral Anti-Collapse Regularization for Self-Supervised Learning* · B. Demirel, C. Dominé, V. Maiorca and others · 2026-09.
    S: Projector-level anti-collapse does not prevent dimensional collapse in the backbone; a spectral λ-balance regulariser (SACReg) raises backbone rank and improves over LeJEPA/VISReg.
    R: Points to measuring effective rank of the encoder output, not just the regularised layer.
23. **chen2026impossibility** · arXiv:2612.26987 · *Why JEPA and LeJEPA Can Fail at Every Global Optimum: A Mathematical Impossibility Result for Predictive Representation Learning* · T. Chen · 2026-12.
    S: Constructs processes where every global optimum of self-prediction and of two-view LeJEPA with SIGReg yields a nearly useless code; also examples where an action-conditioned loss selects a code useless for control and where only the background is transmitted.
    R: Theoretical counterexamples to "JEPA keeps what matters"; supports reporting effect accuracy directly rather than inferring it from loss.
24. **klindt2026when** · arXiv:2605.26379 · *When Does LeJEPA Learn a World Model?* · D. Klindt, Y. LeCun, R. Balestriero · 2026-05 · NeurIPS 2026 (per arXiv comment).
    S: Proves LeJEPA linearly identifies latents in worlds with stationary additive-noise transitions, and that the Gaussian is the unique latent distribution for which this holds; linear orthogonal identifiability enables optimal latent planning.
    R: Theory behind our recipe; our graph systems with clamps are non-stationary under intervention, so the assumptions may not hold — worth stating.
25. **zheng2026dsreg** · arXiv:2610.09457 · *DSReg: Provably Recovering Individual World Latents without Reconstruction* · Y. Zheng, D. Klindt, R. Balestriero, B. Schölkopf · 2026-10.
    S: JEPAs identify latents only up to a linear map; under "Structural Diversity", a post-hoc dependency-sparsity regulariser recovers individual latents up to signed permutation without a decoder.
    R: Relevant if we want per-node latents to align with nodes (node-wise identifiability).

### 3.B Latent / JEPA world models, planning, and their failure modes

26. **lecun2022path** · OpenReview (not machine-verified) · *A Path Towards Autonomous Machine Intelligence* · Y. LeCun · 2022.
    R: Position paper introducing JEPA world models. Not read in this pass.
27. **zhou2024dinowm** · arXiv:2411.04983 · *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning* · G. Zhou, H. Pan, Y. LeCun, L. Pinto · 2024-11.
    S: Predicts future DINOv2 patch features from offline trajectories "without reconstructing the visual world" and plans by optimising action sequences toward goal features; zero-shot on six environments.
    R: Frozen-encoder latent planning baseline; our encoder is trained end-to-end.
28. **maes2026lewm** ★ · arXiv:2603.19312 · *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels* · L. Maes, Q. Le Lidec, D. Scieur, Y. LeCun, R. Balestriero · 2026-03.
    S: First JEPA world model trained stably end-to-end from pixels with only next-embedding prediction plus a Gaussian regulariser, reducing loss hyperparameters from six to one; ~15M parameters, plans up to 48× faster than foundation-model-based world models.
    R: Our recipe is LeWM's (prediction + SIGReg + latent planning) moved to a graph state with node-set interventions.
29. **terver2025jepawm** · arXiv:2512.24497 · *What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?* · B. Terver, T.-Y. Yang, J. Ponce, A. Bardes, Y. LeCun · 2025-12.
    S: Systematic study of architecture, training objective and planner for "JEPA-WMs"; the combined recipe beats DINO-WM and V-JEPA-2-AC on navigation and manipulation.
    R: Design-choice study in pixels; our study is the analogous controlled study on graphs, with reconstruction as an explicit control.
30. **sobal2025pldm** · arXiv:2502.14819 · *Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models* · V. Sobal, W. Zhang, K. Cho, R. Balestriero, T. G. J. Rudner, Y. LeCun · 2025-02.
    S: Compares offline RL and planning with a JEPA latent dynamics model on navigation; planning generalises better to unseen layouts and is more data-efficient, and handles suboptimal data well.
    R: Supports latent planning from reward-free offline data, which is our setup.
31. **cui2026generalization** · arXiv:2606.27014 · *A Generalization Theory for JEPA-Based World Models* · J. Cui, Q. Zhang, H. Wen, L. Cheng, Y. Wang · 2026-06.
    S: Casts JEPA world-model training as low-rank factorisation of an action-conditioned co-occurrence matrix and links pretraining error to planning regret with a finite-sample bound. Experiments: "latent-level prediction exhibits greater robustness under unpredictable observations".
    R: Theory + evidence for hypothesis (i) (robustness to unpredictable observations) and for latent dimension trade-offs.
32. **resani2026dojepa** ★ · arXiv:2609.37378 · *Do-JEPA: From Masking to Intervention in Latent World Models* · H. Resani, J. Q. Shi · 2026-09.
    S: Runs the simulator from the same saved state under an action and a reference action and trains the model to predict the latent difference Δz, with effect, support, propagation and invariance losses. In a synthetic object system it finds the intervened object and recovers a ring-shaped propagation graph; from pixels the effect loss lowers latent effect error by 28.4% on LeWM.
    R: Closest on the *metric*: "effect error" of an action vs. a reference action is essentially our effect accuracy. Differs: objects/pixels not node clamps on a graph state; requires paired counterfactual rollouts for training; does not compare to a reconstruction twin or study nuisance channels.
33. **vakalis2026gap** · arXiv:2608.29998 · *The Intervention Gap in Latent World Models* · D. Vakalis · 2026-08.
    S: Defines planning-time intervention fidelity — whether the model's open-loop transitions move task variables as matched environment interventions do. In TD-MPC2, return falls as operator error grows while reward error stays flat; LeWM's imagined five-step effects are worse than predicting no effect.
    R: Motivates measuring effect accuracy directly; supplies the "worse than no-effect" baseline idea, which we should report.
34. **liu2026ajepa** · arXiv:2609.31161 · *I Act Therefore I Am: When Is JEPA's Action-Conditioning Enough to Learn Causal Mechanisms?* · Y. Liu, Z. Huang, J. Q. Shi · 2026-09.
    S: Identifiability of latent causal states from action-conditioned prediction + entropy maximisation, up to component-wise invertible maps and permutation; key condition is sufficient action-induced variation in transition mechanisms. A-JEPA instantiates it.
    R: Theory for why diverse node-set interventions should help identify the state; suggests ablating action diversity.
35. **balestriero2026counterfactual** · arXiv:2611.24778 · *Counterfactual World Models: JEPAs That Reason About "What If"* · R. Balestriero, Y. LeCun, K. Varaku · 2026-11.
    S: Proves factual-only world models cannot answer counterfactuals in general; under separable action/disturbance forces, the counterfactual is approximately the observed outcome plus the difference of model predictions under the two actions, with O(h²) error.
    R: Gives a principled reading of "effect = prediction(a) − prediction(reference)", the same contrast our effect accuracy uses.
36. **li2026invariance** ★ · arXiv:2612.07779 · *Invariance Is Not Enough: Action-Grounding for Distractor-Robust Planning with JEPA World Models* · J. Li, Z. Song · 2026-12.
    S: In a controlled testbed, predictable distractors can displace control-state information from a JEPA latent; on PushT, appearance-invariant latents can still mis-score plans. CALI adds predictive equivalence across distractor views plus an inverse-dynamics loss.
    R: Very close evidence for our temporally-correlated-nuisance result, in pixels. Cite as prior evidence; inverse dynamics is a possible remedy to test.
37. **toso2026jepabisim** · arXiv:2602.18639 · *JEPA-Bisim: Learning Robust Visual Representations for Planning with Joint-Embedding Predictive World Models* · L. F. Toso, D. Shadunts, Y. Lu and others · 2026-02.
    S: DINO-WM-type JEPAs degrade at test time because they are sensitive to "slow features" (background changes, distractors); a bisimulation encoder improves robustness.
    R: Support for hypothesis (i) (slow nuisance hurts JEPA).
38. **byrd2026cfjepa** · arXiv:2610.00727 · *CF-JEPA: Improving Robustness of JEPA World Models via Controllability Factorization* · M. Byrd, R. Wright, S. Ha · 2026-09.
    S: JEPA world models "are still sensitive to these distractor signals and experience latent collapse"; splitting the latent into controllable/uncontrollable parts fixes this.
    R: Supports that JEPA is not automatically distractor-robust; factorisation is a candidate remedy.
39. **li2026dueling** · arXiv:2608.06706 · *Dueling World Models: Advantage-Style Action Channels for Common-Mode Distractor Rejection* · J. Li, Y. Fei, Z. Zhou, H. Hayashi · 2026-08.
    S: With uncontrolled motion, latent world models go "action-blind" while loss improves; subtracting the mean prediction over actions cancels action-independent distractors. Boundary: distractors whose motion tracks the action.
    R: Read-out-time remedy that could be applied to our graph model; supports measuring action effects as differences.
40. **ivashkov2026sensorimotor** · arXiv:2606.20104 · *Sensorimotor World Models: Perception for Action via Inverse Dynamics* · P. Ivashkov, R. Balestriero, B. Schölkopf · 2026-06 · NeurIPS 2026 (per arXiv comment).
    S: Inverse-dynamics regularisation alone prevents collapse and biases latents toward controllable degrees of freedom, suppressing uncontrollable distractors.
    R: Alternative to SIGReg with built-in distractor suppression; good ablation.
41. **toso2026unstable** · arXiv:2610.07540 · *Preserving Unstable Modes Through Inverse Dynamics in JEPA World Models* · L. F. Toso, Y. LeCun, J. Anderson, O. Bounou · 2026-10.
    S: Next-step prediction plus anti-collapse regularisation can minimise loss while collapsing controllable unstable modes; an inverse-dynamics loss makes the encoder injective on the reachable subspace (proved for linear systems).
    R: Anti-collapse is not enough to keep action-relevant directions; relevant to long-horizon stability and effect accuracy.
42. **lei2026misjudge** · arXiv:2612.32755 · *How World Models Misjudge Actions: A Case Study of LeWM* · Y. Lei · 2026-12 · ICLR 2027 (per arXiv comment).
    S: In LeWM, realised-endpoint scoring ranks candidates better than predicted-endpoint scoring; e.g. Cube's action encoder nearly ignores differences that move the object. Training-free planner changes help; architecture changes do not reliably.
    R: Evidence that LeWM-type models can misjudge action effects; motivates our effect-accuracy metric.
43. **zhang2026select** · arXiv:2609.05461 · *Do Latent World Models Really Select the Right Actions?* · Z. Zhang, Z. Li · 2026-08.
    S: For JEPA-WM and DINO-WM, the latent goal-distance score picks better than chance but the top-scored candidate at the end of a PointMaze search is no more likely to succeed than a random one.
    R: Recommends reporting score quality next to planning success — directly applicable to our CEM results.
44. **yin2026planner** · arXiv:2611.41001 · *Measuring the Planner in Latent World Model Evaluation* · K. Yin, Y. Xie, S. Yin, P. Zou, Y. Liu · 2026-11.
    S: Bounds the planner's share of failures; rate-matched CEM beats released CEM in all nine model–benchmark settings, and ~55% of reported failures are attributed to search.
    R: Our CEM planning results should separate model error from planner error (e.g. planner with true simulator).
45. **li2026rcaux** · arXiv:2605.07278 · *Predictive but Not Plannable: RC-aux for Latent World Models* · W. Li, G. Li, K. Maeda, T. Ogawa, M. Haseyama · 2026-05 · NeurIPS 2026 (per arXiv comment).
    S: Accurate short-horizon prediction can coexist with a latent space poorly aligned to planning; multi-horizon prediction and reachability supervision improve LeWM planning.
    R: Supports separating prediction accuracy from planning success in our evaluation.
46. **baur2026doubt** · arXiv:2611.34830 · *Not all world models can doubt: how training objective and architecture shape epistemic uncertainty in JEPA and RSSM world models* · S. Baur, W. Samek, J. Ma · 2026-11.
    S: Controlled comparison of LeWM (JEPA) and DreamerV3 (RSSM, reconstruction). The reconstruction objective weights entities by pixel area, so small objects can be lost; JEPA passes state perturbations through to uncertainty.
    R: Another controlled JEPA-vs-reconstruction comparison (pixels); supports hypothesis (ii) in the "small but important entity" form.
47. **zhang2026hwm** · arXiv:2604.03208 · *Hierarchical Planning with Latent World Models* · W. Zhang, B. Terver, A. Zholus and others · 2026-04 · CoRL 2026 (per arXiv comment).
    S: Multi-timescale latent world models with latent macro-actions for hierarchical MPC; 70% vs 0% on real Franka pick-and-place.
    R: Long-horizon planning remedy; background.
48. **wang2026straightening** · arXiv:2603.12231 · *Temporal Straightening for Latent Planning* · Y. Wang, O. Bounou, G. Zhou and others · 2026-03 · ICML 2026 (per arXiv comment).
    S: A curvature regulariser straightens latent trajectories so Euclidean latent distance tracks geodesic distance, improving gradient-based planning.
    R: Latent geometry matters for planning cost; relevant to our CEM cost in latent space.
49. **oved2026shorthops** · arXiv:2612.11606 · *Short Hops, Long Plans: Training-Free Long-Horizon Planning with JEPA World Models* · T. Oved, L. Wolf · 2026-12.
    S: Success of a JEPA planner drops sharply with goal distance; prediction errors grow with horizon and the planner exploits them; planning over a graph of offline data fixes much of it.
    R: Evidence on long-horizon rollout error in JEPA WMs.
50. **yalovetzky2026lehami** · arXiv:2610.15267 · *LeHami: Symplectic Latent Dynamics Toward Long-Horizon Rollouts in World Models* · R. Yalovetzky, R. Balestriero, Y. LeCun · 2026-10.
    S: Unconstrained autoregressive JEPA predictors contract the latent distribution over long rollouts; a symplectic Hamiltonian predictor prevents this.
    R: Names rollout contraction as a JEPA failure mode — a concrete thing to measure in our long-horizon stability test.
51. **lv2026leshell** · arXiv:2612.27309 · *LeShell: Planning on the Gaussian Shell of LeWorldModel* · K. Lv, H. Fan, X. Dong · 2026-12.
    S: SIGReg pushes embeddings onto a thin shell of radius √d; distant states become near-orthogonal and ℓ2 distances plateau, which hurts CEM planning; a learned proposal/progress planner improves LeWM+CEM by 14.6–38.3 points.
    R: A SIGReg-specific planning issue: with strong SIGReg, latent ℓ2 costs saturate. Relevant to interpreting our SIGReg-weight vs. planning results.
52. **zoabi2026hjepa** · arXiv:2609.33497 · *Hamiltonian JEPA: Action-Conditioned World Models with an Inherited Control State* · T. Zoabi, A. Ali, L. Wolf · 2026-09.
    S: Separates a wide perceptual code (Bures–Wasserstein prior) from a low-rank control state evolving under port-Hamiltonian dynamics; strong results on pixel control benchmarks.
    R: Background on structured predictors.
53. **ma2026dewm** · arXiv:2612.28582 · *Decoupled Latent Dynamics for Reconstruction-Free World Models* · J. Ma, Q. Hu, Y. Qin and others · 2026-12.
    S: Uniform next-latent prediction favours globally predictive features over fine spatial detail; splitting task-state and spatial-detail components helps.
    R: Another statement of JEPA's bias toward globally predictable features.
54. **maes2026stableworldmodel** · arXiv:2602.08968 · *stable-worldmodel-v1: Reproducible World Modeling Research and Evaluation* · L. Maes, Q. Le Lidec, D. Haramati and others · 2026-02.
    S: Modular world-model library with environments that have controllable factors of variation; used to study zero-shot robustness of DINO-WM.
    R: Reference implementation ecosystem; possible venue for releasing our graph environment.
55. **ulmen2025statespace** · arXiv:2508.10489 · *Learning State-Space Models of Dynamic Systems from Arbitrary Data using Joint Embedding Predictive Architectures* · J. Ulmen, G. Sundaram, D. Görges · 2025-08 · IFAC 2025 (per arXiv comment).
    S: Combines sequence embeddings with neural ODEs in a JEPA to learn latent state-space models (pendulum from images).
    R: JEPA for dynamical systems identification; small-scale precedent.
56. **hansen2022tdmpc** · arXiv:2203.04955 · *Temporal Difference Learning for Model Predictive Control* · N. Hansen, X. Wang, H. Su · 2022-03.
    S: Task-oriented latent dynamics model for short-horizon trajectory optimisation plus a learned terminal value, both trained by TD learning.
    R: Decoder-free latent MPC with reward; our planner is reward-free.
57. **hansen2024tdmpc2** · arXiv:2310.16828 · *TD-MPC2: Scalable, Robust World Models for Continuous Control* · N. Hansen, H. Su, X. Wang · 2023-10 · ICLR 2024 (per arXiv comment).
    S: Decoder-free implicit world model with local latent trajectory optimisation; 104 tasks with one hyperparameter set; a 317M agent for 80 tasks.
    R: Main decoder-free MBRL baseline family.
58. **hafner2019planet** · arXiv:1811.04551 · *Learning Latent Dynamics for Planning from Pixels* · D. Hafner, T. Lillicrap, I. Fischer and others · 2018-11.
    S: PlaNet learns a latent dynamics model with deterministic and stochastic parts from images and plans online in latent space.
    R: Classic reconstruction-based latent planning (CEM in latent space); historical contrast.
59. **hafner2020dreamer** · arXiv:1912.01603 · *Dream to Control: Learning Behaviors by Latent Imagination* · D. Hafner, T. Lillicrap, J. Ba, M. Norouzi · 2019-12.
    S: Learns behaviours by backpropagating value gradients through imagined latent trajectories.
    R: Reconstruction-based world-model contrast.
60. **hafner2023dreamerv3** · arXiv:2301.04104 · *Mastering Diverse Domains through World Models* · D. Hafner, J. Pasukonis, J. Ba, T. Lillicrap · 2023-01.
    S: DreamerV3 solves >150 tasks with one configuration using normalisation, balancing and transformations.
    R: The standard reconstruction-based world model.
61. **schwarzer2021spr** · arXiv:2007.05929 · *Data-Efficient Reinforcement Learning with Self-Predictive Representations* · M. Schwarzer, A. Anand, R. Goel, R. D. Hjelm, A. Courville, P. Bachman · 2020-07.
    S: Predicts its own EMA-target latent states several steps ahead with a transition model; large gains on Atari-100k.
    R: Early multi-step latent self-prediction with actions.
62. **burchi2024mudreamer** · arXiv:2405.15083 · *MuDreamer: Learning Predictive World Models without Reconstruction* · M. Burchi, R. Timofte · 2024-05.
    S: Replaces Dreamer's pixel reconstruction with value and action prediction; batch norm is needed to prevent collapse; more robust to natural-video backgrounds.
    R: Supports hypothesis (ii) and the need for collapse control without reconstruction.
63. **hauri2026dreamercdp** · arXiv:2603.07083 · *Dreamer-CDP: Improving Reconstruction-free World Models Via Continuous Deterministic Representation Prediction* · M. Hauri, F. Zenke · 2026-03.
    S: A JEPA-style predictor on continuous deterministic representations matches Dreamer on Crafter without reconstruction.
    R: Evidence that reconstruction-free can match reconstruction on hard benchmarks.

### 3.C Graph JEPA and graph self-supervised learning

64. **skenderi2023graphjepa** · arXiv:2309.16014 · *Graph-level Representation Learning with Joint-Embedding Predictive Architectures* · G. Skenderi, H. Li, J. Tang, M. Cristani · 2023-09 · TMLR (per arXiv comment).
    S: Graph-JEPA predicts latent representations of masked subgraphs from a context subgraph, with a hyperbolic-coordinate target; good graph classification/regression.
    R: First graph JEPA; static graph-level SSL, no dynamics or actions.
65. **zhang2026nodejepa** · arXiv:2608.04381 · *NodeJEPA: Structure-Conditioned Latent Prediction for Node-Level Graph Self-Supervised Learning* · T. Zhang, J. Xu, J. Chen, J. Li, Y. Xiao, Q. Wang · 2026-08.
    S: Masks k-hop ego-subgraphs and predicts EMA-target latents of masked nodes with a structure-conditioned predictor; variance, covariance and Laplacian spectral regularisers stabilise training. States that attribute-reconstructing methods "can entangle representations with low-level input statistics".
    R: Node-level graph JEPA (static); supports (ii) for graphs.
66. **xu2026hpjepa** · arXiv:2608.00491 · *HP-JEPA: Hierarchical Partitioning for Multi-Resolution Graph Joint-Embedding Predictive Learning* · R. Xu, J. Qu, W. Gao and others · 2026-08.
    S: Multi-resolution partitions for graph JEPA; beats Graph-JEPA on 6 of 8 tasks.
    R: Static graph JEPA; background.
67. **iyer2026mjepa** · arXiv:2610.25163 · *M-JEPA: Predictive Self-Supervised Learning for Molecular Graphs with Scaffold-Shift Evaluation on Tox21* · K. Iyer, N. Sabar · 2026-10 · J. Chem. Inf. Model. 2026 (per arXiv journal_ref).
    S: Masks chemically coherent subgraphs and regresses EMA-teacher embeddings; beats compute-matched InfoNCE on ESOL; Tox21 gains are assay-dependent.
    R: Molecular graph JEPA; background.
68. **piccoli2026polymer** · DOI 10.1039/d5dd00308c (preprint arXiv:2506.18194) · *Joint embedding predictive architecture for self-supervised pretraining on polymer molecular graphs* · F. Piccoli, G. Vogel, J. M. Weber · 2026 · Digital Discovery 5(2).
    S: JEPA pretraining on polymer graphs improves downstream property prediction, especially with very few labels.
    R: Molecular graph JEPA; background.
69. **kulczykowski2026lejepa** · arXiv:2609.04261 · *Self-Supervised Pretraining of Molecular Graph Encoders with LeJEPA* · M. Kulczykowski, R. Łabędzki · 2026-09.
    S: LeJEPA with SIGReg on molecular GNNs (GPS, D-MPNN): frozen-probe gains (ogbg-molhiv ROC-AUC 0.788 vs 0.665) but no robust fine-tuning gains; embeddings saturate at ~16–32 effective dimensions.
    R: **Only prior use of SIGReg on graphs found**; static molecules. The low effective dimension is relevant to our SIGReg analysis.
70. **rabby2026graphjepa** · arXiv:2608.20516 · *When Graph-JEPA Learns the Wrong Thing: Diagnosing and Repairing Category-Conditional Collapse* · G. Rabby, S. Auer · 2026-08.
    S: A Graph-JEPA with healthy linear-probe accuracy and effective rank carries zero usable instance information; the degenerate solution is a global minimum of the predictor/EMA objective.
    R: Collapse diagnosis on graphs (claim iii); warns that rank/probe metrics can look healthy while the representation is useless.
71. **wang2026gbjepa** · arXiv:2608.05928 · *Graph-structured joint-embedding prediction for single-cell transcriptomics* · Y. Wang, Z. Zang, Y. Liu, Z. Lei, S. Z. Li · 2026-08.
    S: GB-JEPA uses graph-connected gene blocks as latent prediction units; the graph controls the scale and predictability of self-supervision. Evaluated on cell annotation and perturbation-response prediction among others.
    R: Gene-graph JEPA for single cells — closest graph-JEPA work in biology, but representation learning, not action-conditioned dynamics.
72. **elsheikh2026celljepa** · arXiv:2602.02093 · *Cell-JEPA: Latent Representation Learning for Single-Cell Transcriptomics* · A. ElSheikh, R.-X. Wang, W. Wu and others · 2026-02.
    S: Reconstruction of masked counts treats technical noise (>90% dropout) as signal; latent prediction is more dropout-robust. On perturbation prediction it improves absolute-state reconstruction but not effect-size estimation.
    R: Supports (ii) in biology, and its perturbation finding mirrors ours: state accuracy ≠ effect accuracy.
73. **zhang2026sgjepa** · arXiv:2607.18412 · *Scalable and Efficient Joint Spiking Embedding Predictive Architecture for Large-Scale Dynamic Graphs* · H. Zhang, Y. Zhu, H. Zhong, L. Chen, Z. Zheng · 2026-07.
    S: Spiking JEPA that splits nodes into context/target along time on dynamic graphs; scales to 13M edges without edge-level reconstruction.
    R: Dynamic-graph JEPA without actions.
74. **thakoor2022bgrl** · arXiv:2102.06514 · *Large-Scale Representation Learning on Graphs via Bootstrapping* · S. Thakoor, C. Tallec, M. G. Azar and others · 2021-02 · ICLR 2022 (per arXiv comment).
    S: BGRL predicts alternative augmentations of the graph (BYOL-style), no negatives; scales to hundreds of millions of nodes.
    R: Predictive (non-reconstructive) graph SSL precedent.
75. **hou2022graphmae** · arXiv:2205.10803 · *GraphMAE: Self-Supervised Masked Graph Autoencoders* · Z. Hou, X. Liu, Y. Cen and others · 2022-05 · KDD 2022 (per arXiv comment).
    S: Masked feature reconstruction with scaled cosine error makes graph autoencoders competitive.
    R: Reconstructive graph SSL contrast.

### 3.D Graph world models, learned graph simulators, dynamics on networks

76. **battaglia2016interaction** · arXiv:1612.00222 · *Interaction Networks for Learning about Objects, Relations and Physics* · P. W. Battaglia, R. Pascanu, M. Lai, D. Rezende, K. Kavukcuoglu · 2016-12 · NeurIPS 2016 (per arXiv comment).
    S: Graph-input model for object/relation reasoning that simulates physical trajectories over thousands of steps.
    R: Origin of learned graph simulators.
77. **sanchezgonzalez2018graph** · arXiv:1806.01242 · *Graph networks as learnable physics engines for inference and control* · A. Sanchez-Gonzalez, N. Heess, J. T. Springenberg and others · 2018-06 · ICML 2018 (per arXiv comment).
    S: Graph-network forward models that generalise across systems, support system identification and gradient-based planning/control.
    R: Graph dynamics model used for control — predecessor of our planning-on-graphs setup (state-space, supervised next-state).
78. **sanchez2020gns** · arXiv:2002.09405 · *Learning to Simulate Complex Physics with Graph Networks* · A. Sanchez-Gonzalez, J. Godwin, T. Pfaff, R. Ying, J. Leskovec, P. W. Battaglia · 2020-02 · ICML 2020 (per arXiv comment).
    S: GNS represents particles as graph nodes and computes dynamics with message passing; long-term accuracy depends on message-passing steps and on noise injection against error accumulation.
    R: Supervised graph simulator; their noise-injection finding is relevant to our long-horizon stability results.
79. **pfaff2021meshgraphnets** · arXiv:2010.03409 · *Learning Mesh-Based Simulation with Graph Networks* · T. Pfaff, M. Fortunato, A. Sanchez-Gonzalez, P. W. Battaglia · 2020-10 · ICLR 2021 (per arXiv journal_ref).
    S: MeshGraphNets learn mesh-based simulation with message passing and adaptive remeshing.
    R: Background on graph simulators.
80. **kipf2020cswm** · arXiv:1911.12247 · *Contrastive Learning of Structured World Models* · T. Kipf, E. van der Pol, M. Welling · 2019-11 · ICLR 2020 (per arXiv comment).
    S: C-SWMs structure each state embedding as a set of object representations and relations modelled by a GNN, trained contrastively, in environments where an agent manipulates objects; they "overcome limitations of models based on pixel reconstruction".
    R: Important early precedent: reconstruction-free, GNN-based latent world model in agent-manipulated environments (objects as nodes, contrastive rather than SIGReg). Should be cited as a close ancestor.
81. **zang2020ndcn** · arXiv:1908.06491 · *Neural Dynamics on Complex Networks* · C. Zang, F. Wang · 2019-08.
    S: Combines ODEs and GNNs to learn continuous-time dynamics on complex networks.
    R: Network-dynamics learning (supervised, no actions).
82. **poli2019gde** · arXiv:1911.07532 · *Graph Neural Ordinary Differential Equations* · M. Poli, S. Massaroli, J. Park, A. Yamashita, H. Asama, J. Park · 2019-11.
    S: Continuous-depth GNNs (GDEs), useful in dynamic settings.
    R: Background on graph neural ODEs.
83. **schutz2026gdm** · arXiv:2609.28670 · *Beyond Static Graph World Models: Learning Stochastic Latent Dynamics over Evolving Topologies* · A. Schutz, N. Hawes, V.-A. Darvariu · 2026-09.
    S: GDM uses a sparse recurrent adjacency and an RSSM for stochastic transitions over evolving topologies; introduces a graph-kernel MMD metric (GDD) for joint graph-state distributions.
    R: Graph world model with stochastic dynamics and evolving topology; not JEPA (loss not stated in abstract).
84. **li2026dygwm** · arXiv:2610.19364 · *Dynamic Graph World Modelling: Learning Future Dynamics from Temporal Context* · B. Li, Y. Yang, Y. Huang and others · 2026-10.
    S: Predicts future node and relation representations with a dual-level joint-embedding objective "without reconstructing the raw graph"; evaluated on link prediction and node classification.
    R: Reconstruction-free graph world model, but no actions, interventions or planning.
85. **li2026beliefgraph** ★ · arXiv:2610.05409 · *BeliefGraph-JEPA: Structured Latent World Models for Action-Conditioned Time Series* · Y. Li, K. Ni, Z. Tan, T. Chen · 2026-10.
    S: Factorises future-driver influence into typed latent-effect states rolled forward and routed through a graph to target nodes in a JEPA; beats baselines on four multi-target systems.
    R: Action-conditioned JEPA with graph routing; actions are exogenous drivers of a time series, not do-interventions on graph nodes; no planning or nuisance study.
86. **yang2026worldasgraph** · arXiv:2609.38927 · *World-as-Graph: Relational World Modeling Through Latent Space Graphs* · Y. Yang, S. Huang, Y. Huang, F. Ke, J. Han, X. Zheng · 2026-09.
    S: Builds time-varying latent graphs from object slots with relation-aware masking in JEPA-style predictive learning; visual reasoning and robotic manipulation.
    R: Graph is inferred over visual objects; we work with a given graph state.
87. **nam2026cjepa** · arXiv:2602.11389 · *Causal-JEPA: Learning World Models through Object-Level Latent Masking* · H. Nam, Q. Le Lidec, L. Maes, Y. LeCun, R. Balestriero · 2026-02.
    S: Masks object-level latents so each masked object must be inferred from context, giving counterfactual-like queries; ~20% gain on counterfactual VQA and planning with 1% of the latent features.
    R: Object-centric JEPA world model; masking is an intervention on what the model sees, not on the system.
88. **feng2025gwm** · arXiv:2507.10539 · *Graph World Model* · T. Feng, Y. Wu, G. Lin, J. You · 2025-07.
    S: A world model over graph-structured multimodal states that represents tasks as action nodes, with message passing in token or embedding space; six task types.
    R: Name clash to note; "actions" are task nodes in a multimodal graph, not physical interventions.
89. **liu2026gwmsurvey** · arXiv:2604.27895 · *Graph World Models: Concepts, Taxonomy, and Future Directions* · J. Liu, S. Yang, M. Wang, Y. Wang, B. Yu · 2026-04.
    S: Survey defining graph world models with a taxonomy of spatial, physical and logical relational inductive biases; calls for dedicated benchmarks.
    R: Useful framing citation; positions our work under "physical RIB".
90. **su2026epimind** ★ · arXiv:2609.35545 · *Graph World Models for Constrained Epidemic Policy Planning* · Y. Su, R. Shelim, L. Wang, W. Saad, N. Ramakrishnan · 2026-09.
    S: EpiMind: a graph-factored recurrent state-space model gives policy-conditioned rollouts from regional latent beliefs; graph-temporal ADMM plans regional interventions under shared-resource constraints. 29% lower admission RMSE than graph-free dynamics.
    R: **Closest on the setting**: node-level (regional) interventions on a graph, learned latent dynamics, planning. Differs: RSSM (generative), constrained ADMM planner, epidemic domain, no reconstruction-free/SIGReg comparison, no nuisance analysis.
91. **song2026rollout** ★ · arXiv:2606.27780 · *Understanding Rollout Error in Graph World Models* · X. Song, Z. Cai · 2026-06.
    S: Derives topology-aware bounds on rollout error in graph world models (fixed and dynamic edges); error and planning regret grow with horizon; Error-Aware GWM improves long-horizon stability.
    R: Directly relevant to our long-horizon rollout stability measurements on graphs; cite for theory of graph-dependent error growth.
92. **ding2026worldgraph** · arXiv:2609.34159 · *WorldGraph: Graph-Native World Modeling* · Z. Ding, Y. Li, X. Xie · 2026-09.
    S: Treats evolving graphs as the world; benchmark GWM-Zero for node/edge/graph transitions on temporal graph data; graph transformer + GRPO.
    R: Graph-as-world framing without interventions.

### 3.E Interventions, identifiability, causal representation learning

93. **scholkopf2021causal** · DOI 10.1109/jproc.2021.3058954 (arXiv:2102.11107) · *Toward Causal Representation Learning* · B. Schölkopf, F. Locatello, S. Bauer and others · 2021 · Proc. IEEE 109(5).
    S: Review linking causal inference and ML; frames causal representation learning as discovering high-level causal variables from low-level observations.
    R: Framing for interventions as actions.
94. **ahuja2023interventional** · arXiv:2209.11924 · *Interventional Causal Representation Learning* · K. Ahuja, D. Mahajan, Y. Wang, Y. Bengio · 2022-09.
    S: Perfect do-interventions leave geometric signatures in latent support, giving identification up to permutation and scaling; imperfect interventions give block-affine identification.
    R: Theory supporting do-style clamps as informative actions.
95. **lippe2022citris** · arXiv:2202.03169 · *CITRIS: Causal Identifiability from Temporal Intervened Sequences* · P. Lippe, S. Magliacane, S. Löwe, Y. M. Asano, T. Cohen, E. Gavves · 2022-02 · ICML 2022 (per arXiv comment).
    S: VAE-based causal representation learning from temporal image sequences with known intervention targets; identifiability for multidimensional factors.
    R: Known-target interventions in temporal sequences — same information structure as our node-set clamps, but reconstruction-based.
96. **brehmer2022weakly** · arXiv:2203.16437 · *Weakly supervised causal representation learning* · J. Brehmer, P. de Haan, P. Lippe, T. Cohen · 2022-03 · NeurIPS 2022 (per arXiv comment).
    S: Causal variables and structure are identifiable from paired pre/post samples under random unknown interventions.
    R: Theory for learning from intervention pairs.
97. (also in 3.B) **liu2026ajepa**, **resani2026dojepa**, **vakalis2026gap**, **balestriero2026counterfactual**, **klindt2026when**, **zheng2026dsreg**.

### 3.F Perturbation-response prediction (Perturb-seq) and virtual-cell world models

98. **norman2019exploring** · DOI 10.1126/science.aax4438 · *Exploring genetic interaction manifolds constructed from rich single-cell phenotypes* · T. M. Norman, M. A. Horlbeck, J. M. Replogle and others · 2019 · Science 365(6455).
    S (from Science editor's summary in Crossref): CRISPR-mediated pooled perturbation screens with single-cell RNA-seq readout are used to map genetic interactions as positions on a transcriptional "manifold".
    R: Our real-data test set.
99. **replogle2022mapping** · DOI 10.1016/j.cell.2022.05.013 · *Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq* · J. M. Replogle, R. A. Saunders, A. N. Pogson and others · 2022 · Cell 185(14).
    S: (PubMed record retrieved; abstract text truncated in our fetch.) Genome-scale Perturb-seq screen.
    R: Larger dataset used by the Delta-Gap and Systema papers; possible extension.
100. **roohani2024gears** · DOI 10.1038/s41587-023-01905-6 · *Predicting transcriptional outcomes of novel multigene perturbations with GEARS* · Y. Roohani, K. Huang, J. Leskovec · 2023 (online) / 2024 (vol. 42) · Nature Biotechnology.
    S: Deep learning plus a gene–gene knowledge graph predicts responses to single and multigene perturbations, including combinations of never-perturbed genes; 40% higher precision for genetic-interaction subtypes.
    R: Graph-based perturbation predictor; the natural deep baseline we do not run.
101. **lotfollahi2023cpa** · DOI 10.15252/msb.202211517 · *Predicting cellular responses to complex perturbations in high-throughput screens* · M. Lotfollahi, A. Klimovskaia Susmelj, C. De Donno and others · 2023 · Mol. Syst. Biol. 19(6).
    S: Compositional perturbation autoencoder combines linear-model interpretability with deep learning; predicts unseen dosages, cell types, drug combinations, and imputes missing Perturb-seq combinations.
    R: Reconstruction-based (autoencoder) perturbation model; compositional/additive latent arithmetic is a point of comparison.
102. **cui2024scgpt** · DOI 10.1038/s41592-024-02201-0 · *scGPT: toward building a foundation model for single-cell multi-omics using generative AI* · H. Cui, C. Wang, H. Maan and others · 2024 · Nature Methods 21(8).
    S (PubMed abstract): Generative pretrained transformer on >33M cells, adapted to cell annotation, integration, perturbation response prediction and network inference.
    R: Foundation-model baseline that the linear-baseline papers test.
103. **ahlmann2025deep** · DOI 10.1038/s41592-025-02772-6 · *Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines* · C. Ahlmann-Eltze, W. Huber, S. Anders · 2025 · Nature Methods 22(8).
    S: Five foundation models and two other deep models are compared with deliberately simple baselines for single and double perturbations; none outperforms the baselines.
    R: Source of our additive reference.
104. **csendes2025benchmarking** · DOI 10.1186/s12864-025-11600-2 · *Benchmarking foundation cell models for post-perturbation RNA-seq prediction* · G. Csendes, G. Sanz, K. Z. Szalay, B. Szalai · 2025 · BMC Genomics 26.
    S: The mean-of-training-examples baseline beats scGPT and scFoundation; Perturb-seq benchmarks have low perturbation-specific variance.
    R: Second independent "simple baseline wins" result; supports using simple baselines and delta-space metrics.
105. **vinastorne2025systema** · DOI 10.1038/s41587-025-02777-8 · *Systema: a framework for evaluating genetic perturbation response prediction beyond systematic variation* · R. Viñas Torné, M. Wiatrak, Z. Piran and others · 2025 · Nature Biotechnology 44(6).
    S: Methods struggle beyond systematic perturbed-vs-control variation; common metrics overestimate performance; Systema focuses on perturbation-specific effects.
    R: Our Norman evaluation should use perturbation-specific (delta) metrics as Systema recommends.
106. **gao2026deltagap** · arXiv:2611.10658 · *The Delta Gap: Cellular World Models for Perturbation Response Prediction Are Far Harder Than Global Correlation Implies* · J. Gao · 2026-11.
    S: On Replogle K562, GEARS reaches global Pearson 0.977 but delta Pearson 0.076, and a mean-training-delta baseline reaches 0.267; proposes delta-space evaluation.
    R: Same message as our "effect accuracy" on synthetic graphs, in biology: predict the effect, not the state.
107. **bendidi2026occam** · arXiv:2611.21959 · *OCCAM: Improved Single-Cell Representation Learning and Perturbation Effect Prediction* · I. Bendidi, K. Kenyon-Dean, A. K. Denton, A. Genovesio, E. Noutahi · 2026-11.
    S: An MLP framework; for double perturbations it composes learned single-gene responses and reduces error vs. competing models and summed single-gene effects.
    R: Recent claim of beating the additive baseline on doubles — a relevant comparison for our Norman result.
108. **qiu2026chreode** · arXiv:2605.28111 · *Chreode: A Cell World Model for One-Step Temporal Dynamics and Perturbation Prediction* · M. Qiu, G. Zheng, Y. Xu and others · 2026-05.
    S: One-step action-conditioned cell-state transition model; as an embedding for GEARS it lowers DE20 MSE on Norman from 0.2121 to 0.1858.
    R: Another "cell world model" evaluated on Norman.
109. **miao2026vclmu** · arXiv:2610.04475 · *VCLMU: Mechanism-Centric Virtual Cell World Modeling for Perturbation Response* · Y. Miao, A. Dehghani Amirabad, S. Oloff, J. Huang, T. Cui, R. Liao · 2026-10.
    S: Cell state as Latent Mechanism Units; perturbations are actions inducing stochastic latent transitions that are decoded to expression; two-stage pretraining; gains on six perturbation-disjoint benchmarks.
    R: Action-on-latent-state view of perturbations, with decoding to expression.
110. **wei2025vcworld** · arXiv:2512.00306 · *VCWorld: A Biological World Model for Virtual Cell Simulation* · Z. Wei, R. Ma, Z. Wang and others · 2025-11 · ICLR 2026 (per arXiv comment).
    S: LLM-driven white-box simulator using structured biological knowledge for drug perturbations.
    R: Different paradigm (LLM reasoning); background for "virtual cell world model".

### 3.G Distractors, nuisance and task-irrelevant information in world models

111. **zhang2021dbc** · arXiv:2006.10742 · *Learning Invariant Representations for Reinforcement Learning without Reconstruction* · A. Zhang, R. McAllister, R. Calandra, Y. Gal, S. Levine · 2020-06 · ICLR 2021 (per arXiv comment).
    S: Bisimulation-metric representations ignore task-irrelevant details (moving distractors, natural video backgrounds) without reconstruction.
    R: Reward-based route to distractor invariance (we use no reward).
112. **fu2021tia** · arXiv:2106.15612 · *Learning Task Informed Abstractions* · X. Fu, G. Yang, P. Agrawal, T. Jaakkola · 2021-06.
    S: MBRL struggles to prioritise task-relevant features; TIA separates reward-correlated features from distractors with two cooperative reconstruction models.
    R: Reconstruction-based remedy for distractors.
113. **wang2022denoised** · arXiv:2206.15477 · *Denoised MDPs: Learning World Models Better Than the World Itself* · T. Wang, S. S. Du, A. Torralba, P. Isola, A. Zhang, Y. Tian · 2022-06.
    S: Classifies information by controllability and reward relevance and learns a world model that factors out noise distractors.
    R: Taxonomy (controllable vs. not, reward-relevant vs. not) that maps onto our nuisance channels (uncontrollable; iid vs. predictable).
114. **pan2022isodream** · arXiv:2205.13817 · *Iso-Dream: Isolating and Leveraging Noncontrollable Visual Dynamics in World Models* · M. Pan, X. Zhu, Y. Wang, X. Yang · 2022-05.
    S: Inverse dynamics separates controllable and noncontrollable dynamics in a Dreamer-style model.
    R: Separation of uncontrollable dynamics; contrast.
115. **okada2021dreaming** · arXiv:2007.14535 · *Dreaming: Model-based Reinforcement Learning by Latent Imagination without Reconstruction* · M. Okada, T. Taniguchi · 2020-07 · ICRA 2021 (per arXiv comment).
    S: Autoencoding in Dreamer causes "object vanishing"; a decoder-free contrastive objective fixes it.
    R: Support for (ii).
116. **deng2022dreamerpro** · arXiv:2110.14565 · *DreamerPro: Reconstruction-Free Model-Based Reinforcement Learning with Prototypical Representations* · F. Deng, I. Jang, S. Ahn · 2021-10.
    S: Reconstruction-based MBRL often fails to discard task-irrelevant details; prototypes learned from recurrent states improve robustness.
    R: Support for (ii).
117. **zhu2023repo** · arXiv:2309.00082 · *RePo: Resilient Model-Based Reinforcement Learning by Regularizing Posterior Predictability* · C. Zhu, M. Simchowitz, S. Gadipudi, A. Gupta · 2023-08.
    S: Constrains observation→latent information while staying predictive of dynamics and reward; resilient to distractors including "noisy TVs".
    R: Information-bottleneck view of distractor robustness.
118. **hutson2024policy** · arXiv:2412.05766 · *Policy-shaped prediction: avoiding distractions in model-based reinforcement learning* · M. Hutson, I. Kauvar, N. Haber · 2024-12 · NeurIPS 2024 (per arXiv comment).
    S: Reconstruction-based MBRL is vulnerable when parts of the world are highly predictable but irrelevant; the model can "exhaust its capacity on meaningless content". Shows this for DreamerV3 and DreamerPro.
    R: Strongest statement of (ii) for *predictable* distractors — the case where our JEPA also struggles; so on predictable nuisance both objectives are expected to suffer.

### 3.H Planning algorithm

119. **rubinstein1999cem** · DOI 10.1023/a:1010091220143 · *The Cross-Entropy Method for Combinatorial and Continuous Optimization* · R. Rubinstein · 1999 · Methodology and Computing in Applied Probability 1(2):127–190.
    R: Citation for CEM (metadata only, abstract not read).

### 3.I Looked at but not recommended

- arXiv:2608.11174 (*VIScore*, Wu, Balestriero, Levine): **withdrawn** — arXiv admin comment says the version was removed by arXiv administrators. Do not cite.
- Many domain-application JEPAs (audio, EEG, remote sensing, driving, medical imaging, wireless) found by queries 1–2: not relevant to the graph/intervention question.
- arXiv:2609.33347, 2611.25415 and other planner-engineering papers for pixel JEPAs: too specific.

---

## 4. Closest prior work and how it differs

Our setting has five parts: **(A)** reconstruction-free latent prediction, **(B)** explicit collapse regularisation (SIGReg), **(C)** actions = do-interventions/clamps on node sets of a graph state, **(D)** planning in latent space (CEM), **(E)** controlled comparison with an identical reconstruction-trained model and a nuisance-channel analysis (iid vs. temporally correlated), plus a SIGReg-weight sweep and a Perturb-seq check.

| work | A | B | C | D | E | main difference from us |
|---|---|---|---|---|---|---|
| **Do-JEPA** (resani2026dojepa) | yes | (builds on LeWM) | interventions on objects/pixels, Δz vs. reference action | no (abstract) | no | Same *quantity* (effect of an action relative to a reference action) but used as a **training loss** that needs paired counterfactual simulator rollouts; objects in pixels, not node clamps on a graph; no reconstruction twin, no nuisance study. Our effect accuracy is an *evaluation* metric on a model trained only on factual transitions. |
| **EpiMind** (su2026epimind) | no (graph-factored RSSM, generative) | no | **yes**: regional interventions on a region graph | yes (graph-temporal ADMM, constrained) | no | Closest **setting**: node-level interventions on a graph with learned latent dynamics and planning. But it is a recurrent state-space model, not a JEPA; no SIGReg; the question is constrained epidemic policy, not representation objective. |
| **LeWorldModel** (maes2026lewm) | yes | yes (Gaussian regulariser = SIGReg) | no (continuous control actions, pixels) | yes (CEM) | no | Same training recipe; we move it to graph states with node-set clamps and add the reconstruction twin and nuisance analysis. |
| **BeliefGraph-JEPA** (li2026beliefgraph) | yes (JEPA) | not stated in abstract | partly: future drivers routed through a graph to target nodes | no | no | Action-conditioned graph JEPA for forecasting; actions are exogenous drivers, not do-interventions; no planning. |
| **DyG-WM** (li2026dygwm) | yes ("without reconstructing the raw graph") | not stated | no actions | no | no | Reconstruction-free graph world model for link prediction/node classification, action-free. |
| **C-SWM** (kipf2020cswm) | yes (contrastive) | contrastive negatives | objects as GNN nodes, agent actions | no (abstract) | compared with pixel reconstruction | Early reconstruction-free GNN world model with agent actions. Differs: contrastive hinge loss not SIGReg, objects discovered from pixels, no do-clamps on node sets, no planning or nuisance study. |
| **Sobal et al. 2022** (sobal2022jepa) | yes | VICReg / SimCLR | no actions | no | **yes**: JEPA vs. reconstruction under changing vs. fixed distractor noise | Already shows our nuisance pattern (JEPA fine with noise that changes every step, fails with fixed noise) in pixels. Our result is a replication/extension on graphs with SIGReg and interventions. |
| **Gulati & Nemenman 2026**; **Li & Song 2026 (Invariance Is Not Enough)**; **Potapov et al. 2026** | yes | contrastive / SIGReg-type (LeWM-like) / none | no / pixel actions / no | no / yes / no | yes (slow vs. fast noise; predictable distractors; JEPA vs. AE in linear system) | Together these cover the nuisance hypothesis in non-graph settings. Potapov et al. warn that AE-vs-JEPA gaps can come from bottleneck/component selection. |
| **Song & Cai 2026** (song2026rollout) | not stated | no | graph-structured planning environments | yes (planning regret) | no | Theory and experiments on rollout-error growth in graph world models — relevant to our long-horizon stability claim, but not JEPA-specific. |
| **Vakalis 2026**; **Lei 2026**; **Zhang & Li 2026** | evaluated on LeWM/JEPA-WM/DINO-WM | — | pixel control | yes | no | Audit whether latent world models get action effects right; we turn the same concern into a metric on graphs with known ground-truth effects. |
| **Kulczykowski & Łabędzki 2026** | yes (LeJEPA) | **SIGReg on graphs** | no (static molecules) | no | no | Only prior SIGReg-on-GNN work found; static property prediction. |

**Honest verdict.** No paper found in this search combines all of (A)–(E). But every single ingredient has close precedent:
- the nuisance finding (iid noise ignored, temporally correlated/slow noise captured) is **already reported** for pixel JEPAs by Sobal et al. (2022), Gulati & Nemenman (2026) and Li & Song (2026), and is consistent with Toso et al. (2026, JEPA-Bisim) and Byrd et al. (2026, CF-JEPA);
- the "effect accuracy" metric is very close to Do-JEPA's effect error and Vakalis's operator error / "worse than no effect" comparison;
- a graph world model with node-level interventions and planning exists (EpiMind), but it is generative/RSSM;
- reconstruction-free GNN world models with actions go back to C-SWM (2019);
- SIGReg has been used on GNNs (static molecules).
So the defensible novelty is the **controlled combination on graphs** — one architecture trained with and without reconstruction, node-set do-actions with known ground-truth effects, effect accuracy + long-horizon stability + CEM planning + nuisance type + SIGReg weight, and a Perturb-seq check — not any single component. The related-work paragraph should say this explicitly and cite Sobal 2022, Gulati 2026, Li & Song 2026, Do-JEPA, EpiMind, C-SWM and Song & Cai 2026, which the current draft does not.

---

## 5. Claims in the literature relevant to our hypotheses (verbatim abstract quotes)

### (i) JEPA ignores unpredictable (high-noise) features but not predictable/slow ones

- **Sobal et al. 2022** (sobal2022jepa): "We find that JEPA methods perform on par or better than reconstruction when distractor noise changes every time step, but fail when the noise is fixed. Furthermore, we provide a theoretical explanation for the poor performance of JEPA-based methods with fixed noise, highlighting an important limitation."
- **Gulati & Nemenman 2026** (gulati2026contrast): "Specifically, when noise features remain approximately constant within each trajectory, contrastive predictive objectives preferentially encode these features instead of the true latent variables governing the system." — and — "We argue that this failure is a property of the objective itself, shared by a long line of contrastive predictive objectives that sample negatives across trajectories."
- **Li & Song 2026** (li2026invariance): "In a controlled testbed, predictable distractors can displace control-state information from the latent."
- **Littwin et al. 2024** (littwin2024jepa): "A common motivation for using the JEPA approach over MAE is that the JEPA objective prioritizes abstract features over fine-grained pixel information (which can be unpredictable and uninformative)." — and — "JEPAs are biased to learn high-influence features, i.e., features characterized by having high regression coefficients."
- **Cui et al. 2026** (cui2026generalization): "In validation experiments, latent-level prediction exhibits greater robustness under unpredictable observations and difficult planning tasks."
- **Toso et al. 2026, JEPA-Bisim** (toso2026jepabisim): "recent latent predictive architectures (JEPAs), including the DINO world model (DINO-WM), display a degradation in test time robustness due to their sensitivity to ``slow features". These include visual variations such as background changes and distractors that are irrelevant to the task being solved."
- **Byrd et al. 2026, CF-JEPA** (byrd2026cfjepa): "JEPA-style latent world models seem like a natural approach for this, as they do not perform pixel-level reconstruction; however, they are still sensitive to these distractor signals and experience latent collapse."
- **Li et al. 2026, Dueling World Models** (li2026dueling): "when a scene contains motion the agent does not control, they quietly go action-blind: predictions for different actions become indistinguishable even as the training loss keeps improving."
- **Ma et al. 2026, DeWM** (ma2026dewm): "existing approaches typically apply a uniform next-latent-state prediction mechanism to predictive factors with different temporal properties. This tends to favor globally predictive features at the expense of fine-grained spatial information".
- Counterpoints / cautions:
  - **Potapov et al. 2026** (potapov2026reconstruction): "While an initial comparison suggests JEPA is markedly more robust to noise, further diagnostics show that autoencoder failures are strongly influenced by asymmetries in objectives and by bottleneck/component-selection effects (confirmed by PCA baselines)."
  - **Chen 2026** (chen2026impossibility): "An action-conditioned loss can select a code useless for control. An active supply penalty can transmit only the background at every optimum."

### (ii) Reconstruction wastes capacity on distractors / high-variance or predictable-but-irrelevant content

- **Balestriero & LeCun 2024** (balestriero2024learning): "We show that the former allocates a model's capacity towards a subspace of the data explaining the observed variance--a subspace with uninformative features for the latter."
- **Hutson et al. 2024** (hutson2024policy): "a known vulnerability of reconstruction-based MBRL consists of scenarios in which detailed aspects of the world are highly predictable, but irrelevant to learning a good policy. Such scenarios can lead the model to exhaust its capacity on meaningless content, at the cost of neglecting important environment dynamics."
- **Burchi & Timofte 2024, MuDreamer** (burchi2024mudreamer): "while the reconstruction loss is essential to Dreamer's performance, it also necessitates modeling unnecessary information. Consequently, Dreamer sometimes fails to perceive crucial elements which are necessary for task-solving when visual distractions are present in the observation".
- **Deng et al. 2021, DreamerPro** (deng2022dreamerpro): "Top-performing Model-Based Reinforcement Learning (MBRL) agents, such as Dreamer, learn the world model by reconstructing the image observations. Hence, they often fail to discard task-irrelevant details and struggle to handle visual distractions."
- **Okada & Taniguchi 2020, Dreaming** (okada2021dreaming): "this autoencoding based approach often causes object vanishing, in which the autoencoder fails to perceives key objects for solving control tasks".
- **Baur et al. 2026** (baur2026doubt): "Its reconstruction objective weights an entity by the pixels it covers, so a small object can be lost due to the training objective."
- **Hauri & Zenke 2026, Dreamer-CDP** (hauri2026dreamercdp): "Existing approaches typically employ reconstruction-based objectives in the observation space, which can render representations sensitive to task-irrelevant details."
- **ElSheikh et al. 2026, Cell-JEPA** (elsheikh2026celljepa): "With dropout rates exceeding 90%, reconstruction objectives encourage models to encode measurement artifacts rather than stable cellular programs."
- **Zhang et al. 2026, NodeJEPA** (zhang2026nodejepa), graph setting: "Self-supervised learning on graphs is largely shaped by contrastive methods that depend on carefully designed augmentations, and by generative methods that reconstruct node attributes in the input space. Both paradigms can entangle representations with low-level input statistics rather than with relational structure."
- **Kipf et al. 2019, C-SWM** (kipf2020cswm): "Our experiments demonstrate that C-SWMs can overcome limitations of models based on pixel reconstruction and outperform typical representatives of this model class in highly structured environments".

Note for the paper: (i) and (ii) together predict that **for iid nuisance JEPA should beat reconstruction, while for predictable/temporally correlated nuisance both may fail** (Sobal 2022 for JEPA; Hutson 2024 for reconstruction). That matches the hypothesis structure of our nuisance experiment.

### (iii) Collapse and sensitivity to the regulariser

- **Maes et al. 2026, LeWM** (maes2026lewm): "existing methods remain fragile, relying on complex multi-term losses, exponential moving averages, pre-trained encoders, or auxiliary supervision to avoid representation collapse." — and — "This reduces tunable loss hyperparameters from six to one compared to the only existing end-to-end alternative."
- **Balestriero & LeCun 2025, LeJEPA** (balestriero2025lejepa): "(i) single trade-off hyperparameter, (ii) linear time and memory complexity, (iii) stability across hyper-parameters, architectures (ResNets, ViTs, ConvNets) and domains".
- **Das & Chaudhari 2026** (das2026lejepa): "The SIGReg term in LeJEPA regularizes features to have an isotropic Gaussian distribution. Our first result is to show that this regularizer, in practice, cannot achieve its goal." — and — "the alignment term in LeJEPA conflicts with SIGReg, because it couples the magnitude of the features with their directions."
- **Wu et al. 2026, VISReg** (wu2026visreg): "Sketching-based methods such as SIGReg address this by aligning embeddings to an isotropic Gaussian, but lack flexibility and suffer from vanishing gradients under collapse."
- **Zhao et al. 2026, Sub-JEPA** (zhao2026subjepa): "Without sufficient structural constraints, excessive representational variance causes the model to collapse to trivial solutions." — and — "enforcing an isotropic Gaussian prior directly in this ambient space introduces an overly strong bias." (Whitespace restored: the arXiv abstract text has missing spaces, e.g. "representationalvariance".)
- **Lv et al. 2026, LeShell** (lv2026leshell): "In high dimensions, embeddings concentrate on a thin Gaussian shell of radius $\sqrt{d_z}$. Distant states are nearly orthogonal, so ambient $\ell_2$ distances plateau near $\sqrt{2d_z}$ and static angular distances saturate."
- **De Melo Costa et al. 2026** (demelocosta2026drive): "Joint-Embedding Predictive Architectures (JEPAs) are prone to representation collapse, typically mitigated through empirical heuristics." — and — "The framework predicts a phase boundary, which we confirm empirically across more than 800 Tabular-JEPA configurations."
- **Toso et al. 2026, unstable modes** (toso2026unstable): "we demonstrate that next step prediction combined with anti-collapse regularization does not guarantee that controllable unstable modes are preserved: the training loss can be minimized while these modes are collapsed".
- **Yalovetzky et al. 2026, LeHami** (yalovetzky2026lehami): "unconstrained autoregressive predictors may contract the latent distribution over long rollouts."
- **Rabby & Auer 2026** (rabby2026graphjepa), graph setting: "This is a property of the objective's optimum: the degenerate solution is a global minimum of the coupled predictor/EMA-target objective, present already at init."
- **Tang et al. 2022** (tang2022understanding): "trivial representations (such as constants) minimize the prediction error, yet it is obviously undesirable to converge to such solutions."
- **Klindt et al. 2026** (klindt2026when): "Our main result is that among all such worlds, the Gaussian is the unique latent distribution for which this guarantee holds."
- **Kulczykowski & Łabędzki 2026** (kulczykowski2026lejepa), SIGReg on GNNs: "Embeddings saturate at ~16-32 effective dimensions".

### (iv) Perturbation prediction: simple baselines and state-vs-effect accuracy (for the Norman experiment)

- **Ahlmann-Eltze et al. 2025** (ahlmann2025deep): "Here we compared five foundation models and two other deep learning models against deliberately simple baselines for predicting transcriptome changes after single or double perturbations. None outperformed the baselines".
- **Csendes et al. 2025** (csendes2025benchmarking): "Surprisingly, we found that even the simplest baseline model—taking the mean of training examples—outperformed scGPT and scFoundation."
- **Viñas Torné et al. 2025, Systema** (vinastorne2025systema): "we show that current methods struggle to generalize beyond systematic variation, the consistent transcriptional differences between perturbed and control cells arising from selection biases or confounders."
- **Gao 2026, Delta Gap** (gao2026deltagap): "On the Replogle K562 screen (509 unseen perturbations, 5000 genes), GEARS achieves global Pearson 0.977, but its delta Pearson is only 0.076. A trivial baseline predicting mean training delta achieves 0.267, which is 3.5x better than GEARS."
- **ElSheikh et al. 2026, Cell-JEPA** (elsheikh2026celljepa): "On perturbation prediction within a single cell line, Cell-JEPA improves absolute-state reconstruction but not effect-size estimation".
- **Bendidi et al. 2026, OCCAM** (bendidi2026occam), counter-claim: "For double perturbations, which target two genes simultaneously, Occam composes learned single-gene responses to better capture the combined response and reduce expression error compared with competing models and summed single-gene effects."

### (v) Effect/intervention accuracy as a separate property of world models

- **Vakalis 2026** (vakalis2026gap): "Planning-time intervention fidelity is a distinct, measurable property of a learned world model" — and — "their imagined five-step effects are worse than predicting no effect and worse than an environment-endpoint oracle."
- **Resani & Shi 2026, Do-JEPA** (resani2026dojepa): "Latent world models are trained to predict what happens next, so nothing in their objective separates what an action caused from what merely co-occurred with it."
- **Zhang & Li 2026** (zhang2026select): "With the released search budget, PointMaze planning succeeds in 91% of episodes, yet the top-scored candidate at the end of a search is no more likely to succeed than a random one."
- **Liu et al. 2026, A-JEPA** (liu2026ajepa): "One key condition for such identifiability is sufficient action-induced variation in the transition mechanisms."

---

## 6. Practical takeaways for the manuscript

1. Fix "\citet{vakalis2026gap} point out" → "points out" (single author).
2. Add the missing closest works to related work: Sobal et al. 2022, Gulati & Nemenman 2026, Li & Song 2026 and Potapov et al. 2026 (nuisance); Do-JEPA (effect metric); EpiMind and Song & Cai 2026 (graph world models with interventions / rollout error); C-SWM (reconstruction-free GNN world model with actions); Kulczykowski & Łabędzki 2026 (SIGReg on GNNs).
3. Recast the nuisance result as consistent with Sobal 2022 / Gulati 2026, not as a new discovery; the new part is that it holds with SIGReg, on graphs, under do-interventions, and is measured on effect accuracy and planning.
4. Report a "predict no effect" baseline for effect accuracy (Vakalis 2026) and, if possible, separate planner from model error (Yin et al. 2026; Zhang & Li 2026).
5. For SIGReg-weight results, relate to LeShell (ℓ2 plateau on the Gaussian shell), VISReg (vanishing gradients near collapse) and Das & Chaudhari (SIGReg–alignment conflict).
6. For Norman: delta-space metrics (Systema; Delta Gap) and the additive baseline (Ahlmann-Eltze); mention OCCAM's claim of beating summed single effects.
7. Upgrade four bib entries with venues (I-JEPA CVPR 2023 DOI; Graph-JEPA TMLR; GNS ICML 2020; Klindt et al. NeurIPS 2026) and verify LeCun 2022 by hand.
8. Many 2026 papers cited here are recent unrefereed preprints; their numbers come from abstracts only.
