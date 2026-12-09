# SemiSL_MultiView_TriTraining

**Tri-Training on frozen SSL features of Crop36 (FashionLetters36) - PAI-SG SemiSL**

Part of the *Physical AI* reference series of the **Statera Working Group**. Multi-classifier method of the semi-supervised Wave 3
comparison in [SSL_Wave3_FL36](https://github.com/Statera-Workshop/SSL_Wave3_FL36); deep semi-supervised methods of Wave 2 in [SemiSL_Wave2_FL36](https://github.com/Statera-Workshop/SemiSL_Wave2_FL36).

## Method

Tri-Training (Zhou & Li 2005): three logistic regressions (C 1, lbfgs) on bootstrap samples of the labeled crops
(features PCA-whitened to 128 dimensions). In each round, the unlabeled crops on which two classifiers agree are added
to the third one's training set when the paper's error / size condition holds (error of the agreeing pair measured on
the labeled set), up to 10 rounds; test prediction = majority vote. Unlabeled pool: 5,000 random train crops per seed.

**Common setup** (identical for the five graph / classical repositories; all methods side by side:
[SSL_Wave3_FL36](https://github.com/Statera-Workshop/SSL_Wave3_FL36)). Frozen 512-d ResNet-18 features of Crop36 (FashionLetters36 object crops, 36 classes; 26,716 train /
6,699 test) from five backbones: random init (seed 777), SimCLR / VICReg / Barlow Twins after 200 SSL epochs
([SSL_Contrastive_SimCLR](https://github.com/Statera-Workshop/SSL_Contrastive_SimCLR), [SSL_Redundancy_VICReg](https://github.com/Statera-Workshop/SSL_Redundancy_VICReg),
[SSL_Redundancy_BarlowTwins](https://github.com/Statera-Workshop/SSL_Redundancy_BarlowTwins)) and the supervised reference trained on all Crop36
labels (an upper reference, not a semi-supervised setting). BN statistics re-estimated on the train crops (labels
unused), features L2-normalised. Labeled = the crops of the labeled images of the nested image splits of
[SemiSL_Wave2_FL36](https://github.com/Statera-Workshop/SemiSL_Wave2_FL36) (1 % = 258 crops, 5 % = 1,340, 10 % = 2,653; lists in `splits/`).
The test crops are unlabeled nodes of the graph / EM (transductive); their labels are read only for the score.
Baseline: labeled-only kNN (k 10, cosine). Deterministic methods are run once; GCN, Co-Training and Tri-Training
with seeds 777 / 778 / 779 (mean, range in brackets). CPU, about one minute per run.

## Results (Crop36 test top-1)

| Features | 1 % | 5 % | 10 % | kNN baseline 1 / 5 / 10 % |
| --- | --- | --- | --- | --- |
| random init (seed 777) | 0.205 (0.005) | 0.337 (0.002) | 0.396 (0.001) | 0.209 / 0.388 / 0.454 |
| SimCLR 200 | 0.675 (0.001) | 0.828 (0.003) | 0.837 (0.001) | 0.570 / 0.765 / 0.810 |
| VICReg 200 | 0.718 (0.005) | 0.843 (0.003) | 0.857 (0.000) | 0.605 / 0.807 / 0.850 |
| Barlow Twins 200 | 0.713 (0.009) | 0.841 (0.002) | 0.856 (0.001) | 0.598 / 0.797 / 0.832 |
| supervised, all Crop36 labels (upper reference) | 0.908 (0.006) | 0.926 (0.001) | 0.928 (0.002) | 0.851 / 0.929 / 0.930 |

On SSL features Tri-Training improves kNN at every label ratio (VICReg 0.718 / 0.843 / 0.857 vs 0.605 / 0.807 /
0.850) but stays below the graph methods at 1 %; seed ranges are below 0.01.

## Run

```bash
python code/make_label_splits.py                 # nested labeled splits (needs FL36 at ~/SSL_Wave1/datasets)
python code/graph_semisl.py extract              # features of the 5 backbones (GPU, ~1 min each) -> ~/SSL_Wave3/feats
python code/graph_semisl.py run --backbone vicreg200 --ratio p10 --seed 777 --methods knn,tritrain
python code/graph_semisl.py sweep                # 5 backbones + the Barlow / VICReg pair x 1 / 5 / 10 % x 3 seeds
```

Crop36 is built by `prep_ssl_data.py` of [SSL_Wave1_FL36](https://github.com/Statera-Workshop/SSL_Wave1_FL36); the
200-epoch backbones are in the Releases of the SSL repositories (paths: `BACKBONES` in `code/graph_semisl.py`).
`code/graph_semisl.py` holds all seven methods; `results/graph/g_sweep/` has every run (one JSON per backbone and
label ratio), `results/graph/features_knn.json` the full-label kNN of each feature set as a check against
[SSL_Wave1_FL36](https://github.com/Statera-Workshop/SSL_Wave1_FL36).
Third-party code: [THIRD_PARTY.md](THIRD_PARTY.md) (MIT notices of the imported helper code in `licenses/`).
