# Solubility Audit

**Do larger models predict aqueous solubility better for unfamiliar molecules?**  
Faris Raza · Solo final project · Python, RDKit, scikit-learn and PyTorch

**The answer depended on which model grew.** On molecules with no close training neighbor, deeper trees lowered root mean squared error (RMSE) from **0.953 to 0.822**. Widening a neural network from 897 to 9,729 parameters improved its training fit, but its test error rose from **0.832 to 0.868**. The paired uncertainty interval includes zero, so the evidence does not establish that widening the network hurts in general.

[Run the project](#run-the-project) · [Inspect the results](results/summary.csv) · [Class slides](presentation/class_slides.pdf) · [Five-minute talk](presentation/rehearsal.md) · [Read the study plan](protocol/Solubility_Audit_Study_Plan.md)

## The gap in drug development

Imagine choosing compounds from a new chemical series for solubility testing. An overestimate can make a poorly soluble candidate look promising. An underestimate can push a useful candidate down the queue. A team deciding how much to invest in a model needs to know how well it handles chemistry it has rarely seen.

A random test can give a reassuring answer to an easier question. Here, **658 of 1,117** randomly held-out molecules had a close training neighbor by the study's fingerprint rule. Even holding out whole scaffolds left **227** such molecules. The primary comparison removes every such neighbor, then asks whether increasing model capacity helps.

## Approach

```mermaid
flowchart TD
    A["1,128 ESOL measurements"] --> B["Canonicalize structures and combine repeats"]
    B --> C["1,117 molecules with measured log solubility"]
    C --> D["Random connectivity groups"]
    C --> E["Whole molecular scaffolds"]
    C --> F["Similarity groups · primary test"]
    D --> G["Rotate five folds for every model"]
    E --> G
    F --> G
    G --> H["Train eight models on three folds"]
    H --> I["Use one fold to calibrate prediction intervals"]
    I --> J["Score one untouched fold"]
    J --> K["Pair errors by molecule and seed, then resample chemical groups"]
```

Five rotations give **every molecule** one held-out prediction per design, model and seed. This matters because exploratory scaffold holdouts covered only 429 distinct molecules and missed both of the largest scaffold groups. The [historical study plan](protocol/Solubility_Audit_Study_Plan.md) records why the design changed. The [assignments](protocol/candidate_folds.csv) were frozen before fitting this comparison. The project reuses the same public benchmark, so independent measurements remain an important next test.

## What happened

The first three numeric columns show test RMSE in log₁₀(mol/L). Lower is better. The last three describe the primary similarity test only. MAE is mean absolute error. Coverage is the fraction of measured values inside nominal 90% prediction intervals. Width is the mean upper bound minus lower bound, also in log units.

| Model | Random | Scaffold | Similarity | MAE | Coverage | Width |
|---|---:|---:|---:|---:|---:|---:|
| Training mean | 2.102 | 2.165 | 2.149 | 1.701 | 89.1% | 7.362 |
| Ridge | 0.987 | 1.038 | 1.027 | 0.801 | 89.9% | 3.320 |
| Forest, depth 4 | 0.851 | 0.945 | 0.953 | 0.717 | 88.6% | 3.111 |
| Forest, uncapped depth | 0.705 | 0.839 | 0.822 | 0.619 | 88.5% | 2.571 |
| Small neural network | 0.717 | 0.939 | 0.832 | 0.628 | 91.0% | 2.881 |
| Wider neural network | 0.725 | 1.034 | 0.868 | 0.637 | 90.9% | 2.904 |
| Forest with fingerprints | **0.677** | **0.829** | **0.800** | **0.608** | 88.7% | 2.560 |
| Graph neural network | 0.914 | 1.127 | 1.063 | 0.811 | 89.9% | 3.411 |

![Eight models across all three holdouts and the small-minus-wide neural network RMSE in each primary fold. Only fold 3 favors the wider network.](docs/comparison.png)

### Did a wider network help?

The primary gain is **small RMSE minus wide RMSE**. A positive difference favors the wider network. The point estimate was **−0.0358 log units**, with a descriptive paired 95% bootstrap interval of **[−0.0834, +0.0042]**. The wider network won **one of five** folds. The [planned rule](results/primary.json) required at least +0.05, an interval entirely above zero and at least four favorable folds. None of those conditions held. The threshold is a project choice without clinical meaning.

The wider network fit its training folds more closely. Averaging the 15 [training RMSEs](results/fits.csv) per network gave 0.298 for the wider model and 0.481 for the smaller one. The test pattern is consistent with overfitting. These runs cannot identify a single cause. A different optimizer budget, stronger regularization or more data could change the result.

### Did deeper trees or different inputs help?

Removing the forest depth cap lowered similarity-test RMSE by **0.131** and helped in [all five folds](results/paired_fold_gains.csv). Adding fingerprints lowered mean RMSE by a further **0.022**, with gains in four folds. The fingerprint forest had the lowest observed error across all three designs. Adding fingerprints also changes how many candidate features each tree considers. The graph network learns different inputs and uses a different training budget. These comparisons cannot isolate capacity.

All eight models had [higher RMSE](results/change_from_random.csv) on the similarity test than on the random test. For example, the fingerprint forest rose by 0.124 while the shallow forest rose by only 0.102. The fingerprint forest still had lower absolute error on unfamiliar molecules. The smallest increase can reward a weak starting model.

## How the experiment works

1. **Clean the measurements.** [Download and check](src/solubility_audit/data.py) the SHA-256 digest of the [pinned DeepChem ESOL file](https://github.com/deepchem/deepchem/blob/108af2176a5f876c2df1df922baadb02d647c826/datasets/delaney-processed.csv). Canonicalize isomeric SMILES with RDKit. Take the median measured log solubility for each exact canonical structure. Eleven duplicate groups include six with conflicting measurements. The source's predicted solubility, supplied descriptors and compound names are excluded from the predictors. This procedure does not standardize salts or tautomers.
2. **Build structure-only folds.** Keep molecules with the same non-stereochemical connectivity together. Compare shuffled connectivity groups, entire Murcko scaffolds and connected components of a similarity graph. Join pairs when the Tanimoto similarity of radius-2, 2,048-bit Morgan fingerprints reaches 0.50. Chains of links can put dissimilar endpoints together. The primary design has 442 components and a maximum test-to-training similarity of 0.492754. The cutoff makes a specific stress test feasible. Other fingerprints or cutoffs could give different results.
3. **Keep training, calibration and testing separate.** Use the [frozen rotation](protocol/fold_diagnostics.csv) 0 → 2 → 1 → 3 → 4 → 0. For each test fold, the next fold calibrates intervals and the other three train models. This yields 670–671 training molecules per random or similarity fit and 618–752 per scaffold fit. The [runner](src/solubility_audit/experiment.py) masks all targets outside training during fitting. Preprocessing statistics use training rows only. The settings are fixed without tuning or early stopping.
4. **Estimate test error.** Pool out-of-fold squared errors over 1,117 molecules, then take the square root. Repeat for each stochastic seed (11, 22, 33) and average the three RMSEs. Compute MAE and interval metrics the same way. The mean and ridge are deterministic and use one run. An initialization standard deviation describes seed sensitivity. It does not measure the uncertainty of an external experiment.
5. **Quantify uncertainty.** For each fit, sort the absolute calibration residuals. The [conformal radius](src/solubility_audit/conformal.py) is the value at one-based rank `ceil((n_cal + 1) × 0.90)`. Report empirical coverage and width under shift because the usual exchangeability assumption may fail. For the separate comparison of model errors, [resample](src/solubility_audit/analysis.py) 442 whole similarity components with replacement 2,000 times using seed 2026. Use identical draws for both models and all seeds. Recompute molecule-weighted RMSE within each draw and seed, then average the paired differences. The 2.5th and 97.5th percentiles condition on these fitted predictions. They omit retraining uncertainty. Training sets overlap across folds.

### Models and computational cost

[Ten RDKit descriptors](src/solubility_audit/features.py) capture molecular weight, calculated logP, topological polar surface area, hydrogen-bond donors and acceptors, rotatable bonds, rings, fraction of sp³ carbon, heavy atom count and aromatic atom fraction.

| Comparison | Implementation |
|---|---|
| Baselines | Training mean and ridge regression with standardized descriptors and α = 1 |
| Neural width | Two ReLU hidden layers, 32/16 or 128/64 units. Standardized descriptors and training targets, 350 full-batch AdamW updates, learning rate 0.003 and weight decay 0.0001 |
| Forest depth | 200 trees, minimum leaf size 2, feature fraction 0.33, depth cap 4 or unlimited. On the similarity fits, average realized depths were 4.0 and 14.3, with 15.6 and 167.9 leaves per tree |
| Fingerprint forest | Same uncapped settings, ten descriptors and 2,048 bits. Candidate features per split rise from 3 to 679 |
| [Graph network](src/solubility_audit/graph.py) | 40 atom features, seven bond features, two width-32 message-passing layers, sum and mean pooling. 8,033 parameters, 100 full-batch AdamW updates, same learning rate and decay |

A [clean rerun](results/replay.json) produced byte-identical prediction and summary files on the same machine. The [recorded run](results/provenance.json) completed 300 fits and 15 controls in about 61 seconds with four CPU workers. [Per-fit times](results/runtime_and_size.csv) include training and inference and exclude shared feature construction. Equal update counts do not imply equal compute or convergence. For storage, `model_bytes` counts FP32 parameter bytes for the descriptor networks, serialized state-dictionary bytes for the graph network and pickle bytes for scikit-learn models. Compare these estimates within families only.

## Attempts to overturn the result

- **Shuffled labels.** Permuting only the wider network's training labels on the primary design raised [RMSE from 0.868 to 3.058](results/shuffle_control.csv). The training-mean baseline scored 2.149. This control reduces concern about a trivial shortcut but cannot exclude all leakage.
- **Seeds and unequal groups.** [Paired gains](results/paired_seed_gains.csv) were −0.0645, −0.0406 and −0.0022. Giving every component equal weight before taking the square root yielded a mean gain of [−0.047](results/group_weighted.csv). Omitting the 198-member largest component from scoring yielded [−0.041](results/sensitivity.csv).
- **Scaffold composition.** Acyclic molecules (316) and the benzene scaffold (253) form 50.9% of the data. Scoring each separately gave small versus wide RMSE of 0.995 versus 1.157 and 0.916 versus 0.949. Dropping both groups from scoring gave 0.910 versus 0.985. See the [sensitivity results](results/sensitivity.csv) for single-group exclusions.
- **Extreme errors.** The largest network disagreement on primary seed 11 was nitroglycerin (`ESOL_0971`). Its measured value was −2.22 and predictions were −0.095 and +4.108. Both intervals missed. This was an intentionally extreme example. In a post hoc check, [omitting it](results/omit_one_molecule.csv) across all three seeds left a gain of −0.022. Omitting each [component](results/omit_one_component.csv) in turn gave −0.042 to −0.022. These checks hold fitted predictions fixed.

**Scope.** ESOL includes molecules outside drug development. The result supports comparing the descriptor and fingerprint forests on an independent solubility series under consistent experimental conditions before using them to prioritize new assays. No prospective assay, therapeutic effect or clinical performance was evaluated.

## Run the project

The tested environment was Linux with Python 3.12 and CPU PyTorch. From the repository root, use a fresh virtual environment. The first run needs internet access for dependencies and the pinned CSV. Four workers reproduced the reported run. Use `--workers 1` for a lower-memory sequential run.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu --no-deps torch==2.8.0+cpu
python -m pip install -e .
python -m pip check
python scripts/run_all.py --workers 4
```

The CPU wheel is installed first to keep the tested Linux setup small. The editable install resolves all remaining dependencies. The runner executes 12 offline tests, fits models, recomputes the statistics, checks the results independently, regenerates the comparison figure and builds the offline explorer. It replaces generated output files, so use a fresh copy to preserve the reference run.

**Try the demo.** Open `demo/Solubility_Audit_Demo.html` in a modern browser after running the project. Select **Show disagreement** to load the classroom example. Compare the two predictions, measured value, nearest training similarity and intervals. Switch designs, models or seeds, or search for a molecule. The explorer displays saved test predictions. It does not fit models or accept new structures. Molecular drawings need browser support for `DecompressionStream`.

**Run checks separately.** The first command works without the data. The verifier requires the generated prediction file from the full run.

```bash
python -m unittest discover -s tests -v
python scripts/verify_results.py
```

The independent [verifier](scripts/verify_results.py) reconstructs identities and similarity groups, checks the fold schedule, and recomputes the saved metrics and primary interval without importing the training or scoring modules. [Verification output](results/verification.json) records hashes and limits. The public source package contains the frozen splits and aggregate results. The runner creates `data/raw/`, `results/private/` and the HTML locally, keeping source measurements and compound-level records out of the public repository.

## Sources and assistance

- [Delaney, 2004](https://doi.org/10.1021/ci034243x) describes the ESOL solubility task. [DeepChem](https://github.com/deepchem/deepchem/blob/108af2176a5f876c2df1df922baadb02d647c826/datasets/delaney-processed.csv) supplies the exact processed file used here.
- [Wu et al., MoleculeNet](https://arxiv.org/abs/1703.00564) and [Yang et al., learned molecular representations](https://arxiv.org/abs/1904.01561) provide background on molecular benchmarks and representation choices.
- [Cawley and Talbot](https://jmlr.org/papers/v11/cawley10a.html) discuss bias from model selection. [Angelopoulos and Bates](https://arxiv.org/abs/2107.07511) explain conformal prediction and its assumptions.
- **AI assistance.** Faris Raza selected the research question about complexity and generalization. OpenAI Codex helped design the comparison, generated the implementation and tests, ran the experiments, checked the outputs, and drafted the documentation, demonstration and presentation. All empirical scores come from the saved runs on the cited measurements.
