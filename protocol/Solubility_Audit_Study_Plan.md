# Do larger models predict solubility better for unfamiliar molecules?

**Faris Raza** · Solo final project · Solubility Audit  
**Archived before training.** The first study is exploratory. The revised evaluation uses the same public ESOL measurements. No new model result is claimed here.

## The main test

The practical question is whether a team evaluating a new chemical series gains predictive accuracy by using a larger model. The primary comparison is a small versus a larger neural network with the same ten molecular descriptors. The primary outcome is the difference in held-out root mean squared error (RMSE) in log10 mol/L on the similarity-separated folds. A positive value of **small-model RMSE minus large-model RMSE** favors the larger network.

The second controlled comparison changes tree depth in a random forest. The graph network and fingerprint experiment answer a separate question about how a model represents molecules. They cannot isolate the effect of capacity by themselves.

## Why the first study needs a stronger test

The previous scaffold runs produced 1,115 prediction rows per model but only 429 distinct test molecules. All 316 acyclic molecules and all 253 molecules with a benzene scaffold remained in training every time. The two groups alone account for 50.9% of the cleaned data. Adding fingerprints to the forest lowered mean scaffold RMSE from 0.891 to 0.854, but also changed the inputs and number of features sampled at each split. This evidence motivated the revised design.

## Eight models and the comparisons they support

| Models | Inputs | Purpose |
|---|---|---|
| Training mean and ridge regression | No features for the mean, ten descriptors for ridge | Establish basic and linear reference errors |
| Two random forests | Ten descriptors for both | Cap depth at four levels versus no explicit depth cap. Match tree count, feature sampling and minimum leaf size. Report realized depth and leaf counts. |
| Two neural networks | Ten descriptors for both | Use two hidden layers of 32 and 16 units versus 128 and 64. With biases, the models have 897 and 9,729 trainable parameters. Match preprocessing, regularization options and stopping rules. |
| Forest with fingerprints | Ten descriptors and 2,048 Morgan fingerprint bits | Compare the earlier combined representation against the descriptor forest. Document the change in feature sampling. |
| Compact message-passing neural network | Atom features and chemical bonds | Test a learned representation from scratch. Compare against the combined forest and the larger descriptor network. |

## Three ways to hold out molecules

Each design uses five folds. A molecule enters the test set once and the calibration set once per design. The other three folds train the model. All eight models share the same assignments. Structures with identical connectivity after removing stereochemistry stay together. The structure-only audit used the previous run's molecule IDs and SMILES, without reading targets or predictions.

| Proposed test | Test molecules over all folds | Test molecules with a training neighbor at similarity ≥ 0.50 | Training size per fold |
|---|---:|---:|---:|
| Random connectivity groups | 1,117 | 658 | 670–671 |
| Entire Murcko scaffolds | 1,117 | 227 | 618–752 |
| Similarity-separated groups, primary | 1,117 | 0 | 670–671 |

For the primary test, connect any two molecules with a radius-2, 2,048-bit Morgan fingerprint Tanimoto similarity of at least 0.50. Put each connected component in one fold. This yielded 442 components. The highest test-to-training similarity was 0.492754. The cutoff is a project design choice checked for feasible fold sizes. It has no universal biological meaning. Scaffold groups are uneven. Report the acyclic and benzene holdouts separately and show the effect of dropping each large group from the summary.

## How the project will try to disprove its own conclusion

1. **Keep test data separate.** Use only the training folds for scaling, validation, model selection and early stopping. Match the tuning budget within each controlled pair. Reserve calibration exclusively for 90% split-conformal intervals. Report coverage and interval width together. Under chemical shift, coverage is empirical.
2. **Compare one molecule at a time.** Pool one held-out prediction per molecule within a design and initialization before calculating RMSE. Repeat stochastic fits using three matched seeds. Average the resulting scores and show the spread. Keep predictions from each fit distinct and report the same comparisons for mean absolute error.
3. **Quantify how sensitive the answer is.** Resample whole similarity components 2,000 times with the small and large models paired. Report a descriptive 95% bootstrap interval for the primary difference conditional on these fitted predictions. Show each fold and initialization. Report molecule-weighted and group-weighted summaries. Overlapping training folds limit uncertainty claims.
4. **Look for failure modes.** Run a shuffled-training-label control, check for overlapping identities and duplicate groups, inspect large errors, and test whether the conclusion survives removal of the largest similarity component. Show absolute errors on unfamiliar molecules alongside each model's change from random testing. A model can win on absolute error and lose on the size of that change.
5. **Apply the same decision rule to wins and losses.** The proposed project-specific threshold for a useful primary gain is 0.05 log units. Call the improvement convincing for this benchmark only if the point estimate reaches that threshold, the paired interval excludes zero in the favorable direction, and at least four of the five folds favor the larger model. Report small, mixed or negative effects plainly. This threshold has no clinical interpretation. A result on ESOL alone cannot prove performance on a new laboratory dataset.

## Design references

- [DeepChem ESOL data at the exact revision used](https://github.com/deepchem/deepchem/blob/108af2176a5f876c2df1df922baadb02d647c826/datasets/delaney-processed.csv) and [MoleculeNet](https://arxiv.org/abs/1703.00564).
- [Yang et al., Analyzing Learned Molecular Representations for Property Prediction](https://arxiv.org/abs/1904.01561).
- [Cawley and Talbot, model selection bias](https://jmlr.org/papers/v11/cawley10a.html).
- [Angelopoulos and Bates, split conformal prediction](https://arxiv.org/abs/2107.07511).

This archive preserves the scientific sections of the plan. The original operational notes are omitted. The reference run used candidate_folds.csv as saved. See the README for the completed study.
