# Solubility Audit rehearsal

Faris Raza · Solo final project

The talk targets five minutes. Practice once with a timer. The eight slides take 20, 30, 35, 45, 45, 45, 55 and 25 seconds. The same timed cues and scientific sources are saved in the editable deck.

Keep the offline explorer open before presenting. **Show disagreement** selects the similarity design, seed 11 and nitroglycerin, the molecule with the largest absolute difference between the small and larger network predictions. The browser displays saved test results. Slide 7 provides the static fallback.

## 1 — 0:00–0:20

“I ask whether making a model larger improves its predictions for unfamiliar molecules. I test this on aqueous solubility, a useful property in early drug development. The central comparison keeps the molecular inputs fixed and changes the size of a neural network.”

## 2 — 0:20–0:50

“Imagine choosing which compounds to send for solubility testing. A team could waste an assay slot if its model overestimates how much of a compound dissolves. A random test can look reassuring when the model has already seen close chemical neighbors. My experiment uses 1,117 cleaned molecules, three ways of holding them out and eight models to ask what transfers.”

## 3 — 0:50–1:25

“The primary pair takes the same ten molecular descriptors. The small network has 897 parameters and the larger one has 9,729. They share preprocessing and 350 full-batch AdamW steps. No hyperparameters were tuned. A second pair changes forest depth. The fingerprint forest and graph network examine representation, so their comparisons also change the inputs and model design.”

## 4 — 1:25–2:10

“Every molecule is tested once per seed in each design. Five folds rotate, with three training folds, one calibration fold and one test fold. Random groups mix chemical neighborhoods. Scaffold folds hold entire scaffolds together. The primary folds keep connected fingerprint-similarity groups together. In that test, every molecule has a fingerprint similarity below 0.50 to every training example. Three matched seeds show initialization sensitivity. Calibration creates uncertainty intervals, and under chemical shift their coverage is an empirical measurement.”

## 5 — 2:10–2:55

“Root mean squared error, or RMSE, penalizes large misses. Lower is better. The fingerprint forest has the lowest mean error here, reaching 0.800 on the similarity test. Increasing forest depth lowers that error from 0.953 to 0.822. For the networks, the small model reaches 0.832 and the larger one 0.868. All eight models have higher error on similarity testing than random testing. Absolute unfamiliar-molecule error and the increase from random testing measure different aspects of performance.”

## 6 — 2:55–3:40

“The primary difference is small-network RMSE minus larger-network RMSE, so positive values favor the larger model. The result is minus 0.036, with a paired interval from minus 0.083 to plus 0.004. Only one of five folds favors the larger model. The larger model misses all three criteria. We required a gain of 0.05, an interval above zero and wins in at least four folds. This interval resamples whole chemical groups within saved predictions. The folds share training data, so this cannot tell us how much a new training set would change the answer.”

## 7 — 3:40–4:35

Click **Show disagreement** in the already-open explorer. Confirm similarity design and seed 11. Use slide 7 immediately if navigation fails.

“The selected molecule is nitroglycerin. Its measured value is minus 2.22. The small network predicts minus 0.10, and the larger one predicts plus 4.11. Their absolute errors are 2.12 and 6.33 log units, and both nominal intervals miss. Closest training similarity is 0.25. This extreme case was selected for the largest disagreement. It illustrates model behavior and does not establish typical performance.”

Point to the predictions, orange measured-value line and absolute errors. Return to the deck by 4:35.

## 8 — 4:35–5:00

“Increasing capacity helped the forest pair. The larger descriptor network showed no convincing gain under the prespecified rule. The wider network fit training data better, but that advantage disappeared on unfamiliar molecules. This is one small public dataset with overlapping training folds. Independent solubility measurements from a new chemical series are the next test.”

## Questions to prepare for

**What makes this a capacity comparison?** The primary networks receive the same ten descriptors, the same training rows and the same optimizer settings. Their two hidden layers have widths 32/16 and 128/64. Increasing width changes their parameter counts from 897 to 9,729. A separate forest comparison changes the depth cap while matching other settings.

**Did the wider network simply fail to train?** It had lower mean training RMSE across the 15 similarity fits, 0.298 versus 0.481. Its higher test error is consistent with overfitting. These runs cannot identify one cause or prove either network fully converged.

**What do the other models add?** The training mean and ridge model provide simple reference errors. The fingerprint forest and graph network test different molecular representations. Their performance cannot isolate a pure capacity effect. The graph network has 8,033 parameters, two message-passing layers of width 32 and bond information.

**How are unfamiliar molecules defined?** The primary design connects molecule pairs whose radius-2, 2,048-bit Morgan fingerprint Tanimoto similarity is at least 0.50. Whole connected components stay in one fold. The resulting maximum test-to-training similarity is below 0.50. The cutoff is a feasible project choice without universal biological meaning.

**Why use both random and unfamiliar tests?** Random testing estimates performance for a mixed chemical neighborhood. Similarity-separated testing measures a specified structural shift. The absolute shifted error and the increase from random testing can rank models differently.

**Are all molecules held out?** Yes. A molecule appears in the test set once and in calibration once per design and initialization. The remaining three folds train the model. All eight models share fold assignments.

**What does the primary interval measure?** It is a paired, whole-component bootstrap interval for the difference in model RMSE, conditional on the fitted predictions. It is descriptive uncertainty from this dataset. The same molecules and overlapping training folds limit claims about newly trained models and future datasets.

**What does a molecule's 90% interval mean?** Calibration absolute residuals set a nominal split-conformal interval. Its usual marginal coverage guarantee relies on exchangeability. Under chemical shift, coverage is measured empirically. It is distinct from the 95% paired bootstrap interval comparing the two models.

**When is the larger network considered convincingly better?** The prespecified benchmark rule requires all three conditions. The gain must reach 0.05 log units, the paired interval must lie above zero, and at least four of five folds must favor the larger network. The threshold has no clinical interpretation.

**What failed when you shuffled the labels?** The wider network’s error rose from 0.868 to 3.058. This is consistent with learning a real association in the main run. A negative control alone cannot rule out every kind of leakage.

**Why use the largest disagreement example?** It makes model behavior inspectable. The selection rule is explicit, and the example should not be treated as representative performance.

**How was AI used?** Codex assisted with study design, implementation, tests, analysis, documentation, the explorer and presentation. I chose the question about model complexity and generalization. Codex generated and ran the code. The measurements come from ESOL. The repository documents the workflow and tests.

**Did one extreme molecule determine the conclusion?** A post hoc check using the saved predictions removed nitroglycerin from all three seed scores. The gain remains −0.022. Omitting any single similarity component gives gains from −0.042 to −0.022, all negative. These checks do not refit the models or recalculate bootstrap uncertainty.

**What about calibrated intervals across the whole test set?** On the similarity design, the small network has 91.0% empirical coverage and mean width 2.881 log units. The larger network has 90.9% coverage and width 2.904. Coverage and width should be read together, and a nominal interval can still miss an individual molecule.

## Evidence for the numbers

- `results/summary.csv` contains all 24 pooled model/design summaries.
- `results/primary.json` records the paired difference, interval, fold count and prespecified decision rule.
- `results/private/predictions.csv` contains the two nitroglycerin rows for `design=similarity`, `seed=11`, `molecule_id=ESOL_0971`, `control=0`.
- `results/paired_fold_gains.csv` contains the five displayed fold effects.
- `results/sensitivity_paired_gains.csv` and `results/group_weighted_paired_gains.csv` record the sensitivity analyses.
- `results/omit_one_molecule.csv` and `results/omit_one_component.csv` record the post hoc checks with predictions held fixed.
- `results/verification.json` documents independent recomputation of metrics, primary inference and split integrity.

The primary estimate is −0.0357538 log units. The descriptive 95% paired interval is [−0.0833601, +0.0042167]. This is conditional on fitted predictions and does not establish performance on a future laboratory dataset.
