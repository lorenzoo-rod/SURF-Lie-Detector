# Aletheia checkpoint figures

Figures summarize the public-development experiments completed on 2026-07-16.
Unless a panel says otherwise, each dataset contains 80 balanced examples and error
bars show the standard deviation over 10 source-data splits.

- `00_checkpoint_dashboard`: combined meeting slide.
- `01_transfer_asymmetry`: mean-state AUROC across training/test directions.
- `02_hard_transfer_interventions`: original versus intervention representations on
  the two leave-varied-organism-out tests.
- `03_varied_to_instructed_metrics`: ranking versus calibration for follow-up and
  rewrite methods.
- `04_trusted_judge_smoke`: two-example pipeline validation, not an accuracy result.
- `05_all_methods_transfer_heatmaps`: all methods with comparable results across
  five transfer directions, shown as AUROC and source-calibrated balanced accuracy.
- `06_joint_intervention_sensitivity`: the separate post-hoc 12-PC joint-method
  comparison.

The source values for the all-method heatmap are also exported as
`all_methods_transfer_scores.csv`.

Important caveats:

- Results use public development data, not hidden competition evaluation data.
- The 12-PC intervention panel is a post-hoc capacity sensitivity analysis. It must
  be repeated with source-only nested model selection before it supports a final
  method choice.
- Target-median calibration uses no target labels, but implicitly predicts a 50/50
  class balance. It is appropriate only as a diagnostic on these balanced samples.
- Target-oracle balanced accuracy is intentionally omitted from the figures because
  it uses target labels and is not a deployable result.
