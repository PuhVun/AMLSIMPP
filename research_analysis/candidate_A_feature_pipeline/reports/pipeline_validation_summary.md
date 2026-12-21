# Pipeline validation (rebuilt, 32 features)
- Rebuilt with `scripts/build_features_labels.py` (env AML_DATA / AML_OUT; optional seed args).
- `audit_leakage.py`: 9/9 seed-horizon combinations PASS (no split-window overlap, label recomputation, historical-feature spot checks).
- `validate_pipeline.py`: 9/9 PASS (headers, row counts, no NaN/inf, no duplicate keys, valid splits).
- Regression: rebuilt seed_0 7d and 30d files equal v1 files minus the five dropped duplicate columns.
- Independent recomputation (pandas, seed_0 14d, v1 files): 0 label mismatches over all cutoffs; 0 feature mismatches at 3 cutoffs.
