# Data folder

Raw and processed datasets go here. Large files (FEA outputs, mesh files,
simulation results) are **git-ignored** by default (see `.gitignore`) —
don't commit large binary data to the repo.

Suggested layout as the project grows:

```
data/
├── raw/          # untouched FEA/simulation outputs
├── processed/    # cleaned, feature-engineered datasets ready for training
└── synthetic/    # generated toy datasets (e.g. from src/utils/data_gen.py)
```

If you need to share a large dataset with Prof. Liang or teammates, use
Google Drive / OneDrive and link it here rather than committing it to git.
