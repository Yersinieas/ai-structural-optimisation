# FYP: AI for Structural Optimization

Final Year Project applying machine learning (PyTorch) to mechanical/aerospace
engineering problems — surrogate modeling, physics-informed neural networks (PINNs),
and topology optimization — advised by Prof. Xuan Liang.

## Project structure

```
fyp-ai-structural-optimization/
├── notebooks/          # Jupyter notebooks — experiments & learning
│   └── 01_pytorch_basics.ipynb
├── src/                # Reusable, importable Python code
│   ├── models/         # Neural network architectures
│   └── utils/          # Data generation, plotting, helpers
├── data/               # Datasets (raw FEA outputs, generated data, etc.)
├── docs/               # Roadmap, notes, proposal drafts
├── tests/              # Sanity checks / unit tests
├── requirements.txt
└── .gitignore
```

## Getting started

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Then open `notebooks/01_pytorch_basics.ipynb` in VS Code to run the first
example: training a neural network to learn the relationship between beam
load/geometry and deflection, compared against the analytical solution.

## Roadmap

See [docs/roadmap.md](docs/roadmap.md) for the phased learning + project plan.

## Workflow

```bash
git add .
git commit -m "message describing progress"
git push
```

Commit after every meaningful milestone — it doubles as a progress log you
can show Prof. Liang.
