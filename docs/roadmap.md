# FYP Roadmap

A phased plan for applying ML to mechanical/aerospace engineering problems.

## Phase 1 — ML/PyTorch fundamentals
- Core neural network concepts: layers, activations, loss functions, backprop
- Build small regression/classification models in PyTorch
- Practice with synthetic engineering datasets (e.g. beam deflection, spring
  stiffness) before touching real FEA data
- Deliverable: `notebooks/01_pytorch_basics.ipynb`

## Phase 2 — Surrogate modeling
- Train a neural network to approximate an expensive simulation (e.g. FEA)
- Compare surrogate predictions vs. ground-truth simulation on held-out cases
- Explore active learning / sampling strategies to reduce required simulation runs

## Phase 3 — Physics-informed neural networks (PINNs)
- Incorporate governing equations (PDE residuals) directly into the loss function
- Apply to a canonical problem (e.g. beam bending, heat conduction) before
  scaling to the actual FYP structure of interest

## Phase 4 — Topology optimization
- Explore ML-accelerated topology optimization (replacing or speeding up
  iterative solvers with learned models)
- Validate against classical SIMP/level-set optimization results

## Phase 5 (stretch) — Extensions
- Additive manufacturing defect detection (image/sensor data + CNN)
- Quantum ML as an exploratory add-on, time permitting

## Working principles
- Commit progress to GitHub after every milestone — this is your log for
  meetings with Prof. Liang
- Prefer small, reproducible experiments in `notebooks/` before promoting
  code into reusable modules in `src/`
- Keep a running list of open questions/blockers to bring to advisor meetings
