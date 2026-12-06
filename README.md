# interstellar-feasibility

Code and results for **"Feasibility Boundaries of Antimatter-Assisted Interstellar Light-Sail Missions"** (L. Sandler, prepared for the
*Journal of the British Interplanetary Society*).

A coupled mission model for five interstellar light-sail architectures that share one requirement (0.1–10 g payload to α Centauri A):

| | Architecture |
|---|---|
| A | Saturn-sourced antimatter powering a space-based laser (antiproton supply as a conditional source–loss scenario) |
| B | ground-based directed-energy array (Starshot-class reference) |
| C | B re-scoped to capture at the destination |
| D | space-based array powered through energy storage |
| E | distributed optical stations fired in sequence (equal total aperture area and installed power to D) |

## Model (`isf/`)
* `physics.py` – relativistic photon-momentum launch with Airy-pattern interception (closed-form velocity–distance relation,
  launch time and emitted energy by quadrature, ODE check), sail heating, photogravitational capture bound calibrated to
  Heller & Hippke (2017), antimatter energy chain with explicit energy conservation for pre-acceleration, Brillouin storage
  limit, icy-moon cavity conduction (Kirchhoff transform, transient check), Glen-law creep closure, proton shielding (NIST PSTAR).
* `mission.py` – sampled ranges, architectures, requirement/capacity pairs, normalised margins M_i = 1 − R_i/C_i, limiting subsystem.
* `studies.py` – validation, reference missions, antimatter chain, icy-moon facility, coupled Monte Carlo (H1), distributed
  stations (H3), Pareto analysis (H2), feasibility maps, Sobol indices. Writes `results/results.json`.
* `figures.py` – Figs. 1–6.

## Reproduce
```
pip install -r requirements.txt
python -m pytest -q tests
python -m isf.studies        # ~20 min on one core
python -m isf.figures
python manuscript/src/build_manuscript.py
```
All sampling uses fixed seeds. Ranges are assumptions; feasible fractions are fractions of the investigated parameter space, not
probabilities of mission success.

MIT licence. A generative AI tool (Claude, Anthropic) assisted with the code; the author reviewed it and takes responsibility.
