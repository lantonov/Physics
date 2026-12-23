# Physics Research Code

This repository contains research scripts and notebooks associated with Lyudmil
Antonov's work in physics. Materials are grouped by subject; most scripts are
standalone explorations rather than a single installable Python package.

## Repository map

| Folder | Topics and examples |
| --- | --- |
| [`astrophysics/`](astrophysics/) | Galactic rotation and scaling relations, black holes, gravitational waves, Mercury's orbit, and observational data analysis. Examples include `RAR.py`, `BTFR1.py`, and `GW150914.py`. |
| [`dynamics-and-numerical-methods/`](dynamics-and-numerical-methods/) | Dynamical systems, Bayesian models, oscillators, KAM theory, frequency modulation, and numerical methods. |
| [`geometric-and-mathematical-physics/`](geometric-and-mathematical-physics/) | Contact and quaternionic geometry, Hopf and Sasakian structures, S5/S7 models, Frenet frames, and geometric visualizations. |
| [`quantum-and-particle-physics/`](quantum-and-particle-physics/) | Qubits, QED, particle masses and decays, neutrinos, and decoherence. |

The repository also includes Mathematica notebooks (`.nb`) and supporting
datasets in CSV and text formats. Data files are kept alongside the scripts
that use them where practical.

## Running a script

Use the language runtime and dependencies required by the individual file.
For a Python example that reads a repository data file, run it from its topic
folder so relative paths resolve:

```bash
cd astrophysics
python RAR.py
```

Other Python scripts can be run with `python path/to/script.py`. Some scripts
expect external datasets, local software, or paths that must be configured in
the source before running. Many scripts produce plots or perform their
analysis immediately when executed.

The Python files commonly use NumPy, SciPy, and Matplotlib; some also require
packages such as pandas, JAX, emcee, PyMC, Astropy, or domain-specific
libraries. Dependencies vary by script, and there is no repository-wide
dependency manifest. Install only the packages needed by the script you want
to run.

The R script `dynamics-and-numerical-methods/Bayes_biosimilar_stan.R` requires
R and the packages `rstan`, `bayesplot`, `ggplot2`, `dplyr`, and `loo`.
Mathematica notebooks require Wolfram Mathematica; some notebooks may also
require additional Mathematica packages.

## Notes

- Files are organized by research topic, not as a unified application.
- Some similarly named files are retained because they implement different
  models, data, or numerical approaches; consult the individual source before
  treating one as interchangeable with another.
- Requirements, data sources, assumptions, and limitations are documented
  within each script where available.
