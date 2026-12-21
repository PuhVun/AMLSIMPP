Generation toolchain for Candidate B (paths inside the .sh reflect the sandbox used):
- JDK 17 Temurin (aarch64), Java sources compiled with `-source 8`; classpath from `.maven-classpath` with `/Users/pavan/AMLRESEARCH/amlsim` mapped to the repo location.
- Python 3.11.18, networkx==1.11, numpy==1.26.4, faker, python-dateutil.
- `shim_run.py`: adds `fractions.gcd` and sorted-set `random.sample`, exactly as for Candidate A.
- `run_graph_gen_B.py`: graph generator with the organization degree step. `gen_B.sh`: graph generation, Java simulation, log conversion. `validate_B.py`: validation and label support.
