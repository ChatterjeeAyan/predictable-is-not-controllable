#!/bin/bash
# Download the Norman et al. (2019) screen (scPerturb, Zenodo 7041849) and the human GO annotations,
# then build data/norman/norman_prep.npz.
set -e
PY=${PYTHON:-python}
mkdir -p data/norman data/go
curl -L -o data/norman/NormanWeissman2019_filtered.h5ad \
  "https://zenodo.org/records/7041849/files/NormanWeissman2019_filtered.h5ad?download=1"
echo "c870e6967d91c017d9da827bab183cd6  data/norman/NormanWeissman2019_filtered.h5ad" | md5sum -c -
curl -L -o data/go/goa_human.gaf.gz "https://current.geneontology.org/annotations/goa_human.gaf.gz"
$PY -m gjwm.prep_norman data/norman/NormanWeissman2019_filtered.h5ad data/go/goa_human.gaf.gz data/norman/norman_prep.npz

# Real networks: OpenFlights airports and routes, and three MATPOWER test cases (IEEE 118, PEGASE 89, IEEE 300).
# The paper used the files with the md5 sums below; upstream files may have changed since.
mkdir -p data/nets
OF=https://raw.githubusercontent.com/jpatokal/openflights/master/data
MP=https://raw.githubusercontent.com/MATPOWER/matpower/master/data
curl -L -o data/nets/airports.dat $OF/airports.dat
curl -L -o data/nets/routes.dat $OF/routes.dat
for c in case118 case89pegase case300; do curl -L -o data/nets/$c.m $MP/$c.m; done
md5sum -c - <<'MD5' || echo "warning: a network file differs from the version used in the paper"
acfcde754e66b4f224562fa74b567b2b  data/nets/airports.dat
afa91c96357bc82265262381dd5fdf34  data/nets/routes.dat
6f6d21eddb1bf5e5be0d20bd799d3518  data/nets/case118.m
c5255ce25de68405ea8424d37fa488bf  data/nets/case89pegase.m
836d4431037e11060eef517b32673d67  data/nets/case300.m
MD5
