
#!/bin/bash

cd "$(dirname "$0")/../.." || exit 1

for c in ten twentyfive fifty hundred; do
    M=model_${c}_stacks
    python ./evaluation/scripts/baseline_hv.py evaluation/data/baselines/budget-stop/$M GNN-MT/models/rl/slb/rq2matched-slb-$M/ $M --title "$M" --out evaluation/results/rq2/slb/$M --width 1.55 --no-legend
done

for c in 18 35 80 160; do
    M=CRA_${c}
    python ./evaluation/scripts/baseline_hv.py evaluation/data/baselines/budget-stop/$M GNN-MT/models/rl/cra/rq2matched-cra-$M/ $M --title "$M" --out evaluation/results/rq2/cra/$M --width 1.55 --no-legend
done

#python ./evaluation/scripts/baseline_hv.py evaluation/data/baselines/budget-stop/CRA_160 GNN-MT/models/rl/cra/rq2matched-cra-CRA_160/ CRA_160 --title "CRA-160" --out evaluation/results/rq2/cra/CRA_160 --width 1.55 --no-legend
#python ./evaluation/scripts/baseline_hv.py evaluation/data/baselines/budget-stop/CRA_80 GNN-MT/models/rl/cra/rq2matched-cra-CRA_80/ CRA_80 --title "CRA-80" --out evaluation/results/rq2/cra/CRA_80 --width 1.55 --no-legend
