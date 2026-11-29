#!/bin/bash

source ../../.env
# 1a 

for c in slb cra sp; do
  O=../results/rq1a/$c
  R=(../../GNN-MT/models/rl/$c/rq1a-$c-n20-p5-{sage,gatv2,transformer}-rnn)

  $CONDA_ENV/bin/python val_hv_over_fes.py --runs "${R[@]}" --out $O
  $CONDA_ENV/bin/python val_hv_over_fes.py --runs "${R[@]}" --out $O --curve current
  $CONDA_ENV/bin/python val_reward_over_fes.py --runs "${R[@]}" --out $O --curve current 
  $CONDA_ENV/bin/python train_reward_over_fes.py --runs "${R[@]}" --out $O               
  $CONDA_ENV/bin/python results_table.py --runs "${R[@]}" --out $O                       
done

#RQ1b
source ../../.env

for c in slb cra sp; do
  O=../results/rq1b/$c
  R=../../GNN-MT/models/rl/$c
  case $c in
    cra|sp) E=gatv2 ;;
    *)      E=sage ;;
  esac

 $CONDA_ENV/bin/python hp_sensitivity.py --runs $R/rq1b-$c-$E-w32 $R/rq1a-$c-n20-p5-$E-rnn $R/rq1b-$c-$E-w128 \
  --labels w32 w64 w128 --x-label "Units" --name units --aggregate iqm --out $O 
  $CONDA_ENV/bin/python hp_sensitivity.py --runs $R/rq1b-$c-$E-d2 $R/rq1a-$c-n20-p5-$E-rnn $R/rq1b-$c-$E-d4 \
  --labels h2 h3 h4 --x-label "Hidden layers (GNN)" --name layers --aggregate iqm --out $O 
  $CONDA_ENV/bin/python hp_sensitivity.py --runs $R/rq1b-$c-$E-lr0.00003 $R/rq1b-$c-$E-lr0.0001 $R/rq1a-$c-n20-p5-$E-rnn $R/rq1b-$c-$E-lr0.001 \
  --labels 3e-5 1e-4 3e-4 1e-3 --x-label "Learning rate" --name lr --aggregate iqm --out $O 
done
