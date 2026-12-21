#!/bin/zsh
# E6.00 ngspice lineage (third code, Form B): full pipeline, one worker process at a time.
# Usage: zsh run_all.sh <scratch_dir>
# Run from PartII_sims/. Writes data/s6/R00_ngspice/. Laptop rule: nice 10, OMP/JULIA threads 1.
set -e
SCR=$1
D=data/s6/R00_ngspice
E=experiments/s6/e600_ngspice
PY=(nice -n 10 env OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1 python3 -I)
mkdir -p $D $SCR/raw $SCR/static $SCR/fig11dig

# 0. netlist device lines against the spec test vectors (ngspice 'op' at forced states)
$PY $E/static_check.py specs/testvec_nbo2.csv $SCR/static $D/static_check.json

# 1. pilots (2 us) for the period, which fixes the horizon rule tstop = ceil(65*P_pilot / 0.5 us)*0.5 us
$PY $E/run_ngspice.py F11   R00a_ngB_pilot 2e-6 1e-6 1e-11 $D $SCR/raw $SCR/raw
$PY $E/run_ngspice.py F11V1 R00b_ngB_pilot 2e-6 1e-6 1e-11 $D $SCR/raw $SCR/raw

# 2. declared runs (spec §8.3 settings): F11 10.5 us (65.2 P), F11-V1 7.5 us (67.0 P)
$PY $E/run_ngspice.py F11   R00a_ngB 10.5e-6 1e-6 1e-11 $D $SCR/raw
$PY $E/run_ngspice.py F11V1 R00b_ngB 7.5e-6  1e-6 1e-11 $D $SCR/raw

# 3. within-code checks: horizon x2, reltol ladder, max step 2 ps, trtol 1, tight reference
$PY $E/run_ngspice.py F11   R00a_ngB_h2  21e-6   1e-6 1e-11 $D $SCR/raw $SCR/raw
$PY $E/run_ngspice.py F11V1 R00b_ngB_h2  15e-6   1e-6 1e-11 $D $SCR/raw $SCR/raw
$PY $E/run_ngspice.py F11   R00a_ngB_rt7 10.5e-6 1e-7 1e-11 $D $SCR/raw $SCR/raw
$PY $E/run_ngspice.py F11V1 R00b_ngB_rt7 7.5e-6  1e-7 1e-11 $D $SCR/raw $SCR/raw
$PY $E/run_ngspice.py F11   R00a_ngB_rt8 10.5e-6 1e-8 1e-11 $D $SCR/raw $SCR/raw
$PY $E/run_ngspice.py F11V1 R00b_ngB_rt8 7.5e-6  1e-8 1e-11 $D $SCR/raw $SCR/raw
$PY $E/run_ngspice.py F11   R00a_ngB_m2  10.5e-6 1e-6 2e-12 $D $SCR/raw $SCR/raw
$PY $E/run_ngspice.py F11V1 R00b_ngB_m2  7.5e-6  1e-6 2e-12 $D $SCR/raw $SCR/raw
$PY $E/run_ngspice.py F11   R00a_ngB_tr1 10.5e-6 1e-6 1e-11 $D $SCR/raw $SCR/raw --opts "trtol=1"
$PY $E/run_ngspice.py F11V1 R00b_ngB_tr1 7.5e-6  1e-6 1e-11 $D $SCR/raw $SCR/raw --opts "trtol=1"
$PY $E/run_ngspice.py F11   R00a_ngB_ref 10.5e-6 1e-8 2e-12 $D $SCR/raw $SCR/raw --opts "trtol=1"
$PY $E/run_ngspice.py F11V1 R00b_ngB_ref 7.5e-6  1e-8 2e-12 $D $SCR/raw $SCR/raw --opts "trtol=1"

# 4. cycle analysis (window W, C1-C3, C5, C6, exit report); waveforms over W for the declared runs
$PY $E/analyze.py $D R00a_ngB --save-window
$PY $E/analyze.py $D R00b_ngB --save-window
for r in R00a_ngB_h2 R00b_ngB_h2 R00a_ngB_rt7 R00b_ngB_rt7 R00a_ngB_rt8 R00b_ngB_rt8 \
         R00a_ngB_m2 R00b_ngB_m2 R00a_ngB_tr1 R00b_ngB_tr1 R00a_ngB_ref R00b_ngB_ref; do
  $PY $E/analyze.py $D $r --save-window-light > /dev/null
done

# 5. Fig. 11(e): read-off of the printed panel, then the comparison
$PY $E/digitize_fig11e.py "../New_Literature/Messaris et al.pdf" $SCR/fig11dig $D/fig11e_readoff.json > /dev/null
$PY $E/compare_fig11e.py $D $D/fig11e_readoff.json $SCR/fig11dig/hi-13.png $D/fig11e_comparison.json $D/fig11e_overlay.png > /dev/null

# 6. summary table (C4 and within-code convergence); diagnostic plot of two cycles per cell
$PY $E/summarize.py $D $D/e600_ngspice_summary.json > /dev/null
$PY $E/plot_cycles.py $D $D/e600_ngspice_cycles.png
echo done
