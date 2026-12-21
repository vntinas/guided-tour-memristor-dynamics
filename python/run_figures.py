"""Re-draw the figures of Part II from the stored data in this repository.

Each script runs from its own folder, as during the work. Plotting only, no simulation.
Usage: python run_figures.py [name ...]   (no names runs all)"""
import os, subprocess, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    ('b5_fig15', 'rev/revtext/b5_fig15.py', 'rev/revtext', []),
    ('fig_coexist6', 'rev/s6neuron/fig_coexist6.py', 'rev/s6neuron', []),
    ('fig_design8', 'rev/s6neuron/fig_design8.py', 'rev/s6neuron', []),
    ('fig_jart_maps', 'rev/s2fig/fig_jart_maps.py', 'rev/s2fig', []),
    ('fig_jart_times', 'rev/s2fig/fig_jart_times.py', 'rev/s2fig', []),
    ('guide_settling', 'rev/revtext/rev/guide_settling.py', 'rev/revtext/rev', []),
    ('relabel_k3', 'rev/revtext/rev/relabel_k3.py', 'rev/revtext/rev', []),
    ('relabel_s3supp', 'rev/revtext/rev/relabel_s3supp.py', 'rev/revtext/rev', []),
    ('render_imply_app_v3', 'rev/s4figs/render_imply_app_v3.py', 'rev/s4figs', []),
    ('render_imply_q_ratemap_grid_v2', 'rev/s4figs/render_imply_q_ratemap_grid_v2.py', 'rev/s4figs', []),
    ('render_imply_q_ratemap_v3', 'rev/s4figs/render_imply_q_ratemap_v3.py', 'rev/s4figs', []),
    ('render_imply_voltage_map_v3', 'rev/s4figs/render_imply_voltage_map_v3.py', 'rev/s4figs', []),
    ('render_s1_v5', 'work/figs/s1_v5/render_s1_v5.py', 'work/figs/s1_v5', []),
    ('render_s2_switching', 'rev/revtext/rev/render_s2_switching.py', 'rev/revtext/rev', []),
    ('render_s2supp_v6', 'work/figs/s2_v6/render_s2supp_v6.py', 'work/figs/s2_v6', []),
    ('render_s3', 'rev/revtext/rev/render_s3.py', 'rev/revtext/rev', []),
    ('render_s4', 'rev/revtext/rev/render_s4.py', 'rev/revtext/rev', ['pd', 'write', 'rewrite', 'thr']),
    ('render_s4_imply_v13', 'rev/revtext/rev/render_s4_imply_v13.py', 'rev/revtext/rev', []),
    ('render_s5', 'rev/revtext/rev/render_s5.py', 'rev/revtext/rev', ['cycle', 'bias', 'pair', 'plane', 'offsets']),
    ('render_s6', 'rev/revtext/rev/render_s6.py', 'rev/revtext/rev', ['spike', 'input', 'slow', 'pulses']),
    ('relabel_b5', 'rev/revtext/rev/relabel_b5.py', 'rev/revtext/rev', []),
    ('crop_b5_v5', 'rev/revtext/v5/crop_b5_v5.py', 'rev/revtext/v5', []),
]
want = set(sys.argv[1:])
for name, script, cwd, args in SCRIPTS:
    if want and name not in want: continue
    print("==", name, flush=True)
    subprocess.run([sys.executable, "-X", "utf8", os.path.join(ROOT, script)] + args, cwd=os.path.join(ROOT, cwd), check=True, env=dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg"))
