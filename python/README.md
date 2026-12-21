# A Guided Tour into the Dynamical Analysis of Resistive Switching Systems: Composite Memristive Circuits

Model code, figure scripts and the stored data behind the figures of

> V. Ntinas, *A Guided Tour into the Dynamical Analysis of Resistive Switching
> Systems: Composite Memristive Circuits*, under submission.

This is Part II of the tutorial. Part I, *Memristor Models*, is in `matlab/`
and was released as tag `v1.0-part1`. Tag **`v2.0-part2`** is the revision used to
produce the figures of Part II, and a snapshot of it is submitted with the
article as supplementary material.

## Requirements

- Python 3.11 with the packages in `requirements.txt`
  (`pip install -r requirements.txt`). These are the versions with which the
  figures were checked, on Windows 11.
- The ngspice cross-checks in `sims/experiments/s6/e600_ngspice/` need ngspice.

## Layout

```
sims/       simulation pipeline
  models/primary/      device and circuit models (JART VCM, NbO2 Mott, WOx, MOSFET,
                       neuron) and the drivers of Sections 2 to 4 (s2s4_*)
  experiments/s6/      drivers of the NbO2 oscillator runs (Section 5)
  data/                the stored runs that the figures read
  figures/style/       shared figure style
rev/        calculations and figure scripts of the final revision
  review/verify/       short calculations behind Sections 3, 5 and 6 (cycle, branch and build-up data)
  s4figs/              IMPLY calculations and figures (Section 4)
  prod_s4imp/          stored IMPLY panels (Section 4)
  crs_pd/              CRS pulse-response calculation (Section 4)
  s6neuron/            neuron calculations and figures (Section 6)
  codex_codes_2026-12-16/phase_reduction/, phasered/, leadmaps/
                       phase reduction of the coupled oscillators (Section 5)
  revtext/rev/, revtext/v5/, s2fig/         final figure scripts
  figures/             figure outputs, and the earlier renders that a final figure starts from
work/       figure scripts of the drafting stage
run_figures.py         regenerates the 40 supported figure files listed below
```

The folders keep the structure in which the work was done, so that each script
finds its data by the same relative paths. Only the drafting folders in `work/`
were shortened. The file `REPO_ROOT` marks the top of
the Part II tree, from which the scripts locate the other folders.

## Reproducing the figures

From `python/`:

```
python run_figures.py            # all supported figures
python run_figures.py render_s3  # one script
```

Each script runs from its own folder and writes its figures next to itself, to a
subfolder of it, or to `rev/figures/`. A full run takes about two minutes. The figure scripts only plot. A few evaluate the model equations
on a grid or integrate a single trajectory, which takes seconds. The drivers in
`sims/models/primary`, `sims/experiments/s6`, `rev/review/verify`, `rev/s4figs`,
`rev/s6neuron` and `rev/codex_codes_2026-12-16` produced the stored data. They are
included for reference and are not needed to draw the figures. Some of them ran
for hours.

`run_figures.py` was run on a fresh copy of this repository, and every output was
compared with the figure printed in the article, rasterized in grayscale at
60 dpi. An output counts as identical when the mean absolute difference is zero. 33 figure
files are redrawn from the stored data and 6 are relabelled or cropped from an
earlier render that is included. All of these are identical to the published
figures. For Fig. 7, the waveforms of panel (b) are redrawn from the stored data,
while the cell drawing of panel (a) is not included. The schematic illustrations
of the article (Figs. 1, 2, 11, 12, 16, 19, 21 and 27) are not part of this
repository.

| Figure | File | Script | Status |
|---|---|---|---|
| Fig. 1 | `overview_scene.png` | none | schematic illustration, not part of this repository |
| Fig. 2 | `devart_jart_cell_test.pdf` | none | schematic illustration, not part of this repository |
| Fig. 3 | `fig_s2_jart_maps_v2.pdf` | `rev/s2fig/fig_jart_maps.py` | redrawn from the stored data, identical |
| Fig. 4 | `s2_switching_v6.pdf` | `rev/revtext/rev/render_s2_switching.py` | redrawn from the stored data, identical |
| Fig. 5 | `loaded_routes_v5.pdf` | `work/figs/render_s2_circuits_restyle.py`; the stored array of the isolated device that it reads was not kept | not redrawn here |
| Fig. 6 | `operational_settling_v6.pdf` | `rev/revtext/rev/guide_settling.py` | redrawn from the stored data, identical |
| Fig. 7 | `s3_cell_timing_v1.pdf` | `rev/revtext/rev/render_s3.py` | waveforms of panel (b) redrawn from the stored data, the cell drawing of panel (a) is not included |
| Fig. 8 | `pulse_maps_v7.pdf` | `rev/revtext/rev/render_s3.py` | redrawn from the stored data, identical |
| Fig. 9 | `programming_protocols_v7.pdf` | `rev/revtext/rev/render_s3.py` | redrawn from the stored data, identical |
| Fig. 10 | `read_disturb_v1.pdf` | `rev/revtext/rev/render_s3.py` | redrawn from the stored data, identical |
| Fig. 11 | `crossbar_1t1r_vmm.pdf` | none | schematic illustration, not part of this repository |
| Fig. 12 | `devart_crs_pair.pdf` | none | schematic illustration, not part of this repository |
| Fig. 13 | `crs_pd_v2.pdf` | `rev/revtext/rev/render_s4.py` | redrawn from the stored data, identical |
| Fig. 14 | `crs_write_v1.pdf` | `rev/revtext/rev/render_s4.py` | redrawn from the stored data, identical |
| Fig. 15 | `crs_rewrite_v1.pdf` | `rev/revtext/rev/render_s4.py` | redrawn from the stored data, identical |
| Fig. 16 | `devart_imply_pair.pdf` | none | schematic illustration, not part of this repository |
| Fig. 17 | `imply_q_ratemap_v3.pdf` | `rev/s4figs/render_imply_q_ratemap_v3.py` | redrawn from the stored data, identical |
| Fig. 18 | `imply_v13.pdf` | `rev/revtext/rev/render_s4_imply_v13.py` | redrawn from the stored data, identical |
| Fig. 19 | `fig_b5_task.pdf` | none | schematic illustration, not part of this repository |
| Fig. 20 | `fig_b5_patterns_v5_ab.pdf` | `rev/revtext/v5/crop_b5_v5.py` | labels and cropping redone on the earlier render `fig_b5_patterns_v3.pdf` (included), identical |
| Fig. 20 | `fig_b5_patterns_v5_c.pdf` | `rev/revtext/v5/crop_b5_v5.py` | labels and cropping redone on the earlier render `fig_b5_patterns_v3.pdf` (included), identical |
| Fig. 21 | `devart_nbo2_cell.pdf` | none | schematic illustration, not part of this repository |
| Fig. 22 | `fig_s5_cycle_v1.pdf` | `rev/revtext/rev/render_s5.py` | redrawn from the stored data, identical |
| Fig. 23 | `fig_s5_bias_v1.pdf` | `rev/revtext/rev/render_s5.py` | redrawn from the stored data, identical |
| Fig. 24 | `fig_s5_pair_v1.pdf` | `rev/revtext/rev/render_s5.py` | redrawn from the stored data, identical |
| Fig. 25 | `fig_s6_k3_v8.pdf` | `rev/revtext/rev/relabel_k3.py` | labels and cropping redone on the earlier render `fig_s6_k3_v7.pdf` (included), identical |
| Fig. 26 | `fig_s5_plane_v1.pdf` | `rev/revtext/rev/render_s5.py` | redrawn from the stored data, identical |
| Fig. 27 | `devart_1m1t1r_cell.pdf` | none | schematic illustration, not part of this repository |
| Fig. 28 | `fig_s6_spike_v1.pdf` | `rev/revtext/rev/render_s6.py` | redrawn from the stored data, identical |
| Fig. 29 | `fig_s6_input_v1.pdf` | `rev/revtext/rev/render_s6.py` | redrawn from the stored data, identical |
| Fig. 30 | `fig_s6_slow_v1.pdf` | `rev/revtext/rev/render_s6.py` | redrawn from the stored data, identical |
| Fig. 31 | `fig_s6_design_v8.pdf` | `rev/s6neuron/fig_design8.py` | redrawn from the stored data, identical |
| Fig. 32 | `fig_s6_pulses_v5.pdf` | `rev/revtext/rev/render_s6.py` | redrawn from the stored data, identical |
| Fig. 33 | `fig_s6_coexist_v6.pdf` | `rev/s6neuron/fig_coexist6.py` | redrawn from the stored data, identical |
| Fig. S1 | `jart_device_physics_v5.pdf` | `work/figs/s1_v5/render_s1_v5.py` | redrawn from the stored data, identical |
| Fig. S2 | `fig_s2_jart_times_v1.pdf` | `rev/s2fig/fig_jart_times.py` | redrawn from the stored data, identical |
| Fig. S3 | `loaded_routes_app_v5.pdf` | `work/figs/s1_v5/render_s1_v5.py` | redrawn from the stored data, identical |
| Fig. S4 | `compliance_v5.pdf` | `work/figs/s1_v5/render_s1_v5.py` | redrawn from the stored data, identical |
| Fig. S5 | `operational_settling_app_v5.pdf` | `work/figs/s1_v5/render_s1_v5.py` | redrawn from the stored data, identical |
| Fig. S6 | `s3_travel_time_v6.pdf` | `work/figs/s2_v6/render_s2supp_v6.py` | redrawn from the stored data, identical |
| Fig. S7 | `s3_pulse_family_v6.pdf` | `work/figs/s2_v6/render_s2supp_v6.py` | redrawn from the stored data, identical |
| Fig. S8 | `fig_s3_algos_v4.pdf` | `rev/revtext/rev/relabel_s3supp.py` | labels and cropping redone on the earlier render `fig_s3_algos_v3.pdf` (included), identical |
| Fig. S9 | `fig_s3_bidir_v4.pdf` | `rev/revtext/rev/relabel_s3supp.py` | labels and cropping redone on the earlier render `fig_s3_bidir_v3.pdf` (included), identical |
| Fig. S10 | `crs_thresholds_v1.pdf` | `rev/revtext/rev/render_s4.py` | redrawn from the stored data, identical |
| Fig. S11 | `imply_app_v3.pdf` | `rev/s4figs/render_imply_app_v3.py` | redrawn from the stored data, identical |
| Fig. S12 | `imply_q_ratemap_grid_v2.pdf` | `rev/s4figs/render_imply_q_ratemap_grid_v2.py` | redrawn from the stored data, identical |
| Fig. S13 | `imply_voltage_map_v3.pdf` | `rev/s4figs/render_imply_voltage_map_v3.py` | redrawn from the stored data, identical |
| Fig. S14 | `fig_b5_rates_supp_v5.pdf` | `rev/revtext/v5/crop_b5_v5.py` | labels and cropping redone on the earlier render `fig_b5_patterns_v3.pdf` (included), identical |
| Fig. S15 | `fig_s6_current_supp_v3.pdf` | drawing script not kept | not redrawn here |
| Fig. S16 | `fig_s6_slice_supp_v2.pdf` | drawing script not kept | not redrawn here |
| Fig. S17 | `fig_s5_offsets_supp_v2.pdf` | `rev/revtext/rev/render_s5.py` | redrawn from the stored data, identical |

Three figures that show results are not redrawn here: Fig. 5 (its stored array
of the isolated device was not kept) and Figs. S15 and S16 (their drawing
scripts were not kept). The calculations
behind them are described in the article and the supplementary material.

## Notes

- `rev/s6neuron/hb2_train.jsonl` (12 MB) holds the 101 runs of parameter set T7 at a
  pulse period of 2 ms, which Fig. 32 and `hb2_post.py` use. `hb2.py` computes the
  complete sweep over both parameter sets and nine pulse periods, which is not included.
- Comments in the model files and drivers refer to the internal specification
  and verification files of the project, which are not part of this repository.
- On Windows, clone or unpack the repository to a short path, because some
  folders are nested deeply.
- The independent re-implementations that were used to check the results of the
  article, and the raw trajectories of the long runs, are not part of this
  repository.

## License

MIT, see `LICENSE` in the repository root.
