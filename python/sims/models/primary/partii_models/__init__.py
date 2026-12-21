"""PartII_sims primary lineage (Python 3, numpy/scipy/mpmath).

One module per model, written from ``PartII_sims/specs`` only (information barrier).
Submodules are imported explicitly (``from partii_models import <module>``); this package
file deliberately imports nothing so that the gates stay independent of each other.

GATE-NEU modules: ``neuron`` (float64 model and event-driven integrator), ``neuron_mpref``
(separate 50-digit mpmath transcription for TV-U3), ``gate_neu`` (gate driver).
"""
