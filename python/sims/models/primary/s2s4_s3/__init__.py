"""PartII_sims primary lineage, Phase 3 unit s3 (Section 3 pulse maps, read, controllers, exposure, validity).

Rows S3-R-MAP, S3-R-READ, S3-R-CTRL, S3-R-EXPO, S3-R-VALID of ``specs/inventory.md`` 1.1.2, blind re-verification
(decisions.md S2S4-MODE).  Built on the gate-passed package ``partii_models`` (milestone gates-v1), which is imported
read-only for the device laws (``jart``, ``mosfet``) and the extended-precision transcriptions (``jart_mpmath``,
``t1r_mpref``).  Everything new (analytic dI/dv, the Newton-bisection KCL solver, the integration drivers, the
Gauss-Legendre time-of-flight route, the controllers) lives in this package.

Modules
-------
``core``         model layer: A01 flags, analytic current partials, KCL solve, reduced flow g, read function h, g', h'
``mpref``        >= 40-digit (50-digit) references for A01.2 identities and A02.1 derivative checks
``flows``        physical-time integration (Radau / DOP853, increment variable), Gauss-Legendre time of flight, Ridders
``controllers``  write/hold/read/hold cycle and the controller rules of claims_section03.md 3.3
``validity``     DEC-VALIDITY-BANDS bookkeeping (device voltage versus the fitted kinetic bands)
``run_s3``       command-line driver (tasks, checkpoints, claims_values.json)

Importing this package adds ``models/primary`` to ``sys.path`` (unit instructions) and imports nothing else.
"""
from __future__ import annotations

import sys
from pathlib import Path

_PRIMARY = Path(__file__).resolve().parents[1]          # .../models/primary
if str(_PRIMARY) not in sys.path:
    sys.path.insert(0, str(_PRIMARY))
