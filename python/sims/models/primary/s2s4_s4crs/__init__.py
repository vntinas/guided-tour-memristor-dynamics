"""Unit s4crs, primary lineage (Python): blind re-verification of the Section 4 CRS rows.

Rows S4-R-CRSMOD, S4-R-CRSWRITE, S4-R-CRSREAD, S4-R-CRSTAB and the CRS side of S4-R-METH
(specs/inventory.md 1.1.3).  Model functions (device law, port current, port rate, node residual,
extended-precision law) are imported read-only from the gate-passed package ``partii_models``
(MILESTONE_gates-v1).  Everything new (analytic dI/dv, safeguarded Newton node solve, BDF-in-ln(t)
driver, increment-form weak reads, diagnostics) lives in this package.

Submodules are imported explicitly; this file imports nothing.
"""
