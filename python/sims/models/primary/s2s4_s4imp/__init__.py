"""Unit s4imp, primary lineage: blind re-verification of the Section 4 IMPLY claims (Phase 3, S2S4-MODE).

Rows S4-R-IMPMOD, S4-R-IMPENC, S4-R-IMPWIN, S4-R-IMPTAB, S4-R-FIGCHK and the IMPLY side of S4-R-METH
(specs/inventory.md 1.1.3).  Model functions come from the gate-passed package ``partii_models`` (read-only,
MILESTONE_gates-v1); everything else (analytic dI/dv, node solver, trajectory driver, reads, predicates, drivers) is
new code in this package.

Method families (DEC-METHOD-FAMILY, inventory cells of the rows):

* node: safeguarded Newton with an analytic dI/dv (bisection safeguard on the physical bracket); scalar x-roots by
  Ridders.  Never brentq / TOMS748 / vector bisection (the original's families).
* trajectories (IM-IMPLY): explicit DOP853 in s = ln t with a first-order start at t0 = 1e-15 s, the solver's own
  event mechanism, plus the path-parametrised cross-check dt/dx_Q = 1/F_Q, dx_P/dx_Q = F_P/F_Q.
* reads (IM-READ): DOP853 on the read increment, preimages by backward integration.

Modules are imported explicitly; this file imports nothing.
"""
