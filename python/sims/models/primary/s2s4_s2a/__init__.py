"""Unit s2a of the Sections 2-4 blind re-verification, PRIMARY lineage (Python).

Rows S2-R-MOD, S2-R-JPHYS, S2-R-LOAD, S2-R-COMP (specs/inventory.md 1.1.1, claim IDs in 1.2).

Model functions (JART law, rate, MOSFET channel law) are imported from the gate-passed, read-only package
``partii_models`` (MILESTONE_gates-v1.md).  Everything numerical that is new lives here:

* ``deriv``   analytic dI_J/dV and dI_J/dL of the explicit conduction fit (A02.1-checked against 50-digit mp.diff),
* ``roots``   Newton with analytic slope + Chandrupatla safeguard, plain Chandrupatla, golden section,
* ``quad``    float64 tanh-sinh quadrature (level halving),
* ``cells``   isolated / series-resistor / 1T1R operating points and reduced flows on top of ``roots`` and ``deriv``,
* ``traj``    scipy BDF trajectories with dense output, events by Chandrupatla on the dense output, dt/dx = 1/f route,
* ``dae_bdf`` a variable-order BDF integrator for the semi-explicit index-1 DAE M y' = F(y), M = diag(1, 0),
* ``mpref``   50-digit references built on the gate-passed ``jart_mpmath`` transcription.

Method families (DEC-METHOD-FAMILY, inventory.md 1.1.1 "independent method" cell, Python part): variable-order BDF
(scipy BDF), tanh-sinh quadrature, Newton with analytic dI/dv and a Chandrupatla safeguard.  Not used anywhere in this
package: Radau, LSODA, DOP853, QUADPACK, cumulative Simpson, Gauss-Legendre, PCHIP, vector bisection, Brent, TOMS748
(scipy ``solve_ivp(events=...)`` and ``minimize_scalar`` are avoided because they call Brent internally).

This file imports nothing so that importing a submodule stays cheap.
"""
