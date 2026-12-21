"""Unit s2b of the Part II Sections 2-4 blind re-verification, PRIMARY lineage (Python).

Rows: S2-R-JDYN, S2-N-M1, S2-R-SETNOM, S2-R-SETSWP, S2-N-M9, S2-R-METH (specs/inventory.md 1.1.1).

Model functions come only from the gate-passed package ``partii_models`` (jart.py, mosfet.py, and for
cross-checks circuits_t1r.py, jart_mpmath.py, t1r_mpref.py); they are imported, never edited.  Everything
new (analytic dI/dv, operating-point driver, tanh-sinh flight quadrature, BDF drivers, settling pipeline)
lives in this package.

Method families (DEC-METHOD-FAMILY, inventory 1.1.1 "independent method" cell, claims_section02.md 7.3):
* trajectories / events / increments: variable-order BDF (scipy ``solve_ivp(method="BDF")`` and the
  ``scipy.integrate.BDF`` stepper), plus the reversed-independent-variable form dt/dx = 1/f;
* flight-time quadrature: tanh-sinh (``scipy.integrate.tanhsinh``) on panels, in x, in the concentration
  coordinate N, and in s = -ln(1-x) near x = 1;
* roots: Chandrupatla (``scipy.optimize.elementwise.find_root``) and Newton with an analytic dI/dv
  (and the analytic dT/dd of mosfet.py) in the device-voltage variable;
* never Radau, LSODA, DOP853, QUADPACK, Simpson, Gauss-Legendre, PCHIP, bisection, Brent or TOMS748.

Importing this package does not import anything heavy; submodules are imported explicitly.
"""
