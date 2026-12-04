# Johnson-Cook constants for the tantalum of E3 (2026-11-12, provisional)

`fit_jc_tantalum.py` (its docstring gives the method). Result, not yet used in a run:
A = 190 MPa (measured onset of yield, Buchheit et al. 2014), B = 359 MPa, n = 0.495 (fit to their
Fig. 3.5 up to a strain of 0.6, rms 13.6 MPa), C = 0.027 (the saturated strength of the multiscale
model of Becker et al. 2009 at 1e3-1e5 /s against the measured curve at a strain of 0.5; the JC form
gives 611-667 MPa where the model gives 391-931 MPa, so the fit is coarse), m = 0.564 (the model's
temperature dependence at 1e4 /s, 293-1000 K, rms 0.028), Tm = 3269 K, reference rate 1e-3 /s.
The deck's A = 733 MPa is about four times the measured yield. Next: rerun E3 at three spacings
with these constants.
