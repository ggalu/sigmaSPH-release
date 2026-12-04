# -*- coding: utf-8 -*-
"""
Library of calibrated material constants for solid mechanics.

Default unit system: mm / ms / GPa
    Length:                  mm
    Time:                    ms
    Mass:                    kg
    Velocity:                mm/ms == m/s
    Stress / Modulus:        GPa
    Density:                 kg/mm^3 == 1e9 kg/m^3 (e.g. 8.96e-6 kg/mm^3 == 8960 kg/m^3)
    Specific Energy:         J/kg == (mm/ms)^2
    Specific Heat Capacity:  J/(kg*K) == (mm/ms)^2/K
    Strain Rate:             ms^-1 == 1e3 s^-1 (e.g. 1.0e-3 ms^-1 == 1.0 s^-1)

Available materials:
    - aluminium (Al 6061-T6)
    - al2017_t4 (Al 2017-T4, shock EOS, for hypervelocity impact)
    - construction_steel (mild / structural S355 steel)
    - copper (OFHC copper)
    - stainless_steel (ductile austenitic 304 / 316L stainless steel)
    - aluminium_kim2025 (the aluminium of Kim et al. 2025, JC on Mie-Grueneisen)
    - concrete_hjc_150, concrete_hjc_20, concrete_hjc_44, concrete_hjc_200
      (Holmquist-Johnson-Cook concretes of Kim et al. 2025 Tables 5 and 8)
    - foam_erofex (EROFEX 2601 foam, the LAME 4.26 low density foam verification set)
    - foam_pmdi20 (PMDI20 rigid polyurethane foam, the LAME 4.27 foam plasticity verification set)
"""
import copy

MATERIAL_LIBRARY = {
    "aluminium": {
        "density0": 2.70e-06,
        "specificHeat": 896.0,
        "eos": {
            "type": "linear",
        },
        "strength": {
            "type": "hypoElastic",
            "youngsModulus": 69.0,
            "poissonRatio": 0.33,
            "plasticity": {
                "model": "johnson_cook",
                "A": 0.324,
                "B": 0.114,
                "n": 0.42,
                "C": 0.002,
                "eps0_dot": 0.001,
                "T0": 293.0,
                "Tm": 925.0,
                "m": 1.34,
                "Cp": 896.0,
                "chi": 0.9,
                "yieldStress": 0.324,
                "hardeningModulus": 0.5,
            }
        }
    },
    "al2017_t4": {
        # Al 2017-T4 for hypervelocity impact, where the linear EOS of `aluminium`
        # above is the wrong volumetric model (14.1).  The EOS half is a genuine
        # 2017 shock fit; the strength half is NOT a 2017-T4 calibration and is
        # documented as a substitution below.
        "density0": 2.79e-06,
        "specificHeat": 875.0,
        "eos": {
            # Linear Us-up shock Hugoniot, Us = c0 + s*up, entered as the physical
            # shock constants; EOS003 turns them into C0..C5 itself (14.1).
            # K0 = rho0 c0^2 = 79.20 GPa, which is the EOS's own bulk modulus and
            # overrides whatever youngsModulus/poissonRatio below would imply.
            "type": "mie_gruneisen",
            "c0": 5328.0,
            "s": 1.34,
            "gamma0": 2.0,
        },
        "strength": {
            # E and nu are here only to set G = E/(2(1+nu)) = 27.22 GPa: K comes
            # from the EOS, so the pair is not required to reproduce it.
            "type": "hypoElastic",
            "youngsModulus": 72.4,
            "poissonRatio": 0.33,
            "plasticity": {
                # Johnson-Cook constants for Al 2024-T351, SUBSTITUTED for 2017-T4,
                # which has no well-attested open-literature JC calibration.  This
                # is the standard workaround in the HVI literature and it biases the
                # projectile's resistance to deformation and breakup slightly HIGH.
                "model": "johnson_cook",
                "A": 0.265,
                "B": 0.426,
                "n": 0.34,
                "C": 0.015,
                "eps0_dot": 0.001,
                "T0": 293.0,
                "Tm": 775.0,
                "m": 1.00,
                "Cp": 875.0,
                "chi": 0.9,
                "yieldStress": 0.265,
                "hardeningModulus": 0.6,
            }
        }
    },
    "construction_steel": {
        "density0": 7.85e-06,
        "specificHeat": 486.0,
        "eos": {
            "type": "linear",
        },
        "strength": {
            "type": "hypoElastic",
            "youngsModulus": 210.0,
            "poissonRatio": 0.30,
            "plasticity": {
                "model": "johnson_cook",
                "A": 0.350,
                "B": 0.275,
                "n": 0.36,
                "C": 0.022,
                "eps0_dot": 0.001,
                "T0": 293.0,
                "Tm": 1780.0,
                "m": 1.00,
                "Cp": 486.0,
                "chi": 0.9,
                "yieldStress": 0.350,
                "hardeningModulus": 1.5,
            }
        }
    },
    "stainless_steel": {
        "density0": 7.90e-06,
        "specificHeat": 500.0,
        "eos": {
            "type": "linear",
        },
        "strength": {
            "type": "hypoElastic",
            "youngsModulus": 193.0,
            "poissonRatio": 0.30,
            "plasticity": {
                "model": "johnson_cook",
                "A": 0.310,
                "B": 1.000,
                "n": 0.65,
                "C": 0.020,
                "eps0_dot": 0.001,
                "T0": 293.0,
                "Tm": 1720.0,
                "m": 1.00,
                "Cp": 500.0,
                "chi": 0.9,
                "yieldStress": 0.310,
                "hardeningModulus": 1.0,
            }
        }
    },
    "copper": {
        "density0": 8.96e-06,
        "specificHeat": 383.0,
        "eos": {
            "type": "linear",
        },
        "strength": {
            "type": "hypoElastic",
            "youngsModulus": 124.0,
            "poissonRatio": 0.34,
            "plasticity": {
                "model": "johnson_cook",
                "A": 0.090,
                "B": 0.292,
                "n": 0.31,
                "C": 0.025,
                "eps0_dot": 0.001,
                "T0": 293.0,
                "Tm": 1356.0,
                "m": 1.09,
                "Cp": 383.0,
                "chi": 0.9,
                "yieldStress": 0.090,
                "hardeningModulus": 1.0,
            }
        }
    },
    "gelatin_10": {
        "density0": 1.03e-06,
        "specificHeat": 3700.0,
        "eos": {
            "type": "mie_gruneisen",
            "c0": 1520.0,
            "s": 1.8,
            "gamma0": 0.17,
        },
        "strength": {
            "type": "hypoElastic",
            "youngsModulus": 1.5e-04,
            "poissonRatio": 0.45,
            "plasticity": {
                "model": "johnson_cook",
                "A": 5.2e-04,
                "B": 1.0e-05,
                "n": 0.1,
                "C": 0.0,
                "eps0_dot": 0.001,
                "T0": 293.0,
                "Tm": 0.0,
                "m": 1.0,
                "Cp": 0.0,
                "chi": 0.9,
                "yieldStress": 5.2e-04,
                "hardeningModulus": 1.0e-05,
            }
        }
    },
    "gelatin_20": {
        "density0": 1.06e-06,
        "specificHeat": 3500.0,
        "eos": {
            "type": "mie_gruneisen",
            "c0": 1520.0,
            "s": 1.87,
            "gamma0": 0.17,
        },
        "strength": {
            "type": "hypoElastic",
            "youngsModulus": 2.82e-04,
            "poissonRatio": 0.45,
            "plasticity": {
                "model": "johnson_cook",
                "A": 3.5e-03,
                "B": 1.0e-05,
                "n": 0.1,
                "C": 0.0,
                "eps0_dot": 0.001,
                "T0": 293.0,
                "Tm": 0.0,
                "m": 1.0,
                "Cp": 0.0,
                "chi": 0.9,
                "yieldStress": 3.5e-03,
                "hardeningModulus": 1.0e-05,
            }
        }
    },
    "tantalum_spall": {
        # Pure Tantalum (Ta) for hypervelocity impact and spallation (Qamar et al. 2025).
        # Volumetric response: Mie-Grüneisen shock EOS (Steinberg 1996), K0 = 194.06 GPa.
        # Deviatoric response: Hypoelastic-viscoplastic (G0 = 69.0 GPa, Johnson-Cook).
        # Damage model: Cocks-Ashby void growth with Chu-Needleman nucleation, the constants of
        # Qamar et al. Table 2. The source computes m from the strength model (its Eq. 9), so m
        # is "strength"; the fixed m = 4 this card had until 2026-10-17 has no source
        # (reports/qamar_spall_investigations_2026-10/qamar_spall_investigations_2026-10.md (Part II)).
        # The Johnson-Cook constants are not from the source, which uses a dislocation-density
        # strength model.
        "density0": 1.669e-05,
        "specificHeat": 140.0,
        "eos": {
            "type": "mie_gruneisen",
            "c0": 3410.0,
            "s": 1.20,
            "gamma0": 1.60,
        },
        "strength": {
            "type": "hypoElastic",
            "youngsModulus": 185.7,
            "poissonRatio": 0.345,
            "plasticity": {
                "model": "johnson_cook",
                "A": 0.733,
                "B": 0.540,
                "n": 0.28,
                "C": 0.054,
                "eps0_dot": 0.001,
                "T0": 293.0,
                "Tm": 3269.0,
                "m": 0.44,
                "Cp": 140.0,
                "chi": 0.9,
                "yieldStress": 0.733,
                "hardeningModulus": 0.540,
            }
        },
        "damage": {
            "model": "cocks_ashby",
            "c1": 1.5,
            "c2": 0.72,
            "c4": 1.0,
            "c5": 0.1,
            "a1": 25.0,
            "fn0": 0.0001,
            "sigma_hM": 0.778,
            "sigma_hS": 0.0389,
            "m": "strength",
            "f_max": 0.5,
        }
    },
    "concrete_hjc_150": {
        # 150 MPa high-strength concrete, Kim et al. (2025) Table 5 after Chen et al. (2023);
        # the target of the Chocron et al. (2019) aluminium-sphere impact.
        # Holmquist-Johnson-Cook (6.11): the three cards read each other's constants and
        # are declared together.  MPa values of the source table are divided by 1e3.
        "density0": 2.70e-06,
        "eos": {
            "type": "hjc",
            "crushPressure": 0.016,
            "crushStrain": 0.001,
            "lockPressure": 0.8,
            "lockStrain": 0.1,
            "K1": 85.0,
            "K2": -171.0,
            "K3": 208.0,
            "tensileStrength": 0.00759,
        },
        "strength": {
            "type": "hypoElastic",
            "shearModulus": 20.16,
            "plasticity": {
                "model": "hjc",
                "fc": 0.15,
                "A": 0.79,
                "B": 1.6,
                "N": 0.61,
                "C": 0.007,
                "Smax": 7.0,
                "eps0_dot": 0.001,
            }
        },
        "damage": {
            "model": "hjc",
            "D1": 0.04,
            "D2": 1.0,
            "EFMIN": 0.01,
        }
    },
    "concrete_hjc_20": {
        # 20 MPa concrete, Kim et al. (2025) Table 8 after Hu et al. (2017).
        # Holmquist-Johnson-Cook (6.11): the three cards read each other's constants and
        # are declared together.  MPa values of the source table are divided by 1e3.
        "density0": 2.40e-06,
        "eos": {
            "type": "hjc",
            "crushPressure": 0.0069,
            "crushStrain": 0.00041,
            "lockPressure": 0.8,
            "lockStrain": 0.1,
            "K1": 17.0,
            "K2": 38.0,
            "K3": 29.8,
            "tensileStrength": 0.0022,
        },
        "strength": {
            "type": "hypoElastic",
            "shearModulus": 12.5,
            "plasticity": {
                "model": "hjc",
                "fc": 0.02,
                "A": 0.79,
                "B": 1.6,
                "N": 0.61,
                "C": 0.007,
                "Smax": 7.0,
                "eps0_dot": 0.001,
            }
        },
        "damage": {
            "model": "hjc",
            "D1": 0.04,
            "D2": 1.0,
            "EFMIN": 0.01,
        }
    },
    "concrete_hjc_44": {
        # 44 MPa concrete, Kim et al. (2025) Table 8 after Hu et al. (2017); the
        # shaped-charge target of their section 4.
        # Holmquist-Johnson-Cook (6.11): the three cards read each other's constants and
        # are declared together.  MPa values of the source table are divided by 1e3.
        "density0": 2.40e-06,
        "eos": {
            "type": "hjc",
            "crushPressure": 0.0147,
            "crushStrain": 0.00074,
            "lockPressure": 0.8,
            "lockStrain": 0.1,
            "K1": 17.0,
            "K2": 38.0,
            "K3": 29.8,
            "tensileStrength": 0.004,
        },
        "strength": {
            "type": "hypoElastic",
            "shearModulus": 14.86,
            "plasticity": {
                "model": "hjc",
                "fc": 0.044,
                "A": 0.79,
                "B": 1.6,
                "N": 0.61,
                "C": 0.007,
                "Smax": 7.0,
                "eps0_dot": 0.001,
            }
        },
        "damage": {
            "model": "hjc",
            "D1": 0.04,
            "D2": 1.0,
            "EFMIN": 0.01,
        }
    },
    "concrete_hjc_200": {
        # 200 MPa concrete, Kim et al. (2025) Table 8 after Hu et al. (2017).
        # Holmquist-Johnson-Cook (6.11): the three cards read each other's constants and
        # are declared together.  MPa values of the source table are divided by 1e3.
        "density0": 2.50e-06,
        "eos": {
            "type": "hjc",
            "crushPressure": 0.0667,
            "crushStrain": 0.0021,
            "lockPressure": 0.8,
            "lockStrain": 0.1,
            "K1": 85.0,
            "K2": -171.0,
            "K3": 208.0,
            "tensileStrength": 0.02,
        },
        "strength": {
            "type": "hypoElastic",
            "shearModulus": 24.3,
            "plasticity": {
                "model": "hjc",
                "fc": 0.2,
                "A": 0.3,
                "B": 1.73,
                "N": 0.79,
                "C": 0.007,
                "Smax": 7.0,
                "eps0_dot": 0.001,
            }
        },
        "damage": {
            "model": "hjc",
            "D1": 0.04,
            "D2": 1.0,
            "EFMIN": 0.01,
        }
    },
    "aluminium_kim2025": {
        # The aluminium of Kim et al. (2025) Table 2 (after Chen et al. 2019): Johnson-Cook
        # strength on the Mie-Grueneisen shock EOS, used there for every aluminium
        # projectile and plate.  The paper writes the EOS in its Hugoniot-referenced form;
        # EOS003 is the cubic expansion of the same Hugoniot (14.1).
        "density0": 2.71e-06,
        # Not in the paper; the handbook value for aluminium alloys.  It only converts
        # heat into the temperature Johnson-Cook softens with.
        "specificHeat": 875.0,
        "eos": {
            "type": "mie_gruneisen",
            "c0": 5300.0,
            "s": 1.5,
            "gamma0": 1.7,
        },
        "strength": {
            # The paper gives G = 27.6 GPa and no E or nu; E = 2G(1 + nu) at nu = 0.33
            # reproduces that G, and K comes from the EOS (rho0 c0^2 = 76.1 GPa).
            "type": "hypoElastic",
            "youngsModulus": 73.416,
            "poissonRatio": 0.33,
            "plasticity": {
                "model": "johnson_cook",
                "A": 0.175,
                "B": 0.380,
                "n": 0.34,
                "C": 0.0015,
                "eps0_dot": 0.001,
                "T0": 273.0,
                "Tm": 775.0,
                "m": 1.0,
                "chi": 0.9,
            }
        }
    },
    "lead_bullet_hornady": {
        # Lead alloy core (97% Pb, 3% Sb) of Hornady 45177 FMJ bullet (.45 ACP 230 gr).
        # Calibrated realistic dynamic plasticity and Mie-Grüneisen shock EOS.
        #
        # Note on literature values:
        # Sandlin & Cassibry (2026), Table 1 adopted B = 300 MPa, C = 0.10, eps0_dot = 0.0005 s^-1,
        # and Tm = 760 K (from Zhang 2019 / Børvik et al. 2009). Under dynamic impact (strain rates
        # 10^4 - 10^5 s^-1), those constants artificially drive lead flow stress past 1.2 GPa
        # (the strength of armor steel), while actual lead alloy has quasi-static yield strength
        # of 12-16 MPa and ultimate tensile strength of 35-45 MPa. Furthermore, pure lead melts at
        # 600.6 K and Pb-3%Sb has its liquidus at 575 K; Tm = 760 K unphysically delayed melting by 185 K.
        #
        # Calibrated parameters:
        # A = 16 MPa (0.016 GPa), B = 35 MPa (0.035 GPa), n = 0.28, C = 0.030,
        # eps0_dot = 1.0 s^-1 = 0.001 ms^-1, T0 = 293 K, Tm = 575 K, m = 1.0, Cp = 124 J/(kg K).
        # Mie-Grüneisen shock EOS: c0 = 2050 m/s = 2050 mm/ms, s = 1.46, gamma0 = 2.74.
        # K0 = rho0 * c0^2 = 1.066e-5 * 2050^2 = 44.80 GPa.
        "density0": 1.066e-05,
        "specificHeat": 124.0,
        "eos": {
            "type": "mie_gruneisen",
            "c0": 2050.0,
            "s": 1.46,
            "gamma0": 2.74,
        },
        "strength": {
            "type": "hypoElastic",
            "youngsModulus": 16.0,
            "poissonRatio": 0.42,
            "plasticity": {
                "model": "johnson_cook",
                "A": 0.016,
                "B": 0.035,
                "n": 0.28,
                "C": 0.030,
                "eps0_dot": 0.001,
                "T0": 293.0,
                "Tm": 575.0,
                "m": 1.0,
                "Cp": 124.0,
                "chi": 0.9,
            }
        }
    },
    "copper_jacket_hornady": {
        # Gilding metal jacket (95% Cu, 5% Zn) of Hornady 45177 FMJ bullet.
        # Calibrated realistic dynamic plasticity and Mie-Grüneisen shock EOS.
        #
        # Note on literature values:
        # Sandlin & Cassibry (2026), Table 1 adopted A = 206 MPa, B = 505 MPa, n = 0.42,
        # eps0_dot = 0.0005 s^-1, and m = 1.68 (from Børvik et al. 2009 for brass/copper).
        # Those parameters are >2.3x stronger than standard OFHC copper (A = 90 MPa, B = 292 MPa),
        # and m = 1.68 strongly suppresses thermal softening (retaining 69% strength at 740 K).
        # Furthermore, the Børvik damage card (D1=0.54, D2=4.89, D3=-3.03) or simple local
        # cutoffs (D1=2.0) zero deviatoric stress and hourglass damping while cutting off tensile
        # pressure, inducing free particle ejection instability in unbonded surface SPH particles.
        #
        # Calibrated parameters:
        # A = 115 MPa (0.115 GPa), B = 320 MPa (0.320 GPa), n = 0.32, C = 0.025,
        # eps0_dot = 1.0 s^-1 = 0.001 ms^-1, T0 = 293 K, Tm = 1356 K, m = 1.09, Cp = 385 J/(kg K).
        # Mie-Grüneisen shock EOS: c0 = 3940 m/s = 3940 mm/ms, s = 1.489, gamma0 = 2.0.
        # K0 = rho0 * c0^2 = 8.80e-6 * 3940^2 = 136.61 GPa.
        "density0": 8.80e-06,
        "specificHeat": 385.0,
        "eos": {
            "type": "mie_gruneisen",
            "c0": 3940.0,
            "s": 1.489,
            "gamma0": 2.0,
        },
        "strength": {
            "type": "hypoElastic",
            "youngsModulus": 121.8,
            "poissonRatio": 0.35,
            "plasticity": {
                "model": "johnson_cook",
                "A": 0.115,
                "B": 0.320,
                "n": 0.32,
                "C": 0.025,
                "eps0_dot": 0.001,
                "T0": 293.0,
                "Tm": 1356.0,
                "m": 1.09,
                "Cp": 385.0,
                "chi": 0.9,
            }
        }
    },
    "cfrp_ud": {
        # Unidirectional Carbon-Fibre-Reinforced Polymer (CFRP)
        # Calibrated for HVI benchmarks from Wicklein et al. (2008) and Ryan et al. (2009).
        # Default units: mm / ms / GPa
        "density0": 1.58e-06,
        "specificHeat": 1000.0,
        "eos": {
            "type": "mie_gruneisen",
            "c0": 3636.3,
            "s": 1.4,
            "gamma0": 0.85,
        },
        "strength": {
            "type": "orthotropic",
            "E1": 135.0,
            "E2": 10.0,
            "E3": 10.0,
            "G12": 5.5,
            "G23": 3.5,
            "G31": 5.5,
            "nu12": 0.30,
            "nu23": 0.35,
            "nu31": 0.0222,
        },
        "damage": {
            "model": "orthotropic",
            "XT": 1.8,
            "XC": 1.2,
            "YT": 0.05,
            "YC": 0.20,
            "ZT": 0.05,
            "S12": 0.07,
            "S23": 0.07,
            "S31": 0.07,
            "Gf_XT": 0.090,
            "Gf_XC": 0.090,
            "Gf_YT": 0.001,
            "Gf_YC": 0.001,
            "Gf_ZT": 0.001,
            "Gf_shear": 0.001,
        }
    },
    "csic_woven": {
        # 2D plain-woven Carbon-Fibre Silicon-Carbide (C/SiC) composite
        # Calibrated from Yang & Xu (2015) and Li et al. (2016).
        # Default units: mm / ms / GPa
        "density0": 2.10e-06,
        "specificHeat": 800.0,
        "eos": {
            "type": "mie_gruneisen",
            "c0": 4122.2,
            "s": 1.3,
            "gamma0": 0.65,
        },
        "strength": {
            "type": "orthotropic",
            "E1": 110.0,
            "E2": 110.0,
            "E3": 35.0,
            "G12": 32.0,
            "G23": 18.0,
            "G31": 18.0,
            "nu12": 0.12,
            "nu23": 0.18,
            "nu31": 0.0573,
        },
        "damage": {
            "model": "orthotropic",
            "XT": 0.22,
            "XC": 0.55,
            "YT": 0.22,
            "YC": 0.55,
            "ZT": 0.045,
            "S12": 0.085,
            "S23": 0.050,
            "S31": 0.050,
            "Gf_XT": 0.015,
            "Gf_XC": 0.015,
            "Gf_YT": 0.015,
            "Gf_YC": 0.015,
            "Gf_ZT": 0.0015,
            "Gf_shear": 0.002,
        }
    },
    "aramid_kevlar": {
        # Balanced cross-ply / woven Kevlar-29/epoxy laminate
        # Calibrated from ANSYS Autodyn Composite Modeling Guide (Section 7.2.1)
        # and Clegg et al. (2003) ballistic fragment impact benchmarks.
        # Default units: mm / ms / GPa
        "density0": 1.44e-06,
        "specificHeat": 1400.0,
        "eos": {
            "type": "mie_gruneisen",
            "c0": 2459.7,
            "s": 1.35,
            "gamma0": 0.70,
        },
        "strength": {
            "type": "orthotropic",
            "E1": 28.0,
            "E2": 28.0,
            "E3": 4.5,
            "G12": 3.5,
            "G23": 1.8,
            "G31": 1.8,
            "nu12": 0.18,
            "nu23": 0.20,
            "nu31": 0.0321,
        },
        "damage": {
            "model": "orthotropic",
            "XT": 1.40,
            "XC": 0.28,
            "YT": 1.40,
            "YC": 0.28,
            "ZT": 0.04,
            "S12": 0.09,
            "S23": 0.05,
            "S31": 0.05,
            "Gf_XT": 0.045,
            "Gf_XC": 0.010,
            "Gf_YT": 0.045,
            "Gf_YC": 0.010,
            "Gf_ZT": 0.002,
            "Gf_shear": 0.003,
        }
    },
    "foam_erofex": {
        # EROFEX 2601 closed-cell polyurethane foam: the verification set of the LAME manual 4.26,
        # the low density foam model (crushed skeleton plus cell air).  Converted to mm / ms / GPa
        # from the manual: E = 20.75 MPa, A = 3.392 MPa, B = 4.192 MPa, p0 = 1.013 MPa (air),
        # rho0 = 110 kg/m^3.  C = -0.517 hardens the crush stress in the volumetric strain, and
        # phi and jMin keep the air pressure finite as the cells close.  The eos and the
        # plasticity cards are the two halves of the model and must be declared together.
        "density0": 1.1e-07,
        "eos": {
            "type": "low_density_foam",
            "A": 3.392e-04,
            "B": 4.192e-04,
            "C": -0.517,
            "nair": 1.0,
            "p0": 1.013e-04,
            "phi": 0.09,
            "jMin": 1e-3,
            "epsA": 0.0,
        },
        "strength": {
            "type": "hypoElastic",
            "youngsModulus": 0.02075,
            "poissonRatio": 0.0,
            "plasticity": {"model": "low_density_foam"},
        },
    },
    "foam_pmdi20": {
        # PMDI20 rigid polyurethane foam: the verification set of the LAME manual 4.27 (Table 4.41,
        # Neilsen et al. 2006). Converted from psi to mm / ms / GPa (1 psi = 6.894757e-6 GPa,
        # 20 pcf = 320.37 kg/m^3 = 3.2037e-7 kg/mm^3).
        "density0": 3.2037e-07,
        "eos": {
            "type": "foam_plasticity",
            "phi": 0.238,
            "A0": 3.5390789e-03,
            "A1": 3.1915831e-02,
            "A2": 2.90,
            "B0": 6.6948093e-03,
            "B1": 5.0866072e-02,
            "B2": 4.89,
            "beta": 0.95,
            "p0": 0.0,
        },
        "strength": {
            "type": "hypoElastic",
            "youngsModulus": 0.155821515,
            "poissonRatio": 0.343,
            "plasticity": {"model": "foam_plasticity"},
        },
    }
}

MATERIAL_ALIASES = {
    "erofex": "foam_erofex",
    "erofex_2601": "foam_erofex",
    "pmdi20": "foam_pmdi20",
    "aluminum": "aluminium",
    "al": "aluminium",
    "al6061": "aluminium",
    "al6061-t6": "aluminium",
    "aluminum_6061_t6": "aluminium",
    "aluminium_6061_t6": "aluminium",
    "al_6061_t6": "aluminium",
    "al2017": "al2017_t4",
    "al2017-t4": "al2017_t4",
    "al2017t4": "al2017_t4",
    "aluminium_2017": "al2017_t4",
    "aluminum_2017": "al2017_t4",
    "steel": "construction_steel",
    "structural_steel": "construction_steel",
    "mild_steel": "construction_steel",
    "s355": "construction_steel",
    "cu": "copper",
    "ofhc_copper": "copper",
    "gelatin": "gelatin_10",
    "ballistic_gelatin": "gelatin_10",
    "bg10": "gelatin_10",
    "bg20": "gelatin_20",
    "10%_gelatin": "gelatin_10",
    "20%_gelatin": "gelatin_20",
    "ss304": "stainless_steel",
    "304": "stainless_steel",
    "304_stainless": "stainless_steel",
    "304_stainless_steel": "stainless_steel",
    "aisi304": "stainless_steel",
    "aisi_304": "stainless_steel",
    "ss316": "stainless_steel",
    "316": "stainless_steel",
    "ss316l": "stainless_steel",
    "316l": "stainless_steel",
    "stainless": "stainless_steel",
    "lead_bullet": "lead_bullet_hornady",
    "bullet_lead": "lead_bullet_hornady",
    "lead_core": "lead_bullet_hornady",
    "lead_antimony": "lead_bullet_hornady",
    "copper_jacket": "copper_jacket_hornady",
    "bullet_jacket": "copper_jacket_hornady",
    "gilding_metal": "copper_jacket_hornady",
    "cfrp": "cfrp_ud",
    "carbon_fibre": "cfrp_ud",
    "carbon_fiber": "cfrp_ud",
    "csic": "csic_woven",
    "c_sic": "csic_woven",
    "c-sic": "csic_woven",
    "kevlar": "aramid_kevlar",
    "aramid": "aramid_kevlar",
    "kevlar_epoxy": "aramid_kevlar",
    "aramid_epoxy": "aramid_kevlar",
}


def normalize_material_name(name: str) -> str:
    """Normalize a material identifier by stripping whitespace, lowercasing, and resolving aliases."""
    if not isinstance(name, str):
        return ""
    clean = name.strip().lower()
    return MATERIAL_ALIASES.get(clean, clean)


def has_library_material(name: str) -> bool:
    """Check if the given identifier exists in the material library."""
    norm = normalize_material_name(name)
    return norm in MATERIAL_LIBRARY


def get_library_material(name: str) -> dict:
    """
    Retrieve a deep copy of a material preset by name or alias.
    Raises KeyError if the name is not recognized.
    """
    norm = normalize_material_name(name)
    if norm not in MATERIAL_LIBRARY:
        valid = sorted(list(MATERIAL_LIBRARY.keys()) + list(MATERIAL_ALIASES.keys()))
        raise KeyError("Material %r not found in library. Available: %s" % (name, ", ".join(valid)))
    return copy.deepcopy(MATERIAL_LIBRARY[norm])


def _deep_merge_dict(base: dict, overrides: dict) -> dict:
    """Recursively merge overrides into base dictionary."""
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge_dict(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def expand_material_preset(entry: dict) -> dict:
    """
    Expand a material specification entry if it references the library.

    Supports:
      1. Explicit library reference:
         {"name": "projectile", "library": "copper", "strength": {...}}
      2. Implicit by name:
         {"name": "copper", ...} where "copper" is in the library and
         crucial fields (like density0 or strength) are omitted.
    """
    if not isinstance(entry, dict):
        return entry

    lib_key = entry.get("library")
    name = entry.get("name")

    if lib_key is not None:
        preset = get_library_material(str(lib_key))
        overrides = {k: v for k, v in entry.items() if k != "library"}
        merged = _deep_merge_dict(preset, overrides)
        if name is not None:
            merged["name"] = name
        return merged

    if isinstance(name, str) and has_library_material(name):
        # If density0 or eos or strength are missing, expand from preset
        if "density0" not in entry or "eos" not in entry or "strength" not in entry:
            preset = get_library_material(name)
            merged = _deep_merge_dict(preset, entry)
            return merged

    return entry
