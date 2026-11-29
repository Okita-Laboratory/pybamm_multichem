# pybamm_multichem (v33.0.0)

A package on top of PyBaMM that computes the discharge and degradation
of diverse batteries with a core of conservation laws and seven
replaceable slots.  A battery is called by passing only "the choice of
the seven slots (the seven-slot spec)" and "a parameter set".  The
degradation law is also chosen, as the closure of slot X.

The equations and values of the earlier scripts (cellcore_v1 to v5,
model_slots_v1, dualion_innocenti_v7, alion_appiah_v1, ssb_tianqi_v1,
ssb_composite_v3, na_sei_nilugal_v2, sei_intervention_v8,
dualion_fade_v11, ssb_tianqi_fade_v1, lco_fade_v2) were reorganized
into one package.  The equations and values were not
changed. tests/check_reproduction_v2.py (renamed from v1 in v33)
confirms that the package gives the same numbers as the original
scripts (see "Checks" below).

## Installation

PyBaMM is pinned to 26.6.2. With a different version, the same code
gives different numbers (v4 in VERSIONS.md).  With other versions, the
package stops when a Cell is created.

```
cd pybamm_multichem_v1
~/venv/bin/pip install -e .
```

## Usage

```python
import pybamm_multichem as pm

# The battery of the paper as it is
ps = pm.cells.TianQiThinFilmLCO()
cell = pm.Cell(ps.PUBLISHED_SPEC, ps)
res = cell.discharge(c_rate=1, gamma=0.8)
print(res.final_capacity, res.capacity_unit)

# Replace one slot (set slot X to L2 and run 200 cycles with the 4.2 V fade of Jang et al. 2003)
cell = pm.Cell(dict(ps.PUBLISHED_SPEC, side="L2"), ps)
rows = pm.degradation.run_fade(cell, cycles=[0, 100, 200], c_rate=1, cutoff_V=4.2)
```

The seven-slot spec is passed as a dictionary.

```python
spec = {"elyte": "E1", "salt": "S2", "anode": "N2", "phases": "F1",
        "geom": "G1", "thermo": "T1", "side": "X0", "temp": "K0"}
```

A seven-slot spec that cannot be assembled stops when the Cell is
created (pm.Abort). It stops in the following two cases.  The package
does not run with a substitute closure or substitute values.

- The backend does not implement that closure (for example, asking thinfilm for E1)
- The parameter set does not have the values for that closure (for example, asking the aluminium set for E1)

## The seven slots

| Slot | What it determines | Closures |
|---|---|---|
| elyte (E) | Electrolyte | E1 binary concentrated solution, E2 multicomponent dilute solution, E3 single-ion conductor |
| salt (S) | Salt balance | S1 rocking chair, S2 anion insertion, S3 source per stoichiometric coefficient |
| anode (N) | Negative electrode | N1 insertion particle, N2 metal |
| phases (F) | Number of solid phases | F1 one phase, F2 two phases |
| geom (G) | Particle shape | G1 sphere, G2 plate |
| thermo (T) | Particle thermodynamics | T1 open-circuit potential table (T2 phase field and T3 MSMR are listed but not implemented) |
| side (X) | Side reactions and degradation | X0 none, X1 solvent-limited SEI, X2 SEI + plating + loss of active material, M1 loss of active-material sites, L1 and L2 loss of contact fraction, H1 and H2 loss of active material in a composite cathode, H3 delamination of a coated interface (v9), D1 dissolution of the positive electrode (v16), R1 consumption of electrolyte anions (v7) |
| temp (K) | Temperature (v2) | K0 isothermal (reference temperature), K1 isothermal (specified temperature, temperature dependence given by the formulas of the parameter set), K2 lumped thermal (self-heating and heat loss) |

From v2 there are eight slots, and the eighth slot K (temp) must also
be specified. Where other files still say "seven-slot spec", read it
as the spec including slot K. For K1 and K2 the temperature is passed
with `PyBaMMLithiumIon(temperature_k=...)` (for K0 it is not
passed. If it does not match, the package stops when the Cell is
created).

The closure of slot S is determined by the stoichiometric coefficients
sigma_i of the electrode reaction (reactions.py). A new reaction is
added with `pm.reactions.register_reaction`. If the charge condition
sum z_i sigma_i = 1 is not satisfied, it stops.

## Backends and the closures they implement

| Backend | Contents | E | S | N | F | G | T | X | K (v2) |
|---|---|---|---|---|---|---|---|---|---|
| core | Core of conservation laws (cellcore_v4). Porous positive electrode + metal negative electrode | E1 E2 | S1 S2 S3 | N2 | F1 F2 | G1 | T1 | X0 M1 D1 R1 | K0 |
| thinfilm | Thin film of Tian and Qi (ssb_tianqi_v1) | E3 | S1 | N2 | F1 | G2 | T1 | X0 L1 L2 | K0 |
| pybamm_dfn | DFN and SPMe of PyBaMM lithium_ion | E1 | S1 | N1 N2 | F1 | G1 | T1 | X0 X1 X2 H1 H2 H3 | K0 K1 K2 |

`pm.backends.supports_table()` prints the same table.

## Parameter sets (batteries)

| Class | Backend | Seven-slot spec of the paper | Slot X closures with values | Source |
|---|---|---|---|---|
| InnocentiPTMA | core | E1 S2 N2 F1 G1 T1 X0 | X0 M1 (F2 also possible, values passed by name) | Innocenti et al. 2023, registry param_registry_v35 |
| AppiahAlGraphite | core | E2 S3 N2 F1 G1 T1 X0 | X0 R1 | Appiah et al. 2023, Huang et al. 2025 |
| TianQiThinFilmLCO | thinfilm | E3 S1 N2 F1 G2 T1 X0 | X0 L1 L2 | Tian and Qi 2017, Jang et al. 2003 |
| ConfortoCompositeSSB | pybamm_dfn | E1 S1 N2 F1 G1 T1 X0 | X0 H1 H2 H3 | Conforto et al. 2021, Taghikhani et al. 2025, Lim et al. 2017 |
| ChayambukaNilugalNa | pybamm_dfn | E1 S1 N1 F1 G1 T1 X1 | X0 X1 | Chayambuka et al. 2022, Nilugal and Ramadesigan 2025 |
| PyBaMMLithiumIon | pybamm_dfn | E1 S1 N1 F1 G1 T1 X2 | X0 X1 X2 | Parameter sets bundled with PyBaMM (OKane2022, Mohtat2020 and others) |
| ChenAlGraphene | core | E2 S3 N2 F1 G1 T1 X0 | X0 | Chen et al. 2017 |
| ZhouAlAQ | core | E2 S3 N2 F1 G1 T1 X0 | X0 | Zhou et al. 2021 |
| BitencAlPQ | core | E2 S3 N2 F1 G1 T1 D1 | X0 D1 | Bitenc et al. 2021 |
| ShiratoriSlime | pybamm_dfn | E1 S1 N1 F1 G1 T1 X0 | X0 | Shiratori et al. 2025 |

### References of the parameter sets

InnocentiPTMA
- A. Innocenti, I. Álvarez Moisés, J.-F. Gohy, S. Passerini, A modified Doyle-Fuller-Newman model enables the macroscale physical simulation of dual-ion batteries, J. Power Sources 580 (2023) 233429. https://doi.org/10.1016/j.jpowsour.2023.233429
- [dataset] A. Innocenti, I. Álvarez Moisés, J.-F. Gohy, S. Passerini, A Modified Doyle-Fuller-Newman Model Enables the Macroscale Physical Simulation of Dual-ion Batteries - Dataset and Software, Zenodo, 2024. https://doi.org/10.5281/zenodo.13768998

AppiahAlGraphite
- W.A. Appiah, M.P. Stockham, J.M. Garcia Lastra, Towards understanding the variation of electrode design parameters on the electrochemical performance of aluminum graphite batteries: An experimental and simulation study, Batteries Supercaps 6 (2023) e202300258. https://doi.org/10.1002/batt.202300258
- H. Huang, Z. Yang, Z. Chen, X. Wang, Z. Lv, X. Lu, F. Qiu, M. Cai, H. Du, Y. Wang, Exploring new strategies for improved aluminium-ion batteries through dual-anion modeling, Appl. Energy 401 (2025) 126768. https://doi.org/10.1016/j.apenergy.2025.126768

TianQiThinFilmLCO
- H.-K. Tian, Y. Qi, Simulation of the effect of contact area loss in all-solid-state Li-ion batteries, J. Electrochem. Soc. 164 (2017) E3512-E3521. https://doi.org/10.1149/2.0481711jes
- Y.-I. Jang, N.J. Dudney, D.A. Blom, L.F. Allard, Electrochemical and electron microscopic characterization of thin-film LiCoO2 cathodes under high-voltage cycling conditions, J. Power Sources 119-121 (2003) 295-299. https://doi.org/10.1016/S0378-7753(03)00160-5

ConfortoCompositeSSB
- G. Conforto, R. Ruess, D. Schröder, E. Trevisanello, R. Fantin, F.H. Richter, J. Janek, Quantification of the impact of chemo-mechanical degradation on the performance and cycling stability of NCM-based cathodes in solid-state Li-ion batteries, J. Electrochem. Soc. 168 (2021) 070546. https://doi.org/10.1149/1945-7111/ac13d2
- K. Taghikhani, W. Huber, P.J. Weddle, M. Asle Zaeem, J.R. Berger, R.J. Kee, Modeling coupled electro-chemo-mechanical phenomena within all-solid-state battery composite cathodes, J. Mech. Phys. Solids 198 (2025) 106060. https://doi.org/10.1016/j.jmps.2025.106060
- J.-M. Lim, T. Hwang, D. Kim, M.-S. Park, K. Cho, M. Cho, Intrinsic origins of crack generation in Ni-rich LiNi0.8Co0.1Mn0.1O2 layered oxide cathode material, Sci. Rep. 7 (2017) 39669. https://doi.org/10.1038/srep39669

ChayambukaNilugalNa
- K. Chayambuka, M. Jiang, G. Mulder, D.L. Danilov, P.H.L. Notten, Physics-based modeling of sodium-ion batteries part I: Experimental parameter determination, Electrochim. Acta 404 (2022) 139726. https://doi.org/10.1016/j.electacta.2021.139726
- K. Chayambuka, G. Mulder, D.L. Danilov, P.H.L. Notten, Physics-based modeling of sodium-ion batteries part II. Model and validation, Electrochim. Acta 404 (2022) 139764. https://doi.org/10.1016/j.electacta.2021.139764
- M.L. Nilugal, V. Ramadesigan, Physics-based modelling and analysis of various ageing mechanisms in sodium-ion batteries, J. Power Sources 641 (2025) 236836. https://doi.org/10.1016/j.jpowsour.2025.236836

PyBaMMLithiumIon (the code uses the parameter sets OKane2022 and Mohtat2020 bundled with PyBaMM)
- V. Sulzer, S.G. Marquis, R. Timms, M. Robinson, S.J. Chapman, Python Battery Mathematical Modelling (PyBaMM), J. Open Res. Softw. 9 (2021) 14. https://doi.org/10.5334/jors.309
- OKane2022. S.E.J. O'Kane, W. Ai, G. Madabattula, D. Alonso-Alvarez, R. Timms, V. Sulzer, J.S. Edge, B. Wu, G.J. Offer, M. Marinescu, Lithium-ion battery degradation: how to model it, Phys. Chem. Chem. Phys. 24 (2022) 7909-7922. https://doi.org/10.1039/D2CP00417H
- OKane2022 (values of the LG M50 cell). C.-H. Chen, F. Brosa Planella, K. O'Regan, D. Gastol, W.D. Widanage, E. Kendrick, Development of experimental techniques for parameterization of multi-scale lithium-ion battery models, J. Electrochem. Soc. 167 (2020) 080534. https://doi.org/10.1149/1945-7111/ab9050
- Mohtat2020. P. Mohtat, S. Lee, V. Sulzer, J.B. Siegel, A.G. Stefanopoulou, Differential expansion and voltage model for Li-ion batteries at practical charging rates, J. Electrochem. Soc. 167 (2020) 110561.

ChenAlGraphene
- H. Chen, H. Xu, S. Wang, T. Huang, J. Xi, S. Cai, F. Guo, Z. Xu, W. Gao, C. Gao, Ultrafast all-climate aluminum-graphene battery with quarter-million cycle life, Sci. Adv. 3 (2017) eaao7233. https://doi.org/10.1126/sciadv.aao7233

ZhouAlAQ
- L. Zhou, Z. Zhang, L. Cui, F. Xiong, Q. An, Z. Zhou, X.-F. Yu, P.K. Chu, K. Zhang, High-capacity and small-polarization aluminum organic batteries based on sustainable quinone-based cathodes with Al3+ insertion, Cell Rep. Phys. Sci. 2 (2021) 100354. https://doi.org/10.1016/j.xcrp.2021.100354

BitencAlPQ
- J. Bitenc, U. Košir, A. Vizintin, N. Lindahl, A. Krajnc, K. Pirnat, I. Jerman, R. Dominko, Electrochemical mechanism of Al metal-organic battery based on phenanthrenequinone, Energy Mater. Adv. 2021 (2021) 9793209. https://doi.org/10.34133/2021/9793209

ShiratoriSlime
- Y. Shiratori, K. Watanabe, K. Saito, R. Sato, Y. Okuno, S. Yasui, Borate-water-based 3D-slime interface quasi-solid electrolytes for Li-ion batteries, Adv. Mater. 37 (2025) 2505649. https://doi.org/10.1002/adma.202505649


This table can be written out from the code with
scripts/paper_figs/cells_table_v1.py (v32).  The full usage is in the
user's manual pybamm_multichem_manual_v3.tex (v33).

From v33, all inputs read by the scripts are included in the package
(`src/pybamm_multichem/data/`).  InnocentiPTMA uses the registry CSV
(data/param_registry_v36-1.csv) and the public data of Innocenti et
al. 2023 (data/innocenti2023/, where OCV curve.mat is). If the
arguments are omitted, it reads these two.  The inputs of the
degradation figures in the appendix (ptma_fade_v1-1.csv, wang2017,
slise2025, zhou2021, and the CSVs of the SEI computations of the
lithium-ion and sodium-ion batteries) and innocenti2024_cells_v1-1.csv
are also in data/.

## Entry point for running degradation (slot X)

`pm.degradation.run_fade(cell, ...)` looks at slot X of the seven-slot spec and calls the following.

| Slot X | Entry | Contents | Original script |
|---|---|---|---|
| M1 | fade_m1 | At each N, set c_max(N) = c_max (1-k)^N and discharge from full charge | dualion_fade_v11 |
| L1, L2 | fade_contact | At each N, set the contact fraction gamma(N) = (1-f)^N and discharge. f is given directly or from the upper voltage by a formula | ssb_tianqi_fade_v1, lco_fade_v2 |
| D1 | fade_d1 | At each N, set c_max(N) = c_max [(1-a) + a exp(-k N)] and discharge from full charge | alion_pq_sim_v1 |
| R1 | fade_reservoir | Reduce the electrolyte anions to a fraction f and discharge, and obtain the number of cycles to reach it from the coulombic efficiency | alion_fade_v2 |
| H1, H2, H3 | fade_composite | Solve one cycle at a time and reduce the active-material fraction in between (H3 takes gc_factor) | ssb_composite_v3 |
| X0, X1, X2 | cycle_pybamm | Run the PyBaMM protocol and return a summary per cycle | na_sei_nilugal_v2, sei_intervention_v8 |

To use only the formulas, use `pm.degradation.laws` (m1_factor,
contact_gamma, fit_lco, composite_loss).  The bisection that
determines the coefficients of H1 and H2 is
`pm.degradation.calibrate_composite`.

## Folders

```
pybamm_multichem_v1/
  README.md, VERSIONS.md, pyproject.toml
  src/pybamm_multichem/
    slots.py          List of the seven slots and their closures
    reactions.py      Contents of slot S (stoichiometric coefficients)
    closures/         Closures of slots E, F and T (E1Binary, E2Dilute, E3SingleIon, F1Single, F2TwoPhase, F1Film, T1SolidSolution)
    backends/         Backends (core, thinfilm, pybamm_dfn)
    cells/            Parameter sets (one per battery)
    degradation/      Formulas of slot X (laws) and the entries that run them in the continuum model (runners)
    cell.py           Cell and Result
    data/             Digitized CSVs (Appiah, Huang, Tian and Qi, Conforto, Lim, Jang)
  tests/check_reproduction_v2.py   Comparison with the original scripts
  examples/run_examples_v2.py      Usage examples
```

The tools that write outputs (tests, examples) do not overwrite
outputs (n in `<name>-<n>` is increased from 1).

## Checks

```
python3 tests/check_reproduction_v2.py --old-code <location of the original scripts> \
    --saved-dir <location of the outputs> --saved-ssb <location of the saved thin-film outputs> --out-dir runs_check
```

The location of the original scripts and the location of the outputs
are code and outputs in pybamm_multichem_code_v1.zip.  The results are
in the v1 section of VERSIONS.md.

## Relation to the earlier package

pybamm_ext_v1 (2026-09-22) is an early package that made sodium,
aluminium, and Tian and Qi callable through the registration interface
of PyBaMM. This package adds to those three the framework of the core
and the slots, the dual-ion battery, the all-solid-state battery with
a composite cathode, and the degradation laws, and reorganizes them
into the form called with the seven-slot spec.  The code of
pybamm_ext_v1 is not used (the values and the digitized CSVs are the
same).

## Comparison across battery types (v3)

The discharge comparison is run with scripts/cell_compare_v4.py (the
contents are in compare/discharge.py).  The seven battery types are
discharged as half cells (comparison of the positive-electrode
materials, per mass of positive active material) and as the cells of
the papers (per electrode area), and the capacity at 0.1C, the mean
voltage, the energy and the retention at 5C are written as rows of a
table.



```
python3 scripts/cell_compare_v4.py --out-dir runs_cc
```

The results are in the v3 section of VERSIONS.md and in
scripts/logs/cell_compare_v3-1.log.

## Comparison of degradation (v5)

Run each group with scripts/fade_compare_sim_v2.py and collect them
into a table with scripts/fade_table_v1.py (the contents are in
compare/fade.py).

```
python3 scripts/fade_compare_sim_v2.py --group liion --out-dir runs_fade
python3 scripts/fade_compare_sim_v2.py --group naion --only 0 --out-dir runs_fade
python3 scripts/fade_table_v1.py --inputs runs_fade/fade_sim_*_v2-*.csv --out-dir runs_fade
```

The groups are liion, naion, ptma, lco, ssb (conditions of the
papers), and liion_common, naion_common, ssb_common (common
conditions, 25 degrees C, charge 1C, discharge 1C, no constant
voltage). ptma needs the registry CSV, the data of Innocenti et al.,
innocenti2024_cells_v1-1.csv and ptma_fade_v1-1.csv.

## Table with the degradation mechanisms added one at a time (v6)

Run with scripts/li_ladder_sim_v1.py (the contents are in
compare/ladder.py). The steps are sei (SEI only), plating (+ Li
plating), lam (+ loss of active material) and cold (the same formulas
at 0 degrees C).

```
python3 scripts/li_ladder_sim_v1.py --out-dir runs_li
python3 scripts/li_ladder_sim_v1.py --steps cold --out-dir runs_li
```

The results are in the v6 section of VERSIONS.md.

## Long cycling and the memory it holds (v6)

PyBaMM keeps about 24 MB per cycle, so solving everything at once
makes a 1500-cycle computation about 36 GB for one run. By default the
package therefore solves 100 cycles at a time and discards each chunk
once it has been read (about 4 GB).  The values agree with solving
everything at once to machine precision (relative 1e-16). The chunk
size can be changed with --chunk, and --chunk 0 solves everything at
once.

```
python3 scripts/fade_compare_sim_v2.py --group naion --only 0 --chunk 100 --out-dir runs_fade
python3 scripts/memcheck_v1.py --group naion --cycles 40 --save-every 20 --chunk 0 --out a.json
python3 scripts/memcheck_v1.py --group naion --cycles 40 --save-every 20 --chunk 10 --out b.json
python3 scripts/memcheck_v1.py --compare a.json b.json
```

The important point is not to recreate the Simulation for each
chunk. Recreating it rebuilds the model, and the values move by about
relative 1e-5. Reusing it and detaching the solution from sim after
reading keeps the values the same to machine precision, and the memory
held stops at the chunk size. The measured table is in the v6 section
of VERSIONS.md.

## Table and figure of the C-rate capability (v7)

Collect the logs of cell_compare_v3.py (run separately for each
C-rate) with rate_table_v2.py, and draw the figure for Appendix A with
fig_rate_capability_v1.py.

```
python3 scripts/rate_table_v2.py --logs scripts/logs/cell_compare_v3-1_0p1C_5C.log \
    scripts/logs/cell_compare_v3-1_0p2C_2C.log scripts/logs/cell_compare_v3-1_ptma_rates.log \
    scripts/logs/cell_compare_v3-1_ptma_ends.log --out-dir runs_rate
python3 scripts/fig_rate_capability_v1.py --table runs_rate/rate_table_v2-1.csv --out-dir runs_rate
```

The results are in the v7 section of VERSIONS.md and in
scripts/logs/rate/.

## Degradation of the aluminium-ion battery (R1 of slot X, v7)

Of the six batteries in the appendix, the discharge of the Al graphite
battery ran as it was, and only the degradation law was missing.  It
is run with R1 of slot X (consumption of the electrolyte anions).

```
python3 scripts/alion_fade_sim_v1.py --mass-mg-cm2 4.0 --out-dir runs_al
python3 scripts/alion_fade_sim_v1.py --cell b --fractions 1.0 0.9 0.8 0.7 --out-dir runs_al
```

The results are in the v7 section of VERSIONS.md and in
scripts/logs/al/.

## All-solid-state battery with a coating (H3 of slot X, v9)

The coating is introduced by multiplying the fracture energy G_c of
the interface by g_c. g_c is determined from the ratio between the
coated and uncoated cells of [Wu 2026].

```
python3 scripts/ssb_coating_sim_v1.py --out-dir runs_ssb
python3 scripts/ssb_coating_sim_v1.py --gc 8 --protocols lowV wu43 --out-dir runs_ssb
```

The results are in the v9 section of VERSIONS.md and in
scripts/logs/ssb_coating/.

## Digitizing figures of the literature (v10)

```
python3 scripts/extract_chen2017_v1.py --pdf chen2017.pdf --out-dir src/pybamm_multichem/data
```

The outputs are chen2017_fig3b_v1-<n>.csv (capacity, charge,
discharge, midpoint, gap) and a check figure with the digitized curves
overlaid on the original image.

## Graphene cathode of the aluminium-ion battery (v12)

```
python3 scripts/alion_graphene_sim_v1.py --out-dir runs_chen
python3 scripts/alion_graphene_sim_v1.py --scan-rp 2.7 5 10 20 --out-dir runs_chen
```

The results are in the v12 section of VERSIONS.md and in scripts/logs/chen/.

## Organic cathode of the aluminium-ion battery (v13)

```
python3 scripts/extract_zhou2021_v1.py --pdf zhou2021.pdf --out-dir src/pybamm_multichem/data
```

The parameter set is cells/zhou2021_al_aq.py. The results, and the
reason why the computation does not agree at high currents, are in the
v13 section of VERSIONS.md.

## Slime battery (digitized in v14, parameter set in v15)

```
python3 scripts/extract_shiratori2025_v1.py --pdf shiratori2025.pdf --out-dir src/pybamm_multichem/data
python3 scripts/slime_rate_sim_v1.py --out-dir runs_shira
python3 scripts/slime_rate_sim_v1.py --scan-rp 6 7 8 9 --out-dir runs_shira
python3 scripts/slime_rate_sim_v1.py --scan-contact 0 80 150 --out-dir runs_shira
```

The digitized outputs are a csv per color (capacity, charge,
discharge, midpoint, gap) and a check figure.  The parameter set is
cells/shiratori2025_slime.py. The results are in the v15 section of
VERSIONS.md.

## Phenanthrenequinone cathode of the aluminium-ion battery (v16)

```
python3 scripts/extract_bitenc2021_v1.py --pdf bitenc2021.pdf --out-dir src/pybamm_multichem/data
python3 scripts/alion_pq_sim_v1.py --out-dir runs_bitenc
python3 scripts/alion_pq_sim_v1.py --scan-i0 1.96 0.6 0.25 --out-dir runs_bitenc
```

Figure 1 is stored in the PDF as vector lines, not as a pixel image,
so the digitization extracts the lines directly.  The parameter set is
cells/bitenc2021_al_pq.py, and slot X is the new D1 (dissolution).
The results are in the v16 section of VERSIONS.md.

Reference if you use this software:
- Tsuyoshi Okita, A simulator for the discharge and degradation of
  diverse batteries built from a conservation-law core and replaceable
  slots, preprint, 2026.
