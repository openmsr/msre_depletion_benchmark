# MSRE Fuel Depletion Benchmark

This repository accompanies the article “Development of a Fuel Depletion Benchmark Model for the Molten Salt Reactor Experiment and Code-to-Code Benchmark with MCNP-ADDER and OpenMC.” It contains the benchmark data, model inputs, and calculated nuclide inventories for coupled neutron transport and fuel depletion simulations over the full Molten Salt Reactor Experiment (MSRE) operating history.

The benchmark draws on legacy MSRE reports for the digitized power history, initial fuel compositions, and material additions and removals. It supports code-to-code verification of fuel depletion methods for liquid-fueled reactors and comparison with experimental measurements. The two included model implementations account for fission product removal.

## Repository contents

| File | Contents |
| --- | --- |
| [MSRE_235_233_Power_History_R27L.xlsx](msre_fuel_dep_benchmark_model/MSRE_235_233_Power_History_R27L.xlsx) | Benchmark power history for the uranium-235 and uranium-233 fuel periods, material additions and removals, and fuel and reductant compositions. |
| [MSRE_Depletion_Validation_Data.xlsx](msre_fuel_dep_benchmark_model/MSRE_Depletion_Validation_Data.xlsx) | Tabulated MSRE measurements compiled from legacy reports, with source notes and separate worksheets for the Compere and Thoma data. |
| [MCNP-ADDER inputs](mcnp-adder/mcnp-adder_inputs/) | MCNP input deck, ADDER depletion and operations input, and the ENDF/B-VII.1-based ADDER depletion library in HDF5 format. |
| [MCNP-ADDER outputs](mcnp-adder/mcnp-adder_outputs/) | Nuclide inventory workbook and ADDER run log. |
| [OpenMC inputs](openmc/openmc_inputs/) | Geometry, materials, and settings XML files, Python depletion and post-processing scripts, and the ENDF/B-VII.1-based OpenMC depletion chain in XML format. |
| [OpenMC outputs](openmc/openmc_outputs/) | Nuclide inventory workbook. |

The benchmark workbooks provide inputs and comparison data for implementations in other depletion codes. Running the supplied models requires the corresponding simulation software and transport cross-section data. The OpenMC scripts use relative paths from the original working layout that differ from this repository layout. Its post-processing script also expects the native OpenMC depletion results file (`depletion_results.h5`), generated during a run. The results workbook is the included inventory export.

## Citation

Cite the companion article and the archived benchmark package when using these materials.

[Archived benchmark package on Zenodo (DOI 10.5281/zenodo.21524176)](https://doi.org/10.5281/zenodo.21524176)
