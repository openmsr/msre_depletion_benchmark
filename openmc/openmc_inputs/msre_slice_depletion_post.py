import openmc
import openmc.deplete
import pandas as pd
import numpy as np
from openmc.data import AVOGADRO, atomic_mass
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
from distutils.util import strtobool

JOULE_PER_EV = 1.602176634e-19


def unikewicz_q_ev(nuclide):
    """Recoverable fission Q [eV] (ADDER / Unikewicz formula)."""
    Z, A, _ = openmc.data.zam(nuclide)
    return (1.29927e-3 * Z * Z * np.sqrt(A) + 33.12) * 1e6


def _results_have_reaction_rates(results):
    """Return True if depletion_results.h5 stored reaction rates."""
    rates = results[0].rates
    return (
        rates is not None
        and getattr(rates, 'n_nuc', 0) > 0
        and 'fission' in getattr(rates, 'index_rx', {})
    )


def fission_rate_and_qsys(results, mat='1', fission_q=None, chain_file=None):
    """
    Fission-rate-weighted system Q and total fission rate vs time.

    Matches ADDER / OpenMC fission-q algebra:
    Q_sys = sum_i Q_i F_i / sum_i F_i

    Parameters
    ----------
    results : openmc.deplete.Results
        Depletion results (reaction rates already power-normalized).
        Must have been written with ``Integrator.integrate(write_rates=True)``.
    mat : str
        Depletable material id.
    fission_q : dict, optional
        Nuclide name -> Q [eV]. Default: Unikewicz for nuclides with
        stored fission rates (else chain fission-yield nuclides).
    chain_file : path-like, optional
        Depletion chain if ``fission_q`` is None and rates are missing names.

    Returns
    -------
    times_d : numpy.ndarray
        Time grid [d].
    F_tot : numpy.ndarray
        Total fission rate [fission/s].
    Q_sys_MeV : numpy.ndarray
        Fission-rate-weighted recoverable Q [MeV/fission].
    energy_W : numpy.ndarray
        sum_i Q_i F_i [W].
    per_nuc : dict
        Nuclide -> (F_i array [fission/s], Q_i [eV]).
    """
    if not _results_have_reaction_rates(results):
        raise RuntimeError(
            "depletion_results.h5 has no reaction rates (rates shape empty). "
            "OpenMC defaults to write_rates=False since 0.15.3. Re-run with "
            "integrator.integrate(write_rates=True), then re-postprocess."
        )

    mat = str(mat)
    if mat not in results[0].rates.index_mat:
        raise RuntimeError(
            "Material {!r} not in reaction-rate index {!r}".format(
                mat, list(results[0].rates.index_mat.keys()))
        )

    if fission_q is None:
        fission_q = {
            nuc: unikewicz_q_ev(nuc)
            for nuc in results[0].rates.index_nuc
        }

    times_s = None
    F_tot = None
    E_eV_per_s = None
    per_nuc = {}

    for nuc, Q in fission_q.items():
        if nuc not in results[0].rates.index_nuc:
            continue
        try:
            t, F = results.get_reaction_rate(mat, nuc, 'fission')
        except KeyError:
            continue
        if times_s is None:
            times_s = t
            F_tot = np.zeros_like(F, dtype=float)
            E_eV_per_s = np.zeros_like(F, dtype=float)
        F_tot += F
        E_eV_per_s += Q * F
        per_nuc[nuc] = (F, Q)

    if times_s is None or not per_nuc:
        raise RuntimeError(
            "No fission rates found for material {!r} despite non-empty "
            "rate tables.".format(mat)
        )

    Q_sys_eV = np.divide(
        E_eV_per_s, F_tot, out=np.zeros_like(E_eV_per_s), where=F_tot > 0)
    return (
        times_s / 86400.0,
        F_tot,
        Q_sys_eV / 1e6,
        E_eV_per_s * JOULE_PER_EV,
        per_nuc,
    )


def save_fission_qsys_csv(results, path, mat='1', fission_q=None, chain_file=None):
    """Compute fission rate / Q_sys and write a CSV summary.

    Parameters
    ----------
    results : openmc.deplete.Results
    path : path-like
        Output CSV path.
    mat, fission_q, chain_file
        Passed to :func:`fission_rate_and_qsys`.

    Returns
    -------
    pandas.DataFrame
        Columns: time_d, F_tot_fission_per_s, Q_sys_MeV, energy_W, plus
        optional source_rate_W from Results when available.
    """
    times_d, F_tot, Q_sys_MeV, energy_W, _ = fission_rate_and_qsys(
        results, mat=mat, fission_q=fission_q, chain_file=chain_file)

    data = {
        'time_d': times_d,
        'F_tot_fission_per_s': F_tot,
        'Q_sys_MeV': Q_sys_MeV,
        'energy_W': energy_W,
    }
    try:
        src = np.asarray(results.get_source_rates(), dtype=float).ravel()
        # source_rate length can differ by one vs transport points
        src_col = np.full(len(times_d), np.nan)
        n = min(len(src), len(times_d))
        src_col[:n] = src[:n]
        data['source_rate_W'] = src_col
    except Exception:
        pass

    df_q = pd.DataFrame(data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df_q.to_csv(path, index=False)
    return df_q


def compare_data_sets(data1, data2, labels, title, save_dir):
    """
    Plots a vertical bar chart comparing two sets of data with relative differences.

    Parameters:
    - data1: List or array of values for the first data set.
    - data2: List or array of values for the second data set.
    - labels: List of labels for each data point (same length as data1 and data2).
    - title: Title of the chart.
    """

    # Ensure data is in numpy array for calculations
    data1 = np.array(data1)
    data2 = np.array(data2)

    # Calculate relative difference as a percentage
    relative_diff = ((data2 - data1) / data1) * 100

    # Limit relative difference to a maximum of 200%
    max_diff = 100
    capped_diff = np.clip(relative_diff, -max_diff, max_diff)

    # Determine colors based on relative difference thresholds
    colors = []
    for diff in capped_diff:
        if abs(diff) < 5:
            colors.append('green')
        elif abs(diff) < 30:
            colors.append('blue')
        elif abs(diff) < 100:
            colors.append('yellow')
        else:
            colors.append('red')

    # Set up the plot
    fig, ax = plt.subplots(figsize=(10, len(labels) * 0.5))

    # Plot bars horizontally
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, capped_diff, color=colors)

    # Add data labels
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Relative Difference (%)")
    ax.set_title(title)

    # Add value labels on the bars, with real values for capped differences
    for i, (v, original_v) in enumerate(zip(capped_diff, relative_diff)):
        if abs(original_v) > max_diff:
            # Show capped value and real value if capped
            label = f"* Actual: {original_v:.2f}%"
            shift = -50
        else:
            label = f"{v:.2f}%"
            if abs(original_v) > max_diff-10:
                shift = -40
            else:
                shift = 5
        ax.text(v + (shift if v >= 0 else -shift), i, label,
                color='black', va='center', ha='left' if v >= 0 else 'right')


    # Limit x-axis to the maximum capped value for a clean scale
    ax.set_xlim(-max_diff, max_diff)
    plt.gca().invert_yaxis()  # Invert y-axis if you want the first label at the top
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.savefig(save_dir / title)

def plot_data_and_relative_difference(time1, time2, nuc, data1, data2, power_history, save_dir):
    """
    Plots two data sets on the y-axis and their relative difference on a secondary y-axis.

    Parameters:
    - data1: List or array of values for the first data set.
    - data2: List or array of values for the second data set.
    - labels: List of labels for each data point (same length as data1 and data2).
    - title: Title of the chart.
    """
    # Calculate relative difference as a percentage
    relative_diff = ((data2 - data1) / data1) * 100

    # Set up the figure and axis objects
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Plot the two data sets on the primary y-axis
    ax1.plot(time1, data1, marker='o', color='b', label="OpenMC")
    ax1.plot(time2, data2, marker='s', color='g', label="Adder")
    ax1.set_ylabel("Nuclide values")
    ax1.set_xlabel("Time [d]")
    ax1.set_yscale("log")
    ax1.set_title(nuc)
    ax1.legend(loc="upper left")

    # Create a secondary y-axis for the relative difference
    ax2 = ax1.twinx()
    ax2.plot(time1, relative_diff, marker='x', color='r', linestyle='--', label="Relative Difference (%)")
    ax2.set_ylabel("Relative Difference (%)", color='r')
    ax2.tick_params(axis='y', labelcolor='r')

    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.savefig(save_dir / f'{nuc}_{power_history}')
    plt.close()

def split_single_string(string):
    if ' ' in string:
        fistr_split_string = string.split('= ')[1]
    else:
        fistr_split_string = string.split('=')[1]
    if ' ' in fistr_split_string:
        second_split_string = fistr_split_string.split(', ')
    else:
        second_split_string = fistr_split_string.split(',')
    return second_split_string

def get_nucs_wo(id):
    comps_string = df['Deplete Op'][id+1]
    vec_ao_string = df['Deplete Op'][id+2]
    comps = split_single_string(comps_string)
    vec_ao = split_single_string(vec_ao_string)
    #convet atom percent in weight percent
    sum_ao =  sum([float(ao)*openmc.data.atomic_mass(nuc) for nuc,ao in zip(comps,vec_ao)])
    dic_wo = {nuc: float(ao)*openmc.data.atomic_mass(nuc)/sum_ao for nuc,ao in zip(comps,vec_ao)}
    return dic_wo

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path,
                        help="output results directory")
    parser.add_argument("--openmc_dir", type=Path,
                        help="Openmc results directory")
    parser.add_argument("--adder_res", type=Path,
                        help="Adder excel result file")
    parser.add_argument("--volume", type=str,
                        default='volume_averaged',
                        help="Volume treatment")
    parser.add_argument('--power_history', type=str)
    parser.add_argument('--reduce_nucs_to_plot', type=lambda x:bool(strtobool(x)))

    args = parser.parse_args()

    if not args.output_dir.is_dir():
        args.output_dir.mkdir()

    omc_res = openmc.deplete.Results(args.openmc_dir / 'depletion_results.h5')
    t_omc = omc_res.get_times(time_units='d')
    k_omc = [k[0] for k in omc_res.get_keff()[1]]
    k_std_omc = [k[1] for k in omc_res.get_keff()[1]]

    if _results_have_reaction_rates(omc_res):
        save_fission_qsys_csv(
            omc_res,
            args.output_dir / 'openmc_fission_rate_qsys.csv',
            mat='1',
        )
    else:
        # Still dump source rates so power history can be checked without rates.
        try:
            src = omc_res.get_source_rates()
            pd.DataFrame({
                'time_d': t_omc,
                'source_rate_W': src,
            }).to_csv(
                args.output_dir / 'openmc_fission_rate_qsys.csv', index=False)
        except Exception:
            pass
        import warnings
        warnings.warn(
            "Skipping F_tot/Q_sys: no reaction rates in {!s}. "
            "Re-run depletion with integrator.integrate(write_rates=True).".format(
                args.openmc_dir / 'depletion_results.h5'),
            UserWarning,
            stacklevel=1,
        )
    if args.volume == 'batchwise':
        #get volume only if openmsr branch is checked out
        vols =  np.array([r.dep_volume[0][0] for r in omc_res])
    elif args.volume == 'constant_density':
        fuel_density = 2.3278 #g/cm3 contant density
        #caluclate volume from number of atoms and constant density
        vols = np.zeros(len(omc_res))
        for nuc in omc_res[0].index_nuc:
            vols += omc_res.get_atoms('1',nuc)[1]/AVOGADRO*atomic_mass(nuc)/fuel_density
    elif args.volume == 'constant_volume':
        # constant volume
        vols = omc_res[0].get_material('1').volume

    elif args.volume == 'volume_averaged':
        #open DF for volume feeding extraction
        df=pd.read_excel(f'adder/MSRE_235_233_Power_History_{args.power_history}.xlsx') #R27E
        #last_timestep = df[np.isnan(df['Step'])].index[0]
        last_timestep = len(omc_res)
        days = df['Duration (h)'][0:last_timestep].values/24 #in days

    try:
        df_adder = pd.read_excel(args.adder_res, skiprows=[0,1], index_col='operation_label')
    except:
        df_adder = pd.read_csv(args.adder_res, skiprows=[0,1], index_col='operation_label')
    k_adder = df_adder.loc['keffs'].values
    k_std_adder =  df_adder.loc['keffs_stddev'].values
    t_adder = df_adder.loc['times'].values
    p_adder = df_adder.loc['powers'].values

    #Dataframe for exporting
    omc_df = pd.DataFrame(columns=range(len(omc_res)))
    #Datasets for comparison
    omc_data = {}
    adder_data = {}
    #nucs to compare
    actinides = ['Pu241','U230','U231','U232','U233','U234','U235','U236','U237','U238',
        'U239','Pu238','Pu239','Pu240','Pu242','Pu243','Np238','Np239','Np240','Np241']
    fission_products = ['H2','H3','He3','Li6','Li7','Be9','F19','F18','O16','B10','Te129_m1','Te132',
        'I131','I134','I135','Xe133','Xe135','Xe137','Cs134','Cs135','Cs137','Ba140',
        'Ce141','Ce143','Ce144','La140','Pr145','Sm149','Kr90','Kr91','Rb90','Sr90',
        'Y90','Zr94','Zr95','Nb95','Tc99_m1','Mo99','Ru103','Ru105','Ru106','Cr53',
        'Cr55','Fe56','Fe59','Co60','Ni60','Ni65','Sm151']

    if args.reduce_nucs_to_plot:
        nucs = actinides + fission_products
    else:
        nucs = omc_res[0].index_nuc
    for nuc in nucs:
        if nuc in df_adder.index:
            atoms_per_vol =[]
            atoms = omc_res.get_atoms('1',nuc)[1]
            if args.volume == 'volume_averaged':
                sys_vol = omc_res[0].get_material('1').volume
                #Fill first atom vector with known values
                atoms_per_vol.append(atoms[0]/sys_vol)
                for i in range(last_timestep-1):
                    feed_rate = df['ADDER feed_rate [kg/day] (10 decimal places)'][i] *1000 #g/day
                    feed_vol = feed_rate * days[i] / df['ADDER feed density [g/cc]'][i]
                    sys_vol += feed_vol
                    atoms_per_vol.append(atoms[i+1]/sys_vol)
            else:
                atoms_per_vol = atoms/vols

            omc_data[nuc] = atoms_per_vol
            adder_data[nuc] = df_adder.loc[nuc].values
            if nuc == 'U238':
                breakpoint()
            plot_data_and_relative_difference(t_omc[:-1], t_adder[:-1], nuc,
                    atoms_per_vol[:-1], df_adder.loc[nuc].values[:-1], args.power_history, args.output_dir)

    omc_df = pd.DataFrame.from_dict(omc_data, orient='index')
    #omc_df.to_csv(args.output_dir / 'openmc_msre_slice_fuel.csv')
    for ts, title in zip([102, 208],['U235_EOC', 'U233_EOC']):
        for nuc_name, nuc_set in zip(['actinides', 'fission_products'],[actinides, fission_products]):
            data1 = [omc_data[nuc][ts] for nuc in nuc_set]
            data2 = [adder_data[nuc][ts] for nuc in nuc_set]
            compare_data_sets(data1, data2, nuc_set, f'{title}_{nuc_name}', args.output_dir)
