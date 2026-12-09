import openmc
import openmc.deplete
import pandas as pd
import numpy as np
import argparse
from distutils.util import strtobool
from pathlib import Path
from decimal import Decimal, getcontext

parser = argparse.ArgumentParser()
parser.add_argument('--batches', type=int)
parser.add_argument('--inactive', type=int)
parser.add_argument('--particles', type=int)
parser.add_argument('--power_history', type=str)
parser.add_argument('--depletion_solver', type=str)
parser.add_argument('--fp_removal', type=lambda x:bool(strtobool(x)))
parser.add_argument('--run_name', type=Path)
args=parser.parse_args()

# Read from mcnp material file
materials = openmc.Materials.from_xml('mcnp/materials.xml')

#Add tfixed tabulated temperature
for mat in materials:
    mat.temperature=900 #K

#C12 not present in endfb71, use C0 instead
if 'endfb71_hdf5' in openmc.config['cross_sections'].parts:
    c12 = materials[1].get_nuclide_densities()['C12'].percent
    materials[1].remove_nuclide('C12')
    materials[1].add_nuclide('C0', c12, 'ao')

#Read geometry from mcnp
geometry = openmc.Geometry.from_xml('mcnp/geometry.xml',
                                    materials='mcnp/materials.xml')

settings = openmc.Settings()
settings.temperature = {'method':'interpolation','range':(293.15,923.15)}
settings.batches = args.batches
settings.inactive = args.inactive
settings.particles = args.particles
settings.photon_transport = False
source_area = openmc.stats.Box([-2.54, 0., 0.],[ -1.5,  2.,  170.18],
              only_fissionable = True)
settings.source = openmc.IndependentSource(space = source_area)

model = openmc.Model(geometry, materials, settings)

#Depletion settings one region
materials[0].volume = 1.22327255E-04*1e6 # cm3 fuel volume from adder/rtrhpc_msre_scaled_feed_235_233_24H.add

#Create Q-values based on current chain file and recoverable energy used in ADDER
chain = openmc.deplete.Chain.from_xml(openmc.config.get('chain_file'))
#Get nuclides with fission yields
fiss_nucs = chain.fission_yields[0]
#Initialize adder fission q values
adder_fission_q = {}
for nuc, values in fiss_nucs.items():
    if values:
        Z,A,_=openmc.data.zam(nuc)
        adder_fission_q[nuc] = (1.29927E-3 * Z * Z * np.sqrt(A) + 33.12)*1e6 #eV

op = openmc.deplete.CoupledOperator(
                    model,
                    normalization_mode = "fission-q", #fixed q-values for power norm.
                    fission_q=adder_fission_q,
                    fission_yield_mode="constant", #constant energy dependent FPY
                    fission_yield_opts={"energy":0.0253}) #thermal energy

op.output_dir = args.run_name

df=pd.read_excel(f'adder/MSRE_235_233_Power_History_{args.power_history}.xlsx')

last_timestep = df[np.isnan(df['Step'])].index[0]
days = df['Duration (h)'][0:last_timestep].values/24 #in days
power = df['One Region Normalized ADDER Power (MWth)'][0:last_timestep].values*1e6 #in W
integrator = openmc.deplete.PredictorIntegrator(
                            op,
                            timesteps=days,
                            timestep_units='d',
                            power=power.tolist(),
                            solver=args.depletion_solver) #cram16

def split_single_string(string):
    if ' ' in string:
        fistr_split_string = string.split('= ')[1]
    else:
        fistr_split_string = string.split('=')[1]
    if ' ' in fistr_split_string:
        second_split_string = fistr_split_string.split(', ')
    else:
        second_split_string = fistr_split_string.split(',')
    if '' in second_split_string:
        second_split_string.remove('')
    return second_split_string

df_feed_mats_list = [(i,fm) for i,fm in enumerate(df['Deplete Op']) if type(fm)==str and fm.startswith('feed_material')]
feed_mats = {}
for idx, name in df_feed_mats_list:
    comps_string = df['Deplete Op'][idx+1]
    vec_ao_string = df['Deplete Op'][idx+2]
    comps = split_single_string(comps_string)
    vec_ao = split_single_string(vec_ao_string)
    #convet atom percent in weight percent
    sum_ao =  sum([float(ao)*openmc.data.atomic_mass(nuc) for nuc,ao in zip(comps,vec_ao)])
    dic_wo = {nuc: float(ao)*openmc.data.atomic_mass(nuc)/sum_ao for nuc,ao in zip(comps,vec_ao)}
    feed_mats[name.split('feed_material_')[1]] = dic_wo

#convert in grams
feed_mat_rates = [(i, df['ADDER feed_material'][i], fr*1000) \
    for i,fr in enumerate(df['ADDER feed_rate [kg/day] (10 decimal places)'][:last_timestep]) if fr != 0]

#Add Feed rates to openmmc depletion integrator
for ts, mat, feed_rate in feed_mat_rates:
    integrator.add_external_source_rate('1', feed_mats[str(mat)], feed_rate, rate_units='g/d', timesteps=[ts])

# Removal rates time weighted
if args.fp_removal:
    integrator.add_transfer_rate('1', ['Xe'], 5e-4)
    integrator.add_transfer_rate('1', ['Kr'], 5e-4)
    integrator.add_transfer_rate('1', ['Rb'], 8e-9)
    integrator.add_transfer_rate('1', ['Cs'], 8e-9)
    integrator.add_transfer_rate('1', ['Nb'], 1e-6)
    integrator.add_transfer_rate('1', ['Mo'], 6e-6)
    integrator.add_transfer_rate('1', ['Tc'], 6e-6)
    integrator.add_transfer_rate('1', ['Ru'], 6e-6)
    integrator.add_transfer_rate('1', ['Ag'], 6e-6 )
    integrator.add_transfer_rate('1', ['Sb'], 1e-6)
    integrator.add_transfer_rate('1', ['Te'], 6e-6)
    integrator.add_transfer_rate('1', ['Br'], 1e-6)
    integrator.add_transfer_rate('1', ['I'],  1e-6)
integrator.integrate()
