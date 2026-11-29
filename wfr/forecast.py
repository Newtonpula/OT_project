"""Generate spectra on requested days using a fitted CPU rollout configuration.

Input NPZ fields: age (days since explosion), wave (Angstrom bin centres) and
mass (integrated flux per 20 Angstrom bin at 10 pc, matching the training grid).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from rollout import ModelDataset, add_tangents, load_series, spectra_at


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('summary',type=Path,help='rollout summary.json')
    parser.add_argument('initial',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--ages',nargs='+',type=float,required=True)
    args = parser.parse_args()
    cfg=json.loads(args.summary.read_text())
    reader=ModelDataset(args.dataset)
    names=cfg['development']
    wave=reader.ot_measures(names[0],window=(3000,10000))['wave'].reshape(-1,4).mean(axis=1)
    with np.load(args.initial,allow_pickle=False) as initial:
        np.testing.assert_allclose(initial['wave'],wave,atol=1e-8,rtol=0)
        age=float(initial['age'].item())
        mass=initial['mass']
    if mass.shape!=wave.shape:
        raise ValueError('Mass must match the training wavelength grid')
    library=[add_tangents(load_series(reader,n),cfg['length']) for n in names]
    estimates=spectra_at(mass,age,args.ages,cfg['bin_width'],library,
                         {'wfr':('wfr',cfg['bandwidth']['wfr'])},cfg['max_fraction'])
    result=np.stack([estimate['wfr'] for estimate in estimates])
    with args.output.open('xb') as f:
        np.savez_compressed(f,ages=args.ages,wave=wave,mass=result)


if __name__=='__main__':
    main()
