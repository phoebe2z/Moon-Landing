"""Render original saved measurements for the static portfolio."""
from pathlib import Path
import json
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, default=ROOT / 'exports')
OUT = parser.parse_args().output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
SPECS = [
    ('shadow', 'shadow_angles', None, 'Shadow angles', 'Angle (degrees)'),
    ('flag', 'flag_complexity', None, 'Flag contour complexity', 'Contour complexity'),
    ('astronaut', 'astronaut_complexity', None, 'Astronaut contour complexity', 'Contour complexity'),
    ('horizon', 'horizon_angles', None, 'Detected horizon line angles', 'Angle (degrees)'),
    ('surface-contrast', 'surface_features', 'contrast', 'Surface contrast', 'Contrast'),
    ('surface-homogeneity', 'surface_features', 'homogeneity', 'Surface homogeneity', 'Homogeneity'),
    ('surface-energy', 'surface_features', 'energy', 'Surface energy', 'Energy'),
    ('surface-correlation', 'surface_features', 'correlation', 'Surface correlation', 'Correlation'),
    ('lander-contours', 'lander_features', 'num_contours', 'Lander contour count', 'Contour count'),
    ('lander-area', 'lander_features', 'max_area', 'Lander maximum contour area', 'Area (pixels squared)'),
    ('lander-perimeter', 'lander_features', 'avg_perimeter', 'Lander average perimeter', 'Perimeter (pixels)'),
]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False})
report=[]
for slug,suffix,key,title,xlabel in SPECS:
    samples=[]
    for label in ('real','fake'):
        values=np.load(ROOT/'histogram_data'/f'{label}_{suffix}.npy',allow_pickle=key is not None)
        values=np.asarray(values.item()[key] if key else values,dtype=float)
        assert values.ndim==1 and values.size and np.isfinite(values).all()
        samples.append(values)
    real,fake=samples
    bins=np.histogram_bin_edges(np.concatenate(samples),bins=30 if suffix.endswith('angles') else 12)
    fig,ax=plt.subplots(figsize=(8.4,4.7),layout='constrained')
    ax.hist(real,bins=bins,color='#34586f',alpha=.68,label=f'Real (n={len(real)})')
    ax.hist(fake,bins=bins,color='#c6523c',alpha=.58,label=f'Fake (n={len(fake)})')
    ax.set(title=title,xlabel=xlabel,ylabel='Feature record count')
    ax.grid(axis='y',alpha=.18)
    ax.set_axisbelow(True)
    ax.legend(frameon=False,fontsize=10)
    fig.savefig(OUT/f'{slug}.png',dpi=170,facecolor='white')
    plt.close(fig)
    report.append({'slug':slug,'real_count':len(real),'fake_count':len(fake)})
(OUT/'measurements.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(f'Rendered {len(report)} feature histograms to {OUT}')
