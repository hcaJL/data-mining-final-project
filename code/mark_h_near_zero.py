"""Add exploratory near-zero flags to existing H layers without changing estimates."""
import argparse
from pathlib import Path
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('source', type=Path)
p.add_argument('output', type=Path)
p.add_argument('--threshold', type=float, required=True)
a = p.parse_args()
if not 0 < a.threshold < 1: p.error('threshold must be between 0 and 1')
if a.output.exists(): raise FileExistsError(a.output)
for chunk in pd.read_csv(a.source, chunksize=100000, dtype={'z_id': str}):
    for role in ('D', 'P'):
        chunk['near_zero_' + role] = chunk.eligible_H_both & (chunk['headroom_' + role + '_00'] <= a.threshold + 1e-12)
    chunk.to_csv(a.output, mode='a', index=False, encoding='utf-8-sig', header=not a.output.exists())
