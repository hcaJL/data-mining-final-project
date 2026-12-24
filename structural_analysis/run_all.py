from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
CODE = ROOT / 'code'
STAGES = ('structure', 'representation_common', 'headroom', 'standardized_correlations', 'unilateral_directions', 'all_candidate_headroom')
parser = argparse.ArgumentParser()
parser.add_argument('--stage', choices=STAGES, action='append', help='要執行的階段；可重複指定')
parser.add_argument('--output-root', type=Path, default=ROOT / 'results')
parser.add_argument('--data', type=Path, default=PROJECT / 'data' / 'cases_M.parquet')
parser.add_argument('--e2', type=Path, default=PROJECT / 'experiments' / 'E2' / 'E2_四象限配對主紀錄.csv')
parser.add_argument('--local', type=Path, default=PROJECT / 'simpson' / 'local' / 'results' / 'local_simpson_summary.csv')
args = parser.parse_args()
out = args.output_root.resolve()
selected = set(args.stage or STAGES)

def run(script, *arguments):
    command = [sys.executable, str(CODE / script), *map(str, arguments)]
    print('Running:', ' '.join(command), flush=True)
    subprocess.run(command, check=True)

if 'structure' in selected:
    common = ['--data', args.data, '--e2', args.e2, '--local', args.local, '--out', out / 'structure']
    run('01_structure.py', *common)
    run('02_structure_supplement.py', *common)
if 'representation_common' in selected:
    run('10_representation_common.py', args.data, '--out', out / 'representation_common')
if 'headroom' in selected:
    run('20_headroom.py', out / 'representation_common' / '分層代理率勝率差與基準.csv', '--out', out / 'headroom')
if 'standardized_correlations' in selected:
    run('30_standardized_correlations.py', out / 'headroom' / '標準化前後完整配對.csv', '--out', out / 'standardized_correlations')
if 'unilateral_directions' in selected:
    run('40_unilateral_directions.py', out / 'standardized_correlations' / '完整條件標準化資料.csv', '--out', out / 'unilateral_directions')
if 'all_candidate_headroom' in selected:
    run('50_all_candidate_headroom.py', '--data', args.data, '--e2', args.e2, '--local', args.local, '--out', out / 'all_candidate_headroom')
