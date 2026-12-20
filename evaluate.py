"""Tables 1-4 of the paper from the embeddings of extract.py.

  python evaluate.py                                           # the released condition tables (configs/condition_tables.json)
  python evaluate.py --tables work/condition_tables.json       # tables fitted by stages/5_condition_table/fit.py

Which model on which test set (the paper's protocol):
  Table 1  CCPG model on CCPG; CCGR-MINI model on CCGR-MINI
  Table 2  CCGR-MINI model on CCPG, CASIA-B*, SUSTech1K (cross-domain)
  Table 3  CCGR-MINI model on CCVID (cross-domain)
  Table 4  MEVID model on MEVID
A test set without embeddings is skipped. Every number is also written to <out>/results.json."""

import argparse
import glob
import json

from idworld import stores
from idworld.evaluation import TEST_SETS, Evaluator
from idworld.paths import FEATS, OUT, REPO, STORES

ap = argparse.ArgumentParser()
ap.add_argument('--tables', default=f'{REPO}/configs/condition_tables.json')
ap.add_argument('--feats', default=FEATS)
ap.add_argument('--stores', default=STORES)
ap.add_argument('--out', default=OUT)
ap.add_argument('--heads', default=OUT, help='condition heads trained here (step 5); default: the heads of the released model files')
args = ap.parse_args()

tables = json.load(open(args.tables))
ev = Evaluator(args.stores, args.heads)
results = {}
for name, family in TEST_SETS:
    model, test_set = name.split('_', 1)
    if not ev.has(name):
        if not glob.glob(f'{args.feats}/{name}_s*.pt'):
            print('skipped (no embeddings):', name)
            continue
        stores.build(model, test_set, args.feats, args.stores)
    results[name] = ev.evaluate(ev.load(name), tables[family])
json.dump(results, open(f'{args.out}/results.json', 'w'), indent=1)


def row(name, method, *keys):
    """Numbers of one test set, in the paper's column order"""
    if name not in results:
        return ['  --'] * len(keys)
    r = results[name][method]
    return [f'{r[k[0]][k[1]] if isinstance(k, tuple) else r[k]:5.1f}' for k in keys]


for method, label in (('rgb', 'RGB recognizer alone'), ('IDWorld', 'IDWorld')):
    print(f'\n{label}')
    print('  Table 1  CCPG CL / UP / DN / BG / mean     ', *row('ccpg_ccpg_test', method, 'CL', 'UP', 'DN', 'BG', 'mean'))
    print('           CCGR-MINI Rank-1 / mAP            ', *row('ccgr_ccgr_test', method, 'R1', 'mAP'))
    print('  Table 2  CCPG CL / UP / DN / BG            ', *row('ccgr_ccpg_test', method, 'CL', 'UP', 'DN', 'BG'))
    print('           CASIA-B* NM / BG / CL             ', *row('ccgr_casiab_test', method, 'NM', 'BG', 'CL'))
    print('           SUSTech1K CL / Overall            ', *row('ccgr_sustech_test', method, 'CL', 'Overall'))
    print('  Table 3  CCVID General Rank-1 / mAP        ', *row('ccgr_ccvid_test', method, ('general', 0), ('general', 1)))
    print('           CCVID CC Rank-1 / mAP             ', *row('ccgr_ccvid_test', method, ('CC', 0), ('CC', 1)))
    print('  Table 4  MEVID mAP / Rank-1                ', *row('mevid_mevid_test', method, ('overall', 1), ('overall', 0)))
print(f'\nsaved {args.out}/results.json')
