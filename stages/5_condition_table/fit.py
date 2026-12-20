"""Step 5c: fit the two condition tables on training identities (idworld/fusion.py).

  gait table   on the CCGR-MINI and CCPG training identities; used by the CCPG and CCGR-MINI models and every cross-domain test
  video table  on the MEVID training identities; used by the MEVID model
Both are fit on embeddings of the CCGR-MINI model: the MEVID model is almost perfect on its own training identities, so they show no
benefit of imagination. The fit starts from the predefined table (configs/condition_table_init.json).

  python extract.py --model ccgr --set ccgr_train     # and ccpg_train, mevid_train
  python stages/5_condition_table/fit.py              # -> <out>/condition_tables.json, about 5 minutes
"""

import argparse
import json

from idworld import fusion, stores
from idworld.evaluation import TABLE_MODEL, TABLE_SOURCES, Evaluator
from idworld.paths import FEATS, OUT, REPO, STORES

ap = argparse.ArgumentParser()
ap.add_argument('--init', default=f'{REPO}/configs/condition_table_init.json')
ap.add_argument('--feats', default=FEATS)
ap.add_argument('--stores', default=STORES)
ap.add_argument('--out', default=OUT)
ap.add_argument('--heads', default=OUT, help='condition heads of heads.py; default: the heads of the released model files')
args = ap.parse_args()

init = json.load(open(args.init))
ev = Evaluator(args.stores, args.heads)
tables = {}
for family, names in TABLE_SOURCES.items():
    print(f'== {family} table, fit on {", ".join(names)}', flush=True)
    for name in names:
        if not ev.has(name):
            stores.build(TABLE_MODEL, name.split('_', 1)[1], args.feats, args.stores)
    sources = [ev.source(ev.load(name)) for name in names]
    tables[family] = fusion.fit_table(sources, ev.outfit_ab(TABLE_MODEL), family, init[family], log=lambda *s: print(*s, flush=True))
    print(json.dumps(tables[family]), flush=True)
json.dump(tables, open(f'{args.out}/condition_tables.json', 'w'), indent=1)
print('saved', f'{args.out}/condition_tables.json')
