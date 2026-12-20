"""Every location IDWorld reads or writes. Five roots, from environment variables (defaults: folders inside this repository):

  IDWORLD_DATASETS     the raw datasets, one folder each (layout: README.md)
  IDWORLD_MODELS       third-party weights (layout: README.md): OpenGait/ (part of the Hugging Face repo opengait/OpenGait: the official
                       BiggerGait and FoundationGait checkpoints), dinov2-small/, BiRefNet_lite/, yolo11x-pose.pt, Qwen-Image-2.1/,
                       Viggle-Qwen-Image-2.1-turbo/
  IDWORLD_CHECKPOINTS  the released weights (Hugging Face Bugjudger/IDWorld); default checkpoints/
  IDWORLD_WORK         everything IDWorld produces: caches, renders, training sets, teacher runs, imaginers, features, stores, tables
  IDWORLD_OPENGAIT     OpenGait at third_party/OPENGAIT_COMMIT with third_party/opengait_idworld.patch applied

Config files may use ${IDWORLD_MODELS}, ${IDWORLD_CHECKPOINTS}, ${IDWORLD_WORK}, ${IDWORLD_DATASETS}, ${IDWORLD_OPENGAIT}; they are
expanded when loaded.
"""

import os

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_root = lambda var, default: os.path.abspath(
    os.path.expanduser(os.environ.setdefault(var, os.path.join(REPO, default)))
)
DATASETS = _root('IDWORLD_DATASETS', 'datasets')
MODELS = _root('IDWORLD_MODELS', 'models')
CHECKPOINTS = _root('IDWORLD_CHECKPOINTS', 'checkpoints')
WORK = _root('IDWORLD_WORK', 'work')
OPENGAIT = _root('IDWORLD_OPENGAIT', 'third_party/OpenGait')

# raw datasets
CCPG_RAW = f'{DATASETS}/CCPG'  # CCPG-ratio-pkl/ (aligned RGB), CCPG-sils-64_64/ (official silhouettes)
CCGR_RAW = f'{DATASETS}/CCGR-MINI'  # CCGR-MINI-RGB-V1/ (AVI), CCGR-MINI_64_64/ (official silhouettes)
MEVID_RAW = f'{DATASETS}/MEVID'  # bbox_train/, bbox_test/, annotation-data/mevid-v1-annotation-data/
CASIAB_RAW = f'{DATASETS}/casiab-128-end2end'  # CASIA-B* (OpenGait end2end pickles)
SUSTECH_RAW = f'{DATASETS}/SUSTech1K-Released-pkl'
CCVID_RAW = f'{DATASETS}/CCVID'  # ccvid.h5, query.txt, gallery.txt (the public h5 release of CCVID)
PARTITIONS = f'{OPENGAIT}/datasets'  # OpenGait's official partitions (CCPG/CCPG.json, CCGR-MINI/CCGR-MINI.json, ...)

# outputs of the steps
CACHE = f'{WORK}/cache'  # step 1: frame caches (ccpg_train/, ccpg_test/, ccgr_train/)
ITEMS = f'{WORK}/items'  # step 1: generator inputs (<name>_items.pkl)
RENDERS = f'{WORK}/renders'  # step 1: generator records (ccpg/, ccgrtrain/, mevidtrain/)
DATA = f'{WORK}/data'  # step 1: training sets (<ds>/<channel>/<key>/00-data.npy)
RUNS = f'{WORK}/opengait'  # steps 2-3: OpenGait runs (cwd of OpenGait; checkpoints in output/)
TEACHER_RUNS = f'{RUNS}/output'
IMAGINERS = f'{WORK}/imaginer'  # step 4: <ds>/<it>.pt
FEATS = f'{WORK}/feats'  # extract.py: embeddings
STORES = f'{WORK}/stores'  # idworld/stores.py: evaluation stores (built by evaluate.py and by step 5, fit.py)
OUT = WORK  # step 5 and evaluate.py: cond_feats.pt, condition_heads_<ds>.pt, condition_tables.json, results.json


def expand(text):
    """${IDWORLD_*} in config files"""
    return os.path.expandvars(text)
