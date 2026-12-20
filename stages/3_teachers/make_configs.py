"""Step 3: the condition experts (teachers). OpenGait configs of every teacher, from TWO recipes shared by all datasets.

  render teacher (view_side, view_back, cloth_grey_bg): the dataset's RGB student
      (BiggerGait, DINOv2-S) finetuned on the renders of the training set: 8 frames per sequence, P x K = 8 x 4, SGD lr 0.01 (x 0.1 at 6k),
      8k iterations, triplet + cross-entropy, optimiser reset.
  head teacher: BiggerGait (DINOv2-S) trained from the DINOv2 weights on the 64 x 64 head-neck crops of F8 (stages/1_data/head_crops.py; 224 x 224
      square input, HPP 4 parts, ResNet9 strides 1-2-2-1, no mask gating): 8 frames, P x K = 8 x 4, SGD lr 0.1 (x 0.1 at 15k), 20k iterations.
  silhouette teacher: FoundationGait 0.03B for every dataset. CCPG and CCGR-MINI: the official finetuned checkpoints (not trained here;
      $IDWORLD_MODELS/OpenGait/FoundationGait/{CCPG,CCGR-MINI}/0.03B/). MEVID (no official checkpoint): the official 0.03B pretraining
      checkpoint ($IDWORLD_MODELS/OpenGait/FoundationGait/pretraining/0.03B/) finetuned on MEVID's silhouettes
      (stages/1_data/silhouettes.py) with the official recipe of the 100-identity CCPG (OpenGait's
      configs/foundationgait/finetune_ccpg_0.03B.yaml): 16 x 32 sequences x 30 frames, SGD lr 0.1 (x 0.1 at 2k; first three stages
      frozen), 3k iterations.

-> configs/teachers/<ds>_<channel>.yaml (paths as ${IDWORLD_*} placeholders, expanded when loaded). Training: train.sh.
Usage: python stages/3_teachers/make_configs.py
"""

import os, json, copy, yaml

from idworld.paths import DATA, REPO as REL

STUDENT = {'ccpg': 'ccpg.yaml', 'ccgr': 'ccgr.yaml', 'mevid': 'mevid.yaml'}
RENDER = {
    'ccpg': ['view_side', 'view_back', 'cloth_grey_bg'],
    'ccgr': ['view_side', 'view_back', 'cloth_grey_bg'],
    'mevid': ['view_side', 'view_back', 'cloth_grey_bg'],
}
FG_PRETRAINED = '${IDWORLD_MODELS}/OpenGait/FoundationGait/pretraining/0.03B/FoundationGait_Scaling_L1484_C8421.pt'  # the official 0.03B pretraining
load = lambda f: yaml.safe_load(open(f))


def data_cfg(ds, ch, n_ids):
    return {
        'dataset_name': f'IDWorld_{ds}_{ch}',
        'dataset_root': f'${{IDWORLD_WORK}}/data/{ds}/{ch}',
        'dataset_partition': f'${{IDWORLD_WORK}}/data/{ds}/train.json',
        'data_in_use': [True],
        'num_workers': 8,
        'remove_no_gallery': False,
        'test_dataset_name': f'IDWorld_{ds}_{ch}',
        'cache': False,
    }


def render_teacher(ds, ch, n_ids):
    s = load(f'{REL}/configs/students/{STUDENT[ds]}')
    c = copy.deepcopy(s)
    ck = s['evaluator_cfg']['restore_hint']
    c['data_cfg'] = data_cfg(ds, ch, n_ids)
    c['model_cfg']['SeparateBNNecks']['class_num'] = n_ids
    c['evaluator_cfg'].update({'restore_hint': 8000, 'save_name': f'{ds}_{ch}'})
    c['optimizer_cfg'] = {'lr': 0.01, 'momentum': 0.9, 'solver': 'SGD', 'weight_decay': 0.0005}
    c['scheduler_cfg'] = {'gamma': 0.1, 'milestones': [6000], 'scheduler': 'MultiStepLR'}
    c['trainer_cfg'].update(
        {
            'restore_hint': ck,
            'restore_ckpt_strict': False,
            'optimizer_reset': True,
            'scheduler_reset': True,
            'total_iter': 8000,
            'save_iter': 4000,
            'save_name': f'{ds}_{ch}',
            'sync_BN': False,
            'with_test': False,
            'enable_float16': True,
            'find_unused_parameters': True,
        }
    )
    c['trainer_cfg']['sampler'] = {
        'batch_shuffle': True,
        'batch_size': [8, 4],
        'frames_num_fixed': 8,
        'frames_skip_num': 0,
        'sample_type': 'fixed_unordered',
        'type': 'TripletSampler',
    }
    return c


def head_teacher(ds, n_ids):
    c = load(f'{REL}/configs/teachers/_head_template.yaml')
    c['data_cfg'] = data_cfg(ds, 'head', n_ids)
    c['model_cfg']['SeparateBNNecks']['class_num'] = n_ids
    c['evaluator_cfg'].update({'restore_hint': 20000, 'save_name': f'{ds}_head'})
    c['trainer_cfg'].update({'save_name': f'{ds}_head', 'save_iter': 10000})
    return c


def silhouette_teacher(ds, n_ids):
    """FoundationGait 0.03B finetuned with the official recipe (datasets without an official checkpoint)"""
    c = load(f'{REL}/configs/teachers/_fg_template.yaml')
    c['data_cfg'] = data_cfg(ds, 'sil30', n_ids)
    c['model_cfg']['SeparateBNNecks']['class_num'] = n_ids
    c['evaluator_cfg'].update({'restore_hint': 3000, 'save_name': f'{ds}_sil'})
    c['trainer_cfg'].update(
        {'restore_hint': FG_PRETRAINED, 'save_name': f'{ds}_sil', 'with_test': False, 'find_unused_parameters': False}
    )  # the IDWorld patch freezes the unused / lr-0 parts: no graph walk per step
    return c


os.makedirs(f'{REL}/configs/teachers', exist_ok=True)
for ds in ('ccpg', 'ccgr', 'mevid'):
    f = f'{DATA}/{ds}/train.json'
    if not os.path.exists(f):
        print('skip', ds, '(no training set yet)')
        continue
    n = len(json.load(open(f))['TRAIN_SET'])
    extra = [('sil', silhouette_teacher(ds, n))] if ds == 'mevid' else []
    for ch, c in [(ch, render_teacher(ds, ch, n)) for ch in RENDER[ds]] + [('head', head_teacher(ds, n))] + extra:
        out = f'{REL}/configs/teachers/{ds}_{ch}.yaml'
        yaml.safe_dump(c, open(out, 'w'), sort_keys=False)
        print(out, n, 'ids')
