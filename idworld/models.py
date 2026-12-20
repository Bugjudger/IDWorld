"""Frozen recognisers used by IDWorld, loaded from OpenGait configs + checkpoints (weights only).

  Student  : BiggerGait (DINOv2-S) trained on RGB. student_front() = ONE backbone pass -> DINOv2 tokens, human mask, human-space latent.
  Teachers : read their own input (silhouette, head crop or a render) during training only; at test time only their deep layers run, on the
             IMAGINED latent.
    FoundationGait  latent = layer-2 map of the 64 x 64 silhouette (128 x 32 x 22); read out by layers 3-4 + temporal max + head
    BiggerGait      latent = its human-space map (C x 64 x 32 body, 192 x 32 x 32 head); read out by its Gait_Net
OpenGait (with the IDWorld patch, third_party/opengait_idworld.patch) must be importable: set IDWORLD_OPENGAIT."""

import hashlib
import os
import shutil
import socket
import sys

import torch
import torch.nn.functional as F
from einops import rearrange

from .paths import OPENGAIT, WORK, expand

RGB_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
RGB_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def _opengait():
    """Import OpenGait (models, config loader, logger)."""
    if not torch.distributed.is_initialized():  # OpenGait models expect a process group; a single local one is enough
        s = socket.socket()
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
        s.close()
        for k, v in (('MASTER_ADDR', '127.0.0.1'), ('MASTER_PORT', str(port)), ('RANK', '0'), ('WORLD_SIZE', '1')):
            os.environ.setdefault(k, v)
        torch.distributed.init_process_group('nccl', init_method='env://')
    if f'{OPENGAIT}/opengait' not in sys.path:
        sys.path.insert(0, f'{OPENGAIT}/opengait')
    from modeling import models, base_model
    from utils import config_loader, get_msg_mgr

    base_model.BaseModel.get_loader = lambda self, *a, **k: None  # only the weights are needed (no dataset walk)
    return models, config_loader, get_msg_mgr


def local_copy(path):
    """Optional: with IDWORLD_CKPT_CACHE=<local dir>, each checkpoint is copied there once (network file systems can be slow)."""
    d = os.environ.get('IDWORLD_CKPT_CACHE')
    if not d or not os.path.isfile(path):
        return path
    os.makedirs(d, exist_ok=True)
    st = os.stat(path)  # key: path + size + mtime (a relinked file must not hit an old copy)
    key = hashlib.md5(f'{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}'.encode()).hexdigest()[:8]
    dst = f'{d}/{key}_{os.path.basename(path)}'
    if not os.path.exists(dst):
        tmp = f'{dst}.{os.getpid()}.tmp'
        shutil.copyfile(path, tmp)
        os.replace(tmp, dst)
    return dst


def expanded(cfg_file):
    """The config with ${IDWORLD_*} expanded (OpenGait reads plain paths) -> <WORK>/configs/<hash>_<name>."""
    p = os.path.abspath(cfg_file)
    txt = open(p).read()
    if '${' not in txt:
        return p
    d = f'{WORK}/configs'
    os.makedirs(d, exist_ok=True)
    q = f'{d}/{hashlib.md5(p.encode()).hexdigest()[:6]}_{os.path.basename(p)}'
    tmp = f'{q}.{os.getpid()}.tmp'
    open(tmp, 'w').write(expand(txt))
    os.replace(tmp, q)
    return q


def load_opengait(cfg_file, ckpt, tag='idworld'):
    """OpenGait model (eval mode, frozen, on the GPU) from a config file and a checkpoint path."""
    models, config_loader, get_msg_mgr = _opengait()
    cfg_file = expanded(cfg_file)
    cwd = os.getcwd()
    os.chdir(OPENGAIT)
    ckpt = local_copy(os.path.realpath(ckpt))
    try:
        cfg = config_loader(cfg_file)
        cfg['evaluator_cfg']['restore_hint'] = os.path.abspath(ckpt)
        get_msg_mgr().init_logger(f'{WORK}/logs/opengait/{tag}', False)
        m = getattr(models, cfg['model_cfg']['model'])(cfg, False)
    finally:
        os.chdir(cwd)
    m.eval()
    m.requires_grad_(False)
    m.no_mask = cfg['model_cfg'].get('aspect', 2) == 1  # head teachers: square input, no mask gating
    return m.cuda()


@torch.no_grad()
def student_front(BG, img, cond=False):
    """BiggerGait front end. img (n, s, 3, H, W) uint8 -> tokens (ns, 4608, h, w), human mask (ns, 1, h, w), human-space latent (ns, C, 2h, 2w)
    (exactly the input of BiggerGait's Gait_Net). h, w = 32, 16 for bodies (448 x 224), 16, 16 for head crops (224 x 224).
    cond=True also returns the condition feature of every frame: [CLS ; mean patch token] of the last (frozen) DINOv2 layer (ns, 768).
    """
    n, s = img.shape[:2]
    grid_h, grid_w = BG.image_size * BG.aspect // 14, BG.image_size // 14  # DINOv2 patch grid (patch size 14)
    x = (img.reshape(n * s, *img.shape[2:]).float() - RGB_MEAN.to(img.device)) / RGB_STD.to(img.device)
    layers = BG.Backbone(BG.preprocess(x, BG.image_size), output_hidden_states=True).hidden_states[1:]
    # tokens: every DINOv2 layer, concatenated and layer-normed, CLS dropped -> a feature map
    tokens = F.layer_norm(torch.cat(layers, -1), (BG.f4_dim * len(layers),), eps=1e-6)[:, 1:]
    tokens = rearrange(tokens, 'b (h w) c -> b c h w', h=grid_h)
    # human mask: BigGait's mask branch on the last layer
    mask = F.layer_norm(layers[-1], (BG.f4_dim,), eps=1e-6)[:, 1:].contiguous()
    mask, _ = BG.Mask_Branch(mask.view(-1, BG.f4_dim), mse=False)
    mask = (mask[:, 1] > 0.5).float().view(n * s, 1, grid_h, grid_w)
    mask_sils = BG.preprocess(mask, BG.sils_size)
    # human-space latent: one conv per group of layers, concatenated (the input of Gait_Net)
    layer_chunks = list(torch.chunk(tokens, BG.total_layer_num, dim=1))
    per_group = BG.group_layer_num
    groups = [torch.cat(layer_chunks[i * per_group : (i + 1) * per_group], 1) for i in range(BG.num_FPN)]
    human_space = torch.cat([BG.HumanSpace_Conv[i](group) for i, group in enumerate(groups)], 1)
    if not BG.no_mask:
        human_space = human_space * (mask_sils > 0.5).to(tokens.dtype)
    if cond:
        last = F.layer_norm(layers[-1], (BG.f4_dim,), eps=1e-6)
        return tokens, mask, human_space, torch.cat([last[:, 0], last[:, 1:].mean(1)], -1)
    return tokens, mask, human_space


def gaitnet_readout(BG, hs, n):
    """BiggerGait Gait_Net on a human-space latent (ns, C, H, W) -> embedding (n, 256, parts), logits list (gradients flow into hs)."""
    feats = BG.Gait_Net.test_1(rearrange(hs, '(n s) c h w -> n c s h w', n=n))
    embeddings, logits = BG.Gait_Net.test_2(feats, None)
    return torch.cat(embeddings, -1), logits


class BiggerGaitTeacher:
    """A BiggerGait expert (head crops or a render). target: its own front end on its input."""

    kind = 'biggergait'

    def __init__(self, cfg, ckpt, tag):
        self.net = load_opengait(cfg, ckpt, tag)

    @torch.no_grad()
    def target(self, x):
        return student_front(self.net, x)[2]  # x (n, s, 3, H, W) uint8 -> (ns, C, H', W')

    def readout(self, z, n):
        return gaitnet_readout(self.net, z, n)


class FoundationGaitTeacher:
    """FoundationGait 0.03B on the dataset's 64 x 64 silhouettes (CCPG, CCGR-MINI: the official checkpoint; MEVID: finetuned in step 3,
    stages/3_teachers/train.sh). target: the layer-2 map (128 x 32 x 22)."""

    kind = 'foundationgait'

    def __init__(self, cfg, ckpt, tag):
        self.net = load_opengait(cfg, ckpt, tag)

    @torch.no_grad()
    def target(self, sil):
        """sil (n, s, 64, 64) uint8 -> (ns, 128, 32, 22). OpenGait's silhouette transform: /255, cut 10 px on each side."""
        tb = self.net.teacher_backbone
        x = (sil.float() / 255.0)[..., 10:-10].unsqueeze(1)
        return rearrange(tb.layer2(tb.layer1(tb.layer0(x))), 'n c s h w -> (n s) c h w')

    def readout(self, z, n):
        """(ns, 128, 32, 22) -> embedding (n, 256, 31), [logits]: layers 3-4, temporal max, part pooling, projector, head."""
        tb = self.net.teacher_backbone
        f = tb.layer4(tb.layer3(rearrange(z, '(n s) c h w -> n c s h w', n=n)))
        f = tb.TP(f, None, options={"dim": 2})[0]
        f = F.normalize(tb.projector(tb.HPP(f)), dim=1)
        embedding = self.net.FCs(f)
        return embedding, [self.net.BNNecks(embedding)[1]]


def load_teacher(kind, cfg, ckpt, tag):
    """kind 'foundationgait' (silhouette) or 'biggergait' (head crop, renders)."""
    return (FoundationGaitTeacher if kind == 'foundationgait' else BiggerGaitTeacher)(cfg, ckpt, tag)
