"""Step 1: data, the renders: imagine every rendered training frame under canonical conditions with a frozen image editor (training data only).
Qwen-Image-2.1 + the Viggle v0.3 turbo LoRA (fused, scale 1), 4 Euler steps (sigmas 1, .75, .5, .25 + the resolution shift), no CFG.
Condition = the RGB frame (256 x 128); every target is a 256 x 128 image generated in ONE joint sequence with a block attention mask:
each target sees the prompt prefix, the condition image, its own prompt and its own tokens only (targets do not see each other).
Targets (prompts verbatim from configs/imagine_prompts.json): sil, view_side, view_back, cloth_grey (cloth_grey is masked by the generated
silhouette, black outside). Seed of a frame = crc32('<key>/<index>').
Output: <RENDERS>/<name>/<key>.pkl = {'jpg': {target: JPEG q95}, 'sil': 1-bit PNG of the generated silhouette (mean over RGB > 0)}.
Input: <ITEMS>/<name>_items.pkl, a list of {'key', 'cond' (JPEG of the condition frame)} made by ccpg_items.py / ccgr_items.py /
mevid_items.py. Weights: $IDWORLD_MODELS/Qwen-Image-2.1 and $IDWORLD_MODELS/Viggle-Qwen-Image-2.1-turbo.
Usage (one >= 80 GB GPU; --lowmem for 24 GB; requirements-render.txt):
  python stages/1_data/render.py --name ccpg|ccgrtrain|mevidtrain [--rank r --nworkers n] [--bs 16]
"""

import os, sys, io, json, time, pickle, zlib, argparse, numpy as np
from PIL import Image

from idworld.paths import MODELS, ITEMS as ITEMS_DIR, RENDERS

ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True)
ap.add_argument('--items', default=None, help='default <ITEMS>/<name>_items.pkl')
ap.add_argument('--rank', type=int, default=0)
ap.add_argument('--nworkers', type=int, default=1)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--targets', default='sil,view_side,view_back,cloth_grey')
ap.add_argument('--model', default=f'{MODELS}/Qwen-Image-2.1')
ap.add_argument('--lora_dir', default=f'{MODELS}/Viggle-Qwen-Image-2.1-turbo')
ap.add_argument('--lowmem', action='store_true', help='decode the VAE in chunks of 8 (24 GB GPUs)')
ap.add_argument(
    '--prompts', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../configs/imagine_prompts.json')
)
args = ap.parse_args()
import torch, torch.nn.functional as F
from diffusers import QwenImage21Pipeline, FlowMatchEulerDiscreteScheduler
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21AttnProcessor, _qwenimage21_prepare_qkv
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift

BF16 = torch.bfloat16
DEVICE = torch.device('cuda:0')
TARGETS = args.targets.split(',')
SIGMAS = [1.0, 0.75, 0.5, 0.25]
STEPS = 4


def log(*s):
    print(time.strftime('%m-%d %H:%M:%S'), f'[gen{args.rank}]', *s, flush=True)


def jpg(im, q=95):
    b = io.BytesIO()
    im.save(b, 'JPEG', quality=q)
    return b.getvalue()


def png_1bit(mask):
    b = io.BytesIO()
    Image.fromarray((mask * 255).astype(np.uint8)).convert('1').save(b, 'PNG')
    return b.getvalue()


PROMPTS = json.load(open(args.prompts))['prompts']
TARGET_PROMPTS = {k: PROMPTS[k] for k in TARGETS}
ITEMS = pickle.load(open(args.items or f'{ITEMS_DIR}/{args.name}_items.pkl', 'rb'))
mine = [(i, it['key']) for i, it in enumerate(ITEMS)][args.rank :: args.nworkers]
cache_path = lambda key: f'{RENDERS}/{args.name}/{key}.pkl'
log(f'{len(ITEMS)} items, mine {len(mine)}; targets {TARGETS}')
pipe = QwenImage21Pipeline.from_pretrained(args.model, torch_dtype=BF16).to(DEVICE)
transformer, vae = pipe.transformer, pipe.vae
image_processor = pipe.processor.image_processor
image_processor.size = {'shortest_edge': 1024, 'longest_edge': image_processor.size['longest_edge']}
image_processor.min_pixels = 1024
scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.lora_dir, subfolder='scheduler')
pipe.load_lora_weights(f'{args.lora_dir}/Qwen-Image-2.1-viggle-turbo-v0.3-6step-lora-r256.safetensors', adapter_name='v03')
pipe.set_adapters(['v03'], [1.0])
pipe.fuse_lora(components=['transformer'], lora_scale=1.0, adapter_names=['v03'])
LATENT_MEAN = torch.tensor(vae.config.latents_mean, device=DEVICE).view(1, -1, 1, 1, 1)
LATENT_STD = torch.tensor(vae.config.latents_std, device=DEVICE).view(1, -1, 1, 1, 1)


@torch.no_grad()
def grey_tail(prompt, W, H):
    """Prompt hidden states with a grey placeholder image (the LM never sees the real frame): (prefix, tail)"""
    pe, pm, ipm = pipe._get_qwen_prompt_embeds([prompt], [Image.new('RGB', (W, H), (128, 128, 128))], DEVICE)
    h, im_ = pe[0][pm[0].bool()], ipm[0][pm[0].bool()]
    pads = im_.nonzero()[:, 0]
    return h[: int(pads[0])], h[int(pads[-1]) + 1 :]


ATTN_STATE = {}  # shared by the attention processors of every block (set by dit_forward / JointGenerator)


class JointAttnProcessor(QwenImage21AttnProcessor):
    """Attention of one transformer block with the joint mask; captures (step 1) or reuses (steps 2-4) the keys / values of the
    non-target tokens. ATTN_STATE: 'mask' the attention mask, 'cap' a list to capture into, 'kvc' the cache, 'context_tokens' indices.
    """

    def __init__(self, l):
        super().__init__()
        self.l = l

    def __call__(self, attn, hidden_states, rotary_emb=None, **kw):
        q, k, v, _ = _qwenimage21_prepare_qkv(attn, hidden_states, rotary_emb, None, None, None)
        if ATTN_STATE.get('cap') is not None:
            ATTN_STATE['cap'].append((k[:, ATTN_STATE['NTI']].contiguous(), v[:, ATTN_STATE['NTI']].contiguous()))
        if ATTN_STATE.get('kvc') is not None:
            k, v = torch.cat([ATTN_STATE['kvc'][self.l][0], k], 1), torch.cat([ATTN_STATE['kvc'][self.l][1], v], 1)
        o = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=ATTN_STATE['mask'][None, None]
        ).transpose(1, 2)
        return attn.to_out[1](attn.to_out[0](o.flatten(2, 3).type_as(q)))


for l_, b in enumerate(transformer.transformer_blocks):
    b.attn.set_processor(JointAttnProcessor(l_))


@torch.no_grad()
def dit_forward(x, sig, rows, rot, tm, mask):
    """One transformer pass at noise level sig; returns the velocity of the tokens `rows`."""
    ts = torch.cat([sig.expand(x.shape[0]), sig.new_zeros(1)]).to(BF16)
    temb = transformer.time_text_embed(ts, x)
    mod = transformer.modulation(temb)
    ATTN_STATE['mask'] = mask
    for b in transformer.transformer_blocks:
        x = b(hidden_states=x, modulation=mod, rotary_emb=rot, target_token_mask=tm)
    return transformer.proj_out(transformer.norm_out(x, temb, tm))[:, rows]


class JointGenerator:
    """All targets of a frame in ONE transformer sequence.
    Token layout: [prompt prefix | condition image | tail_0 | target_0 | tail_1 | target_1 | ...]; tail_k = the rest of target k's
    prompt. Attention mask (attn_mask[query, key]): the prefix is causal; the condition sees prefix + condition; tail_k sees prefix +
    condition + itself (causal); target_k sees prefix + condition + tail_k + target_k. Targets never see each other.
    Speed: step 1 runs the full sequence and caches the keys / values of every non-target token (they do not change over the steps);
    steps 2-4 run the target tokens only against that cache (target_attn_mask). Both are captured as CUDA graphs per batch size.
    """

    @torch.no_grad()
    def __init__(self, prompts, Hc, Wc, Ht, Wt):
        self.keys = list(prompts)
        self.n_targets = len(self.keys)
        self.Hc, self.Wc, self.Ht, self.Wt = Hc, Wc, Ht, Wt
        prompt_parts = [grey_tail(prompts[k], Wc, Hc) for k in self.keys]
        self.prefix_h = transformer.txt_in(prompt_parts[0][0][None].to(BF16))
        self.tail_h = [transformer.txt_in(t[None].to(BF16)) for _, t in prompt_parts]
        n_prefix = self.prefix_h.shape[1]
        n_tail = [t.shape[1] for t in self.tail_h]
        lat_hc, lat_wc, self.lat_ht, self.lat_wt = Hc // 16, Wc // 16, Ht // 16, Wt // 16
        n_cond = lat_hc * lat_wc
        self.n_target = n_target = self.lat_ht * self.lat_wt
        token_kinds, ropes = [], []
        for k in range(self.n_targets):
            seq_mask = torch.tensor(
                [False] * n_prefix + [True] * n_cond + [False] * n_tail[k] + [True] * n_target, device=DEVICE
            )
            r = transformer.pos_embed([(1, lat_hc, lat_wc), (1, self.lat_ht, self.lat_wt)], seq_mask, device=DEVICE)
            if k == 0:
                ropes.append(r[: n_prefix + n_cond])
                token_kinds += ['pre'] * n_prefix + ['obs'] * n_cond
            ropes.append(r[n_prefix + n_cond :])
            token_kinds += [f'tail{k}'] * n_tail[k] + [f'tgt{k}'] * n_target
        self.rope = torch.cat(ropes)
        token_kinds = np.array(token_kinds)
        self.n_tokens = n_tokens = len(token_kinds)
        self.token_index = token_index = {
            k_: torch.tensor(np.where(token_kinds == k_)[0], device=DEVICE) for k_ in set(token_kinds.tolist())
        }
        attn_mask = torch.zeros(n_tokens, n_tokens, dtype=torch.bool, device=DEVICE)
        pre, obs = token_index['pre'], token_index['obs']
        prefix_and_cond = torch.cat([pre, obs])
        attn_mask[pre[:, None], pre[None]] = torch.tril(torch.ones(n_prefix, n_prefix, dtype=torch.bool, device=DEVICE))
        attn_mask[obs[:, None], prefix_and_cond[None]] = True
        for k in range(self.n_targets):
            tail, tgt = token_index[f'tail{k}'], token_index[f'tgt{k}']
            attn_mask[tail[:, None], prefix_and_cond[None]] = True
            attn_mask[tail[:, None], tail[None]] = torch.tril(
                torch.ones(len(tail), len(tail), dtype=torch.bool, device=DEVICE)
            )
            attn_mask[tgt[:, None], torch.cat([prefix_and_cond, tail, tgt])[None]] = True
        self.is_target = torch.tensor(np.char.startswith(token_kinds.astype(str), 'tgt'), device=DEVICE)
        self.target_tokens = self.is_target.nonzero(as_tuple=True)[0]
        self.context_tokens = (~self.is_target).nonzero(as_tuple=True)[0]
        self.attn_mask = attn_mask
        self.target_attn_mask = attn_mask[self.target_tokens][:, torch.cat([self.context_tokens, self.target_tokens])]
        self.all_target = torch.ones(len(self.target_tokens), dtype=torch.bool, device=DEVICE)
        scheduler.set_timesteps(
            sigmas=SIGMAS,
            device=DEVICE,
            mu=calculate_shift(
                n_target,
                scheduler.config.get('base_image_seq_len', 256),
                scheduler.config.get('max_image_seq_len', 4096),
                scheduler.config.get('base_shift', 0.5),
                scheduler.config.get('max_shift', 1.15),
            ),
        )
        self.sigmas = scheduler.sigmas.float().to(DEVICE)
        self.graphs = {}

    @torch.no_grad()
    def prep(self, imgs):
        x = (
            torch.stack([torch.from_numpy(np.asarray(im.resize((self.Wc, self.Hc), Image.BICUBIC))) for im in imgs])
            .to(DEVICE)
            .permute(0, 3, 1, 2)
            .float()
            / 255.0
        )
        z = torch.cat([x * 2 - 1, torch.ones_like(x[:, :1])], 1)[:, :, None].to(BF16)
        cond_latent = (
            ((vae.encode(z).latent_dist.mode() - LATENT_MEAN) / LATENT_STD).flatten(2).transpose(1, 2).to(BF16)
        )
        hidden = torch.zeros(len(imgs), self.n_tokens, 4096, device=DEVICE, dtype=BF16)
        hidden[:, self.token_index['pre']] = self.prefix_h
        hidden[:, self.token_index['obs']] = transformer.img_in(cond_latent)
        for k in range(self.n_targets):
            hidden[:, self.token_index[f'tail{k}']] = self.tail_h[k]
        return hidden

    @torch.no_grad()
    def graph(self, B):
        if B in self.graphs:
            return self.graphs[B]
        S = self
        hidden = torch.zeros(B, S.n_tokens, 4096, device=DEVICE, dtype=BF16)
        latents = torch.zeros(B, S.n_targets * S.n_target, 64, device=DEVICE, dtype=BF16)
        sigma_full, sigma_target = torch.zeros((), device=DEVICE), torch.zeros((), device=DEVICE)
        kv_box = {}

        def full_step():
            ATTN_STATE['NTI'] = S.context_tokens
            x = hidden.clone()
            x[:, S.target_tokens] = transformer.img_in(latents)
            ATTN_STATE['cap'] = []
            v = dit_forward(x, sigma_full, S.target_tokens, S.rope, S.is_target, S.attn_mask)
            kv = ATTN_STATE['cap']
            ATTN_STATE['cap'] = None
            return v, kv

        def target_step():
            ATTN_STATE['kvc'] = kv_box['kv']
            v = dit_forward(
                transformer.img_in(latents),
                sigma_target,
                slice(None),
                S.rope[S.target_tokens],
                S.all_target,
                S.target_attn_mask,
            )
            ATTN_STATE['kvc'] = None
            return v

        def capture(fn):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    o = fn()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                o = fn()
            return g, o

        kv_box['kv'] = full_step()[1]
        graph_full, (vel_full, kv) = capture(full_step)
        kv_box['kv'] = kv
        graph_target, vel_target = capture(target_step)
        self.graphs[B] = (hidden, latents, sigma_full, sigma_target, graph_full, vel_full, graph_target, vel_target)
        return self.graphs[B]

    @torch.no_grad()
    def run(self, imgs, seeds):
        B = len(imgs)
        hidden_buf, latents_buf, sigma_full, sigma_target, graph_full, vel_full, graph_target, vel_target = self.graph(
            B
        )
        sigmas = self.sigmas
        latents = torch.stack(
            [torch.randn(self.n_targets * self.n_target, 64, generator=torch.Generator().manual_seed(s)) for s in seeds]
        ).to(DEVICE, BF16)
        hidden_buf.copy_(self.prep(imgs))
        latents_buf.copy_(latents)
        sigma_full.copy_(sigmas[0])
        graph_full.replay()
        latents = (latents.float() + (sigmas[1] - sigmas[0]) * vel_full.float()).to(BF16)
        for j in range(1, STEPS):
            latents_buf.copy_(latents)
            sigma_target.copy_(sigmas[j])
            graph_target.replay()
            latents = (latents.float() + (sigmas[j + 1] - sigmas[j]) * vel_target.float()).to(BF16)
        z_dec = (
            latents.view(B * self.n_targets, self.n_target, 64)
            .float()
            .transpose(1, 2)
            .reshape(B * self.n_targets, 64, 1, self.lat_ht, self.lat_wt)
            * LATENT_STD
            + LATENT_MEAN
        ).to(BF16)
        dec_chunk = 8 if args.lowmem else len(z_dec)  # 24 GB GPUs: decode in chunks
        decoded = torch.cat(
            [
                vae.decode(z_dec[i : i + dec_chunk], return_dict=False)[0][:, :3, 0]
                for i in range(0, len(z_dec), dec_chunk)
            ]
        )
        return decoded.float().clamp(-1, 1).view(B, self.n_targets, 3, self.Ht, self.Wt)


generator = JointGenerator(TARGET_PROMPTS, 256, 128, 256, 128)
if pipe.text_encoder is not None:
    pipe.text_encoder.to('cpu')
torch.cuda.empty_cache()
to_pil = lambda t: Image.fromarray(
    ((t.permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
)


@torch.no_grad()
def process(batch):
    frames = [Image.open(io.BytesIO(ITEMS[i]['cond'])).convert('RGB') for i, _ in batch]
    seeds = [zlib.crc32(f'{k}/{i}'.encode()) for i, k in batch]
    renders = generator.run(frames, seeds)
    target_index = {k: j for j, k in enumerate(TARGETS)}
    m = (renders[:, target_index['sil']].mean(1, keepdim=True) > 0).float()
    sil = m[:, 0].bool().cpu().numpy()  # generated silhouette
    out = []
    for b, (i, key) in enumerate(batch):
        g = {
            k: (
                to_pil(renders[b, target_index[k]] * m[b] - (1 - m[b]))
                if k == 'cloth_grey'
                else to_pil(renders[b, target_index[k]])
            )
            for k in TARGETS
        }  # grey outfit x silhouette
        out.append((cache_path(key), {'jpg': {k: jpg(v) for k, v in g.items()}, 'sil': png_1bit(sil[b])}))
    return out


t0 = time.time()
ndone = nskip = 0
batch = []


def flush():
    global batch, ndone
    for path, rec in process(batch):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + '.tmp'
        pickle.dump(rec, open(tmp, 'wb'))
        os.replace(tmp, path)
    ndone += len(batch)
    batch = []


for it in mine:
    if os.path.exists(cache_path(it[1])):
        nskip += 1
        continue
    batch.append(it)
    if len(batch) == args.bs:
        flush()
        if ndone % (args.bs * 25) == 0:
            log(f'generated {ndone} (+{nskip} cached), {ndone / (time.time() - t0):.2f} frames/s')
if batch:
    flush()
log(f'done: generated {ndone}, skipped {nskip}')
