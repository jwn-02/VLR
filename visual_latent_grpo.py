"""Experimental Qwen3-VL latent policy / OCRBench pilot.
Install dependencies with: python -m pip install -r requirements.txt
Frozen VLM; clipped group-relative policy gradient on Gaussian latent actions.
Not a reproduction of an existing trained model. CUDA integration untested.
"""
import argparse, json, math, random, unicodedata
import torch
from torch import nn
from torch.distributions import Normal
from datasets import load_dataset
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

MODEL = 'Qwen/Qwen3-VL-2B-Instruct'

class LatentPolicy(nn.Module):
    def __init__(self, d, rank=16, sigma=.5):
        super().__init__()
        self.head = nn.Linear(d, rank)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer('basis', torch.randn(rank, d) / math.sqrt(rank))
        self.sigma = sigma

    def distribution(self, h):
        h = torch.nn.functional.layer_norm(h.float(), (h.shape[-1],))
        return Normal(self.head(h), self.sigma)

    def inject(self, h, z, scale=.15):
        rms = h.float().square().mean(dim=-1, keepdim=True).sqrt()
        return (h.float() + scale * rms * (z @ self.basis)).to(h.dtype)

class Pilot:
    def __init__(self, args):
        self.args = args
        self.device = 'cuda'
        self.processor = AutoProcessor.from_pretrained(MODEL, max_pixels=args.max_pixels)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16, attn_implementation='eager',
            device_map={'': 0}).eval().requires_grad_(False)
        self.policy = LatentPolicy(self.model.config.text_config.hidden_size).to(self.device)
        self.collect = False
        self.visual_idx = None
        self.masses = []
        self.hooks = [layer.self_attn.register_forward_hook(self.attn_hook)
                      for layer in self.model.model.language_model.layers[-4:]]
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])

    def attn_hook(self, module, inputs, output):
        if self.collect:
            weights = output[1]
            if weights is None:
                raise RuntimeError('Attention weights unavailable; use eager attention.')
            # [batch, heads, query, key] -> sum over original image keys.
            self.masses.append(weights[0, :, -1, :].float()
                               .index_select(-1, self.visual_idx).sum(-1).mean().item())

    def prepare(self, sample):
        messages = [{'role':'user', 'content':[
            {'type':'image', 'image':sample['image'].convert('RGB')},
            {'type':'text', 'text':sample['question'].strip() + '\nAnswer briefly and directly.'}]}]
        x = self.processor.apply_chat_template(messages, tokenize=True,
                    add_generation_prompt=True, return_dict=True, return_tensors='pt')
        return {k:v.to(self.device) for k,v in x.items()
                if k in ('input_ids','attention_mask','pixel_values','image_grid_thw')}

    @torch.no_grad()
    def rollout(self, x, mode, sample_action=False):
        self.visual_idx = (x['input_ids'][0] == self.model.config.image_token_id).nonzero().flatten()
        if not self.visual_idx.numel():
            raise RuntimeError('No visual tokens found.')
        # Prefill through full multimodal backbone: image features, DeepStack and M-RoPE.
        out = self.model.model(**x, use_cache=True)
        h = out.last_hidden_state[:, -1:, :]
        cache = out.past_key_values
        states, actions, old_lp, scores = [], [], [], []
        n = 0 if mode == 'direct' else self.args.latents

        def step(**kwargs):
            pos = torch.tensor([cache.get_seq_length()], device=self.device)
            return self.model.model(**kwargs, past_key_values=cache,
                                    cache_position=pos, use_cache=True)

        for _ in range(n):
            latent = h
            if mode == 'policy':
                dist = self.policy.distribution(h)
                z = dist.sample() if sample_action else dist.mean
                latent = self.policy.inject(h, z)
                states.append(h[0,0].float().cpu())
                actions.append(z[0,0].cpu())
                old_lp.append(dist.log_prob(z).sum(-1).item())
            self.masses = []
            self.collect = True
            try:
                out = step(inputs_embeds=latent)
            finally:
                self.collect = False
            h, cache = out.last_hidden_state[:, -1:, :], out.past_key_values
            scores.append(sum(self.masses) / len(self.masses))
        # Greedy answer decoding; only latent actions are stochastic during training.
        ids = []
        for _ in range(self.args.answer_tokens):
            token = self.model.lm_head(h).argmax(-1)
            t = token.item()
            if t in self.eos:
                break
            ids.append(t)
            out = step(input_ids=token)
            h, cache = out.last_hidden_state[:, -1:, :], out.past_key_values
        text = self.processor.tokenizer.decode(ids, skip_special_tokens=True)
        return dict(answer=text, attention=scores, states=states, actions=actions, old_lp=old_lp,
                    image_tokens=self.visual_idx.numel())


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', str(text)).lower().split())


def train_correct(pred, answers):
    # Pilot reward: normalized exact match against any TextVQA annotator.
    return float(any(norm(pred) == norm(a) for a in answers))


def ocr_correct(pred, row):
    # OCRBench-style substring scoring; see lmms-eval task for canonical reporting.
    answers = row['answer']
    if isinstance(answers, str): answers = [answers]
    def fold(s):
        return ''.join(chr(ord(c)-0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E
                       else ' ' if ord(c) == 0x3000 else c for c in str(s))
    def clean(s):
        if row['dataset'] == 'HME100k': return str(s).strip().replace('\n',' ').replace(' ','')
        return fold(s).lower().strip().replace('\n',' ')
    return int(any(clean(a) and clean(a) in clean(pred) for a in answers))


def train(p, args):
    ds = load_dataset('lmms-lab-encoder/textvqa', split='train')
    rng = random.Random(args.seed)
    indices = rng.sample(range(len(ds)), min(args.limit, len(ds)))
    opt = torch.optim.AdamW(p.policy.parameters(), lr=args.lr)
    for i, idx in enumerate(indices):
        row = ds[idx]
        x = p.prepare(row)
        runs = [p.rollout(x, 'policy', sample_action=True) for _ in range(args.group)]
        acc = torch.tensor([train_correct(r['answer'], row['answers']) for r in runs], device=p.device)
        vis = torch.tensor([sum(a > args.tau for a in r['attention'])/args.latents for r in runs], device=p.device)
        rewards = acc + args.alpha * vis
        adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)
        states = torch.stack([torch.stack(r['states']) for r in runs]).to(p.device)
        actions = torch.stack([torch.stack(r['actions']) for r in runs]).to(p.device)
        old = torch.tensor([r['old_lp'] for r in runs], device=p.device)
        for _ in range(args.updates):
            lp = p.policy.distribution(states).log_prob(actions).sum(-1)
            ratio = (lp-old).clamp(-20,20).exp()
            a = adv[:,None]
            loss = -torch.minimum(ratio*a, ratio.clamp(.8,1.2)*a).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(p.policy.parameters(), 1.)
            opt.step()
        print(f'{i+1}/{len(indices)} acc={acc.mean().item():.3f} attn_reward={vis.mean().item():.3f} reward_std={rewards.std(unbiased=False).item():.3f}', flush=True)
    torch.save(dict(policy=p.policy.state_dict(), latents=args.latents, max_pixels=args.max_pixels,
                    alpha=args.alpha, tau=args.tau), args.checkpoint)


def evaluate(p, args):
    ds = load_dataset('echo840/OCRBench', split='test')
    indices = random.Random(args.seed).sample(range(len(ds)), min(args.limit,len(ds)))
    if args.mode == 'policy':
        ckpt = torch.load(args.checkpoint, map_location=p.device, weights_only=True)
        if ckpt['latents'] != args.latents or ckpt['max_pixels'] != args.max_pixels:
            raise ValueError('Use matching training latent count and max_pixels.')
        p.policy.load_state_dict(ckpt['policy'])
    correct = 0
    with open(args.output, 'w', encoding='utf-8') as f:
        for i, idx in enumerate(indices):
            row = ds[idx]
            r = p.rollout(p.prepare(row), args.mode)
            score = ocr_correct(r['answer'], row)
            correct += score
            f.write(json.dumps(dict(index=idx, question=row['question'], gt=row['answer'],
                category=row['question_type'], score=score, prediction=r['answer'],
                attention=r['attention'], image_tokens=r['image_tokens']), ensure_ascii=False)+'\n')
            print(f'{i+1}/{len(indices)} score={100*correct/(i+1):.2f}', flush=True)
    print(f'Final pilot score: {correct}/{len(indices)} = {100*correct/len(indices):.2f}%')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('command', choices=['train','eval'])
    ap.add_argument('--mode', choices=['direct','raw','policy'], default='raw')
    ap.add_argument('--latents', type=int, default=4)
    ap.add_argument('--limit', type=int, default=100)
    ap.add_argument('--group', type=int, default=4)
    ap.add_argument('--updates', type=int, default=2)
    ap.add_argument('--tau', type=float, default=.2)
    ap.add_argument('--alpha', type=float, default=.2)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max-pixels', type=int, default=32*32*512)
    ap.add_argument('--answer-tokens', type=int, default=64)
    ap.add_argument('--checkpoint', default='latent_policy.pt')
    ap.add_argument('--output', default='ocr_results.jsonl')
    args=ap.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required.')
    if min(args.limit,args.latents,args.answer_tokens,args.updates) < 1 or args.group < 2: ap.error('positive counts and group >= 2 required')
    if not 0<=args.alpha<1 or not 0<=args.tau<=1: ap.error('alpha in [0,1), tau in [0,1]')
    torch.manual_seed(args.seed)
    p=Pilot(args)
    train(p,args) if args.command=='train' else evaluate(p,args)

if __name__=='__main__': main()
