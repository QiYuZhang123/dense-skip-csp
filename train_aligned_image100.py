"""Train the paper-aligned E-ConvNeXt Tiny on ImageNet-100.

The defaults follow the E-ConvNeXt ImageNet-100 recipe.  This is deliberately
separate from the historical prototype trainer so old results cannot be
mistaken for an official-structure reproduction.
"""
from __future__ import annotations
import argparse, csv, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image
try:
    from torch.amp import GradScaler, autocast  # torch >= 2.3
    make_scaler = lambda enabled: GradScaler('cuda', enabled=enabled)
except ImportError:
    from torch.cuda.amp import GradScaler  # torch 2.2 and older: CUDA-only scaler
    from torch import autocast
    make_scaler = lambda enabled: GradScaler(enabled=enabled)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from aligned_models import build_model, count_parameters
from timm.data.auto_augment import rand_augment_transform


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); torch.backends.cudnn.benchmark = True


def make_mix_targets(y, num_classes, lam, y2=None):
    if y2 is None: y2 = y.roll(1)
    one = torch.zeros(y.size(0), num_classes, device=y.device).scatter_(1, y[:, None], 1)
    two = torch.zeros(y.size(0), num_classes, device=y.device).scatter_(1, y2[:, None], 1)
    return lam * one + (1 - lam) * two


def smooth_soft_targets(target, epsilon, num_classes):
    """Match Paddle CELoss: smooth one-hot or Mixup/CutMix soft targets."""
    return target * (1.0 - epsilon) + epsilon / num_classes


def batch_mix(x, y, num_classes, mixup=0.8, cutmix=1.0):
    if mixup <= 0 and cutmix <= 0: return x, y, False
    if random.random() < 0.5 and cutmix > 0:
        lam = np.random.beta(cutmix, cutmix)
        perm = torch.randperm(x.size(0), device=x.device)
        H, W = x.shape[-2:]
        cut_rat = np.sqrt(1 - lam); cw, ch = int(W * cut_rat), int(H * cut_rat)
        cx, cy = random.randrange(W), random.randrange(H)
        x1, x2 = max(cx-cw//2, 0), min(cx+cw//2, W)
        y1, y2 = max(cy-ch//2, 0), min(cy+ch//2, H)
        x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1 - ((x2-x1)*(y2-y1))/(H*W)
        return x, make_mix_targets(y, num_classes, lam, y[perm]), True
    lam = np.random.beta(mixup, mixup)
    perm = torch.randperm(x.size(0), device=x.device)
    return lam*x + (1-lam)*x[perm], make_mix_targets(y, num_classes, lam, y[perm]), True


def dynamic_beta_stats(model):
    values = [torch.tanh(p.detach()).flatten().cpu()
              for name, p in model.named_parameters()
              if name.endswith('dynamic_beta_raw')]
    if not values:
        return {}
    values = torch.cat(values)
    return {
        'beta_mean': values.mean().item(),
        'beta_abs_mean': values.abs().mean().item(),
        'beta_abs_max': values.abs().max().item(),
    }


def run(a):
    seed_all(a.seed); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    norm = transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))
    # Compare the historical approximation against the official timm policy.
    if a.aug_profile == 'timm':
        timm_auto_aug = rand_augment_transform('rand-m9-mstd0.5-inc1', {
            'translate_const': int(224 * 0.45),
            'img_mean': tuple(min(255, round(255 * x)) for x in (0.485, 0.456, 0.406)),
            'interpolation': Image.Resampling.BICUBIC,
        })
        aug = timm_auto_aug
    else:
        aug = transforms.RandAugment(num_ops=2, magnitude=9,
                                     interpolation=transforms.InterpolationMode.BICUBIC)
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.08, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(), aug,
        transforms.ToTensor(), norm, transforms.RandomErasing(p=0.25, value='random'),
    ])
    val_tf = transforms.Compose([transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224), transforms.ToTensor(), norm])
    root = Path(a.data)
    train_ds, val_ds = datasets.ImageFolder(str(root/'train'), train_tf), datasets.ImageFolder(str(root/'val'), val_tf)
    if len(train_ds.classes) != 100 or train_ds.class_to_idx != val_ds.class_to_idx:
        raise RuntimeError('ImageNet-100 train/val class mappings are inconsistent')
    # RNG separation: the data stream (shuffle order + worker/augmentation
    # seeds) is driven by data_seed alone, identical across model arms with
    # the same data_seed; model init draws from the global seed as before.
    data_seed = a.data_seed if a.data_seed is not None else a.seed
    g = torch.Generator()
    g.manual_seed(data_seed)
    tr = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=a.workers,
                    pin_memory=True, persistent_workers=a.workers > 0, drop_last=True,
                    generator=g)
    va = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                    pin_memory=True, persistent_workers=a.workers > 0)
    model_kwargs = {'num_classes': 100}
    if a.depth_boost:
        model_kwargs['depth_boost'] = {a.depth_boost[0]: a.depth_boost[1]}
    if a.skip_end_fusion:
        model_kwargs['skip_end_fusion'] = True
    if a.global_end_fusion_stages:
        model_kwargs['global_end_fusion_stages'] = tuple(a.global_end_fusion_stages)
    if a.model == 'denseskipcsp':
        model_kwargs.update(skip_ratio=a.skip_ratio,
                            active_stages=tuple(a.active_stages))
        if a.freeze_skip_beta:
            model_kwargs.update(freeze_skip_beta=True)
    model = build_model(a.model, **model_kwargs).to(device)
    lr = a.base_lr * a.batch_size / 128.0
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        (no_decay if param.ndim == 1 or name.endswith('.bias') else decay).append(param)
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': .05},
                             {'params': no_decay, 'weight_decay': 0.0}],
                            lr=lr, betas=(.9,.999), eps=1e-8)
    steps = a.epochs * len(tr); warm = a.warmup * len(tr)
    def lr_lambda(step):
        if step < warm: return max(1e-3, (step+1)/max(1,warm))
        cosine = 0.5 * (1 + np.cos(np.pi * (step-warm) / max(1, steps-warm)))
        return a.min_lr / lr + (1 - a.min_lr / lr) * cosine
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_fp16 = device.type == 'cuda' and a.amp_dtype == 'fp16'
    amp_dtype = torch.float16 if a.amp_dtype == 'fp16' else torch.bfloat16
    scaler = make_scaler(use_fp16)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=.1)
    print(json.dumps({'model':a.model,'params':count_parameters(model),'train':len(train_ds),'val':len(val_ds),'lr':lr,'device':str(device)}), flush=True)
    best, rows, global_step = 0.0, [], 0
    for ep in range(1, a.epochs+1):
        model.train(); tl=tc=tn=0; start=time.time()
        for batch_idx, (x,y) in enumerate(tr):
            if a.max_train_batches and batch_idx >= a.max_train_batches: break
            x,y=x.to(device,non_blocking=True),y.to(device,non_blocking=True)
            x, target, mixed = batch_mix(x,y,100,a.mixup,a.cutmix)
            opt.zero_grad(set_to_none=True)
            with autocast('cuda', enabled=device.type=='cuda', dtype=amp_dtype):
                z=model(x)
                if mixed:
                    if a.mix_label_smoothing:
                        target = smooth_soft_targets(target, 0.1, 100)
                    loss = -(target * torch.log_softmax(z,1)).sum(1).mean()
                else:
                    loss = loss_fn(z,y)
            scaler.scale(loss).backward()
            scale_before = scaler.get_scale()
            scaler.step(opt); scaler.update()
            # AMP may skip an optimizer step after detecting inf/nan gradients.
            # Advance the LR schedule only when the optimizer actually stepped.
            if scaler.get_scale() >= scale_before:
                sched.step(); global_step += 1
            bs=x.size(0); tl += loss.item()*bs; tc += (z.argmax(1)==y).sum().item(); tn += bs
        model.eval(); vl=vc=vn=0
        with torch.no_grad():
            for batch_idx, (x,y) in enumerate(va):
                if a.max_val_batches and batch_idx >= a.max_val_batches: break
                x,y=x.to(device,non_blocking=True),y.to(device,non_blocking=True)
                with autocast('cuda', enabled=device.type=='cuda', dtype=amp_dtype): z=model(x); loss=loss_fn(z,y)
                bs=x.size(0); vl += loss.item()*bs; vc += (z.argmax(1)==y).sum().item(); vn += bs
        row={'epoch':ep,'train_loss':tl/tn,'train_acc':100*tc/tn,'val_loss':vl/vn,'val_acc':100*vc/vn,'lr':opt.param_groups[0]['lr'],'seconds':time.time()-start}
        row.update(dynamic_beta_stats(model)); rows.append(row); print(json.dumps(row),flush=True)
        if row['val_acc'] > best: best=row['val_acc']; torch.save({'model':model.state_dict(),'epoch':ep,'best_acc':best,'args':vars(a)},out/'best.pt')
    with open(out/'metrics.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    print(json.dumps({'best_val_acc':best,'out':str(out)}), flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--model',choices=['baseline','denseskipcsp'],required=True); p.add_argument('--data',default='/root/autodl-tmp/data/imagenet100'); p.add_argument('--out',required=True); p.add_argument('--epochs',type=int,default=100); p.add_argument('--batch-size',type=int,default=64); p.add_argument('--workers',type=int,default=8); p.add_argument('--base-lr',type=float,default=1.25e-4); p.add_argument('--min-lr',type=float,default=1e-6); p.add_argument('--warmup',type=int,default=5); p.add_argument('--mixup',type=float,default=.8); p.add_argument('--cutmix',type=float,default=1.0); p.add_argument('--amp-dtype',choices=['bf16','fp16'],default='bf16'); p.add_argument('--aug-profile',choices=['old','timm'],default='timm'); p.add_argument('--mix-label-smoothing',action=argparse.BooleanOptionalAction,default=True); p.add_argument('--seed',type=int,default=0); p.add_argument('--skip-ratio',type=float,default=.25); p.add_argument('--active-stages',type=int,nargs='+',default=[2,3]); p.add_argument('--freeze-skip-beta',action=argparse.BooleanOptionalAction,default=False); p.add_argument('--skip-end-fusion',action=argparse.BooleanOptionalAction,default=False); p.add_argument('--global-end-fusion-stages',type=int,nargs='+',default=None); p.add_argument('--data-seed',type=int,default=None); p.add_argument('--depth-boost',type=int,nargs=2,default=None,metavar=('STAGE','ADD')); p.add_argument('--max-train-batches',type=int,default=0,help='smoke-test limit; 0 means full epoch'); p.add_argument('--max-val-batches',type=int,default=0,help='smoke-test limit; 0 means full validation'); run(p.parse_args())
