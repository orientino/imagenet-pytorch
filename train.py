import argparse
import math
import os

import numpy as np
import torch
import torch.nn as nn
import wandb
from torch.amp import autocast
from torch.optim import Adam

from data import get_dataloaders
from model import vit_small_patch16


def cosine_scheduler(base_lr, total_steps, warm_steps=0):
    warm_schedule = (
        np.linspace(0, base_lr, warm_steps + 1)[1:] if warm_steps > 0 else np.array([])
    )
    iters = np.arange(total_steps - warm_steps)
    schedule = 0.5 * base_lr * (1 + np.cos(np.pi * iters / len(iters)))
    return np.concatenate((warm_schedule, schedule))


def mixup(x, y, n_classes, p=0.2):
    """https://github.com/google-research/big_vision/blob/main/big_vision/utils.py#L1146"""
    a = np.random.beta(p, p)
    a = max(a, 1 - a)
    mixed_x = a * x + (1 - a) * x.roll(1, dims=0)
    y_onehot = torch.zeros(y.size(0), n_classes, device=y.device).scatter_(
        1, y.unsqueeze(1), 1
    )
    mixed_y = a * y_onehot + (1 - a) * y_onehot.roll(1, dims=0)
    return mixed_x, mixed_y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bs", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--wd", type=float, default=0.0)
    parser.add_argument("--mom", type=float, default=0.9)
    parser.add_argument("--data", type=str, default="i1k", choices=["i1k", "i21k"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--warm_ratio", type=float, default=0.1)
    parser.add_argument("--mixup_p", type=float, default=0.2)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--accum_steps", type=int, default=1)
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--dir_output", type=str, required=True)
    parser.add_argument("--dir_data", type=str, required=True)
    parser.add_argument("--n_workers", type=int, default=8)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--eval_interval", type=int, default=1000)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    dir_output = os.path.join(args.dir_output, args.run_name)
    os.makedirs(dir_output, exist_ok=True)
    wandb.init(project="imagenet-pytorch", mode="disabled" if args.debug else "online")
    wandb.config.update(args)
    wandb.config.update({"bs": args.bs * args.accum_steps}, allow_val_change=True)

    tr_loader, vl_loader, n_classes = get_dataloaders(
        dataset=args.data,
        dir_data=args.dir_data,
        batch_size=args.bs,
        n_workers=args.n_workers,
    )

    model = vit_small_patch16(n_classes=n_classes).cuda()
    if args.compile:
        model = torch.compile(model)
    criterion = nn.CrossEntropyLoss()

    steps_per_epoch = (len(tr_loader) // args.accum_steps) * args.accum_steps
    total_steps = args.epochs * steps_per_epoch // args.accum_steps
    optimizer = Adam(model.parameters(), lr=args.lr, betas=(args.mom, args.mom))
    scheduler = cosine_scheduler(
        base_lr=args.lr,
        total_steps=total_steps,
        warm_steps=int(args.warm_ratio * total_steps),
    )

    tr_loss = 0.0
    best_acc = 0.0
    global_step = 0
    for epoch in range(args.epochs):
        model.train()
        for step, (x, y) in enumerate(tr_loader):
            if step >= steps_per_epoch:
                break

            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with autocast("cuda", dtype=torch.bfloat16):
                if args.mixup_p > 0:
                    x, y_soft = mixup(x, y, n_classes, p=args.mixup_p)
                    logits = model(x)
                    loss = -torch.sum(y_soft * torch.log_softmax(logits, dim=1), dim=1).mean()  # fmt: skip
                else:
                    loss = criterion(model(x), y)
                loss = loss / args.accum_steps
            loss.backward()
            tr_loss += loss.item()

            # take the step only every `args.accum_steps`, including
            # - independent weight decay update (https://arxiv.org/pdf/2309.14322)
            # - evaluation and save the checkpoint
            if (step + 1) % args.accum_steps == 0:
                lr = scheduler[global_step]
                for p in optimizer.param_groups:
                    p["lr"] = lr
                if args.grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                # decoupled independent weight decay
                with torch.no_grad():
                    mult = lr / args.lr
                    for p in model.parameters():
                        p.data.mul_(1 - args.wd * mult)

                if global_step % args.log_interval == 0:
                    print(f"step {global_step} tr_loss {tr_loss:.4f} lr {lr:.6f}")
                    wandb.log({"train/loss": tr_loss, "train/lr": lr})
                if math.isnan(tr_loss):
                    return
                tr_loss = 0.0

                # evaluation and save the checkpoint
                if args.eval_interval > 0 and global_step % args.eval_interval == 0:
                    model.eval()
                    vl_loss, vl_correct1, vl_correct5, vl_n = 0, 0, 0, 0
                    with torch.no_grad():
                        for x, y in vl_loader:
                            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
                            with autocast("cuda", dtype=torch.bfloat16):
                                out = model(x)
                            vl_loss += criterion(out, y).item() * x.size(0)
                            top5 = out.topk(5, dim=1)[1]
                            vl_correct1 += top5[:, 0].eq(y).sum().item()
                            vl_correct5 += top5.eq(y.view(-1, 1)).sum().item()
                            vl_n += x.size(0)
                    vl_acc1 = vl_correct1 / vl_n * 100
                    vl_acc5 = vl_correct5 / vl_n * 100
                    print(
                        f"step {global_step} vl_acc1 {vl_acc1:.2f} vl_acc5 {vl_acc5:.2f}"
                    )
                    wandb.log(
                        {
                            "val/loss": vl_loss / vl_n,
                            "val/acc1": vl_acc1,
                            "val/acc5": vl_acc5,
                        }
                    )
                    w = model.state_dict()
                    torch.save(w, os.path.join(dir_output, "last.pth"))
                    if vl_acc1 > best_acc:
                        best_acc = vl_acc1
                        torch.save(w, os.path.join(dir_output, "best.pth"))
                    model.train()


if __name__ == "__main__":
    main()
