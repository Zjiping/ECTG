import argparse, random, os, time, pickle, bisect
from collections import Counter
from pathlib import Path
from itertools import accumulate

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('-d', '--dataset', type=str, required=True)
    p.add_argument('--output_dir', default='./embed', help='Output directory.')
    p.add_argument('--embed_dim', type=int, default=64)
    p.add_argument('--window', type=int, default=5,
                   help='Fixed-window radius used to calibrate the temporal window.')
    p.add_argument('--time_window', type=float, default=None,
                   help='Temporal window in seconds; calibrated automatically when omitted.')
    p.add_argument('--window_side', type=str, default='both', help='Context-window direction.')
    p.add_argument('--neg', type=int, default=5, help='Number of negative samples.')
    p.add_argument('--batch_size', type=int, default=2048)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()

args = get_args()
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
device = torch.device('cuda', args.device)

with open(f"./data/{args.dataset}/train.pkl", 'rb') as f:
    data = pickle.load(f)
split = 'train'
seqs = data[split]
type_seqs = [[x["type_event"] for x in s] for s in seqs]
time_delta_seqs = [[x["time_since_last_event"] for x in s] for s in seqs]
time_seqs = [list(accumulate(seq)) for seq in time_delta_seqs]

all_events = [e for seq in type_seqs for e in seq]
n_types = len(set(all_events))
print(f'loaded {args.dataset} dataset, {len(type_seqs)} sequences, {n_types} unique events')

def count_avg_neighbors(time_seqs, delta):
    """Return the mean number of surrounding events within a temporal window."""
    total, cnt = 0, 0
    for tseq in time_seqs:
        times = np.array(tseq, dtype=np.float64)
        for i, t in enumerate(times):
            left  = t - delta
            right = t + delta
            l_idx = bisect.bisect_left(times, left)
            r_idx = bisect.bisect_right(times, right)
            n_nei = r_idx - l_idx - 1
            total += n_nei
            cnt   += 1
    return total / cnt

target = 2 * args.window
if args.time_window is None:
    print('Calibrating time_window to match average neighbor count ~=', target)
    # Search from 0.1 seconds to seven days.
    low, high = 0.1, 86400 * 7
    best = high
    for _ in range(25):
        mid = (low + high) / 2
        avg = count_avg_neighbors(time_seqs, mid)
        if abs(avg - target) < abs(count_avg_neighbors(time_seqs, best) - target):
            best = mid
        if avg < target:
            low = mid
        else:
            high = mid
    args.time_window = best
    print(f'Auto-selected time_window = {args.time_window:.2f} sec, '
          f'avg_neighbors = {count_avg_neighbors(time_seqs, args.time_window):.2f}')

class EventTimeWindowDataset(Dataset):
    def __init__(self, type_seqs, time_seqs, time_window, neg, n_types, window_side='both'):
        assert window_side in {'left', 'right', 'both'}
        self.n_types = n_types
        self.neg = neg
        self.window_side = window_side
        pairs = []

        for tseq, tpseq in zip(time_seqs, type_seqs):
            times = np.array(tseq, dtype=np.float64)
            for i, (t, c) in enumerate(zip(times, tpseq)):
                if window_side == 'left':
                    left  = t - time_window
                    right = t
                elif window_side == 'right':
                    left  = t
                    right = t + time_window
                else:  # 'both'
                    left  = t - time_window
                    right = t + time_window

                l_idx = bisect.bisect_left(times, left)
                r_idx = bisect.bisect_right(times, right)
                for j in range(l_idx, r_idx):
                    if i == j:
                        continue
                    pairs.append((c, tpseq[j]))

        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        c, p = self.pairs[idx]
        neg = torch.randint(0, self.n_types, (self.neg,))
        neg = torch.where(neg == c, (neg + 1) % self.n_types, neg)
        return torch.tensor(c), torch.tensor(p), neg

ds = EventTimeWindowDataset(type_seqs, time_seqs, args.time_window, args.neg, n_types, args.window_side)
dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                num_workers=4, pin_memory=True)

class SkipEvent(nn.Module):
    def __init__(self, n_types, emb_dim):
        super().__init__()
        self.c_emb  = nn.Embedding(n_types, emb_dim)
        self.ctx_emb = nn.Embedding(n_types, emb_dim)
        self.c_emb.weight.data.uniform_(-0.5/emb_dim, 0.5/emb_dim)
        self.ctx_emb.weight.data.uniform_(-0.5/emb_dim, 0.5/emb_dim)

    def forward(self, c, p, n):
        c_vec = self.c_emb(c)                              # [B, emb]
        p_vec = self.ctx_emb(p)                            # [B, emb]
        n_vec = self.ctx_emb(n)                            # [B, neg, emb]
        pos_score = (c_vec * p_vec).sum(-1)                # [B]
        neg_score = torch.bmm(n_vec, c_vec.unsqueeze(-1)).squeeze(-1)  # [B, neg]
        loss = - (torch.log(torch.sigmoid(pos_score)).mean()
                  + torch.log(torch.sigmoid(-neg_score)).mean())
        return loss

model = SkipEvent(n_types, args.embed_dim).to(device)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)

model.train()
for epoch in range(1, args.epochs+1):
    total_loss = 0
    bar = tqdm(dl, desc=f'Epoch {epoch}')
    for c, p, n in bar:
        c, p, n = c.to(device), p.to(device), n.to(device)
        opt.zero_grad()
        loss = model(c, p, n)
        loss.backward()
        opt.step()
        total_loss += loss.item()
        bar.set_postfix(loss=f'{loss.item():.4f}')
    print(f'Epoch {epoch} done, avg_loss={total_loss/len(dl):.4f}')

embed_matrix = model.c_emb.weight.data

output_path = Path(args.output_dir)
output_path.mkdir(exist_ok=True, parents=True)
save_file = output_path / f'{args.dataset}_timeWindow{args.time_window:.2f}_embedding.pt'
torch.save(embed_matrix.cpu(), save_file)
print(f'saved -> {save_file}')
