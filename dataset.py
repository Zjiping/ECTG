import pickle
from typing import List, Dict
from itertools import accumulate

import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset


class BaseDataset(Dataset):
    def __init__(self, data: Dict, dataset_id: str):
        self.time_seqs = data['time_seqs']
        self.time_delta_seqs = data['time_delta_seqs']
        self.type_seqs = data['type_seqs']
        self.text_seqs = data.get('text_seqs', [[""] * len(seq) for seq in self.time_seqs])
        self.dataset_id = dataset_id

    def __len__(self):
        return len(self.time_seqs)

    def __getitem__(self, idx):
        return {
            'time_seqs': self.time_seqs[idx],
            'time_delta_seqs': self.time_delta_seqs[idx],
            'type_seqs': self.type_seqs[idx],
            'text_seqs': self.text_seqs[idx],
            'dataset_id': self.dataset_id
        }


class MultiDataset(Dataset):
    """Sample a dataset by weight, then sample one sequence uniformly."""
    def __init__(self, datasets: List[Dataset], weights: List[float]):
        self.datasets = datasets
        self.weights = torch.tensor(weights, dtype=torch.float)
        self.total_size = int(sum(len(d) * w for d, w in zip(datasets, weights)))

    def __len__(self):
        return self.total_size

    def __getitem__(self, idx):
        dataset_idx = torch.multinomial(self.weights, 1).item()
        dataset = self.datasets[dataset_idx]
        inner_idx = torch.randint(len(dataset), (1,)).item()
        return dataset[inner_idx]


class DataCollatorEventEmbedding:
    """Map event types to embeddings and right-align sequences for next-event prediction."""
    def __init__(self, type_embeddings: Dict[str, torch.Tensor], dataset_names: List[str], max_event: int=128):
        self.type_embeddings = type_embeddings  # Dict[dataset_name, tensor(K, d)]
        self.hidden_size = self._resolve_active_embedding_dim(dataset_names)
        self.max_event = max_event

    def _resolve_active_embedding_dim(self, dataset_names: List[str]):
        active_dims = {}
        for name in dataset_names:
            if name not in self.type_embeddings:
                available = ", ".join(sorted(k for k in self.type_embeddings.keys() if k != "prompt"))
                raise KeyError(f"Missing type embeddings for active dataset '{name}'. Available datasets: {available}")
            active_dims[name] = self.type_embeddings[name].shape[1]
        if not active_dims:
            raise ValueError("At least one active dataset is required to resolve type embedding dimension.")
        if len(set(active_dims.values())) != 1:
            raise ValueError(f"Active datasets must use the same type embedding dimension, got {active_dims}.")
        return next(iter(active_dims.values()))

    def __call__(self, raw_batch: List[Dict]):
        max_evt = max(len(item['time_seqs']) for item in raw_batch)
        max_evt = min(max_evt, self.max_event)
        total_len = max_evt
        
        batch_size = len(raw_batch)
        hidden_size = self.hidden_size
        
        event_embeddings = torch.zeros(batch_size, total_len, hidden_size, dtype=torch.bfloat16)
        time_seqs = torch.zeros(batch_size, total_len, dtype=torch.float32)
        time_delta_seqs = torch.zeros(batch_size, total_len, dtype=torch.float32)
        type_seqs = torch.zeros(batch_size, total_len, dtype=torch.long)
        batch_non_pad_mask = torch.zeros(batch_size, total_len, dtype=torch.bool)
        attention_mask = torch.zeros(batch_size, total_len, dtype=torch.bool)
        batch_texts = []
        
        for i, item in enumerate(raw_batch):
            t, d, k = item['time_seqs'], item['time_delta_seqs'], item['type_seqs']
            txt_seq = item['text_seqs']
            L = len(t)
            dataset_id = item['dataset_id']
            
            # Keep the most recent events and right-align each sequence.
            if L > max_evt:
                t, d, k = t[-max_evt:], d[-max_evt:], k[-max_evt:]
                L = max_evt
                txt_seq = txt_seq[-max_evt:]
            pad_len = max_evt - L
            
            type_emb = self.type_embeddings[dataset_id][k]  # shape: [L, hidden_size]

            event_embeddings[i, -L:, :] = type_emb
            time_seqs[i, -L:] = torch.tensor(t)
            time_delta_seqs[i, -L:] = torch.tensor(d)
            type_seqs[i, -L:] = torch.tensor(k)
            batch_non_pad_mask[i, -L:] = True
            attention_mask[i, pad_len:] = True
            batch_texts.append([''] * pad_len + txt_seq)
        return {
            'event_embeddings': event_embeddings,              # [B, S, D]
            'time_seqs': time_seqs,                            # [B, S]
            'time_delta_seqs': time_delta_seqs,                # [B, S]
            'type_seqs': type_seqs,                            # [B, S]
            'batch_non_pad_mask': batch_non_pad_mask,          # [B, S]
            'attention_mask': attention_mask,                  # [B, S]
            'texts': batch_texts,
            'dataset_id': [item['dataset_id'] for item in raw_batch]

        }


def build_multiloader(data_config: Dict, split: str, batch_size: int,
                      num_workers=0, type_embeddings_path: str = None):
    """
    Expected data configuration:
        retweet:
          data_path: ...
          data_format: pkl
          weight: 0.7
          num_event_types: 3
    split in ['train','dev','test']
    """
    if type_embeddings_path:
        type_embeddings = torch.load(type_embeddings_path, weights_only=True)
        type_embeddings = {k: v.to(torch.bfloat16) for k, v in type_embeddings.items()}
    else:
        type_embeddings = None

    sub_datasets, weights = [], []
    for name, spec in data_config.items():
        path = spec['data_path'].replace('train', split)
        if spec['data_format'] == 'pkl':
            with open(path, 'rb') as f:
                data = pickle.load(f)
            type_seqs = []
            time_delta_seqs = []
            text_seqs = []

            for seq in data[split]:
                typ = [x["type_event"] for x in seq]
                dlt = [x["time_since_last_event"] for x in seq]
                # Preserve event-text alignment; missing text is represented by an empty string.
                txt = [x.get("text", "") for x in seq]

                type_seqs.append(typ)
                time_delta_seqs.append(dlt)
                text_seqs.append(txt)
            time_seqs = [list(accumulate(seq)) for seq in time_delta_seqs]    
            data = {'time_seqs': time_seqs, 
                    'time_delta_seqs': time_delta_seqs, 
                    'type_seqs': type_seqs, 'text_seqs': text_seqs}
            ds = BaseDataset(data, dataset_id=name)
        else:
            raise ValueError
        sub_datasets.append(ds)
        weights.append(spec['weight'] if split == 'train' else 1.0)

    if split == 'train':
        multi_ds = MultiDataset(sub_datasets, weights)
    else:
        multi_ds = ConcatDataset(sub_datasets)

    collator = DataCollatorEventEmbedding(type_embeddings, list(data_config.keys()))
    loader = DataLoader(multi_ds,
                        batch_size=batch_size,
                        shuffle=(split=='train'),
                        collate_fn=collator,
                        num_workers=num_workers,
                        pin_memory=True)
    return loader
