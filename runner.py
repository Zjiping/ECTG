import os
import warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_NO_WARNINGS"] = "1"
warnings.filterwarnings("ignore")

import math
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from model import EventPredictionModel
from dataset import build_multiloader
from utils import set_seed, init_save_dir
from config import Config
from logger import setup_logging, ProjectLogger

logger = ProjectLogger(__name__).get_logger()


class Runner:
    def __init__(self, args):
        full_data_config = Config.build_from_yaml_file(args.data_config_path)
        self.data_config = {name: full_data_config[name] for name in args.dataset}
        self.model_config = Config.build_from_yaml_file(args.model_config_path)
        set_seed(args.seed)
        self.model_config.seed = args.seed

        for attr in [
            'gpu', 'model_name', 'evaluate_only', 'batch_size', 'epoch', 'peft_type',
            'type_embeddings_path', 'patience', 'model_path', 'text_encoder_path',
            'lora_lr', 'opt_lr', 'gate_mode', 'dynamic_gate_reg_ratio',
            'innov_loss_weight', 'type_loss_weight', 'time_loss_weight',
            'text_aux_loss_weight',
        ]:
            if getattr(args, attr, None) is not None:
                setattr(self.model_config, attr, getattr(args, attr))

        self.save_dir = args.save_dir or init_save_dir()
        Path(self.save_dir).mkdir(parents=True, exist_ok=True)
        backup_config = Config({'model': self.model_config, 'data': self.data_config})
        backup_config.to_yaml_file(Path(self.save_dir) / 'config.yaml')
        setup_logging(log_dir=self.save_dir)

        self.type_embeddings_path = Path(self.model_config.type_embeddings_path) / 'type_embeddings.pt'

        self.train_loader = build_multiloader(
            self.data_config, 'train',
            self.model_config.batch_size, num_workers=0,
            type_embeddings_path=self.type_embeddings_path
        )
        self.dev_loaders = {
            name: build_multiloader(
                {name: spec}, 'dev', self.model_config.batch_size,
                type_embeddings_path=self.type_embeddings_path
            )
            for name, spec in self.data_config.items()
        }
        self.test_loaders = {
            name: build_multiloader(
                {name: spec}, 'test', self.model_config.batch_size,
                type_embeddings_path=self.type_embeddings_path
            )
            for name, spec in self.data_config.items()
        }
        logger.critical("Successfully load multi-dataset.")

        self.device = torch.device("cuda", self.model_config.gpu)
        self.model = EventPredictionModel(self.model_config, self.data_config, self.type_embeddings_path)
        if args.load_model_path:
            self.load(args.load_model_path)
            logger.critical(f"Load checkpoint from {args.load_model_path}")

        lora_params, head_params = [], []
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                if 'lora_' in n:
                    lora_params.append(p)
                else:
                    head_params.append(p)

        self.opt = torch.optim.AdamW([
                {'params': head_params, 'lr': self.model_config.opt_lr},
                {'params': lora_params, 'lr': self.model_config.lora_lr}
            ], lr=self.model_config.opt_lr, weight_decay=self.model_config.weight_decay)

        total_steps = self.model_config.epoch * len(self.train_loader)
        warmup_steps = int(0.1 * total_steps)
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(self.opt, total_iters=max(warmup_steps, 1))
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=max(total_steps - warmup_steps, 1))
        self.scheduler = torch.optim.lr_scheduler.SequentialLR(
            self.opt, schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[max(warmup_steps, 1)])

        logger.critical("Initialized model.")
        logger.info(f"Num of trainable parameters {sum(p.numel() for p in self.model.parameters() if p.requires_grad)}")

    def save(self, filename="model_weights.pth"):
        trainable = {name for name, p in self.model.named_parameters() if p.requires_grad}
        ckpt = {k: v for k, v in self.model.state_dict().items() if k in trainable}
        torch.save(ckpt, Path(self.save_dir) / filename)

    def load(self, save_path):
        ckpt = torch.load(save_path, weights_only=True, map_location='cpu')
        self.model.load_state_dict(ckpt, strict=False)

    def _metric_from_metrics(self, metrics):
        avg_acc = np.mean([m['acc'] for m in metrics.values()])
        avg_rmse = np.mean([m['rmse'] for m in metrics.values()])
        return avg_acc - avg_rmse

    def train(self):
        best_metric = -1e8
        best_epoch = 0
        for epoch in range(1, self.model_config.epoch + 1):
            self.model.train()
            running_loss = 0.0
            total_batches = len(self.train_loader)

            with logging_redirect_tqdm():
                pbar = tqdm(enumerate(self.train_loader), total=total_batches,
                            desc=f"Epoch {epoch}", leave=False, ncols=100)
                for idx, batch in pbar:
                    batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                             for k, v in batch.items()}
                    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                        loss = self.model(batch)
                    self.opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.opt.step()
                    running_loss += loss.item()

                    pbar.set_postfix(loss=running_loss / (idx + 1))

            epoch_loss = running_loss / len(self.train_loader)
            logger.info(f'Epoch {epoch} train loss {epoch_loss:.4f}')

            should_stop = False

            if epoch % self.model_config.valid_freq == 0:
                metrics = self.predict(self.dev_loaders, "Dev")
                cur_metric = self._metric_from_metrics(metrics)

                if cur_metric > best_metric:
                    best_metric = cur_metric
                    best_epoch = epoch
                    self.save()
                    logger.info(f"Best updated at epoch {epoch}")
                if epoch - best_epoch >= self.model_config.patience:
                    should_stop = True

            if should_stop:
                logger.critical("Early stopping.")
                break

            self.scheduler.step()

        if best_epoch > 0:
            self.load(Path(self.save_dir) / "model_weights.pth")
            logger.critical(f'Load best model state from epoch {best_epoch}')
        logger.info('Training finished!')

        if best_epoch == 0:
            self.save()

    @torch.no_grad()
    def predict(self, loaders: dict, phase: str):
        """
        loaders: dict{name: DataLoader}
        return dict{name: {'rmse': xx, 'acc': xx}}
        """
        self.model.eval()
        ret = {}
        for name, loader in loaders.items():
            l2, correct, total = 0, 0, 0
            for batch in loader:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    l2b, cb, tb = self.model.predict(batch)
                l2 += l2b
                correct += cb
                total += tb
            rmse = math.sqrt(l2 / total)
            acc = correct / total * 100
            ret[name] = {'rmse': rmse, 'acc': acc}
            logger.critical(f"{phase} {name}: rmse={rmse:.4f}  acc={acc:.2f}%")
        return ret

    def run(self):
        if not self.model_config.evaluate_only:
            self.train()
        self.predict(self.test_loaders, "Test")
