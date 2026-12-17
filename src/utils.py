"""Utility functions for reproducibility, data loading, scheduling, and W&B logging."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import datasets, transforms


@dataclass
class ExperimentConfig:
    """Centralized configuration for LFSS and baseline experiments.

    Default hyper-parameters follow Section 5.2 and Appendix D of the LFSS paper
    (Li et al., ICML 2025) for 32x32 image datasets (e.g., CIFAR-10, SVHN).

    Attributes:
        dataset: Dataset name ('cifar10', 'svhn', or 'fashion_mnist').
        method: Method identifier ('lfss', 'byol', 'only_ls', 'wo_li', 'wo_lc', 'wo_fp').
        num_clusters: Ground-truth number of clusters K.
        feature_dim: Output representation dimension (256 in Appendix D).
        hidden_dim: Hidden dimension of projection and prediction MLPs.
        epochs: Total training epochs T (1000 in paper; 250-500 for core Colab runs).
        warmup_epochs: Warm-up epoch threshold eta before enabling L_C.
        batch_size: Mini-batch size b (256 in Section 5.2).
        lr: Base learning rate for SGD (0.05 in Appendix D).
        predictor_lr_mult: Learning rate multiplier for predictor head h (10.0 in Appendix D).
        min_lr: Minimum learning rate for cosine annealing (0.0 in Appendix D).
        momentum: SGD momentum factor (0.9 in Appendix D).
        weight_decay: SGD weight decay (5e-4 in Appendix D).
        ema_decay: Target network momentum decay rate m in [0, 1].
        temperature: Contrastive temperature tau (0.5 in Appendix D).
        lam: Balance weight lambda for (L_I + L_C) in Eq. (10) (0.1 in Section 5.2).
        delta: Unstable sample exclusion ratio delta in Eq. (6) (0.1 in Section 5.2).
        sigma: Gaussian noise intensity sigma in Eq. (9) (0.001 for CIFAR-10).
        use_noise: Whether to add Gaussian noise sigma * xi in L_S.
        use_instance_loss: Whether to include instance-level loss L_I.
        use_cluster_loss: Whether to include cluster-level loss L_C after warm-up.
        use_predecessor: Whether to use predecessor network f_p for stability signals.
        seed: Global random seed for reproducibility.
        num_workers: Number of DataLoader worker processes.
        use_amp: Enable mixed precision (FP16) on CUDA devices.
        eval_interval: Epoch interval for periodic K-means evaluation and logging.
        save_interval: Epoch interval for saving checkpoints.
        data_dir: Relative directory path for storing downloaded datasets.
        output_dir: Relative directory path for checkpoints and JSON metrics.
        use_wandb: Enable Weights & Biases experiment tracking.
        wandb_project: Public W&B project name.
        wandb_group: W&B run group name (e.g., 'exp1_main').
        run_name: Unique run name for mapping reports and W&B dashboards.
    """

    dataset: str = "cifar10"
    method: str = "lfss"
    num_clusters: int = 10
    feature_dim: int = 256
    hidden_dim: int = 512
    epochs: int = 500
    warmup_epochs: int = 200
    batch_size: int = 256
    lr: float = 0.05
    predictor_lr_mult: float = 10.0
    min_lr: float = 0.0
    momentum: float = 0.9
    weight_decay: float = 5e-4
    ema_decay: float = 0.996
    temperature: float = 0.5
    lam: float = 0.1
    delta: float = 0.1
    sigma: float = 0.001
    use_noise: bool = True
    use_instance_loss: bool = True
    use_cluster_loss: bool = True
    use_predecessor: bool = True
    seed: int = 42
    num_workers: int = 2
    use_amp: bool = True
    eval_interval: int = 50
    save_interval: int = 50
    data_dir: str = "data"
    output_dir: str = "checkpoints"
    use_wandb: bool = False
    wandb_project: str = "dm-lab3-lfss-group18"
    wandb_group: str = "exp1_main"
    run_name: str = "exp1_cifar10_lfss_seed42"

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to a plain dictionary.

        Returns:
            Dictionary representation of all hyper-parameters.
        """
        return asdict(self)


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Select the best available compute device (CUDA > MPS > CPU).

    Returns:
        Selected ``torch.device`` instance.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class IndexedTwoViewDataset(Dataset):
    """Dataset wrapper returning sample index, raw view, two augmented views, and label.

    This matches LFSS Algorithm 1, where each sample x_i is augmented twice into
    (x_i^o, x_i^t) for contrastive/self-distillation losses while global K-means
    and sample stability tracking use the unaugmented image x_i.

    Args:
        base_dataset: Underlying dataset returning (PIL image, label).
        aug_transform: Stochastic augmentation pipeline (SimCLR style).
        eval_transform: Deterministic evaluation normalization pipeline.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        aug_transform: Callable,
        eval_transform: Callable,
    ) -> None:
        self.base_dataset = base_dataset
        self.aug_transform = aug_transform
        self.eval_transform = eval_transform

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(
        self, index: int
    ) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        image, label = self.base_dataset[index]
        x_raw = self.eval_transform(image)
        x_o = self.aug_transform(image)
        x_t = self.aug_transform(image)
        return index, x_raw, x_o, x_t, int(label)


def build_transforms(
    dataset_name: str, image_size: int = 32
) -> tuple[transforms.Compose, transforms.Compose]:
    """Create SimCLR-style augmentation and deterministic eval transforms.

    Args:
        dataset_name: One of 'cifar10', 'svhn', or 'fashion_mnist'.
        image_size: Target spatial resolution (default 32).

    Returns:
        Tuple of ``(aug_transform, eval_transform)``.
    """
    name = dataset_name.lower()
    if name == "cifar10":
        mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
        extra_pre: list[Any] = []
        allow_hflip = True
    elif name == "svhn":
        mean, std = (0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)
        extra_pre = []
        # Horizontal flipping changes digit semantics (e.g., 2 vs 5), so disable it.
        allow_hflip = False
    elif name == "fashion_mnist":
        mean, std = (0.2860, 0.2860, 0.2860), (0.3530, 0.3530, 0.3530)
        extra_pre = [
            transforms.Resize((image_size, image_size)),
            transforms.Grayscale(num_output_channels=3),
        ]
        allow_hflip = True
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    aug_ops: list[Any] = [
        *extra_pre,
        transforms.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
    ]
    if allow_hflip:
        aug_ops.append(transforms.RandomHorizontalFlip(p=0.5))

    aug_ops.extend(
        [
            transforms.RandomApply(
                [transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8
            ),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    eval_ops: list[Any] = [
        *extra_pre,
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]
    return transforms.Compose(aug_ops), transforms.Compose(eval_ops)


def get_dataloaders(
    config: ExperimentConfig,
    subset_size: Optional[int] = None,
) -> tuple[DataLoader, DataLoader, int]:
    """Build training and evaluation DataLoaders for the configured dataset.

    Following Table 2 of the LFSS paper, CIFAR-10 combines train + test splits
    (60,000 samples) for unsupervised clustering evaluation.

    Args:
        config: Experiment configuration object.
        subset_size: Optional cap on sample count for quick smoke tests.

    Returns:
        Tuple of ``(train_loader, eval_loader, num_samples)``.
    """
    data_root = Path(config.data_dir)
    data_root.mkdir(parents=True, exist_ok=True)

    aug_tf, eval_tf = build_transforms(config.dataset, image_size=32)
    name = config.dataset.lower()

    if name == "cifar10":
        train_ds = datasets.CIFAR10(root=str(data_root), train=True, download=True)
        test_ds = datasets.CIFAR10(root=str(data_root), train=False, download=True)
        base_ds: Dataset = ConcatDataset([train_ds, test_ds])
    elif name == "svhn":
        base_ds = datasets.SVHN(root=str(data_root), split="test", download=True)
    elif name == "fashion_mnist":
        train_ds = datasets.FashionMNIST(root=str(data_root), train=True, download=True)
        test_ds = datasets.FashionMNIST(root=str(data_root), train=False, download=True)
        base_ds = ConcatDataset([train_ds, test_ds])
    else:
        raise ValueError(f"Unsupported dataset: {config.dataset}")

    if subset_size is not None and subset_size < len(base_ds):
        rng = np.random.default_rng(config.seed)
        indices = rng.choice(len(base_ds), size=subset_size, replace=False).tolist()
        base_ds = Subset(base_ds, indices)

    wrapped_ds = IndexedTwoViewDataset(base_ds, aug_tf, eval_tf)
    num_samples = len(wrapped_ds)
    pin_memory = torch.cuda.is_available()

    generator = torch.Generator()
    generator.manual_seed(config.seed)

    train_loader = DataLoader(
        wrapped_ds,
        batch_size=min(config.batch_size, num_samples),
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        drop_last=num_samples >= config.batch_size,
        persistent_workers=config.num_workers > 0,
        generator=generator,
    )
    eval_loader = DataLoader(
        wrapped_ds,
        batch_size=min(config.batch_size * 2, num_samples),
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=config.num_workers > 0,
    )
    return train_loader, eval_loader, num_samples


def adjust_cosine_lr(
    optimizer: torch.optim.Optimizer,
    step: int,
    total_steps: int,
    base_lr: float,
    min_lr: float = 0.0,
    predictor_lr_mult: float = 10.0,
) -> float:
    """Adjust learning rate per iteration using cosine annealing (Appendix D).

    Sets the predictor head's learning rate to ``predictor_lr_mult`` times
    the base learning rate (10x in Appendix D of the LFSS paper).

    Args:
        optimizer: PyTorch optimizer with param groups named 'backbone' and 'predictor'.
        step: Current zero-based training iteration.
        total_steps: Total number of training iterations.
        base_lr: Initial learning rate for the backbone.
        min_lr: Minimum learning rate at the end of cosine decay.
        predictor_lr_mult: Multiplier applied to the predictor head group.

    Returns:
        Updated backbone learning rate for logging.
    """
    progress = min(max(step / max(total_steps, 1), 0.0), 1.0)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    lr = min_lr + (base_lr - min_lr) * cosine_decay

    for group in optimizer.param_groups:
        mult = predictor_lr_mult if group.get("name") == "predictor" else 1.0
        group["lr"] = lr * mult
    return lr


def save_json(payload: dict[str, Any], path: Path | str) -> None:
    """Save a dictionary to a formatted JSON file.

    Args:
        payload: JSON-serializable dictionary.
        path: Output file path.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def load_json(path: Path | str) -> dict[str, Any]:
    """Load a JSON file into a Python dictionary.

    Args:
        path: Path to an existing JSON file.

    Returns:
        Parsed dictionary.
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def init_wandb_run(config: ExperimentConfig) -> Any:
    """Initialize a Weights & Biases run if enabled in config.

    Args:
        config: Experiment configuration specifying project, group, and run name.

    Returns:
        Active ``wandb.Run`` object, or ``None`` when ``config.use_wandb`` is False.
    """
    if not config.use_wandb:
        return None
    import wandb

    return wandb.init(
        project=config.wandb_project,
        name=config.run_name,
        group=config.wandb_group,
        tags=[config.dataset, config.method],
        config=config.to_dict(),
    )
