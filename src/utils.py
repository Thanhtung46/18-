"""Utility functions for reproducibility, pure-PyTorch data loading, scheduling, and W&B logging.

Uses only Python standard library, NumPy, SciPy, and PyTorch (zero torchvision dependency).
"""

from __future__ import annotations

import gzip
import json
import math
import os
import pickle
import random
import tarfile
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import scipy.io
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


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
        masking_mode: Sample filtering strategy for L_C ('stability' for Eq. 6
            stability-guided masking, or 'random' for custom random-masking ablation).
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
    masking_mode: str = "stability"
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


class SimCLRAugmenter:
    """Pure-PyTorch SimCLR image augmentation pipeline (no torchvision required).

    Applies RandomResizedCrop, optional RandomHorizontalFlip, ColorJitter
    (brightness, contrast, saturation), RandomGrayscale, and channel-wise
    normalization directly on float tensors in ``[0, 1]``.

    Args:
        mean: Per-channel normalization mean ``(R, G, B)``.
        std: Per-channel normalization standard deviation ``(R, G, B)``.
        image_size: Output spatial resolution (default 32).
        allow_hflip: Enable random horizontal flip (disable for digits like SVHN).
    """

    def __init__(
        self,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        image_size: int = 32,
        allow_hflip: bool = True,
    ) -> None:
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        self.image_size = image_size
        self.allow_hflip = allow_hflip

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Apply channel-wise standardization to an image tensor.

        Args:
            x: Float tensor of shape ``(3, H, W)`` in ``[0, 1]``.

        Returns:
            Normalized tensor of shape ``(3, H, W)``.
        """
        return (x - self.mean) / self.std

    def _random_resized_crop(self, x: torch.Tensor) -> torch.Tensor:
        """Crop a random sub-region (scale 0.2..1.0) and resize to ``image_size``."""
        _, height, width = x.shape
        area = float(height * width)
        crop_h, crop_w = height, width

        for _ in range(10):
            target_area = random.uniform(0.2, 1.0) * area
            aspect_ratio = math.exp(random.uniform(math.log(0.75), math.log(4.0 / 3.0)))
            w = int(round(math.sqrt(target_area * aspect_ratio)))
            h = int(round(math.sqrt(target_area / aspect_ratio)))
            if 0 < w <= width and 0 < h <= height:
                crop_h, crop_w = h, w
                break

        top = random.randint(0, height - crop_h)
        left = random.randint(0, width - crop_w)
        cropped = x[:, top : top + crop_h, left : left + crop_w].unsqueeze(0)
        resized = F.interpolate(
            cropped,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
        return resized.squeeze(0)

    @staticmethod
    def _color_jitter(x: torch.Tensor) -> torch.Tensor:
        """Apply random brightness, contrast, and saturation jitter (strength 0.4)."""
        ops = ["brightness", "contrast", "saturation"]
        random.shuffle(ops)
        out = x
        for op in ops:
            factor = random.uniform(0.6, 1.4)
            if op == "brightness":
                out = out * factor
            elif op == "contrast":
                mean_val = out.mean(dim=(1, 2), keepdim=True)
                out = (out - mean_val) * factor + mean_val
            elif op == "saturation":
                gray = (
                    0.2989 * out[0:1] + 0.5870 * out[1:2] + 0.1140 * out[2:3]
                )
                out = (out - gray) * factor + gray
            out = out.clamp(0.0, 1.0)
        return out

    @staticmethod
    def _to_grayscale(x: torch.Tensor) -> torch.Tensor:
        """Convert 3-channel RGB tensor to 3-channel luminance grayscale."""
        gray = 0.2989 * x[0:1] + 0.5870 * x[1:2] + 0.1140 * x[2:3]
        return gray.expand_as(x)

    def augment(self, x: torch.Tensor) -> torch.Tensor:
        """Generate one SimCLR-augmented and normalized view from a ``[0, 1]`` tensor.

        Args:
            x: Float tensor of shape ``(3, H, W)`` in ``[0, 1]``.

        Returns:
            Augmented and normalized tensor of shape ``(3, image_size, image_size)``.
        """
        out = self._random_resized_crop(x)
        if self.allow_hflip and random.random() < 0.5:
            out = torch.flip(out, dims=[2])
        if random.random() < 0.8:
            out = self._color_jitter(out)
        if random.random() < 0.2:
            out = self._to_grayscale(out)
        return self.normalize(out)


class IndexedTwoViewDataset(Dataset):
    """Dataset returning sample index, raw view, two augmented views, and label.

    Matches LFSS Algorithm 1: each sample ``x_i`` is augmented twice into
    ``(x_i^o, x_i^t)`` while global K-means and stability tracking use the
    unaugmented normalized image ``x_raw``.

    Args:
        images: Image array of shape ``(N, 3, 32, 32)`` with dtype ``uint8``.
        labels: Integer label array of shape ``(N,)``.
        augmenter: ``SimCLRAugmenter`` instance.
        eval_mode: When ``True``, skip random two-view augmentation and return
            .only normalized raw images to accelerate feature extraction.
    """

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        augmenter: SimCLRAugmenter,
        eval_mode: bool = False,
    ) -> None:
        self.images = images
        self.labels = labels
        self.augmenter = augmenter
        self.eval_mode = eval_mode

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(
        self, index: int
    ) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        img = torch.from_numpy(self.images[index]).float().div_(255.0)  # (3, 32, 32)
        x_raw = self.augmenter.normalize(img)
        if self.eval_mode:
            return index, x_raw, x_raw, x_raw, int(self.labels[index])
        x_o = self.augmenter.augment(img)
        x_t = self.augmenter.augment(img)
        return index, x_raw, x_o, x_t, int(self.labels[index])


def _download_file(urls: str | list[str], dest: Path, timeout: int = 30) -> Path:
    """Download a file atomically with mirror fallback and progress reporting.

    Args:
        urls: Single URL or ordered list of mirror URLs to attempt.
        dest: Destination file path on disk.
        timeout: Socket timeout in seconds per mirror attempt.

    Returns:
        Path to the downloaded file.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    url_list = [urls] if isinstance(urls, str) else list(urls)
    last_err: Optional[Exception] = None
    tmp_dest = dest.with_name(dest.name + ".tmp")

    for url in url_list:
        try:
            print(f"[Download] Fetching {dest.name} from {url} ...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_dest.open("wb") as out:
                total = int(resp.headers.get("Content-Length", 0))
                downloaded = 0
                next_pct = 20
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int(100 * downloaded / total)
                        if pct >= next_pct:
                            print(
                                f"  -> {pct}% ({downloaded / 1e6:.1f} / {total / 1e6:.1f} MB)",
                                flush=True,
                            )
                            next_pct += 20
            tmp_dest.replace(dest)
            print(f"[Download] Done: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
            return dest
        except Exception as exc:
            last_err = exc
            if tmp_dest.exists():
                tmp_dest.unlink()
            print(f"[Download] Mirror failed ({exc}), trying next mirror...", flush=True)

    raise RuntimeError(f"Failed to download {dest.name} from all mirrors: {last_err}")


def _load_cifar10(data_root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Download and parse CIFAR-10 (train + test = 60,000 samples) using stdlib.

    Args:
        data_root: Directory for caching archive and extracted batches.

    Returns:
        Tuple ``(images, labels)`` with shapes ``(60000, 3, 32, 32)`` and ``(60000,)``.
    """
    urls = [
        "https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz",
        "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
        "https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-python.tar.gz",
    ]
    archive = _download_file(urls, data_root / "cifar-10-python.tar.gz")
    extract_dir = data_root / "cifar-10-batches-py"
    if not (extract_dir / "data_batch_1").exists():
        print("[Extract] Extracting cifar-10-python.tar.gz ...", flush=True)
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(path=data_root)

    batch_files = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
    all_images: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for fname in batch_files:
        with (extract_dir / fname).open("rb") as handle:
            entry = pickle.load(handle, encoding="bytes")
        imgs = entry[b"data"].reshape(-1, 3, 32, 32)
        lbls = np.asarray(entry[b"labels"], dtype=np.int64)
        all_images.append(imgs)
        all_labels.append(lbls)

    return np.concatenate(all_images, axis=0), np.concatenate(all_labels, axis=0)


def _load_svhn(data_root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Download and parse SVHN test split (26,032 samples) using ``scipy.io``.

    Args:
        data_root: Directory for caching ``test_32x32.mat``.

    Returns:
        Tuple ``(images, labels)`` with shapes ``(26032, 3, 32, 32)`` and ``(26032,)``.
    """
    url = "http://ufldl.stanford.edu/housenumbers/test_32x32.mat"
    mat_path = _download_file(url, data_root / "svhn" / "test_32x32.mat")
    mat = scipy.io.loadmat(str(mat_path))
    # Original X shape is (32, 32, 3, N) -> transpose to (N, 3, 32, 32).
    images = np.transpose(mat["X"], (3, 2, 0, 1)).astype(np.uint8)
    # In SVHN, digit '0' is encoded as label 10 -> map 10 -> 0.
    labels = (mat["y"].reshape(-1).astype(np.int64)) % 10
    return images, labels


def _load_fashion_mnist(data_root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Download and parse Fashion-MNIST (70,000 samples) resized to 3x32x32.

    Args:
        data_root: Directory for caching IDX ``.gz`` files.

    Returns:
        Tuple ``(images, labels)`` with shapes ``(70000, 3, 32, 32)`` and ``(70000,)``.
    """
    base_url = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"
    files = {
        "train_img": "train-images-idx3-ubyte.gz",
        "train_lbl": "train-labels-idx1-ubyte.gz",
        "test_img": "t10k-images-idx3-ubyte.gz",
        "test_lbl": "t10k-labels-idx1-ubyte.gz",
    }
    fdir = data_root / "fashion_mnist"
    paths = {k: _download_file(base_url + v, fdir / v) for k, v in files.items()}

    def _read_idx_images(path: Path) -> np.ndarray:
        with gzip.open(path, "rb") as handle:
            buf = np.frombuffer(handle.read(), dtype=np.uint8, offset=16)
        return buf.reshape(-1, 1, 28, 28)

    def _read_idx_labels(path: Path) -> np.ndarray:
        with gzip.open(path, "rb") as handle:
            return np.frombuffer(handle.read(), dtype=np.uint8, offset=8).astype(np.int64)

    imgs_28 = np.concatenate(
        [_read_idx_images(paths["train_img"]), _read_idx_images(paths["test_img"])],
        axis=0,
    )
    lbls = np.concatenate(
        [_read_idx_labels(paths["train_lbl"]), _read_idx_labels(paths["test_lbl"])],
        axis=0,
    )
    # Resize 28x28 -> 32x32 and replicate to 3 channels.
    imgs_t = torch.from_numpy(imgs_28).float()
    imgs_32 = F.interpolate(imgs_t, size=(32, 32), mode="bilinear", align_corners=False)
    imgs_rgb = imgs_32.repeat(1, 3, 1, 1).clamp(0.0, 255.0).to(torch.uint8).numpy()
    return imgs_rgb, lbls


def get_dataloaders(
    config: ExperimentConfig,
    subset_size: Optional[int] = None,
) -> tuple[DataLoader, DataLoader, int]:
    """Build training and evaluation DataLoaders using pure Python/SciPy/PyTorch.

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
    name = config.dataset.lower()

    if name == "cifar10":
        images, labels = _load_cifar10(data_root)
        augmenter = SimCLRAugmenter(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2023, 0.1994, 0.2010),
            image_size=32,
            allow_hflip=True,
        )
    elif name == "svhn":
        images, labels = _load_svhn(data_root)
        augmenter = SimCLRAugmenter(
            mean=(0.4377, 0.4438, 0.4728),
            std=(0.1980, 0.2010, 0.1970),
            image_size=32,
            allow_hflip=False,
        )
    elif name == "fashion_mnist":
        images, labels = _load_fashion_mnist(data_root)
        augmenter = SimCLRAugmenter(
            mean=(0.2860, 0.2860, 0.2860),
            std=(0.3530, 0.3530, 0.3530),
            image_size=32,
            allow_hflip=True,
        )
    else:
        raise ValueError(f"Unsupported dataset: {config.dataset}")

    if subset_size is not None and subset_size < len(labels):
        rng = np.random.default_rng(config.seed)
        indices = rng.choice(len(labels), size=subset_size, replace=False)
        images = images[indices]
        labels = labels[indices]

    train_ds = IndexedTwoViewDataset(images, labels, augmenter, eval_mode=False)
    eval_ds = IndexedTwoViewDataset(images, labels, augmenter, eval_mode=True)
    num_samples = len(train_ds)
    pin_memory = torch.cuda.is_available()

    generator = torch.Generator()
    generator.manual_seed(config.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=min(config.batch_size, num_samples),
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        drop_last=num_samples >= config.batch_size,
        persistent_workers=config.num_workers > 0,
        generator=generator,
    )
    eval_loader = DataLoader(
        eval_ds,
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

    run_id = os.environ.get("WANDB_RUN_ID") or config.run_name
    return wandb.init(
        project=config.wandb_project,
        id=run_id,
        name=config.run_name,
        group=config.wandb_group,
        tags=[config.dataset, config.method],
        config=config.to_dict(),
        resume="allow",
    )
