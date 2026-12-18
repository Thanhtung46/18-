"""From-scratch PyTorch implementation of LFSS (Learning from Sample Stability).

Implements the ResNet-18 (32x32) backbone, asymmetric three-branch architecture
(online f_o, target f_t, predecessor f_p, predictor head h), all three objective
terms (L_S, L_I, L_C), and the two-stage training loop from:
    Zhixin Li, Yuheng Jia, Hui Liu, Junhui Hou.
    "Learning from Sample Stability for Deep Clustering", ICML 2025.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader

from src.metrics import (
    bin_stability_accuracy,
    compute_sample_stability,
    evaluate_clustering,
)
from src.utils import (
    ExperimentConfig,
    adjust_cosine_lr,
    get_device,
    init_wandb_run,
    save_json,
    set_seed,
)


class BasicBlock(nn.Module):
    """Standard residual block for ResNet-18 implemented from scratch in PyTorch.

    Args:
        in_channels: Number of input feature channels.
        out_channels: Number of output feature channels.
        stride: Spatial stride for the first convolution (1 or 2).
    """

    expansion: int = 1

    def __init__(
        self, in_channels: int, out_channels: int, stride: int = 1
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply residual block transformation.

        Args:
            x: Input tensor of shape ``(B, C_in, H, W)``.

        Returns:
            Output tensor of shape ``(B, C_out, H', W')``.
        """
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class ResNet18CIFAR(nn.Module):
    """ResNet-18 backbone adapted for 32x32 images (Appendix D of LFSS).

    Replaces the 7x7 stride-2 stem and initial max-pooling layer with a 3x3
    stride-1 convolution, followed by a 2-layer MLP projector producing
    ``feature_dim``-dimensional embeddings (256 in Appendix D).

    Args:
        feature_dim: Dimension of output representations (default 256).
        hidden_dim: Hidden layer width of the projection MLP (default 512).
    """

    def __init__(self, feature_dim: int = 256, hidden_dim: int = 512) -> None:
        super().__init__()
        self.in_channels = 64

        # Modified stem for 32x32 images (Appendix D: 3x3 conv, no max-pool).
        self.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(64, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(128, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(256, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(512, num_blocks=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.projector = nn.Sequential(
            nn.Linear(512, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_dim, bias=True),
        )

    def _make_layer(
        self, out_channels: int, num_blocks: int, stride: int
    ) -> nn.Sequential:
        """Build a sequential residual stage.

        Args:
            out_channels: Channel count for blocks in this stage.
            num_blocks: Number of residual blocks (2 per stage for ResNet-18).
            stride: Downsampling stride for the first block.

        Returns:
            ``nn.Sequential`` containing the residual blocks.
        """
        strides = [stride] + [1] * (num_blocks - 1)
        layers: list[nn.Module] = []
        for s in strides:
            layers.append(BasicBlock(self.in_channels, out_channels, stride=s))
            self.in_channels = out_channels * BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract projected representations from input images.

        Args:
            x: Batch of RGB images, shape ``(B, 3, 32, 32)``.

        Returns:
            Projected representation tensor of shape ``(B, feature_dim)``.
        """
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)  # (B, 64, 32, 32)
        out = self.layer1(out)  # (B, 64, 32, 32)
        out = self.layer2(out)  # (B, 128, 16, 16)
        out = self.layer3(out)  # (B, 256, 8, 8)
        out = self.layer4(out)  # (B, 512, 4, 4)
        out = self.avgpool(out).flatten(1)  # (B, 512)
        return self.projector(out)  # (B, feature_dim)


class PredictionHead(nn.Module):
    """Two-layer MLP predictor head h used in self-distillation (Section 4).

    Args:
        feature_dim: Input and output embedding dimension (default 256).
        hidden_dim: Intermediate hidden dimension (default 512).
    """

    def __init__(self, feature_dim: int = 256, hidden_dim: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_dim, bias=True),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Map online representation to predicted target representation.

        Args:
            z: Online embedding tensor of shape ``(B, D)``.

        Returns:
            Predicted embedding tensor of shape ``(B, D)``.
        """
        return self.net(z)


class LFSSModel(nn.Module):
    """Asymmetric three-branch network for LFSS (Figure 3 of the paper).

    Maintains:
        - ``online_net`` (f_o) and ``predictor`` (h): updated via backpropagation.
        - ``target_net`` (f_t): momentum-updated from f_o with stop-gradient.
        - ``predecessor_net`` (f_p): copied from f_t at the end of each epoch
          with stop-gradient to measure sample stability across consecutive epochs.

    Args:
        feature_dim: Representation dimension D (default 256).
        hidden_dim: Hidden dimension for projector/predictor MLPs (default 512).
    """

    def __init__(self, feature_dim: int = 256, hidden_dim: int = 512) -> None:
        super().__init__()
        self.online_net = ResNet18CIFAR(feature_dim=feature_dim, hidden_dim=hidden_dim)
        self.predictor = PredictionHead(feature_dim=feature_dim, hidden_dim=hidden_dim)

        self.target_net = copy.deepcopy(self.online_net)
        self.predecessor_net = copy.deepcopy(self.target_net)

        # Apply stop-gradient to both f_t and f_p (Section 4).
        for param in self.target_net.parameters():
            param.requires_grad = False
        for param in self.predecessor_net.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def update_target_network(self, decay: float) -> None:
        """Update target network parameters via exponential moving average.

        Implements ``theta_t = m * theta_t + (1 - m) * theta_o`` (Section 4).

        Args:
            decay: Momentum decay rate ``m`` in ``[0, 1]``.
        """
        for param_o, param_t in zip(
            self.online_net.parameters(), self.target_net.parameters()
        ):
            param_t.data.mul_(decay).add_(param_o.data, alpha=1.0 - decay)

    @torch.no_grad()
    def update_predecessor_network(self) -> None:
        """Copy current target network weights into the predecessor network f_p.

        Implements ``f_p <- f_t`` at the end of each epoch (Algorithm 1, line 12).
        """
        self.predecessor_net.load_state_dict(self.target_net.state_dict())

    def forward(
        self,
        x_o: torch.Tensor,
        x_t: torch.Tensor,
        sigma: float = 0.001,
        use_noise: bool = True,
        compute_predecessor: bool = True,
    ) -> dict[str, Optional[torch.Tensor]]:
        """Run a forward pass across online, target, and optional predecessor branches.

        Args:
            x_o: First augmented view fed to f_o and f_p, shape ``(B, 3, 32, 32)``.
            x_t: Second augmented view fed to f_t, shape ``(B, 3, 32, 32)``.
            sigma: Gaussian noise intensity for self-distillation (Eq. 9).
            use_noise: Whether to inject Gaussian noise before predictor h.
            compute_predecessor: Whether to run ``predecessor_net(x_o)`` (skipped
                when not required by ``L_I`` to reduce GPU overhead).

        Returns:
            Dictionary containing ``z_o``, ``pred_o``, ``z_t`` (shape ``(B, D)``),
            and ``z_p`` (shape ``(B, D)`` or ``None``).
        """
        z_o = self.online_net(x_o)  # (B, D)
        if use_noise and sigma > 0.0:
            noise = torch.randn_like(z_o) * sigma
            pred_o = self.predictor(z_o + noise)  # (B, D)
        else:
            pred_o = self.predictor(z_o)  # (B, D)

        with torch.no_grad():
            z_t = self.target_net(x_t)  # (B, D)
            z_p = self.predecessor_net(x_o) if compute_predecessor else None

        return {"z_o": z_o, "pred_o": pred_o, "z_t": z_t, "z_p": z_p}


def self_distillation_loss(
    z_t: torch.Tensor, pred_o: torch.Tensor
) -> torch.Tensor:
    """Compute self-distillation with noise loss L_S.

    Implements Eq. (9) (and Eq. 3 when noise is disabled):
        L_S = (1 / N) * sum_i (2 - 2 * sim(f_t(x_i^t), h(f_o(x_i^o) + sigma * xi)))

    Args:
        z_t: Target representations ``f_t(x_i^t)``, shape ``(B, D)``.
        pred_o: Predicted online representations ``h(...)``, shape ``(B, D)``.

    Returns:
        Scalar loss tensor.
    """
    z_t_norm = F.normalize(z_t.detach(), dim=1)
    pred_norm = F.normalize(pred_o, dim=1)
    cos_sim = torch.sum(z_t_norm * pred_norm, dim=1)  # (B,)
    return torch.mean(2.0 - 2.0 * cos_sim)


def instance_lfss_loss(
    z_o: torch.Tensor, z_ref: torch.Tensor, temperature: float = 0.5
) -> torch.Tensor:
    """Compute instance-level LFSS contrastive loss L_I.

    Implements Eq. (4) using standard numerically stable InfoNCE / NT-Xent
    cross-entropy where ``(z_o[i], z_ref[i])`` is the positive pair (same sample
    across consecutive epochs when ``z_ref = f_p(x_i^o)``) and ``(z_o[i], z_ref[k])``
    for ``k != i`` are negative pairs.

    Args:
        z_o: Online representations ``f_o(x_i^o)``, shape ``(B, D)``.
        z_ref: Reference representations (``f_p(x_i^o)`` in LFSS, or ``f_t(x_i^t)``
            in the ablation without predecessor network), shape ``(B, D)``.
        temperature: Softmax temperature parameter ``tau`` (default 0.5).

    Returns:
        Scalar loss tensor.
    """
    z_o_norm = F.normalize(z_o, dim=1)  # (B, D)
    z_ref_norm = F.normalize(z_ref.detach(), dim=1)  # (B, D)
    logits = torch.matmul(z_o_norm, z_ref_norm.T) / temperature  # (B, B)
    targets = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, targets)


def select_stable_samples(
    stability: np.ndarray, unstable_ratio: float = 0.1
) -> np.ndarray:
    """Identify the boolean mask of stable samples by excluding the most unstable.

    Implements Eq. (6):
        N_s = floor(N * (1 - delta)),
        S = argsort(sim(f_t(x_i), f_p(x_i)))[-N_s:]

    Args:
        stability: Per-sample stability scores of shape ``(N,)``.
        unstable_ratio: Fraction ``delta`` in ``[0, 1]`` to exclude (default 0.1).

    Returns:
        Boolean array of shape ``(N,)`` where ``True`` marks samples in ``S``.
    """
    num_samples = len(stability)
    num_stable = max(1, int(np.floor(num_samples * (1.0 - unstable_ratio))))
    stable_indices = np.argsort(stability)[-num_stable:]
    mask = np.zeros(num_samples, dtype=bool)
    mask[stable_indices] = True
    return mask


def select_random_samples(
    num_samples: int, unstable_ratio: float = 0.1, seed: int = 42
) -> np.ndarray:
    """Randomly exclude a ``delta`` fraction of samples (custom ablation baseline).

    Used to verify whether cluster-level gains in Eq. (7) stem from sample
    stability guidance rather than random sample dropout regularization.

    Args:
        num_samples: Total dataset size ``N``.
        unstable_ratio: Fraction ``delta`` in ``[0, 1]`` to mask out randomly.
        seed: Deterministic random seed for reproducibility.

    Returns:
        Boolean array of shape ``(N,)`` where ``True`` marks retained samples.
    """
    num_keep = max(1, int(np.floor(num_samples * (1.0 - unstable_ratio))))
    rng = np.random.default_rng(seed)
    keep_indices = rng.choice(num_samples, size=num_keep, replace=False)
    mask = np.zeros(num_samples, dtype=bool)
    mask[keep_indices] = True
    return mask


def compute_cluster_centers(
    embeddings: torch.Tensor,
    cluster_ids: torch.Tensor,
    stable_mask: Optional[torch.Tensor],
    num_clusters: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute L2-normalized cluster centers within a mini-batch.

    Implements Eq. (5) (when ``stable_mask is None``) and Eq. (7) (using the
    intersection ``C_i intersect S`` to exclude unstable samples from cluster
    center estimation).

    Args:
        embeddings: Feature representations of shape ``(B, D)``.
        cluster_ids: Global K-means cluster assignments of shape ``(B,)``.
        stable_mask: Optional boolean tensor of shape ``(B,)`` indicating membership
            in stable set ``S``.
        num_clusters: Total number of clusters ``K``.

    Returns:
        Tuple ``(centers, active_mask)`` where ``centers`` has shape ``(K, D)``
        and ``active_mask`` is a boolean tensor of shape ``(K,)`` marking clusters
        with at least one valid sample in the current batch.
    """
    device = embeddings.device
    feat_dim = embeddings.size(1)
    centers = torch.zeros((num_clusters, feat_dim), device=device, dtype=embeddings.dtype)
    active_mask = torch.zeros(num_clusters, device=device, dtype=torch.bool)

    for k in range(num_clusters):
        in_cluster = cluster_ids == k
        if stable_mask is not None:
            in_cluster = in_cluster & stable_mask
        if torch.any(in_cluster):
            summed = embeddings[in_cluster].sum(dim=0)
            centers[k] = F.normalize(summed.unsqueeze(0), dim=1).squeeze(0)
            active_mask[k] = True

    return centers, active_mask


def cluster_lfss_loss(
    z_o: torch.Tensor,
    z_t: torch.Tensor,
    cluster_ids: torch.Tensor,
    stable_mask: Optional[torch.Tensor],
    num_clusters: int,
    temperature: float = 0.5,
) -> torch.Tensor:
    """Compute cluster-level LFSS contrastive loss L_C.

    Implements Eq. (7) and Eq. (8): treats online and target centers of the same
    cluster ``(c_i^o, c_i^t)`` as positive pairs and centers of different clusters
    ``(c_i^o, c_k^t)`` as negative pairs.

    Args:
        z_o: Online representations ``f_o(x_i^o)``, shape ``(B, D)``.
        z_t: Target representations ``f_t(x_i^t)``, shape ``(B, D)``.
        cluster_ids: Global cluster assignments for batch samples, shape ``(B,)``.
        stable_mask: Optional boolean mask of stable samples in the batch, shape ``(B,)``.
        num_clusters: Number of clusters ``K``.
        temperature: Contrastive temperature ``tau`` (default 0.5).

    Returns:
        Scalar cluster-level contrastive loss tensor.
    """
    centers_o, active_o = compute_cluster_centers(
        z_o, cluster_ids, stable_mask, num_clusters
    )
    centers_t, active_t = compute_cluster_centers(
        z_t.detach(), cluster_ids, stable_mask, num_clusters
    )
    active = active_o & active_t
    num_active = int(active.sum().item())
    if num_active < 2:
        return torch.zeros((), device=z_o.device, dtype=z_o.dtype)

    c_o = centers_o[active]  # (K_act, D)
    c_t = centers_t[active]  # (K_act, D)
    logits = torch.matmul(c_o, c_t.T) / temperature  # (K_act, K_act)
    targets = torch.arange(num_active, device=z_o.device)
    return F.cross_entropy(logits, targets)


class LFSSTrainer:
    """Two-stage trainer supporting LFSS, BYOL baseline, and all ablation variants.

    Implements Algorithm 1 of the LFSS paper with optional mixed-precision (AMP),
    checkpoint resume, periodic stability snapshots, and W&B tracking.

    Args:
        config: ``ExperimentConfig`` specifying hyper-parameters and flags.
        device: Optional target device; defaults to CUDA > MPS > CPU.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        device: Optional[torch.device] = None,
    ) -> None:
        self.config = config
        self.device = device if device is not None else get_device()
        set_seed(config.seed)

        self.model = LFSSModel(
            feature_dim=config.feature_dim,
            hidden_dim=config.hidden_dim,
        ).to(self.device)

        param_groups = [
            {"params": self.model.online_net.parameters(), "lr": config.lr, "name": "backbone"},
            {
                "params": self.model.predictor.parameters(),
                "lr": config.lr * config.predictor_lr_mult,
                "name": "predictor",
            },
        ]
        self.optimizer = torch.optim.SGD(
            param_groups,
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
        self.use_amp = bool(config.use_amp and self.device.type == "cuda")
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

    @torch.no_grad()
    def extract_features(
        self, eval_loader: DataLoader, compute_predecessor: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract raw-image target and optional predecessor representations.

        Args:
            eval_loader: Deterministic DataLoader returning ``(idx, x_raw, x_o, x_t, y)``.
            compute_predecessor: Whether to also compute ``predecessor_net(x_raw)``.

        Returns:
            Tuple ``(z_target, z_pred, labels)`` with shapes ``(N, D)``, ``(N, D)``, ``(N,)``.
        """
        self.model.eval()
        num_samples = len(eval_loader.dataset)
        feat_dim = self.config.feature_dim

        z_target = np.zeros((num_samples, feat_dim), dtype=np.float32)
        z_pred = np.zeros((num_samples, feat_dim), dtype=np.float32)
        labels = np.zeros(num_samples, dtype=np.int64)

        for indices, x_raw, _x_o, _x_t, y in eval_loader:
            x_raw = x_raw.to(self.device, non_blocking=True)
            idx_np = indices.numpy()
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                ft_out = self.model.target_net(x_raw)
                fp_out = (
                    self.model.predecessor_net(x_raw) if compute_predecessor else None
                )
            z_target[idx_np] = ft_out.float().cpu().numpy()
            if fp_out is not None:
                z_pred[idx_np] = fp_out.float().cpu().numpy()
            labels[idx_np] = y.numpy()

        return z_target, z_pred, labels

    def save_checkpoint(
        self,
        path: Path | str,
        epoch: int,
        history: list[dict[str, Any]],
    ) -> None:
        """Persist model weights, optimizer state, and training history.

        Args:
            path: Destination ``.pt`` checkpoint file path.
            epoch: Latest completed 1-based epoch.
            history: List of per-epoch metric dictionaries.
        """
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "config": self.config.to_dict(),
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scaler_state_dict": self.scaler.state_dict(),
                "history": history,
            },
            ckpt_path,
        )

    def load_checkpoint(self, path: Path | str) -> tuple[int, list[dict[str, Any]]]:
        """Restore model, optimizer, and history from a saved checkpoint.

        Args:
            path: Path to an existing ``.pt`` checkpoint file.

        Returns:
            Tuple ``(last_epoch, history)``.
        """
        ckpt = torch.load(Path(path), map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scaler_state_dict" in ckpt and self.use_amp:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        return int(ckpt.get("epoch", 0)), list(ckpt.get("history", []))

    def train(
        self,
        train_loader: DataLoader,
        eval_loader: DataLoader,
        resume: bool = True,
        snapshot_epochs: Optional[list[int]] = None,
        verbose: bool = True,
        on_epoch_end: Optional[
            Callable[[dict[str, Any], list[dict[str, Any]]], None]
        ] = None,
    ) -> dict[str, Any]:
        """Execute the full LFSS training loop and final 10-trial K-means evaluation.

        Args:
            train_loader: Shuffled DataLoader for training batches.
            eval_loader: Deterministic DataLoader for global K-means and evaluation.
            resume: Whether to resume from an existing checkpoint if found.
            snapshot_epochs: Optional list of epochs at which to store stability arrays
                (for reproducing Observation 1, Table 1, and Table 5).
            verbose: Print per-epoch loss, timing, ETA, and periodic metrics.
            on_epoch_end: Optional callback ``fn(record, history)`` invoked after
                each epoch for live notebook visualization/monitoring.

        Returns:
            Summary dictionary containing config, training history, final 10-trial
            metrics, stability bin curves, and checkpoint paths.
        """
        cfg = self.config
        out_dir = Path(cfg.output_dir) / cfg.run_name
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / "latest.pt"

        start_epoch = 1
        history: list[dict[str, Any]] = []
        if resume and ckpt_path.exists():
            last_ep, history = self.load_checkpoint(ckpt_path)
            start_epoch = last_ep + 1

        wandb_run = init_wandb_run(cfg)
        steps_per_epoch = max(len(train_loader), 1)
        total_steps = cfg.epochs * steps_per_epoch
        global_step = (start_epoch - 1) * steps_per_epoch

        stability_snapshots: dict[int, np.ndarray] = {}
        bin_curves: dict[int, dict[str, list[float]]] = {}
        snap_set = set(snapshot_epochs or [])
        prev_centroids: Optional[np.ndarray] = None
        need_fp_in_batch = bool(cfg.use_instance_loss and cfg.use_predecessor)
        recent_epoch_secs: list[float] = []

        for epoch in range(start_epoch, cfg.epochs + 1):
            t0 = time.perf_counter()
            cluster_ids_all: Optional[np.ndarray] = None
            stable_mask_all: Optional[np.ndarray] = None

            # After warm-up eta, run global K-means and filter stable samples (Algorithm 1).
            if cfg.use_cluster_loss and epoch > cfg.warmup_epochs:
                need_fp_for_mask = bool(
                    cfg.use_predecessor and cfg.masking_mode == "stability"
                )
                z_t_all, z_p_all, _labels = self.extract_features(
                    eval_loader, compute_predecessor=need_fp_for_mask
                )
                norms = np.linalg.norm(z_t_all, axis=1, keepdims=True)
                z_t_unit = z_t_all / np.clip(norms, a_min=1e-12, a_max=None)

                # Warm-start K-means from previous epoch centroids for ~8x speedup.
                if prev_centroids is None:
                    km = KMeans(
                        n_clusters=cfg.num_clusters,
                        n_init=10,
                        random_state=cfg.seed + epoch,
                    )
                else:
                    km = KMeans(
                        n_clusters=cfg.num_clusters,
                        init=prev_centroids,
                        n_init=1,
                        random_state=cfg.seed + epoch,
                    )
                cluster_ids_all = km.fit_predict(z_t_unit)
                prev_centroids = km.cluster_centers_

                if cfg.masking_mode == "random":
                    stable_mask_all = select_random_samples(
                        len(z_t_all), cfg.delta, seed=cfg.seed + epoch
                    )
                elif cfg.use_predecessor:
                    stab_all = compute_sample_stability(z_t_all, z_p_all)
                    stable_mask_all = select_stable_samples(stab_all, cfg.delta)

            # Keep all branches in train mode so target/predecessor BatchNorm uses
            # live batch statistics (required by BYOL/LFSS to prevent collapse);
            # stop-gradient is enforced via torch.no_grad() and requires_grad=False.
            self.model.train()

            ep_total = 0.0
            ep_ls = 0.0
            ep_li = 0.0
            ep_lc = 0.0
            num_batches = 0

            for indices, _x_raw, x_o, x_t, _y in train_loader:
                current_lr = adjust_cosine_lr(
                    self.optimizer,
                    step=global_step,
                    total_steps=total_steps,
                    base_lr=cfg.lr,
                    min_lr=cfg.min_lr,
                    predictor_lr_mult=cfg.predictor_lr_mult,
                )
                global_step += 1

                x_o = x_o.to(self.device, non_blocking=True)
                x_t = x_t.to(self.device, non_blocking=True)

                self.optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    outputs = self.model(
                        x_o,
                        x_t,
                        sigma=cfg.sigma,
                        use_noise=cfg.use_noise,
                        compute_predecessor=need_fp_in_batch,
                    )
                    loss_s = self_distillation_loss(outputs["z_t"], outputs["pred_o"])

                    if cfg.use_instance_loss:
                        z_ref = (
                            outputs["z_p"] if cfg.use_predecessor else outputs["z_t"]
                        )
                        loss_i = instance_lfss_loss(
                            outputs["z_o"], z_ref, temperature=cfg.temperature
                        )
                    else:
                        loss_i = torch.zeros((), device=self.device)

                    if (
                        cfg.use_cluster_loss
                        and epoch > cfg.warmup_epochs
                        and cluster_ids_all is not None
                    ):
                        idx_np = indices.numpy()
                        batch_clusters = torch.as_tensor(
                            cluster_ids_all[idx_np],
                            device=self.device,
                            dtype=torch.long,
                        )
                        batch_stable = (
                            torch.as_tensor(
                                stable_mask_all[idx_np],
                                device=self.device,
                                dtype=torch.bool,
                            )
                            if stable_mask_all is not None
                            else None
                        )
                        loss_c = cluster_lfss_loss(
                            outputs["z_o"],
                            outputs["z_t"],
                            batch_clusters,
                            batch_stable,
                            num_clusters=cfg.num_clusters,
                            temperature=cfg.temperature,
                        )
                    else:
                        loss_c = torch.zeros((), device=self.device)

                    # Eq. (10): L = L_S + lambda * (L_I + L_C)
                    loss = loss_s + cfg.lam * (loss_i + loss_c)

                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()

                # Momentum update f_t <- m*f_t + (1-m)*f_o
                self.model.update_target_network(cfg.ema_decay)

                ep_total += float(loss.item())
                ep_ls += float(loss_s.item())
                ep_li += float(loss_i.item())
                ep_lc += float(loss_c.item())
                num_batches += 1

            # End-of-epoch predecessor update f_p <- f_t (Algorithm 1, line 12)
            # First record stability snapshots before overwriting f_p.
            need_eval = (
                (epoch % cfg.eval_interval == 0)
                or (epoch == cfg.epochs)
                or (epoch in snap_set)
            )
            record: dict[str, Any] = {
                "epoch": epoch,
                "lr": current_lr if num_batches > 0 else cfg.lr,
                "loss_total": ep_total / max(num_batches, 1),
                "loss_S": ep_ls / max(num_batches, 1),
                "loss_I": ep_li / max(num_batches, 1),
                "loss_C": ep_lc / max(num_batches, 1),
            }

            if need_eval:
                z_t_eval, z_p_eval, y_eval = self.extract_features(eval_loader)
                eval_res = evaluate_clustering(
                    z_t_eval,
                    y_eval,
                    num_clusters=cfg.num_clusters,
                    n_trials=10 if epoch == cfg.epochs else 3,
                    seed=cfg.seed,
                )
                stab_eval = compute_sample_stability(z_t_eval, z_p_eval)
                record["NMI"] = eval_res["NMI_mean"]
                record["ACC"] = eval_res["ACC_mean"]
                record["ARI"] = eval_res["ARI_mean"]
                record["stability_mean"] = float(np.mean(stab_eval))

                if epoch in snap_set or epoch == cfg.epochs:
                    stability_snapshots[epoch] = stab_eval
                    bin_curves[epoch] = bin_stability_accuracy(
                        stab_eval, y_eval, eval_res["predictions"], n_bins=10
                    )

            self.model.update_predecessor_network()
            epoch_sec = time.perf_counter() - t0
            recent_epoch_secs.append(epoch_sec)
            avg_sec = float(np.mean(recent_epoch_secs[-10:]))
            eta_min = (cfg.epochs - epoch) * avg_sec / 60.0
            record["epoch_sec"] = round(epoch_sec, 2)
            record["eta_min"] = round(eta_min, 2)
            history.append(record)

            if wandb_run is not None:
                wandb_run.log(record, step=epoch)

            if epoch % cfg.save_interval == 0 or epoch == cfg.epochs:
                self.save_checkpoint(ckpt_path, epoch, history)

            if on_epoch_end is not None:
                on_epoch_end(record, history)
            elif verbose:
                eval_str = (
                    f" | NMI={record['NMI']:.2f} ACC={record['ACC']:.2f} ARI={record['ARI']:.2f}"
                    if "NMI" in record
                    else ""
                )
                print(
                    f"[{cfg.run_name}] Ep {epoch:03d}/{cfg.epochs} | "
                    f"{epoch_sec:5.1f}s (ETA {eta_min:5.1f}m) | "
                    f"LR={record['lr']:.4f} | "
                    f"Loss={record['loss_total']:.4f} "
                    f"(S={record['loss_S']:.3f}, I={record['loss_I']:.3f}, C={record['loss_C']:.3f})"
                    f"{eval_str}",
                    flush=True,
                )

        # Final 10-trial K-means evaluation at the last epoch (Section 5.2).
        z_t_final, z_p_final, y_final = self.extract_features(eval_loader)
        final_eval = evaluate_clustering(
            z_t_final,
            y_final,
            num_clusters=cfg.num_clusters,
            n_trials=10,
            seed=cfg.seed,
        )
        final_stab = compute_sample_stability(z_t_final, z_p_final)
        final_bins = bin_stability_accuracy(
            final_stab, y_final, final_eval["predictions"], n_bins=10
        )

        # Save stability snapshots as compressed NPZ for notebooks.
        if stability_snapshots:
            np.savez_compressed(
                out_dir / "stability_snapshots.npz",
                **{f"ep_{ep}": arr for ep, arr in stability_snapshots.items()},
            )

        summary: dict[str, Any] = {
            "config": cfg.to_dict(),
            "final_metrics": {
                "NMI_mean": final_eval["NMI_mean"],
                "NMI_std": final_eval["NMI_std"],
                "ACC_mean": final_eval["ACC_mean"],
                "ACC_std": final_eval["ACC_std"],
                "ARI_mean": final_eval["ARI_mean"],
                "ARI_std": final_eval["ARI_std"],
                "NMI_trials": final_eval["NMI_trials"],
                "ACC_trials": final_eval["ACC_trials"],
                "ARI_trials": final_eval["ARI_trials"],
            },
            "final_stability_bins": final_bins,
            "snapshot_bin_curves": {str(k): v for k, v in bin_curves.items()},
            "history": history,
            "checkpoint_path": str(ckpt_path),
        }
        save_json(summary, out_dir / "results.json")

        if wandb_run is not None:
            for key in ("NMI_mean", "NMI_std", "ACC_mean", "ACC_std", "ARI_mean", "ARI_std"):
                wandb_run.summary[f"final/{key}"] = summary["final_metrics"][key]
            wandb_run.finish()

        return summary
