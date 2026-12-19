import marimo

__generated_with = "0.9.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src import (
        ExperimentConfig,
        LFSSTrainer,
        get_dataloaders,
        paired_ttest,
        set_seed,
    )
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _verified_results import load_verified

    return (
        ExperimentConfig,
        LFSSTrainer,
        PROJECT_ROOT,
        Path,
        get_dataloaders,
        load_verified,
        mo,
        np,
        paired_ttest,
        pd,
        plt,
        set_seed,
    )


@app.cell
def _(mo):
    mo.md(
        r"""
        # Thực nghiệm 3: Đánh giá LFSS trên Bộ dữ liệu mới (SVHN)

        Để kiểm chứng khả năng tổng quát hóa của **LFSS** ngoài các bộ dữ liệu benchmark trong bài báo gốc (CIFAR-10/20, STL-10, ImageNet), chúng tôi thiết kế thực nghiệm bổ sung trên bộ dữ liệu **SVHN** (*Street View House Numbers*, tập test gồm $26{,}032$ ảnh RGB $32\times 32\times 3$, $K=10$ lớp chữ số `0–9`):

        - **Lý do chọn SVHN:** Kích thước ảnh $32\times 32\times 3$ tương thích trực tiếp với mạng trục `ResNet18CIFAR`, nhưng miền ảnh thực tế chứa nhiều chữ số bị mờ, nghiêng, lóa sáng và chữ số nhiễu ở rìa — tạo ra tỷ lệ lớn các mẫu không điển hình (*atypical samples*), rất phù hợp để kiểm chứng giả thuyết về **độ ổn định của mẫu** (*sample stability*).
        - **Điều chỉnh tăng cường dữ liệu:** Tắt phép lật ngang (`RandomHorizontalFlip`) vì lật ngang làm thay đổi ngữ nghĩa của chữ số.
        """
    )
    return


@app.cell
def _(PROJECT_ROOT, mo):
    EXECUTION_MODE = "eval_from_checkpoint"
    DATASET_NAME = "svhn"  # Có thể đổi sang "fashion_mnist" nếu cần so sánh thêm
    USE_WANDB = False
    WANDB_PROJECT = "dm-lab3-lfss-group18"
    NEW_DS_EPOCHS = 1000
    WARMUP_EPOCHS = 200
    SEED = 42

    CKPT_ROOT = PROJECT_ROOT / "checkpoints"
    DATA_ROOT = PROJECT_ROOT / "data"

    mo.md(
        f"**Cấu hình tập dữ liệu mới:** `dataset={DATASET_NAME}`, `MODE={EXECUTION_MODE}`, "
        f"`epochs={NEW_DS_EPOCHS}`, `warmup={WARMUP_EPOCHS}`, `seed={SEED}`."
    )
    return (
        CKPT_ROOT,
        DATASET_NAME,
        DATA_ROOT,
        EXECUTION_MODE,
        NEW_DS_EPOCHS,
        SEED,
        USE_WANDB,
        WANDB_PROJECT,
        WARMUP_EPOCHS,
    )


@app.cell
def _(
    CKPT_ROOT,
    DATASET_NAME,
    DATA_ROOT,
    EXECUTION_MODE,
    ExperimentConfig,
    LFSSTrainer,
    NEW_DS_EPOCHS,
    SEED,
    USE_WANDB,
    WANDB_PROJECT,
    WARMUP_EPOCHS,
    get_dataloaders,
    load_verified,
    mo,
    np,
    set_seed,
):
    set_seed(SEED)

    _byol_cfg = ExperimentConfig(
        dataset=DATASET_NAME,
        method="byol",
        num_clusters=10,
        epochs=NEW_DS_EPOCHS,
        warmup_epochs=NEW_DS_EPOCHS,
        use_noise=False,
        use_instance_loss=False,
        use_cluster_loss=False,
        use_predecessor=False,
        seed=SEED,
        data_dir=str(DATA_ROOT),
        output_dir=str(CKPT_ROOT),
        use_wandb=USE_WANDB,
        wandb_project=WANDB_PROJECT,
        wandb_group="exp3_new_dataset",
        run_name=f"exp3_{DATASET_NAME}_byol_seed{SEED}",
    )

    _lfss_cfg = ExperimentConfig(
        dataset=DATASET_NAME,
        method="lfss",
        num_clusters=10,
        epochs=NEW_DS_EPOCHS,
        warmup_epochs=WARMUP_EPOCHS,
        lam=0.1,
        delta=0.1,
        sigma=0.001,
        use_noise=True,
        use_instance_loss=True,
        use_cluster_loss=True,
        use_predecessor=True,
        seed=SEED,
        data_dir=str(DATA_ROOT),
        output_dir=str(CKPT_ROOT),
        use_wandb=USE_WANDB,
        wandb_project=WANDB_PROJECT,
        wandb_group="exp3_new_dataset",
        run_name=f"exp3_{DATASET_NAME}_lfss_seed{SEED}",
    )

    _byol_file = CKPT_ROOT / _byol_cfg.run_name / "results.json"
    _lfss_file = CKPT_ROOT / _lfss_cfg.run_name / "results.json"

    if EXECUTION_MODE != "eval_from_checkpoint":
        raise ValueError("Chạy notebook Colab/Kaggle để huấn luyện; Marimo chỉ đọc kết quả.")
    new_byol_res = load_verified(_byol_file, run_name=_byol_cfg.run_name,
        dataset=DATASET_NAME, method="byol", seed=SEED, warmup_epochs=NEW_DS_EPOCHS,
        use_noise=False, use_instance_loss=False, use_cluster_loss=False, use_predecessor=False)
    new_lfss_res = load_verified(_lfss_file, run_name=_lfss_cfg.run_name,
        dataset=DATASET_NAME, method="lfss", seed=SEED)
    new_ds_note = "Đã nạp kết quả thật, đúng cấu hình và đủ 1000 epoch."

    mo.md(f"**Trạng thái dữ liệu:** {new_ds_note}")
    return new_byol_res, new_ds_note, new_lfss_res


@app.cell
def _(DATASET_NAME, mo, new_byol_res, new_lfss_res, paired_ttest, pd):
    _rows = []
    for _name, _res in [("BYOL (Baseline)", new_byol_res), ("LFSS (Ours)", new_lfss_res)]:
        _m = _res["final_metrics"]
        _rows.append(
            {
                "Phương pháp": _name,
                "NMI (%)": f"{_m['NMI_mean']:.2f} ± {_m['NMI_std']:.2f}",
                "ACC (%)": f"{_m['ACC_mean']:.2f} ± {_m['ACC_std']:.2f}",
                "ARI (%)": f"{_m['ARI_mean']:.2f} ± {_m['ARI_std']:.2f}",
            }
        )
    new_ds_df = pd.DataFrame(_rows)

    _tt = paired_ttest(
        new_lfss_res["final_metrics"]["ACC_trials"],
        new_byol_res["final_metrics"]["ACC_trials"],
    )
    _gain_acc = (
        new_lfss_res["final_metrics"]["ACC_mean"]
        - new_byol_res["final_metrics"]["ACC_mean"]
    )

    mo.vstack(
        [
            mo.md(f"## Kết quả so sánh BYOL vs LFSS trên {DATASET_NAME.upper()}"),
            mo.ui.table(new_ds_df),
            mo.md(
                f"**Mức cải thiện ACC:** `{_gain_acc:+.2f}%` "
                f"(kiểm định $t$-test: $p = {_tt['p_value']:.2e}$)."
            ),
        ]
    )
    return (new_ds_df,)


@app.cell
def _(DATASET_NAME, mo, new_byol_res, new_lfss_res, plt):
    _fig, _ax = plt.subplots(figsize=(7.2, 4.2))
    _b = new_byol_res["final_stability_bins"]
    _l = new_lfss_res["final_stability_bins"]

    _ax.plot(_b["bin_ids"], _b["bin_accuracies"], marker="o", color="#1f2937", label="BYOL")
    _ax.plot(_l["bin_ids"], _l["bin_accuracies"], marker="s", color="#b91c1c", label="LFSS")
    _ax.set_xlabel("Sample Stability Bins (1 = Bất ổn nhất, 10 = Ổn định nhất)")
    _ax.set_ylabel("Clustering Prediction Accuracy")
    _ax.set_title(f"Kiểm chứng Quan sát 1 & hiệu quả LFSS trên {DATASET_NAME.upper()}")
    _ax.set_xticks(range(1, 11))
    _ax.grid(True, linestyle="--", alpha=0.4)
    _ax.legend()
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(f"## Kiểm chứng Quan sát 1 trên miền dữ liệu mới ({DATASET_NAME.upper()})"),
            _fig,
            mo.md(
                "Đối chiếu các đường cong thực tế để kiểm tra mối liên hệ giữa độ ổn định và độ chính xác. "
                "Không giả định trước tính đơn điệu; mất cân bằng lớp và giả định K-means có thể ảnh hưởng kết quả."
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
