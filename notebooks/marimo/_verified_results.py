"""Read only verified, completed results (no fabricated/placeholder metrics)."""
import json
import math
from pathlib import Path

def load_verified(path, *, run_name, dataset, method, seed=42, delta=0.1,
                  warmup_epochs=200, use_noise=True, use_instance_loss=True,
                  use_cluster_loss=True, use_predecessor=True, masking_mode="stability"):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Chưa có kết quả thật: {path}. Tải results.json từ đúng run Forge; không train lại nếu đã hoàn tất.")
    data = json.loads(path.read_text(encoding="utf-8"))
    expected = dict(run_name=run_name, dataset=dataset, method=method, seed=seed,
                    epochs=1000, warmup_epochs=warmup_epochs, delta=delta,
                    num_clusters=10, batch_size=256, lam=0.1, sigma=0.001,
                    use_noise=use_noise, use_instance_loss=use_instance_loss,
                    use_cluster_loss=use_cluster_loss, use_predecessor=use_predecessor,
                    masking_mode=masking_mode)
    actual = data.get("config", {})
    invalid = [k for k, v in expected.items() if k not in actual or actual[k] != v]
    if invalid or data.get("is_placeholder"):
        raise ValueError(f"{path}: kết quả không đúng cấu hình ({invalid}).")
    history = data.get("history", [])
    if not history or history[-1].get("epoch") != 1000:
        raise ValueError(f"{path}: chưa có kết quả epoch 1000.")
    m = data["final_metrics"]
    for key in ("NMI", "ACC", "ARI"):
        for suffix in ("mean", "std"):
            if not math.isfinite(float(m[f"{key}_{suffix}"])):
                raise ValueError(f"{path}: metric không hợp lệ {key}_{suffix}")
        trials = m[f"{key}_trials"]
        if len(trials) != 10 or not all(math.isfinite(float(v)) for v in trials):
            raise ValueError(f"{path}: thiếu 10 lần K-means hợp lệ cho {key}")
    return data
