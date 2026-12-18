# Đồ án 3: Phân cụm và Ứng dụng — Nhóm 18

**Môn học:** Khai thác dữ liệu và ứng dụng (Data Mining and Applications)  
**Đơn vị:** Bộ môn Khoa học Máy tính, Trường ĐH Khoa học Tự nhiên — ĐHQG TP.HCM  
**Bài báo lựa chọn:** *Learning from Sample Stability for Deep Clustering (LFSS)* — Zhixin Li, Yuheng Jia, Hui Liu, Junhui Hou (**ICML 2025**, PMLR 267)  
**Báo cáo chi tiết:** [`Report.pdf`](./Report.pdf)  
**Project W&B công khai:** `https://wandb.ai/<wandb-username>/dm-lab3-lfss-group18` *(cập nhật link công khai sau khi chạy Colab)*

---

## 1. Thành viên nhóm & Phân công công việc

| STT | MSSV | Họ và tên | Vai trò & Nhiệm vụ chính | Mức đóng góp |
| :---: | :---: | :--- | :--- | :---: |
| 1 | `24127415` | Nguyễn Tuấn Khanh | Phân tích bài báo (Bối cảnh, Phê bình & Độ phức tạp), cài đặt `src/utils.py` & `src/metrics.py`, chạy Thực nghiệm 2 (Ablation Study & siêu tham số) và Thực nghiệm 3 (SVHN) | `50%` |
| 2 | `24127583` | Nguyễn Thanh Tùng | Phân tích kỹ thuật phương pháp đề xuất (Phần A), tự cài đặt `src/model.py` (`ResNet18CIFAR`, `LFSSModel`, `LFSSTrainer`), chạy Thực nghiệm 1 (CIFAR-10), thiết lập W&B, hoàn thiện `Report.pdf` & `README.md` | `50%` |

---

## 2. Cấu trúc thư mục dự án

```text
18/
├── README.md                              # Chỉ mục dự án, phân công, hướng dẫn chạy & bảng ánh xạ
├── Report.pdf                             # Báo cáo hoàn chỉnh (Phần A + Phần B, LaTeX Times New Roman)
├── requirements.txt                       # Danh sách thư viện và phiên bản cố định
├── .gitignore                             # Quy tắc loại trừ cache, checkpoint nặng, log tạm
├── paper/
│   └── 6351_Learning_from_Sample_Stab.pdf # Bản PDF bài báo gốc (ICML 2025)
├── src/
│   ├── __init__.py                        # Export API chính của gói src
│   ├── model.py                           # Cài đặt từ đầu ResNet18CIFAR, LFSSModel (f_o, f_t, f_p, h), L_S, L_I, L_C, LFSSTrainer
│   ├── utils.py                           # ExperimentConfig, set_seed, SimCLR 2-view DataLoader, Cosine LR, JSON/W&B helper
│   └── metrics.py                         # ACC (Hungarian), NMI, ARI, K-means 10 trials, Sample Stability, độ lệch tương đối, t-test
├── notebooks/
│   ├── marimo/
│   │   ├── 01_main_experiments.py         # marimo: Quan sát 1–2, so sánh chính BYOL vs LFSS (CIFAR-10), Figure 4a, Bảng 5
│   │   ├── 02_ablation_study.py           # marimo: Ablation Study 6 cấu hình (Bảng 4) & độ nhạy siêu tham số delta (Figure 7a)
│   │   └── 03_new_dataset.py              # marimo: Đánh giá tổng quát hóa LFSS trên bộ dữ liệu mới (SVHN)
│   └── colab/                             # 13 notebook Colab độc lập (mỗi file chạy 1 cấu hình + Live Monitor)
│       ├── exp1_01_cifar10_byol.ipynb
│       ├── exp1_02_cifar10_lfss.ipynb
│       ├── exp2_01_ablation_byol.ipynb
│       ├── exp2_02_ablation_only_ls.ipynb
│       ├── exp2_03_ablation_wo_li.ipynb
│       ├── exp2_04_ablation_wo_lc.ipynb
│       ├── exp2_05_ablation_wo_fp.ipynb
│       ├── exp2_06_ablation_lfss.ipynb
│       ├── exp2_07_delta_0p3.ipynb
│       ├── exp2_08_delta_0p5.ipynb
│       ├── exp2_09_custom_random_mask.ipynb
│       ├── exp3_01_svhn_byol.ipynb
│       └── exp3_02_svhn_lfss.ipynb
└── data/                                  # Dữ liệu tải tự động bằng Python/SciPy/PyTorch thuần (không commit lên Git)
```

---

## 3. Bảng ánh xạ Notebook — Colab / Molab — Weights & Biases (W&B)

> **Lưu ý về Molab:** Tại thời điểm thực hiện, nhóm chưa đăng ký được tài khoản cloud **Molab** (`molab.marimo.io`), do đó toàn bộ quá trình huấn luyện GPU được thực thi trên **Google Colab**, log công khai trên **Weights & Biases**, và toàn bộ notebook nộp bài trong `notebooks/` được đóng gói đúng chuẩn **`marimo` (`.py`)** chạy sạch **Run All**.

| Notebook (`marimo`) | Mục đích thực nghiệm | Notebook Colab độc lập | Tên W&B Run | Link W&B Run | Seed |
| :--- | :--- | :--- | :--- | :---: | :---: |
| [`01_main_experiments.py`](./notebooks/marimo/01_main_experiments.py) | CIFAR-10 — Baseline **BYOL** (Bảng 3, 500 ep) | [`exp1_01_cifar10_byol.ipynb`](./notebooks/colab/exp1_01_cifar10_byol.ipynb) | `exp1_cifar10_byol_seed42` | `[Link W&B]` | `42` |
| [`01_main_experiments.py`](./notebooks/marimo/01_main_experiments.py) | CIFAR-10 — Đề xuất **LFSS** (Bảng 3, Fig 1/4a, 500 ep) | [`exp1_02_cifar10_lfss.ipynb`](./notebooks/colab/exp1_02_cifar10_lfss.ipynb) | `exp1_cifar10_lfss_seed42` | `[Link W&B]` | `42` |
| [`02_ablation_study.py`](./notebooks/marimo/02_ablation_study.py) | CIFAR-10 — Ablation `BYOL` (Bảng 4, 250 ep) | [`exp2_01_ablation_byol.ipynb`](./notebooks/colab/exp2_01_ablation_byol.ipynb) | `exp2_ablation_byol_seed42` | `[Link W&B]` | `42` |
| [`02_ablation_study.py`](./notebooks/marimo/02_ablation_study.py) | CIFAR-10 — Ablation `Only L_S` (Bảng 4, 250 ep) | [`exp2_02_ablation_only_ls.ipynb`](./notebooks/colab/exp2_02_ablation_only_ls.ipynb) | `exp2_ablation_only_ls_seed42` | `[Link W&B]` | `42` |
| [`02_ablation_study.py`](./notebooks/marimo/02_ablation_study.py) | CIFAR-10 — Ablation `LFSS w/o L_I` (Bảng 4, 250 ep) | [`exp2_03_ablation_wo_li.ipynb`](./notebooks/colab/exp2_03_ablation_wo_li.ipynb) | `exp2_ablation_wo_li_seed42` | `[Link W&B]` | `42` |
| [`02_ablation_study.py`](./notebooks/marimo/02_ablation_study.py) | CIFAR-10 — Ablation `LFSS w/o L_C` (Bảng 4, 250 ep) | [`exp2_04_ablation_wo_lc.ipynb`](./notebooks/colab/exp2_04_ablation_wo_lc.ipynb) | `exp2_ablation_wo_lc_seed42` | `[Link W&B]` | `42` |
| [`02_ablation_study.py`](./notebooks/marimo/02_ablation_study.py) | CIFAR-10 — Ablation `LFSS w/o predecessor` (Bảng 4, 250 ep) | [`exp2_05_ablation_wo_fp.ipynb`](./notebooks/colab/exp2_05_ablation_wo_fp.ipynb) | `exp2_ablation_wo_fp_seed42` | `[Link W&B]` | `42` |
| [`02_ablation_study.py`](./notebooks/marimo/02_ablation_study.py) | CIFAR-10 — Ablation `LFSS` & $\delta=0.1$ (Bảng 4 / Fig 7a) | [`exp2_06_ablation_lfss.ipynb`](./notebooks/colab/exp2_06_ablation_lfss.ipynb) | `exp2_ablation_lfss_seed42` | `[Link W&B]` | `42` |
| [`02_ablation_study.py`](./notebooks/marimo/02_ablation_study.py) | CIFAR-10 — Siêu tham số $\delta=0.3$ (Fig 7a) | [`exp2_07_delta_0p3.ipynb`](./notebooks/colab/exp2_07_delta_0p3.ipynb) | `exp2_delta_0p3_seed42` | `[Link W&B]` | `42` |
| [`02_ablation_study.py`](./notebooks/marimo/02_ablation_study.py) | CIFAR-10 — Siêu tham số $\delta=0.5$ (Fig 7a) | [`exp2_08_delta_0p5.ipynb`](./notebooks/colab/exp2_08_delta_0p5.ipynb) | `exp2_delta_0p5_seed42` | `[Link W&B]` | `42` |
| [`02_ablation_study.py`](./notebooks/marimo/02_ablation_study.py) | CIFAR-10 — **Ablation tự thiết kế**: Random Masking ($\delta=0.1$) | [`exp2_09_custom_random_mask.ipynb`](./notebooks/colab/exp2_09_custom_random_mask.ipynb) | `exp2_custom_random_mask_seed42` | `[Link W&B]` | `42` |
| [`03_new_dataset.py`](./notebooks/marimo/03_new_dataset.py) | Tập mới **SVHN** — Baseline **BYOL** (250 ep) | [`exp3_01_svhn_byol.ipynb`](./notebooks/colab/exp3_01_svhn_byol.ipynb) | `exp3_svhn_byol_seed42` | `[Link W&B]` | `42` |
| [`03_new_dataset.py`](./notebooks/marimo/03_new_dataset.py) | Tập mới **SVHN** — Đề xuất **LFSS** (250 ep) | [`exp3_02_svhn_lfss.ipynb`](./notebooks/colab/exp3_02_svhn_lfss.ipynb) | `exp3_svhn_lfss_seed42` | `[Link W&B]` | `42` |

- **Kho lưu trữ checkpoint & file `results.json` (Google Drive / Hugging Face):** `[Điền link tải thư mục checkpoints công khai]`
- **Nguồn & phiên bản dữ liệu (tự động tải trong `src/utils.py`):**
  - **CIFAR-10** (train + test = 60,000 ảnh $32\times 32\times 3$, 10 lớp): `cifar-10-python.tar.gz` — [University of Toronto](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz).
  - **SVHN** (tập test = 26,032 ảnh $32\times 32\times 3$, 10 lớp chữ số): `test_32x32.mat` — [Stanford UFLDL](http://ufldl.stanford.edu/housenumbers/test_32x32.mat).

---

## 4. Hướng dẫn cài đặt và chạy mã nguồn

### 4.1. Yêu cầu hệ thống & Cài đặt môi trường (Local)
- **Python:** $\ge 3.9$ (đã kiểm thử trên Python 3.11).
- Tạo môi trường ảo và cài đặt thư viện:
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate          # Windows: .venv\Scripts\activate
  pip install -U pip
  pip install -r requirements.txt
  ```

### 4.2. Chạy và kiểm tra các Notebook `marimo` (`Run All`)
Mỗi notebook có hai chế độ trong biến `EXECUTION_MODE`:
- `"eval_from_checkpoint"` *(mặc định)*: Nạp kết quả `results.json` / `stability_snapshots.npz` từ `checkpoints/` (nếu có) để chạy sạch **Run All** trong vài giây, tự tính lại độ lệch tương đối, kiểm định $t$-test và vẽ toàn bộ biểu đồ.
- `"train"`: Chạy huấn luyện đầy đủ từ đầu (khuyến nghị chạy trên Google Colab GPU).

Mở giao diện tương tác `marimo`:
```bash
marimo edit notebooks/marimo/01_main_experiments.py
```

Hoặc kiểm tra **Run All** toàn bộ 3 notebook:
```bash
marimo export html notebooks/marimo/01_main_experiments.py -o /tmp/01_main_experiments.html
marimo export html notebooks/marimo/02_ablation_study.py -o /tmp/02_ablation_study.html
marimo export html notebooks/marimo/03_new_dataset.py -o /tmp/03_new_dataset.html
```

### 4.3. Huấn luyện trên Google Colab GPU & Theo dõi W&B
1. Mở Google Colab, chọn **Runtime $\to$ Change runtime type $\to$ GPU (T4 / L4 / A100)**.
2. Clone repository và cài `marimo`, `wandb`:
   ```bash
   !git clone https://github.com/Thanhtung46/18-.git /content/18
   %cd /content/18
   !pip install -q marimo wandb
   ```
3. Đăng nhập W&B bằng Colab Secret `WANDB_API_KEY` (hoặc `wandb.login()`), sau đó gọi `LFSSTrainer(cfg).train(..., resume=True)` với `output_dir` trỏ vào Google Drive để tự động lưu checkpoint mỗi 50 epoch.

---

## 5. Tóm tắt cấu hình thực nghiệm chính

| Thành phần | Thiết lập trong mã nguồn (`src/`) | Đối chiếu bài báo gốc (Mục 5.2 & Phụ lục D) |
| :--- | :--- | :--- |
| **Backbone** | `ResNet18CIFAR` (tự cài bằng `torch.nn`, conv1 $3\times 3$, bỏ max-pool đầu, output 256 chiều) | ResNet-18 điều chỉnh cho $32\times 32$, output 256 chiều |
| **Bộ tối ưu & LR** | SGD (`lr=0.05`, `momentum=0.9`, `weight_decay=5e-4`), Cosine Annealing, LR đầu dự đoán $h$ gấp $10\times$ | Giống hệt Phụ lục D |
| **Siêu tham số LFSS** | `batch_size=256`, $\tau=0.5$, $\lambda=0.1$, $\delta=0.1$, $\sigma=0.001$, $m=0.996$ | Giống hệt Mục 5.2 & Phụ lục D |
| **Đánh giá** | K-means trung bình ± độ lệch chuẩn trên **10 lần chạy** (`seed=42..51`), kiểm định $t$-test ($\alpha=0.05$) | Giống hệt Mục 5.2 & Phụ lục F |
| **Độ chính xác số học** | Mixed Precision (`AMP FP16`) trên CUDA để tối ưu thời gian Colab | FP32 trên NVIDIA RTX 4090 |

---

## 6. Trích dẫn bài báo gốc

```bibtex
@inproceedings{li2025lfss,
  title     = {Learning from Sample Stability for Deep Clustering},
  author    = {Li, Zhixin and Jia, Yuheng and Liu, Hui and Hou, Junhui},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {267},
  year      = {2025}
}
```
