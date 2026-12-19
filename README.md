# Đồ án 3: Phân cụm và Ứng dụng — Nhóm 18

**Môn học:** Khai thác dữ liệu và ứng dụng (Data Mining and Applications)  
**Đơn vị:** Bộ môn Khoa học Máy tính, Trường ĐH Khoa học Tự nhiên — ĐHQG TP.HCM  
**Bài báo lựa chọn:** *Learning from Sample Stability for Deep Clustering (LFSS)* — Zhixin Li, Yuheng Jia, Hui Liu, Junhui Hou (**ICML 2025**, PMLR 267)  
**Báo cáo chi tiết:** [`Report.pdf`](./Report.pdf) — IEEE Conference Format, 12 trang (11 trang nội dung chính)  
**Project W&B/Forge:** [dm-lab3-lfss-group18](https://forge.coreweave.com/wandb/stephent-hcmus/dm-lab3-lfss-group18/table)  
**Model checkpoints:** [Google Drive — LFSS Group 18](https://drive.google.com/drive/folders/1yc_6338B9pZlyQN54BG6hFxrLooephky?usp=drive_link)

---

## 1. Thành viên nhóm & Phân công công việc

| STT | MSSV | Họ và tên | Vai trò & Nhiệm vụ chính | Mức đóng góp |
| :---: | :---: | :--- | :--- | :---: |
| 1 | `24127415` | Nguyễn Tuấn Khanh | Phân tích bài báo (Bối cảnh, Phê bình & Độ phức tạp), cài đặt `src/utils.py` & `src/metrics.py`, chạy Thực nghiệm 2 (Ablation Study & siêu tham số) và Thực nghiệm 3 (SVHN) | `50%` |
| 2 | `24127583` | Nguyễn Thanh Tùng | Phân tích kỹ thuật phương pháp đề xuất (Phần A), tự cài đặt `src/model.py` (`ResNet18CIFAR`, `LFSSModel`, `LFSSTrainer`), chạy Thực nghiệm 1 (CIFAR-10), thiết lập W&B, hoàn thiện `Report.pdf` & `README.md` | `50%` |

---

## 2. Cấu trúc thư mục dự án

```text
18-/
├── README.md                              # Chỉ mục dự án, phân công, hướng dẫn chạy & bảng ánh xạ
├── Report.pdf                             # Báo cáo IEEE Conference, 12 trang (11 trang nội dung chính)
├── checkpoints/                           # 11 JSON kết quả cuối, NPZ stability và manifest; không chứa model weights
├── requirements.txt                       # Danh sách thư viện và ràng buộc phiên bản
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
│   │   ├── 03_new_dataset.py              # marimo: Đánh giá tổng quát hóa LFSS trên bộ dữ liệu mới (SVHN)
│   │   └── _verified_results.py          # Kiểm tra kết quả đầu vào
│   └── colab/                             # 11 notebook độc lập 1,000 epoch (tương thích cả Colab & Kaggle + Live Monitor)
│       ├── 01_exp1_cifar10_byol.ipynb
│       ├── 02_exp1_cifar10_lfss.ipynb
│       ├── 03_exp2_ablation_only_ls.ipynb
│       ├── 04_exp2_ablation_wo_li.ipynb
│       ├── 05_exp2_custom_random_mask.ipynb
│       ├── 06_exp2_ablation_wo_lc.ipynb
│       ├── 07_exp2_ablation_wo_fp.ipynb
│       ├── 08_exp2_delta_0p3.ipynb
│       ├── 09_exp2_delta_0p5.ipynb
│       ├── 10_exp3_svhn_byol.ipynb
│       └── 11_exp3_svhn_lfss.ipynb
└── data/                                  # Tạo tự động khi huấn luyện; không nằm trong ZIP
```

---

## 3. Bảng ánh xạ Notebook — Colab / Molab — Weights & Biases (W&B)

> **Lưu ý về Molab:** Tại thời điểm thực hiện, nhóm chưa đăng ký được tài khoản cloud **Molab** (`molab.marimo.io`), do đó quá trình huấn luyện GPU được thực thi trên **Google Colab/Kaggle**, theo dõi trên **W&B/Forge**. Ba notebook Marimo phân tích artifact final; xem hướng dẫn Run All ở Mục 4.2.

| Notebook (`marimo`) | Mục đích thực nghiệm (1,000 epoch) | Notebook Colab/Kaggle độc lập | Tên W&B Run | Epoch hoàn tất | Seed |
| :--- | :--- | :--- | :--- | :---: | :---: |
| [`01_main_experiments.py`](./notebooks/marimo/01_main_experiments.py) | CIFAR-10 — Baseline **BYOL** *(Bảng 3 + Bảng 4)* | [`01_exp1_cifar10_byol.ipynb`](./notebooks/colab/01_exp1_cifar10_byol.ipynb) | `exp1_cifar10_byol_seed42` | 1000/1000 | `42` |
| [`01_main_experiments.py`](./notebooks/marimo/01_main_experiments.py) | CIFAR-10 — **LFSS** $\delta=0.1$ *(Bảng 3, 4, Fig 1/4a/7a)* | [`02_exp1_cifar10_lfss.ipynb`](./notebooks/colab/02_exp1_cifar10_lfss.ipynb) | `exp1_cifar10_lfss_seed42` | 1000/1000 | `42` |
| [`02_ablation_study.py`](./notebooks/marimo/02_ablation_study.py) | CIFAR-10 — Ablation `Only L_S` *(Bảng 4)* | [`03_exp2_ablation_only_ls.ipynb`](./notebooks/colab/03_exp2_ablation_only_ls.ipynb) | `exp2_ablation_only_ls_seed42` | 1000/1000 | `42` |
| [`02_ablation_study.py`](./notebooks/marimo/02_ablation_study.py) | CIFAR-10 — Ablation `LFSS w/o L_I` *(Bảng 4)* | [`04_exp2_ablation_wo_li.ipynb`](./notebooks/colab/04_exp2_ablation_wo_li.ipynb) | `exp2_ablation_wo_li_seed42` | 1000/1000 | `42` |
| [`02_ablation_study.py`](./notebooks/marimo/02_ablation_study.py) | CIFAR-10 — **Ablation tự thiết kế**: Random Masking ($\delta=0.1$) | [`05_exp2_custom_random_mask.ipynb`](./notebooks/colab/05_exp2_custom_random_mask.ipynb) | `exp2_custom_random_mask_seed42` | 1000/1000 | `42` |
| [`02_ablation_study.py`](./notebooks/marimo/02_ablation_study.py) | CIFAR-10 — Ablation `LFSS w/o L_C` *(Bảng 4)* | [`06_exp2_ablation_wo_lc.ipynb`](./notebooks/colab/06_exp2_ablation_wo_lc.ipynb) | `exp2_ablation_wo_lc_seed42` | 1000/1000 | `42` |
| [`02_ablation_study.py`](./notebooks/marimo/02_ablation_study.py) | CIFAR-10 — Ablation `LFSS w/o predecessor` *(Bảng 4)* | [`07_exp2_ablation_wo_fp.ipynb`](./notebooks/colab/07_exp2_ablation_wo_fp.ipynb) | `exp2_ablation_wo_fp_seed42` | 1000/1000 | `42` |
| [`02_ablation_study.py`](./notebooks/marimo/02_ablation_study.py) | CIFAR-10 — Siêu tham số $\delta=0.3$ *(Fig 7a)* | [`08_exp2_delta_0p3.ipynb`](./notebooks/colab/08_exp2_delta_0p3.ipynb) | `exp2_delta_0p3_seed42` | 1000/1000 | `42` |
| [`02_ablation_study.py`](./notebooks/marimo/02_ablation_study.py) | CIFAR-10 — Siêu tham số $\delta=0.5$ *(Fig 7a)* | [`09_exp2_delta_0p5.ipynb`](./notebooks/colab/09_exp2_delta_0p5.ipynb) | `exp2_delta_0p5_seed42` | 1000/1000 | `42` |
| [`03_new_dataset.py`](./notebooks/marimo/03_new_dataset.py) | Tập mới **SVHN** — Baseline **BYOL** | [`10_exp3_svhn_byol.ipynb`](./notebooks/colab/10_exp3_svhn_byol.ipynb) | `exp3_svhn_byol_seed42` | 1000/1000 | `42` |
| [`03_new_dataset.py`](./notebooks/marimo/03_new_dataset.py) | Tập mới **SVHN** — Đề xuất **LFSS** | [`11_exp3_svhn_lfss.ipynb`](./notebooks/colab/11_exp3_svhn_lfss.ipynb) | `exp3_svhn_lfss_seed42` | 1000/1000 | `42` |

- **Hướng dẫn:** xem Mục 4 và các notebook độc lập trong `notebooks/colab/`.

- **Artifact thực nghiệm:** 11 thư mục run trong [`checkpoints/`](./checkpoints/), mỗi thư mục có `results.json` với đủ 1000 epoch và 10 trial K-means. Run LFSS CIFAR-10 có thêm `stability_snapshots.npz`. [Manifest](./checkpoints/manifest.json) ghi SHA-256 của từng file. Trọng số `latest.pt` không nằm trong gói nộp; nếu cần resume hãy tải đúng checkpoint tại [Google Drive](https://drive.google.com/drive/folders/1yc_6338B9pZlyQN54BG6hFxrLooephky?usp=drive_link). Quyền truy cập Drive và Forge phụ thuộc cài đặt chia sẻ của nhóm.
- **Nguồn & phiên bản dữ liệu (tự động tải trong `src/utils.py`):**
  - **CIFAR-10** (train + test = 60,000 ảnh $32\times 32\times 3$, 10 lớp): `cifar-10-python.tar.gz` — [University of Toronto](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz).
  - **SVHN** (tập test = 26,032 ảnh $32\times 32\times 3$, 10 lớp chữ số): `test_32x32.mat` — [Stanford UFLDL](http://ufldl.stanford.edu/housenumbers/test_32x32.mat).

---

## 4. Hướng dẫn cài đặt và chạy mã nguồn

### 4.1. Yêu cầu hệ thống & cài đặt môi trường (Local)

Khuyến nghị Python 3.11. Mở terminal tại thư mục gốc của repository.

**Windows (CMD):**

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Linux/macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4.2. Chạy và kiểm tra các Notebook `marimo` (`Run All`)
Ba notebook Marimo dùng `EXECUTION_MODE = "eval_from_checkpoint"` để đọc kết quả thật từ `checkpoints/`, vẽ biểu đồ và tính sai lệch. Không chuyển sang train trong Marimo: các notebook Colab/Kaggle độc lập mới dùng để huấn luyện. Không cần GPU hoặc tải lại dataset để phân tích kết quả. Giá trị SD thể hiện 10 lần khởi tạo K-means trên cùng embedding, không phải 10 seed huấn luyện.

Mở giao diện tương tác `marimo`:
```bash
marimo edit notebooks/marimo/01_main_experiments.py
```

Hoặc kiểm tra **Run All** toàn bộ 3 notebook:
```bash
marimo export html notebooks/marimo/01_main_experiments.py -o 01_main_experiments.html
marimo export html notebooks/marimo/02_ablation_study.py -o 02_ablation_study.html
marimo export html notebooks/marimo/03_new_dataset.py -o 03_new_dataset.html
```

### 4.3. Huấn luyện hoặc tiếp tục thực nghiệm trên Colab/Kaggle

1. Mở notebook đúng ID trong `notebooks/colab/` và chọn GPU.
2. Chạy các cell thiết lập môi trường, repository và dữ liệu theo hướng dẫn trong notebook.
3. Đặt `WANDB_API_KEY` bằng Secrets của Colab/Kaggle; không ghi key vào source hoặc Git.
4. Đối chiếu `RUN_NAME` với bảng thực nghiệm. Colab lưu checkpoint tại `/content/drive/MyDrive/LFSS_Group18_checkpoints`; Kaggle dùng `/kaggle/working/checkpoints`.
5. Nếu tiếp tục huấn luyện, tải đúng `latest.pt` từ [Google Drive](https://drive.google.com/drive/folders/1yc_6338B9pZlyQN54BG6hFxrLooephky?usp=drive_link) và đặt vào thư mục tương ứng `CKPT_ROOT/RUN_NAME/`, hoặc sử dụng trường `CHECKPOINT_SOURCE` theo hướng dẫn của notebook. Không dùng checkpoint từ run khác.
6. Chạy huấn luyện, theo dõi [W&B/Forge](https://forge.coreweave.com/wandb/stephent-hcmus/dm-lab3-lfss-group18/table) và lưu lại `results.json` khi hoàn thành.

Chỉ cần bước 4.2 nếu mục tiêu là xem kết quả đã huấn luyện; không cần tải trọng số hoặc chạy lại GPU.

---

## 5. Tóm tắt cấu hình thực nghiệm chính

| Thành phần | Thiết lập trong mã nguồn (`src/`) | Đối chiếu bài báo gốc (Mục 5.2 & Phụ lục D) |
| :--- | :--- | :--- |
| **Backbone** | `ResNet18CIFAR` (tự cài bằng `torch.nn`, conv1 $3\times 3$, bỏ max-pool đầu, output 256 chiều) | ResNet-18 điều chỉnh cho $32\times 32$, output 256 chiều |
| **Bộ tối ưu & LR** | SGD (`lr=0.05`, `momentum=0.9`, `weight_decay=5e-4`), Cosine Annealing, LR đầu dự đoán $h$ gấp $10\times$ | Tham chiếu Phụ lục D |
| **Siêu tham số LFSS** | `batch_size=256`, $\tau=0.5$, $\lambda=0.1$, $\delta=0.1$, $\sigma=0.001$, $m=0.996$ | Tham chiếu Mục 5.2 & Phụ lục D |
| **Đánh giá** | K-means trung bình ± độ lệch chuẩn trên **10 lần khởi tạo** (`seed=42..51`) trên cùng embedding; t-test trong notebook chỉ dùng tham khảo | Tham chiếu Mục 5.2 & Phụ lục F |
| **Độ chính xác số học** | Mixed Precision (`AMP FP16`) trên CUDA để tối ưu thời gian Colab | FP32 trên NVIDIA RTX 4090 |

---

## 6. Kết quả thực nghiệm

Tất cả 11 cấu hình có đủ 1.000 epoch và 10 lần khởi tạo K-means ở bước đánh giá cuối. Các số liệu dưới đây được trích từ artifact final đã kiểm chứng; đơn vị là phần trăm, trình bày mean ± SD.

| ID | Dataset | Cấu hình | NMI (%) | ACC (%) | ARI (%) | Artifact |
| :---: | :--- | :--- | ---: | ---: | ---: | :---: |
| 01 | CIFAR-10 | BYOL | 56.29 ± 1.372 | 62.03 ± 2.962 | 33.03 ± 3.050 | [JSON](./checkpoints/exp1_cifar10_byol_seed42/results.json) |
| 02 | CIFAR-10 | LFSS (δ=0.1) | 74.54 ± 0.001 | 81.76 ± 0.001 | 65.87 ± 0.002 | [JSON](./checkpoints/exp1_cifar10_lfss_seed42/results.json) |
| 03 | CIFAR-10 | Only L_S | 74.36 ± 1.030 | 82.10 ± 1.409 | 66.89 ± 1.810 | [JSON](./checkpoints/exp2_ablation_only_ls_seed42/results.json) |
| 04 | CIFAR-10 | LFSS w/o L_I | 74.80 ± 0.004 | 83.15 ± 0.002 | 68.82 ± 0.004 | [JSON](./checkpoints/exp2_ablation_wo_li_seed42/results.json) |
| 05 | CIFAR-10 | Random masking (δ=0.1) | 69.56 ± 0.005 | 74.85 ± 0.003 | 59.95 ± 0.006 | [JSON](./checkpoints/exp2_custom_random_mask_seed42/results.json) |
| 06 | CIFAR-10 | LFSS w/o L_C | 69.77 ± 2.841 | 67.97 ± 3.921 | 57.18 ± 4.329 | [JSON](./checkpoints/exp2_ablation_wo_lc_seed42/results.json) |
| 07 | CIFAR-10 | LFSS w/o predecessor | 79.76 ± 0.002 | 86.91 ± 0.001 | 75.42 ± 0.002 | [JSON](./checkpoints/exp2_ablation_wo_fp_seed42/results.json) |
| 08 | CIFAR-10 | LFSS (δ=0.3) | 77.83 ± 0.001 | 84.43 ± 0.001 | 71.44 ± 0.002 | [JSON](./checkpoints/exp2_delta_0p3_seed42/results.json) |
| 09 | CIFAR-10 | LFSS (δ=0.5) | 77.40 ± 0.002 | 84.99 ± 0.001 | 71.46 ± 0.002 | [JSON](./checkpoints/exp2_delta_0p5_seed42/results.json) |
| 10 | SVHN | BYOL | 32.90 ± 1.458 | 33.78 ± 2.297 | 13.64 ± 1.801 | [JSON](./checkpoints/exp3_svhn_byol_seed42/results.json) |
| 11 | SVHN | LFSS (δ=0.1) | 55.64 ± 0.010 | 43.92 ± 0.004 | 37.97 ± 0.008 | [JSON](./checkpoints/exp3_svhn_lfss_seed42/results.json) |

**Nhận xét:** LFSS chuẩn cải thiện NMI, ACC và ARI so với BYOL trên cả CIFAR-10 và SVHN. Tuy nhiên kết quả CIFAR-10 chưa đạt mức báo cáo trong bài gốc. Khi bỏ predecessor, điểm số của nhóm cao hơn LFSS chuẩn; đây là kết quả quan sát cần được kiểm chứng thêm, không phải bằng chứng rằng predecessor luôn làm giảm hiệu năng. Các thí nghiệm dùng một training seed (42); SD ở bảng đo biến thiên do khởi tạo K-means, không đo biến thiên giữa nhiều lần huấn luyện độc lập.

### 6.1. Tài nguyên thực nghiệm

Báo cáo được trình bày theo [IEEE Conference Format](https://www.ieee.org/conferences/publishing/templates), sử dụng mẫu LaTeX `IEEEtran` ở chế độ `conference`. PDF gồm 12 trang: 11 trang nội dung chính, trang 12 gồm tài liệu tham khảo rồi phụ lục A. Tài liệu tham khảo và phụ lục không tính vào yêu cầu 10–15 trang nội dung chính. File `Report.pdf` nằm tại thư mục gốc repository, ngang cấp `README.md`, theo [hướng dẫn nộp đồ án](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/clustering-paper/).

- [Báo cáo IEEE](./Report.pdf)
- [Kết quả JSON, stability NPZ và manifest](./checkpoints/)
- [Trọng số checkpoint trên Google Drive](https://drive.google.com/drive/folders/1yc_6338B9pZlyQN54BG6hFxrLooephky?usp=drive_link)
- [W&B/Forge Dashboard](https://forge.coreweave.com/wandb/stephent-hcmus/dm-lab3-lfss-group18/table)

GitHub chỉ lưu dữ liệu kết quả có kích thước nhỏ; không commit `latest.pt`, `best.pt`, secrets, logs tạm hoặc dataset tải về. Trọng số được lưu riêng trên Drive. Người tái lập cần quyền truy cập phù hợp vào kho lưu trữ nếu muốn tiếp tục huấn luyện.

---

## 7. Trích dẫn bài báo gốc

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
