# Hướng dẫn Thiết lập & Chạy Thực nghiệm (Google Colab & Kaggle) — Nhóm 18

Toàn bộ **11 notebook thực nghiệm độc lập** trong [`notebooks/colab/`](./notebooks/colab/) đều được cấu hình **1,000 epoch (`warm-up = 200`)** bám sát bài báo gốc LFSS (ICML 2025) và **tự động nhận diện môi trường** để chạy trực tiếp được trên **cả Google Colab lẫn Kaggle** mà không cần sửa code.

---

## 1. Bảng phân công 11 file thực nghiệm cho 2 thành viên

> Do toàn bộ thực nghiệm đều chạy đồng bộ **1,000 epoch**, hai cấu hình `01` (CIFAR-10 BYOL) và `02` (CIFAR-10 LFSS, $\delta=0.1$) **tự động dùng chung** cho cả Thực nghiệm 1 (Bảng 3) và Thực nghiệm 2 (Bảng 4 & Figure 7a), tránh chạy trùng lặp ~9 giờ GPU.

### Thành viên 1 — Nguyễn Thanh Tùng (`24127583`) *(5 file — ~22 – 26.5 giờ GPU T4/P100)*

| STT | Tên file cần chạy (`notebooks/colab/`) | Thực nghiệm | Tập dữ liệu | Epochs (Warm-up) | Ước tính T4/P100 | Run ID (W&B & Checkpoint) |
| :-: | :--- | :--- | :---: | :---: | :---: | :--- |
| 01 | [`01_exp1_cifar10_byol.ipynb`](./notebooks/colab/01_exp1_cifar10_byol.ipynb) | Baseline `BYOL` *(Bảng 3 + Bảng 4)* | CIFAR-10 | 1,000 (1,000) | ~3.5 giờ | `exp1_cifar10_byol_seed42` |
| 02 | [`02_exp1_cifar10_lfss.ipynb`](./notebooks/colab/02_exp1_cifar10_lfss.ipynb) | `LFSS` đầy đủ $\delta=0.1$ *(Bảng 3 + Bảng 4 + Fig 1/4a/7a)* | CIFAR-10 | 1,000 (200) | ~5.2 giờ | `exp1_cifar10_lfss_seed42` |
| 03 | [`03_exp2_ablation_only_ls.ipynb`](./notebooks/colab/03_exp2_ablation_only_ls.ipynb) | Ablation `Only L_S` *(Bảng 4)* | CIFAR-10 | 1,000 (1,000) | ~3.5 giờ | `exp2_ablation_only_ls_seed42` |
| 04 | [`04_exp2_ablation_wo_li.ipynb`](./notebooks/colab/04_exp2_ablation_wo_li.ipynb) | Ablation `LFSS w/o L_I` *(Bảng 4)* | CIFAR-10 | 1,000 (200) | ~4.8 giờ | `exp2_ablation_wo_li_seed42` |
| 05 | [`05_exp2_custom_random_mask.ipynb`](./notebooks/colab/05_exp2_custom_random_mask.ipynb) | **Ablation tự thiết kế:** `Random Masking` ($\delta=0.1$) | CIFAR-10 | 1,000 (200) | ~5.0 giờ | `exp2_custom_random_mask_seed42` |

### Thành viên 2 — Nguyễn Tuấn Khanh (`24127415`) *(6 file — ~22.5 – 27.5 giờ GPU T4/P100)*

| STT | Tên file cần chạy (`notebooks/colab/`) | Thực nghiệm | Tập dữ liệu | Epochs (Warm-up) | Ước tính T4/P100 | Run ID (W&B & Checkpoint) |
| :-: | :--- | :--- | :---: | :---: | :---: | :--- |
| 06 | [`06_exp2_ablation_wo_lc.ipynb`](./notebooks/colab/06_exp2_ablation_wo_lc.ipynb) | Ablation `LFSS w/o L_C` *(Bảng 4)* | CIFAR-10 | 1,000 (1,000) | ~3.8 giờ | `exp2_ablation_wo_lc_seed42` |
| 07 | [`07_exp2_ablation_wo_fp.ipynb`](./notebooks/colab/07_exp2_ablation_wo_fp.ipynb) | Ablation `LFSS w/o predecessor` *(Bảng 4)* | CIFAR-10 | 1,000 (200) | ~4.6 giờ | `exp2_ablation_wo_fp_seed42` |
| 08 | [`08_exp2_delta_0p3.ipynb`](./notebooks/colab/08_exp2_delta_0p3.ipynb) | Siêu tham số $\delta = 0.3$ *(Figure 7a)* | CIFAR-10 | 1,000 (200) | ~5.2 giờ | `exp2_delta_0p3_seed42` |
| 09 | [`09_exp2_delta_0p5.ipynb`](./notebooks/colab/09_exp2_delta_0p5.ipynb) | Siêu tham số $\delta = 0.5$ *(Figure 7a)* | CIFAR-10 | 1,000 (200) | ~5.2 giờ | `exp2_delta_0p5_seed42` |
| 10 | [`10_exp3_svhn_byol.ipynb`](./notebooks/colab/10_exp3_svhn_byol.ipynb) | Tập mới `SVHN` — Baseline `BYOL` | SVHN | 1,000 (1,000) | ~1.6 giờ | `exp3_svhn_byol_seed42` |
| 11 | [`11_exp3_svhn_lfss.ipynb`](./notebooks/colab/11_exp3_svhn_lfss.ipynb) | Tập mới `SVHN` — `LFSS` đầy đủ | SVHN | 1,000 (200) | ~2.3 giờ | `exp3_svhn_lfss_seed42` |

---

## 2. Thiết lập Weights & Biases (`WANDB_API_KEY`) — Làm 1 lần duy nhất

1. Đăng nhập tại [https://wandb.ai](https://wandb.ai) (khuyên dùng chung 1 tài khoản/Team để mọi run gom vào cùng project `dm-lab3-lfss-group18`).
2. Vào [https://wandb.ai/authorize](https://wandb.ai/authorize) $\rightarrow$ copy chuỗi **API Key** (40 ký tự).
3. Sau khi chạy thử run đầu tiên, vào trang project `dm-lab3-lfss-group18` trên `wandb.ai` $\rightarrow$ **Settings** $\rightarrow$ chuyển **Privacy** sang **Public** để giảng viên kiểm tra được kết quả theo đúng rubric.

---

## 3. Cách chạy trên Google Colab

1. **Mở file notebook từ GitHub:**
   - Truy cập [https://colab.research.google.com](https://colab.research.google.com) $\rightarrow$ tab **GitHub** $\rightarrow$ dán `https://github.com/Thanhtung46/18-` $\rightarrow$ chọn file `notebooks/colab/XX_...ipynb` được phân công.
2. **Bật GPU:**
   - Chọn **Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU** (hoặc L4 / A100 nếu có Colab Pro) $\rightarrow$ **Save**.
3. **Gắn `WANDB_API_KEY` vào Colab Secrets:**
   - Bấm biểu tượng **chiếc chìa khóa (Secrets)** ở thanh công cụ bên trái $\rightarrow$ **Add new secret**.
   - **Name:** `WANDB_API_KEY` | **Value:** dán API key $\rightarrow$ bật công tắc **Notebook access**.
4. **Chạy toàn bộ:**
   - Chọn **Runtime $\rightarrow$ Run all**.
   - Chấp nhận quyền truy cập **Google Drive** ở Bước 1; toàn bộ checkpoint (`latest.pt`) và kết quả (`results.json`) tự lưu vào `/content/drive/MyDrive/LFSS_Group18_checkpoints/<run_name>/` mỗi 50 epoch.
   - Nếu Colab bị ngắt giữa chừng, chỉ cần mở lại và bấm **Run all** — code có sẵn `resume=True` sẽ tự động train tiếp từ checkpoint gần nhất.

---

## 4. Cách chạy trên Kaggle (30 giờ GPU/tuần miễn phí, chạy nền tối đa 12 giờ/phiên)

### Cách A: Chạy trên giao diện Kaggle Notebook (Đơn giản nhất)
> **Không cần upload thủ công thư mục `src/` hay cả repo lên Kaggle:** Bạn chỉ cần import duy nhất **01 file `.ipynb`**. Ngay tại **Bước 1** trong notebook, code đã cài sẵn lệnh tự động `git clone https://github.com/Thanhtung46/18-.git /kaggle/working/18` để kéo toàn bộ mã nguồn `src/` từ GitHub về Kaggle (chỉ cần bật **Internet: ON**).

1. Vào [https://www.kaggle.com/code](https://www.kaggle.com/code) $\rightarrow$ **New Notebook**.
2. Chọn **File $\rightarrow$ Import Notebook** $\rightarrow$ chọn tab **GitHub** (dán `https://github.com/Thanhtung46/18-` rồi chọn file `notebooks/colab/XX_...ipynb`) **hoặc** tải trực tiếp file `XX_...ipynb` từ máy lên.
3. Ở khung **Session options** bên phải:
   - **Accelerator:** chọn **GPU P100** (hoặc **GPU T4 x2**).
   - **Internet:** bật **ON** *(bắt buộc để cell Bước 1 tự `git clone` repo `18-`, tải CIFAR-10/SVHN và log W&B)*.
4. **Gắn `WANDB_API_KEY` vào Kaggle Secrets:**
   - Trên thanh menu chọn **Add-ons $\rightarrow$ Secrets $\rightarrow$ Add Secret**.
   - **Label:** `WANDB_API_KEY` | **Value:** dán API key $\rightarrow$ tích chọn **Attach to notebook**.
5. **Chạy nền không cần mở trình duyệt:**
   - Bấm **Save Version** (góc trên phải) $\rightarrow$ chọn **Save & Run All (Commit)** $\rightarrow$ bấm **Save**.
   - Kaggle sẽ chạy nền tối đa 12 giờ; bạn có thể tắt máy và theo dõi trực tiếp tiến độ trên **W&B**.
6. **Tải kết quả sau khi xong:**
   - Mở lại phiên bản vừa chạy xong $\rightarrow$ tab **Output** $\rightarrow$ tải thư mục `checkpoints/<run_name>/` (chứa `results.json`, `latest.pt`, `stability_snapshots.npz`).

### Cách B: Chạy tự động bằng Kaggle CLI từ máy tính
1. Cài CLI và xác thực (`~/.kaggle/kaggle.json` lấy từ *Kaggle Account $\rightarrow$ API $\rightarrow$ Create New Token*):
   ```bash
   pip install -q kaggle
   kaggle config view
   ```
2. Tạo thư mục tạm (bên ngoài `18/`) chứa bản copy file `XX_...ipynb` và file `kernel-metadata.json`:
   ```json
   {
     "id": "<kaggle-username>/lfss-01-cifar10-byol",
     "title": "lfss-01-cifar10-byol",
     "code_file": "01_exp1_cifar10_byol.ipynb",
     "language": "python",
     "kernel_type": "notebook",
     "is_private": "true",
     "enable_gpu": "true",
     "enable_tpu": "false",
     "enable_internet": "true",
     "dataset_sources": [],
     "competition_sources": [],
     "kernel_sources": []
   }
   ```
3. Đẩy lên chạy nền, kiểm tra trạng thái và tải kết quả:
   ```bash
   kaggle kernels push -p <thu-muc-kernel>
   kaggle kernels status <kaggle-username>/lfss-01-cifar10-byol
   kaggle kernels output <kaggle-username>/lfss-01-cifar10-byol -p ./downloaded_outputs
   ```
   *(Lưu ý: Nếu chạy qua CLI cần bật Secret `WANDB_API_KEY` 1 lần trên giao diện Kaggle của kernel đó hoặc thiết lập trên web Kaggle.)*

---

## 5. Gộp kết quả của 2 thành viên & kiểm thử `marimo`

Sau khi cả 2 thành viên chạy xong 11 file, gom toàn bộ các thư mục `<run_name>/` (tối thiểu cần `results.json` và `stability_snapshots.npz`) vào chung thư mục `18/checkpoints/`:

```text
18/checkpoints/
├── exp1_cifar10_byol_seed42/       # (tự mirror sang exp2_ablation_byol_seed42)
├── exp1_cifar10_lfss_seed42/       # (tự mirror sang exp2_ablation_lfss_seed42 & exp2_delta_0p1_seed42)
├── exp2_ablation_only_ls_seed42/
├── exp2_ablation_wo_li_seed42/
├── exp2_custom_random_mask_seed42/
├── exp2_ablation_wo_lc_seed42/
├── exp2_ablation_wo_fp_seed42/
├── exp2_delta_0p3_seed42/
├── exp2_delta_0p5_seed42/
├── exp3_svhn_byol_seed42/
└── exp3_svhn_lfss_seed42/
```

Sau đó kiểm tra chạy sạch (`Run All`) toàn bộ 3 notebook `marimo`:
```bash
marimo export html notebooks/marimo/01_main_experiments.py -o /tmp/01.html
marimo export html notebooks/marimo/02_ablation_study.py -o /tmp/02.html
marimo export html notebooks/marimo/03_new_dataset.py -o /tmp/03.html
```
