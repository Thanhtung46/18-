# Tóm tắt yêu cầu Đồ án 3: Phân cụm và ứng dụng (Clustering with Applications)

- **Môn học:** Khai thác dữ liệu và ứng dụng (Data Mining and Applications)
- **Đơn vị phụ trách:** Giảng viên thực hành, với sự đóng góp của Th.S Lê Nhựt Nam (Bộ môn Khoa học máy tính, ĐH KHTN - ĐHQG TP.HCM)
- **Nguồn đề bài:** [Lab Book - Phân cụm và ứng dụng](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/clustering-paper/)

---

## 1. Mục tiêu đồ án

Mỗi nhóm chọn **01 bài báo khoa học** về bài toán phân cụm từ danh sách giảng viên cung cấp và hoàn thành 2 nhiệm vụ chính:
1. **Đọc hiểu và phân tích bài báo:** Trình bày lại nội dung, phương pháp và đánh giá phê bình bằng ngôn ngữ và sự hiểu biết của chính sinh viên.
2. **Tái hiện thực nghiệm:** Tự cài đặt lại thuật toán và tái hiện một phần hoặc toàn bộ kết quả thực nghiệm trong bài báo, sau đó đánh giá và so sánh với kết quả gốc.

*(Lưu ý từ trang tổng quan đồ án: Cuối học kỳ sẽ có phần thi vấn đáp, sinh viên trình bày và trả lời câu hỏi về các đồ án đã làm.)*

---

## 2. Quy định lựa chọn bài báo

- **Các hướng nghiên cứu tiêu biểu trong danh sách:**
  - Phân cụm phổ (Spectral Clustering) và các biến thể.
  - Phân cụm dựa trên mật độ (Density-based: DBSCAN, OPTICS, HDBSCAN và các mở rộng).
  - Phân cụm phân cấp (Hierarchical Clustering).
  - Phân cụm dựa trên đồ thị (Graph-based Clustering).
  - Phân cụm cho dữ liệu chiều cao (High-dimensional Clustering, Subspace Clustering).
  - Phân cụm sâu (Deep Clustering) kết hợp mạng nơ-ron.
  - Phân cụm có ràng buộc (Constrained Clustering).
  - Phân cụm ứng dụng (phân đoạn ảnh, phân tích văn bản, phân tích mạng...).
- **Quy tắc đăng ký:**
  - Mỗi nhóm chọn 1 bài báo, **không trùng lặp** giữa các nhóm trong cùng lớp (nguyên tắc ai đăng ký trước được trước).
  - Nguồn gốc bài báo và thời hạn đăng ký tuân theo quy định của giảng viên.
  - Ngay cả khi bài báo có mã nguồn công khai (GitHub, Papers with Code, trang web tác giả...), nhóm vẫn phải tuân thủ quy tắc tự cài đặt lại từ đầu ở Phần B.

---

## 3. Phần A: Đọc hiểu và phân tích bài báo

### 3.1. Bối cảnh và động lực nghiên cứu
- **Vấn đề được giải quyết:** Nêu rõ bài toán đặt ra, tầm quan trọng của bài toán và minh họa bằng ví dụ thực tế trực quan theo cách diễn đạt của nhóm.
- **Hạn chế của các phương pháp tiền nhiệm:** Phân tích cụ thể **ít nhất 2 phương pháp trước đó** được bài báo đề cập (ý tưởng cốt lõi, hạn chế cần vượt qua và lý do hạn chế đó gây bất cập trong thực tế).
- **Đóng góp chính (Contributions):** Liệt kê và diễn giải theo cách hiểu của nhóm; phân tách rõ:
  - Đóng góp lý thuyết.
  - Đóng góp kỹ thuật.
  - Đóng góp thực nghiệm.

### 3.2. Phương pháp đề xuất *(Phần kỹ thuật quan trọng nhất)*
- **Ký hiệu và bài toán hình thức:** Định nghĩa nhất quán toàn bộ ký hiệu toán học; phát biểu đầy đủ bài toán tối ưu hóa (nếu có).
- **Kiến trúc và pipeline tổng thể:** Vẽ sơ đồ tổng thể của phương pháp (bằng TikZ hoặc công cụ tương đương) và mô tả luồng dữ liệu từ đầu vào đến đầu ra.
- **Các thành phần kỹ thuật:** Với mỗi thành phần/module, cần trả lời rõ 3 câu hỏi:
  1. Thành phần này làm gì?
  2. Tại sao cần thành phần này?
  3. Hoạt động như thế nào về mặt toán học? *(Kèm công thức và giải thích từng biến)*.
- **Tính chất lý thuyết:** Trình bày lại và giải thích trực quan ý nghĩa của các bổ đề, định lý, chứng minh trong bài báo (không bắt buộc chứng minh lại hoàn toàn nhưng phải hiểu bản chất).
- **Độ phức tạp:** Phân tích độ phức tạp thời gian và không gian của thuật toán, đồng thời so sánh với các phương pháp tiền nhiệm.

### 3.3. Phân tích phê bình bài báo *(Critical Thinking)*
- **Điểm mạnh:** Nêu **ít nhất 3 điểm mạnh** thực sự, có dẫn chứng từ lý thuyết hoặc thực nghiệm.
- **Hạn chế và điểm yếu:** Phân tích **ít nhất 2 hạn chế** mà bài báo chưa giải quyết hoặc chưa thảo luận kỹ (khuyến khích đưa quan sát cá nhân).
- **Giả định tiềm ẩn:** Chỉ ra các giả định của phương pháp về dữ liệu đầu vào và đánh giá tính hợp lý của chúng trong thực tế.
- **Hướng phát triển tiếp theo:** Đề xuất **ít nhất 2 hướng mở rộng** tiềm năng sau khi đọc bài báo.

---

## 4. Phần B: Tái hiện thực nghiệm

### 4.1. Quy tắc về mã nguồn
- **Bắt buộc tự cài đặt lại từ đầu** dựa trên mô tả trong bài báo.
- Nếu bài báo có mã nguồn công khai, chỉ được phép dùng để **kiểm tra và đối chiếu kết quả**, tuyệt đối **không sao chép hoặc chỉnh sửa trực tiếp**.

### 4.2. Phạm vi tái hiện *(Chọn 1 trong 2 tùy độ phức tạp bài báo)*
1. **Phạm vi đầy đủ:** Tái hiện toàn bộ các thực nghiệm chính (main experiments) trên tập dữ liệu giống hệt hoặc tương tự.
2. **Phạm vi cốt lõi:** Tái hiện **ít nhất 2 thực nghiệm quan trọng nhất** (bắt buộc có thực nghiệm so sánh hiệu năng chính dạng bảng hoặc hình). Phần còn lại thay bằng phân tích *ablation study* hoặc thực nghiệm bổ sung tự thiết kế.

### 4.3. Yêu cầu kỹ thuật & cài đặt
- **Ngôn ngữ:** Python $\ge 3.9$.
- **Thư viện được phép dùng:** `numpy`, `scipy`, `scikit-learn`, `torch` hoặc `tensorflow` (nếu là bài báo Deep Learning), và `networkx` (nếu liên quan đến đồ thị). Không sao chép mã nguồn của chính thuật toán đề xuất.
- **Công cụ Notebook:** Sử dụng **marimo** (`https://marimo.io`).
  - Mỗi thực nghiệm đặt trong **một notebook riêng**, có các ô Markdown giải thích từng bước.
  - Phải chạy sạch hoàn toàn với **Run All** trước khi nộp *(phần bị lỗi runtime sẽ không được chấm)*.
- **Tính tái lập (Reproducibility):** Nên cố định `random_state`.
- **Chuẩn code:** Các hàm quan trọng phải có `docstring` mô tả rõ mục đích, tham số đầu vào và giá trị trả về.

### 4.4. Nội dung thực nghiệm bắt buộc
- **Tái hiện kết quả chính:** Chạy lại các thực nghiệm trong phạm vi đã chọn; lập bảng so sánh giữa số liệu được báo cáo trong bài báo và số liệu từ cài đặt của nhóm; tính **độ lệch tương đối** cho từng chỉ số đánh giá.
- **Phân tích sai lệch:** Nếu kết quả tái hiện khác với bài báo, phân tích và giải thích các nguyên nhân khả dĩ (siêu tham số chưa nêu rõ, phiên bản thư viện, khởi tạo ngẫu nhiên...). Nếu bài báo có mã nguồn công khai, so sánh kết quả của nhóm với kết quả từ mã gốc và phân tích điểm khác biệt.
- **Ablation study tự thiết kế:** Thiết kế **ít nhất một thực nghiệm ablation không có trong bài báo gốc** để kiểm chứng tầm quan trọng của một thành phần kỹ thuật cụ thể (ví dụ: bỏ một module, thay thế bằng phương án đơn giản hơn, hoặc thay đổi một siêu tham số quan trọng).
- **Đánh giá trên tập dữ liệu mới:** Áp dụng phương pháp đã cài đặt lên **ít nhất một tập dữ liệu không có trong bài báo gốc**; phân tích kết quả và nhận xét liệu phương pháp có hoạt động tốt ngoài phạm vi tác giả đã thử nghiệm không.

### 4.5. Độ đo đánh giá phân cụm
Sinh viên phải báo cáo kết quả bằng **ít nhất 3 độ đo** sau đây, phù hợp với loại dữ liệu và điều kiện có nhãn hay không:

| Nhóm | Độ đo | Điều kiện sử dụng |
| :--- | :--- | :--- |
| Có nhãn thật | **Accuracy (ACC)** | Cần Hungarian matching |
| Có nhãn thật | **Normalized Mutual Information (NMI)** | Phổ biến nhất |
| Có nhãn thật | **Adjusted Rand Index (ARI)** | Bất biến với hoán vị nhãn |
| Không có nhãn | **Silhouette Score** | Đo độ tách biệt cụm |
| Không có nhãn | **Davies-Bouldin Index** | Càng nhỏ càng tốt |
| Không có nhãn | **Calinski-Harabasz Index** | Càng lớn càng tốt |

---

## 5. Yêu cầu báo cáo (`Report.pdf`)

- **Định dạng:** Mẫu **IEEE conference format** ([IEEE Templates](https://www.ieee.org/conferences/publishing/templates)).
- **Độ dài:** Phần nội dung chính dài **10 đến 15 trang**. Tài liệu tham khảo đặt sau phần nội dung chính, phụ lục đặt sau tài liệu tham khảo *(hai phần này không tính vào giới hạn trang)*.
- **Vị trí lưu:** Đặt `Report.pdf` ở thư mục gốc của repository, **ngang cấp với `README.md`**.
- **Cấu trúc bắt buộc:**
  1. **Tóm tắt** (~nửa trang): nêu bài báo, phương pháp cài đặt và kết quả chính.
  2. **Giới thiệu:** bối cảnh, động lực và đóng góp của bài báo.
  3. **Phương pháp:** ký hiệu, kiến trúc và các thành phần kỹ thuật.
  4. **Phân tích phê bình bài báo.**
  5. **Mô tả và đánh giá các thực nghiệm tái hiện** (kết quả chính, phân tích sai lệch, ablation tự thiết kế, tập dữ liệu mới).
  6. **Kết luận:** kết quả, khó khăn và hướng phát triển.
  7. **Tài liệu tham khảo:** gồm bài báo gốc và **ít nhất 5 tài liệu liên quan**.
  8. **Phụ lục** *(nếu có, đặt sau tài liệu tham khảo)*.
- **Quy định trình bày:**
  - Viết bằng tiếng Việt hoặc tiếng Anh, **thống nhất một ngôn ngữ** từ đầu đến cuối; giữ thuật ngữ kỹ thuật tiếng Anh khi cần và giải thích ở lần xuất hiện đầu tiên.
  - Mọi hình vẽ, bảng biểu phải có caption và được tham chiếu trong văn bản.
  - Mọi công thức toán phải được đánh số và giải thích đầy đủ các ký hiệu.
  - **Không sao chép hình ảnh từ bài báo gốc** — phải tự vẽ lại hoặc tái tạo bằng công cụ (TikZ, matplotlib...).

---

## 6. Tổ chức đồ án và nộp bài

- **Hình thức nộp:** Nộp **duy nhất 01 link trên Moodle** trỏ đến **public GitHub repository** của nhóm.
- **Nền tảng liên kết công khai trong `README.md`:**
  - **Molab (`https://molab.marimo.io`):** Xuất bản mỗi notebook `marimo` lên Molab và đặt link xem công khai trong bảng trên `README.md`.
  - **Weights & Biases (`https://wandb.ai`):** Track toàn bộ thực nghiệm trên một **project công khai** (ghi cấu hình chạy, seed, metric, tên run) và gắn link project + từng run vào `README.md`.
- **Nội dung bắt buộc của `README.md`:** Tên & MSSV thành viên, bảng phân công công việc, hướng dẫn cài đặt và chạy, bảng ánh xạ `Notebook ↔ Molab ↔ W&B run`, tổng link project W&B, cùng **tên, phiên bản và nguồn dữ liệu** *(ghi thêm checksum SHA-256 nếu dùng bản sao lưu)*.
- **Bài báo gốc & Dữ liệu:** Đính kèm PDF bài báo tại `paper/paper.pdf`. Dữ liệu lớn host trên Hugging Face hoặc Kaggle; notebook tự tải và chuẩn bị dữ liệu khi chạy.
- **Thi vấn đáp cuối kỳ:** Đồ án nằm trong phạm vi vấn đáp cuối kỳ (nhóm trình bày và trả lời câu hỏi về mọi nội dung đã làm).

```text
Group_ID/
├── README.md                     # Chỉ mục: thành viên, phân công, hướng dẫn, bảng ánh xạ Molab & W&B
├── Report.pdf                    # Báo cáo IEEE 10–15 trang (ngang cấp README.md)
├── requirements.txt
├── paper/
│   └── paper.pdf                 # Bản PDF bài báo gốc
├── notebooks/
│   ├── 01_main_experiments.py    # marimo notebook
│   ├── 02_ablation_study.py      # marimo notebook
│   └── 03_new_dataset.py         # marimo notebook
├── src/
│   ├── model.py                  # Cài đặt chính của thuật toán
│   ├── utils.py
│   └── metrics.py                # Các độ đo đánh giá
└── data/                         # Dữ liệu (bản lớn host trên Hugging Face / Kaggle)
```

---

## 7. Tiêu chí chấm điểm (Rubric)

| Tiêu chí | Tỷ trọng |
| :--- | :---: |
| **Phần A: Đọc hiểu và phân tích bài báo** | **45%** |
| — Bối cảnh, động lực, đóng góp trình bày bằng ngôn ngữ riêng | 10% |
| — Phương pháp với ký hiệu, kiến trúc, thành phần kỹ thuật, công thức | 20% |
| — Phân tích phê bình với điểm mạnh, hạn chế, giả định, hướng mở | 15% |
| **Phần B: Tái hiện thực nghiệm** | **50%** |
| — Cài đặt đúng thuật toán, so sánh với kết quả bài báo | 20% |
| — Phân tích sai lệch và **ablation study tự thiết kế** | 15% |
| — Thực nghiệm trên **tập dữ liệu mới** kèm phân tích | 15% |
| **Chất lượng hoàn thiện (W&B đối chiếu, báo cáo, mã nguồn)** | **5%** |
| **Tổng cộng** | **100%** |

- **Rubric Phần A:**
  - *Xuất sắc:* Diễn đạt bằng ngôn ngữ riêng, hiểu đúng mọi công thức, phê bình sâu sắc và có căn cứ.
  - *Tốt:* Hiểu đúng phương pháp nhưng phê bình còn sơ sài hoặc bề mặt.
  - *Đạt:* Mô tả đúng ý chính nhưng thiếu chiều sâu hoặc có sai sót nhỏ về ký hiệu.
  - *Chưa đạt:* Sao chép gần như nguyên văn bài báo, hoặc hiểu sai phương pháp.
- **Rubric Phần B:**
  - *Xuất sắc:* Kết quả tái hiện sát bài báo, phân tích sai lệch thuyết phục, ablation study có insight rõ ràng, tập dữ liệu mới được phân tích sâu.
  - *Tốt:* Tái hiện được kết quả chính, phân tích đầy đủ nhưng ablation còn đơn giản.
  - *Đạt:* Cài đặt chạy được, kết quả có sai lệch nhưng có giải thích hợp lý.
  - *Chưa đạt:* Mã nguồn không chạy, hoặc kết quả lệch nghiêm trọng mà không giải thích được.
- **Liêm chính học thuật & AI:**
  - Sao chép bài báo hoặc sao chép code (kể cả từ mã nguồn công khai của bài báo) $\Rightarrow$ **0 điểm toàn bộ đồ án**.
  - Cho phép sử dụng AI hỗ trợ viết code và báo cáo, nhưng sinh viên phải **giải thích được mọi nội dung** trong buổi vấn đáp.

---

## 8. Checklist nhanh trước khi nộp bài

- [ ] Đăng ký bài báo không trùng với các nhóm khác trong lớp.
- [ ] Hoàn thành đủ 3 mục của **Phần A** (Bối cảnh, Phương pháp có sơ đồ tự vẽ & công thức đánh số, Phân tích phê bình).
- [ ] Tự cài đặt thuật toán bằng Python $\ge 3.9$, có đầy đủ `docstring` và cố định `random_state`.
- [ ] Đủ **3 độ đo** (ACC, NMI, ARI), có bảng đối chiếu độ lệch tương đối & phân tích sai lệch.
- [ ] Có **ít nhất 1 Ablation study tự thiết kế** (không có trong bài báo gốc) và **ít nhất 1 tập dữ liệu mới**.
- [ ] Tách từng thực nghiệm thành file `marimo` riêng biệt, kiểm tra chạy sạch **Run All**, xuất bản lên **Molab** & log **W&B công khai**.
- [ ] `Report.pdf` chuẩn **IEEE** dài **10–15 trang nội dung chính**, $\ge 5$ tài liệu tham khảo ngoài bài gốc, không copy ảnh gốc.
- [ ] `paper/paper.pdf` và `README.md` đầy đủ thông tin, nguồn dữ liệu và bảng ánh xạ công khai trên **public GitHub repo**.

---

## 9. Ước lượng tài nguyên tính toán & Thời gian huấn luyện (Nhóm 18)

### 9.1. So sánh hạ tầng & Lý do chọn số epoch
- **Bài báo gốc (ICML 2025):** Huấn luyện trên **NVIDIA RTX 4090**, `1,000 epoch`, `warm-up = 200`, FP32, trên nhiều tập dữ liệu (lên tới ImageNet-1K 1.28M ảnh).
- **Hạ tầng nhóm:** **Google Colab GPU** (T4 16GB / L4 24GB / A100 40GB), bật **Mixed Precision (`AMP FP16`)** và đã áp dụng **3 tối ưu tốc độ** trong `src/` *(bỏ augmentation thừa ở `eval_loader`, warm-start K-means `n_init=1` trong vòng train $L_C$, bỏ forward `predecessor_net` khi không dùng)* giúp tăng tốc **~2× – 2.5×** trên T4 mà không đổi bản chất thuật toán.
- **Lý do dùng 500 / 250 epoch:** Chạy 1,000 epoch cho cả 13 thực nghiệm cần ~45–55 giờ trên T4 (dễ vượt giới hạn phiên & quota Colab Free). Mức **500 epoch** (Exp 1) và **250 epoch nhất quán** (Exp 2 & 3) vừa đủ hội tụ rõ ràng, vừa công bằng cho Ablation Study, và sẽ được giải thích minh bạch trong mục *Phân tích sai lệch* của `Report.pdf`.

### 9.2. Ước tính thời gian & bộ nhớ cho từng notebook Colab (sau tối ưu)

- **VRAM ước tính:** ~2.5 – 4.0 GB (chạy thoải mái trên mọi GPU Colab kể cả T4 16GB với `batch_size = 256`, `AMP FP16`).
- **Dung lượng lưu trữ Google Drive:** ~140 MB / checkpoint `latest.pt` $\Rightarrow$ 13 thực nghiệm cần tổng cộng **~1.8 – 2.2 GB** trên Google Drive.

| # | Notebook Colab độc lập | Tập dữ liệu | Epochs (Warm-up) | Có $L_C$? | Colab **T4** | Colab **L4 / A100** |
| :-: | :--- | :---: | :---: | :-: | :---: | :---: |
| 01 | `01_exp1_cifar10_byol.ipynb` | CIFAR-10 (60k) | 500 (500) | Không | **~1.6 – 2.1 giờ** | ~0.7 – 1.0 giờ |
| 02 | `02_exp1_cifar10_lfss.ipynb` | CIFAR-10 (60k) | 500 (200) | **Có** | **~2.3 – 3.0 giờ** | ~1.0 – 1.5 giờ |
| 03 | `03_exp2_ablation_byol.ipynb` | CIFAR-10 (60k) | 250 (250) | Không | **~0.8 – 1.1 giờ** | ~0.35 – 0.5 giờ |
| 04 | `04_exp2_ablation_only_ls.ipynb` | CIFAR-10 (60k) | 250 (250) | Không | **~0.8 – 1.1 giờ** | ~0.35 – 0.5 giờ |
| 05 | `05_exp2_ablation_wo_li.ipynb` | CIFAR-10 (60k) | 250 (100) | **Có** | **~1.1 – 1.4 giờ** | ~0.45 – 0.7 giờ |
| 06 | `06_exp2_ablation_wo_lc.ipynb` | CIFAR-10 (60k) | 250 (250) | Không | **~0.9 – 1.2 giờ** | ~0.4 – 0.55 giờ |
| 07 | `07_exp2_ablation_wo_fp.ipynb` | CIFAR-10 (60k) | 250 (100) | **Có** | **~1.0 – 1.3 giờ** | ~0.45 – 0.65 giờ |
| 08 | `08_exp2_ablation_lfss.ipynb` *(kiêm $\delta=0.1$)* | CIFAR-10 (60k) | 250 (100) | **Có** | **~1.2 – 1.5 giờ** | ~0.5 – 0.75 giờ |
| 09 | `09_exp2_delta_0p3.ipynb` | CIFAR-10 (60k) | 250 (100) | **Có** | **~1.2 – 1.5 giờ** | ~0.5 – 0.75 giờ |
| 10 | `10_exp2_delta_0p5.ipynb` | CIFAR-10 (60k) | 250 (100) | **Có** | **~1.2 – 1.5 giờ** | ~0.5 – 0.75 giờ |
| 11 | `11_exp2_custom_random_mask.ipynb` | CIFAR-10 (60k) | 250 (100) | **Có** | **~1.1 – 1.4 giờ** | ~0.45 – 0.7 giờ |
| 12 | `12_exp3_svhn_byol.ipynb` | SVHN (26k) | 250 (250) | Không | **~0.35 – 0.5 giờ** | ~0.15 – 0.25 giờ |
| 13 | `13_exp3_svhn_lfss.ipynb` | SVHN (26k) | 250 (100) | **Có** | **~0.5 – 0.7 giờ** | ~0.25 – 0.35 giờ |
| | **Tổng cộng 13 thực nghiệm** | | | | **~14 – 18 giờ GPU** | **~6.0 – 9.0 giờ GPU** |

> *(Ghi chú: Nếu chạy đủ **1,000 epoch** cho `01` và `02` trên T4 sẽ tốn khoảng **3.5 – 4.2 giờ** cho BYOL và **4.8 – 6.2 giờ** cho LFSS; mọi notebook đều bật `resume=True` lưu checkpoint mỗi 50 epoch nên có thể chạy nối tiếp an toàn khi Colab hết phiên.)*