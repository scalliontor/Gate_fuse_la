# GateFuse-LA: phân đoạn tâm nhĩ trái khi có ít nhãn

Mã nguồn và kết quả của bài tập lớn môn Học máy, lớp E23TTNT01, nhóm 04, đề tài “Nghiên cứu ảnh hưởng của lượng dữ
liệu gán nhãn đến mô hình phân đoạn tâm nhĩ trái trên ảnh MRI tim”. Câu hỏi chung: khi chỉ có ít khối ảnh có nhãn,
GateFuse có phân đoạn tâm nhĩ trái trên ảnh LGE-MRI tốt hơn U-Net 2D học từ đầu không, và vì sao.

GateFuse là mô hình nhóm đã xây dựng từ trước. Hai bộ mã hóa ViT-B/16 đông cứng (DINOv3 học trên ảnh tự nhiên,
MRI-CORE học trên ảnh MRI) cho hai bản đồ đặc trưng 32 × 32 của mỗi lát cắt ngang. Một cổng học được, tính cho từng
token, trộn hai bản đồ: F = g · P_DINOv3 + (1 − g) · P_MRI-CORE; một bộ giải mã nhẹ sinh mặt nạ, rồi hậu xử lý hình
thái làm sạch mặt nạ 3D. Đối chứng là U-Net 2D học từ đầu và một phương pháp cổ điển (ngưỡng Otsu kèm hình thái học).

## Bốn câu hỏi

Dữ liệu được chia cố định thành 72 khối huấn luyện, 8 khối kiểm định và 20 khối kiểm tra (`prep/splits.json`, trong
mã và bảng kết quả gọi là `main`). "few" là 8 khối đầu của danh sách huấn luyện, "full" là cả 72. Kiểm định chéo 5 fold
dùng 80 khối ngoài tập kiểm tra. Công thức cơ sở là mặc định của `train_ml.py`: hàm mất mát `bce_dice`, không tăng
cường dữ liệu, cổng token, độ rộng đầu 128.

Một số thuật ngữ trong mã và README khác với báo cáo: fold là phần (của kiểm định chéo), seed là hạt, đường cong học là
đường học, đường cong lũy thừa là đường lũy thừa, cổng một giá trị là cổng vô hướng, chênh lệch là hiệu, n* là điểm
giao n_c.

| Phần (thành viên) | Câu hỏi | Mã (`code/`) | Kết quả (`results/`) |
|---|---|---|---|
| 1. Đường học và hậu xử lý theo n (Nguyễn Gia Đức Trung) | Khoảng cách GateFuse − U-Net thay đổi thế nào khi số khối có nhãn n tăng (4, 8, 16, 36, 72), và có phụ thuộc việc chọn khối nào để gán nhãn không? Hậu xử lý có giúp ít đi khi n lớn không? | `make_subsets.py`, `make_draws_dot5.py`, `learning_curve.py`, `pp_vs_n.py`, `lc_draws.py` | `learning_curve/`, `pp_vs_n/`, `lc_draws/` |
| 2. Công thức huấn luyện U-Net (Bế Quốc Khánh) | Hàm mất mát và tăng cường dữ liệu có thu hẹp khoảng cách giữa U-Net và GateFuse ở 8 khối không? Vì sao kết luận đổi chiều giữa tập kiểm tra 20 khối và 80 khối ngoài fold? | `losses.py`, `augment.py`, `recipe_report.py`, `recipe_reversal.py`, `dot5_infer.py` | `recipe_report/`, `recipe_reversal/` |
| 3. Dạng cổng và độ rộng đầu (Vũ Hùng Anh) | Cổng token 32 × 32 có tốt hơn cổng một giá trị cho cả ảnh hoặc cổng theo kênh không? Độ rộng đầu 32 đến 256 có ảnh hưởng không? Mô hình dựa vào bộ mã hóa nào khi cổng bị ép thành hằng số? | `heads_ml.py`, `gate_analysis.py`, `gate_forcing.py`, `dot5_infer.py`, `dot5_gmean.py`, `dot5_gsweep.py` | `gate_analysis/`, `gate_forcing/` |
| 4. Kiểm định chéo, hiệu chuẩn và bất đồng hạt giống (Phạm Tuấn Anh) | Trên 80 khối ngoài fold, khoảng tin cậy 95 % của chênh lệch GateFuse − U-Net có loại trừ 0 không? Xác suất dự đoán có được hiệu chuẩn tốt không, và độ bất đồng giữa các seed có báo trước khối kém không? | `make_folds.py`, `evaluate_ml.py`, `stats_ml.py`, `calibration.py`, `cv_seeds.py`, `triage.py` | `evaluate_ml/`, `stats_ml/`, `calibration/`, `cv_seeds/`, `triage/` |

`train_ml.py` dùng chung cho cả bốn phần; nó nạp `losses.py`, `augment.py` và `heads_ml.py`. Mọi script phân tích dùng
`stats_ml.py`: kiểm định Wilcoxon cặp theo khối, hiệu chỉnh Holm trong từng họ so sánh, khoảng tin cậy bootstrap
10.000 lần lấy mẫu lại (seed 0), kiểm định Friedman với hệ số W của Kendall.

Các lượt chạy chia thành năm đợt (trong mã và trong `plans/` gọi là night 1 đến night 5). Đợt 1 là các lượt của mô
hình gốc (`runs/`), đợt 2 và 3 là các thí nghiệm chính của bốn phần, đợt 4 (`cv_seeds/`) lặp lại mọi so sánh 8 khối
trên 80 khối ngoài fold với 3 seed, đợt 5 gồm bốn phân tích bổ sung (`lc_draws/`, `recipe_reversal/`, `gate_forcing/`,
`triage/`). Đợt 4 và 5 được thêm sau khi đã có kết quả của các đợt trước và được báo cáo là phân tích bổ sung. Danh
sách lượt chạy của đợt 2 đến 5 được viết trước khi chạy và nằm trong `plans/`; kế hoạch của đợt 4 và 5 còn ghi cả cách
phân tích và quy tắc đọc kết quả (khóa `analysis_plan`).

## Cấu trúc thư mục

```
code/
  mã gốc của GateFuse:
    config.py, data_prep.py, encoders.py, extract_features.py, models.py, train.py, classical.py,
    postprocess.py, metrics.py, evaluate.py, analysis.py, benchmark.py, figures.py, make_tables.py,
    make_samples.py, demo.py, make_video.py, make_pptx.py
  thí nghiệm của môn Học máy:
    train_ml.py          bản sao của train.py thêm --split-file, --loss, --aug, --fusion; bắt buộc --out
    make_subsets.py      file chia cho đường cong học (n = 4, 8, 16, 36, 72 và hai lần bốc ngẫu nhiên 8 khối)
    make_draws_dot5.py   hai lần bốc ngẫu nhiên ở n = 4, 16, 36 (đợt 5), cùng quy tắc với make_subsets.py
    make_folds.py        file chia cho kiểm định chéo 5 fold
    losses.py            hàm mất mát theo tên: bce_dice, soft_dice, focal_tversky
    augment.py           tăng cường dữ liệu cho U-Net, chạy trên thiết bị huấn luyện
    heads_ml.py          kiểu cổng theo tên: token, scalar, channel
    evaluate_ml.py       chấm điểm mọi lượt chạy sau từng kiểu hậu xử lý
    stats_ml.py          kiểm định cặp, Holm, bootstrap, Friedman; câu hỏi kiểm định chéo
    calibration.py       ECE, Brier, temperature scaling, độ bất đồng giữa các seed
    learning_curve.py    đường cong học, khoảng cách theo n, đường cong lũy thừa và điểm giao
    pp_vs_n.py           lợi ích của hậu xử lý theo n
    recipe_report.py     sáu công thức huấn luyện U-Net ở 8 khối, công thức chọn được ở 72 khối
    gate_analysis.py     kiểu cổng, độ rộng đầu, giá trị cổng theo vùng
    cv_seeds.py          đợt 4: mọi so sánh 8 khối trên 80 khối ngoài fold, 3 seed
    lc_draws.py          đợt 5: ba tập huấn luyện ở mỗi n, khớp lại đường cong lũy thừa
    recipe_reversal.py   đợt 5: thiết kế 2 × 2 tách ảnh hưởng của tập huấn luyện và tập đánh giá
    gate_forcing.py      đợt 5: ép cổng thành hằng số trên 15 mô hình của kiểm định chéo
    dot5_infer.py        đợt 5: cho các mô hình đã huấn luyện dự đoán lại (ô B, ô C, cổng ép 1, 0 và 0,5)
    dot5_gmean.py        đợt 5: cổng ép bằng giá trị trung bình của chính mô hình
    dot5_gsweep.py       đợt 5: cổng ép 0,1 đến 0,4
    triage.py            đợt 5: xếp danh sách khối cần xem lại theo độ bất đồng giữa các seed
tests/      kiểm thử trên CPU với dữ liệu giả nhỏ
results/    bảng và hình đã tổng hợp (CSV, JSON, TXT, PNG; không có ảnh MRI)
plans/      danh sách lượt chạy của đợt 2 đến 5, kèm kế hoạch phân tích của đợt 4 và 5 (JSON)
requirements.txt      phiên bản mô hình gốc đã dùng (Apple M2 Pro)
requirements-ml.txt   phiên bản đã dùng cho các thí nghiệm của môn Học máy
```

`lc_draws.py`, `recipe_reversal.py` và `gate_forcing.py` là bản viết lại của các script đã dùng khi chạy; chạy trên
cùng đầu vào, chúng cho lại đúng các bảng trong `results/lc_draws/`, `results/recipe_reversal/` và
`results/gate_forcing/`.

## Dữ liệu và trọng số

Không có gì dưới đây nằm trong gói mã. Mọi thứ nằm trong thư mục làm việc `LA_WORK` (biến môi trường; mặc định là
`work/` cạnh `code/`).

* **Dữ liệu**: 100 khối có nhãn của *2018 Left Atrium Segmentation Challenge* (Xiong và cs., Medical Image Analysis 2021),
  bản `.h5` đã cắt quanh tâm nhĩ do kho UA-MT phân phối, commit `88ed29ad794f877122e542a7fa9505a76fa83515` của
  <https://github.com/yulequan/UA-MT>. Chỉ dùng cho học tập và nghiên cứu theo điều khoản của ban tổ chức cuộc thi.
* **DINOv3 ViT-B/16**: tự tải qua `timm` (`vit_base_patch16_dinov3.lvd1689m`, Hugging Face
  `timm/vit_base_patch16_dinov3.lvd1689m`, revision `c6a5fb7d12bbd3cf3b0079253141c3332aaed7da`, `model.safetensors`
  342.579.728 byte, SHA-256 `1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332`), theo giấy phép
  DINOv3 của Meta.
* **MRI-CORE ViT-B/16** (Apache-2.0, <https://github.com/mazurowski-lab/mri_foundation>): file `MRI_CORE_vitb.pth`,
  435.830.190 byte, SHA-256 `0ca90aeba09568f2e10a2e9851d2f2e22b21796067f5dfc7d65548e1a3078276`, tải từ Google Drive
  bằng `gdown`.
* Lát đã xử lý (`prep/`, khoảng 1,1 GB), đặc trưng đã trích (`features/`, khoảng 28 GB ở float16), checkpoint và dự
  đoán của từng lượt chạy (`runs/`, `runs_ml/`) đều do các lệnh dưới đây sinh ra.

```powershell
$env:LA_WORK = "<thư mục làm việc, cần khoảng 35 GB trống>"
git clone --filter=blob:none --sparse https://github.com/yulequan/UA-MT.git "$env:LA_WORK/data/uamt_src"
git -C "$env:LA_WORK/data/uamt_src" sparse-checkout set data
git -C "$env:LA_WORK/data/uamt_src" checkout 88ed29ad794f877122e542a7fa9505a76fa83515
New-Item -ItemType Directory -Force "$env:LA_WORK/weights/mricore" | Out-Null
gdown 1nPkTI3H0vsujlzwY8jxjKwAbOCTJv4yW -O "$env:LA_WORK/weights/mricore/MRI_CORE_vitb.pth"
```

Trên Linux hoặc macOS thay dòng đầu bằng `export LA_WORK=<thư mục>` và các đường dẫn bằng `$LA_WORK/...`.

## Môi trường

Python 3.12.6. Các thí nghiệm chạy trên Windows 11 với GPU NVIDIA RTX 3050 Ti Laptop (4 GB), PyTorch 2.5.1 bản
CUDA 12.1, mỗi lúc một lượt chạy trên GPU. Phiên bản các gói nằm trong `requirements-ml.txt`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-ml.txt
```

Mã tự chọn `cuda`, `mps` hoặc `cpu`. Trên Windows đặt `HF_HUB_DISABLE_SYMLINKS_WARNING=1` để bỏ cảnh báo của
Hugging Face.

## Cách chạy

Chạy từ thư mục gốc của gói (`gatefuse-la/`), với `LA_WORK` đã đặt như trên.

**1. Chuẩn bị dữ liệu và đặc trưng.**

```powershell
python code/data_prep.py --raw "$env:LA_WORK/data/uamt_src/data"   # 8.800 lát -> prep/ (images.npy, labels.npy, meta.csv, splits.json)
python code/extract_features.py --encoder dinov3                   # -> features/dinov3.npy
python code/extract_features.py --encoder mricore                  # -> features/mricore.npy
```

**2. Đợt 1: 24 lượt của mô hình gốc bằng `train.py`**, kết quả vào `runs/`; rồi đối chứng cổ điển:

```powershell
foreach ($lab in 'full','few') { foreach ($m in 'gate','unet') { foreach ($s in 0,1,2) {
    python code/train.py --model $m --labels $lab --seed $s } } }
foreach ($m in 'dinov3','mricore','concat') { foreach ($s in 0,1,2) { python code/train.py --model $m --labels few --seed $s } }
foreach ($s in 0,1,2) { python code/train.py --model concat --labels full --seed $s }
python code/classical.py
```

**3. File chia dữ liệu** (xác định, sinh từ `prep/splits.json`, ghi vào `LA_WORK/splits/`):

```powershell
python code/make_subsets.py      # n4, n8, n16, n36, n72, n8_draw1, n8_draw2
python code/make_folds.py        # fold0_full ... fold4_few
python code/make_draws_dot5.py   # n4_draw1 ... n36_draw2 (đợt 5)
```

**4. Đợt 2 và 3 bằng `train_ml.py`**, kết quả vào `runs_ml/<tên>` (`--out` là bắt buộc). Với các tùy chọn mặc định,
`train_ml.py` huấn luyện y hệt `train.py`. Khi có `--split-file`, `--labels` chỉ chọn lịch huấn luyện: `few` là 2.000
vòng, `full` là 4.000 vòng. Mỗi dòng dưới đây chạy với seed 0, 1, 2 (hai lần bốc ngẫu nhiên và kiểm định chéo chỉ seed 0).
Các script phân tích nhận ra lượt chạy qua `config.json` của nó, không qua tên thư mục; tên đầy đủ của từng lượt nằm trong
`plans/night2_plan.json` và `plans/night3_plan.json`.

| Nhóm | Lệnh (rút gọn, thêm `--seed S --device cuda --out $env:LA_WORK/runs_ml/<tên>_sS`) | Số lượt |
|---|---|---|
| Cổng một giá trị, theo kênh (8 khối) | `--model gate --labels few --fusion scalar` hoặc `--fusion channel` | 6 |
| Độ rộng đầu 32, 64, 256 (8 khối) | `--model gate --labels few --width 32` | 9 |
| Cổng một giá trị, theo kênh (72 khối) | `--model gate --labels full --fusion scalar` hoặc `--fusion channel` | 6 |
| Đường cong học n = 4 | `--model gate` hoặc `unet`, `--labels few --split-file $env:LA_WORK/splits/n4.json` | 6 |
| Đường cong học n = 16, 36 | `--model gate` hoặc `unet`, `--labels full --split-file $env:LA_WORK/splits/n16.json` | 12 |
| Hai lần bốc ngẫu nhiên 8 khối (seed 0) | `--labels few --split-file $env:LA_WORK/splits/n8_draw1.json` | 4 |
| Đối chứng lịch 4.000 vòng ở 8 khối | `--labels full --split-file $env:LA_WORK/splits/n8.json` | 6 |
| Công thức U-Net (8 khối) | `--model unet --labels few` với `--loss soft_dice` hoặc `focal_tversky` và `--aug none`, và với `--loss bce_dice`, `soft_dice` hoặc `focal_tversky` và `--aug on` | 15 |
| Công thức tốt nhất ở 72 khối | `--model unet --labels full --loss <loss> --aug <aug>` (chọn bởi `recipe_report.py`) | 3 |
| Kiểm định chéo 5 fold | `--model gate` hoặc `unet`, `--labels full` hoặc `few`, `--split-file $env:LA_WORK/splits/fold0_full.json` | 20 |

Điểm n = 8 và n = 72 của đường cong học, cổng token, `dinov3`, `mricore`, `concat` và U-Net với công thức cơ sở lấy từ
các lượt của đợt 1.

**5. Đợt 4 và 5.** Đợt 4 gồm 96 lượt, đợt 5 gồm 12 lượt; lệnh đầy đủ của từng lượt (trường `args`) nằm trong
`plans/night4_plan.json` và `plans/night5_plan.json`, mọi đường dẫn viết tương đối so với `LA_WORK`.

Mỗi lượt xong để lại `summary.json`; khi chạy lại cả danh sách, bỏ qua lượt nào đã có file này (`evaluate_ml.py` cũng
bỏ qua và nêu tên lượt chưa có `summary.json`). Thời gian trung bình của một lượt trên máy ở mục "Môi trường": GateFuse
4,8 phút ở 8 khối và 17,6 phút ở 72 khối; U-Net 8,0 và 15,9 phút.

**6. Chấm điểm và phân tích** (chạy trên CPU, ghi vào `LA_WORK/analysis/`):

```powershell
python code/evaluate_ml.py       # mọi lượt trong runs/ và runs_ml/ -> analysis/evaluate_ml/per_case.csv, summary.csv
python code/recipe_report.py     # chọn công thức tốt nhất theo Dice trên tập kiểm định -> best_recipe.json
```

Rồi huấn luyện công thức đó ở 72 khối (lệnh nằm trong khóa `night3_args` của `best_recipe.json`; nếu đó chính là U-Net
với công thức cơ sở thì không cần, vì `runs/unet_full_s*` đã có), chạy lại `evaluate_ml.py` cho các lượt mới, và chạy các
phân tích còn lại:

```powershell
python code/recipe_report.py
python code/stats_ml.py
python code/gate_analysis.py
python code/learning_curve.py
python code/pp_vs_n.py
python code/calibration.py
```

Đợt 4: chấm các lượt `runs_ml/cv_fold*_few_*` (truyền đường dẫn từng lượt) bằng `evaluate_ml.py` với
`--out $env:LA_WORK/analysis/cv_seeds/evaluate_ml`, chạy `calibration.py` trên các lượt GateFuse và U-Net đó với
`--out $env:LA_WORK/analysis/cv_seeds/calibration`, rồi `python code/cv_seeds.py`.

Đợt 5: `recipe_reversal.py` và `gate_forcing.py` cần thêm một bước suy luận lại, không huấn luyện thêm. Các lệnh
dưới đây (dùng GPU nếu có) cho những mô hình đã huấn luyện dự đoán lại và ghi vào `LA_WORK/infer_dot5/` dưới dạng thư
mục lượt chạy. Trước khi dự đoán, mỗi mô hình phải dự đoán lại đúng `pred_test.npz` của chính nó, nếu không script dừng.

```powershell
python code/dot5_infer.py cellB   # ô B: 30 mô hình của các fold, trên 20 khối kiểm tra main
python code/dot5_infer.py cellC   # ô C: 6 mô hình học trên 8 khối cố định, trên 64 khối của nhóm 80 khối
python code/dot5_infer.py gate    # 15 mô hình GateFuse của các fold: cổng học được, cổng ép 1, 0 và 0,5
python code/dot5_gmean.py         # cổng ép bằng giá trị trung bình của chính mô hình
python code/dot5_gsweep.py        # cổng ép 0,1; 0,2; 0,3 và 0,4
```

Chấm bằng `evaluate_ml.py <thư mục> --splits test --pp raw --out $env:LA_WORK/analysis/dot5/<tên>/evaluate_ml`:

| `<tên>` | Thư mục được chấm |
|---|---|
| `recipe_reversal` | `infer_dot5/cellB`, `infer_dot5/cellC`, `runs_ml/recipe_bce_dice_augon_s0` đến `_s2`, `runs/unet_few_s0` đến `_s2` |
| `gate`, `gate_gmean`, `gate_sweep` | thư mục cùng tên trong `infer_dot5/` |
| `lc_draws` | các lượt `runs_ml/lc_n*_s0`, `runs/gate_few_s0`, `runs/unet_few_s0` |

Sau đó chạy `lc_draws.py`, `recipe_reversal.py`, `gate_forcing.py` và `triage.py`; `triage.py` chỉ đọc
`analysis/cv_seeds/calibration/disagreement.csv`. Đường dẫn mặc định và lệnh mẫu nằm ở đầu từng script.

## Kết quả

`results/` là bản sao các file nhỏ của những thư mục `analysis/` trên:

```
evaluate_ml/      summary.csv: điểm trung bình của mọi lượt (Dice, Jaccard, HD95, ASD, sai số thể tích) theo tập và kiểu hậu xử lý
stats_ml/         GateFuse − U-Net trên tập kiểm tra main và trên 80 khối ngoài fold; ci_width.png
calibration/      ECE, Brier, temperature scaling, đường tin cậy, AUROC của độ bất đồng giữa các seed
learning_curve/   điểm của đường cong học, khoảng cách theo n, đường cong lũy thừa, điểm giao n*, hai lần bốc, lịch 4.000 vòng
pp_vs_n/          lợi ích của từng kiểu hậu xử lý theo n, tương quan Spearman
recipe_report/    sáu công thức U-Net, công thức chọn trên tập kiểm định (best_recipe.json), so sánh ở 72 khối
gate_analysis/    kiểu cổng, độ rộng đầu, hiệu quả tính toán, giá trị cổng theo vùng
cv_seeds/         đợt 4: so sánh 8 khối trên 80 khối ngoài fold, 3 seed; calibration/ của các lượt này;
                  evaluate_chk/: kiểm tra đặc trưng trích lại cho cùng kết quả với đặc trưng ban đầu
lc_draws/         đợt 5: khoảng cách theo từng tập huấn luyện, theo n, và đường cong lũy thừa khớp lại
recipe_reversal/  đợt 5: bốn ô của thiết kế 2 × 2, phân rã chênh lệch, từng fold của ô B, ảnh hưởng của một khối
gate_forcing/     đợt 5: cổng học được so với cổng ép thành hằng số, thống kê cổng của 15 mô hình
triage/           đợt 5: độ phủ và AURC khi xếp khối theo độ bất đồng; triage.png
```

`per_case.csv` (mỗi hàng một khối, một lượt, một kiểu hậu xử lý) và `per_run/` không được đưa vào; `evaluate_ml.py`
sinh lại chúng. Trong `results/recipe_report/best_recipe.json` đường dẫn được viết tương đối so với `LA_WORK`.

## Kiểm thử

```powershell
python -m pip install -r requirements-ml.txt
python -m pytest tests -q
```

Kiểm thử chạy trên CPU với một `LA_WORK` giả rất nhỏ (vài lát và đặc trưng ngẫu nhiên), không cần dữ liệu thật. Trong
đó có phép kiểm tra rằng `train_ml.py` với các tùy chọn mặc định huấn luyện giống hệt `train.py` đến từng bit.
