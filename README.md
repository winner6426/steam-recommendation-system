# Steam Recommendation System

Gợi ý game Steam từ review (`is_recommended`), so sánh ba thí nghiệm trên cùng giao thức chia theo thời gian:
MF/CF (Phase 1), Hybrid CF + content (Phase 2) và cùng Hybrid với InfoNCE (Phase 3).
Thiết kế và giao thức: [architecture.md](architecture.md). Kế hoạch và kết quả: [project.md](project.md).

## Kết quả chính (test, 912.762 user, cutoff 2022-09-30)

| Mô hình | NDCG@10 | Recall@10 |
|---|---|---|
| Popularity | 0,0181 | 0,0338 |
| Recent popularity (60 ngày) | 0,0372 | 0,0767 |
| MF + BCE | 0,0209 | 0,0456 |
| Hybrid + BPR + in-batch negatives | 0,0353 | 0,0630 |
| **Hybrid + InfoNCE + in-batch negatives** | **0,0393** | 0,0710 |

InfoNCE hơn BPR khi dùng cùng in-batch negatives (+0,0037 NDCG@10, thắng 3/3 seed).
Chi tiết, kiểm định và giới hạn: [project.md](project.md) §6.

## Cài đặt

Python 3.12.

```powershell
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements-models.txt
pip install -e .
```

## Chạy demo

```powershell
python scripts/serve_demo.py --config configs/demo.yaml
```

Mở http://127.0.0.1:8000 (thêm `--port 8080` nếu cổng bận). Trên trang có thể:

- nhập `user_id` hoặc chọn user mẫu để xem review và gợi ý của từng mô hình; game user review tích cực sau cutoff được đánh dấu "trúng";
- ở mục **Người chơi mới**, chọn tối đa 5 game/tag để nhận gợi ý; không chọn gì thì hiện game phổ biến.

Demo cần hai thứ **không có trong Git** (quá lớn), đường dẫn đặt trong `configs/demo.yaml`:

| File | Dung lượng | Nguồn |
|---|---|---|
| `artifacts/bundles/main-test-batchneg-seed43/` | ~430 MB | `scripts/export_bundle.py` từ checkpoint đã train |
| `data/processed/steamrec.duckdb` | ~650 MB | `python scripts/prepare_data.py --config configs/data.json` từ dataset gốc trong `data/` |

## Online test (interleaving với người thật)

```powershell
python scripts/serve_online.py --host 0.0.0.0     # người tham gia cùng Wi-Fi mở địa chỉ được in ra
python scripts/analyze_online.py                  # sau buổi test
```

Module riêng `src/steamrec/online/`, dùng cùng bundle và database với demo. Thiết kế, cách chạy buổi test, cách chọn cặp mô hình và giới hạn có trong [docs/online-test.md](docs/online-test.md).

## Chạy test

```powershell
python -m pytest -q
```

Test dùng dữ liệu giả lập nhỏ, không cần `data/` hay `artifacts/`.

## Cấu trúc

```
configs/        protocol, trial của từng phase, cấu hình demo
scripts/        chuẩn bị dữ liệu, train/đánh giá, kiểm định, export bundle, demo
src/steamrec/   data, features, models, losses, training, evaluation, baselines, serving, online
tests/          unit test
experiments/    manifest dữ liệu và kết quả từng run (experiments/runs/)
```

Train toàn bộ dữ liệu chạy trên Kaggle GPU; lệnh và quy tắc chọn cấu hình ở đầu `scripts/run_experiments.py`.
