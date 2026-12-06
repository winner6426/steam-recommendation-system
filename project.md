# Kế hoạch dự án: Steam Game Recommender

## 1. Mục tiêu và phạm vi

Xây dựng hệ thống xếp hạng Top-K game cho user từ lịch sử review Steam. Dự án tiến hành ba phase có thể so sánh: **(1) CF bằng Matrix Factorization, (2) CF + content, (3) hybrid + contrastive learning**. [architecture.md](architecture.md) là đặc tả luồng dữ liệu, công thức và phục vụ tương ứng.

Câu hỏi nghiên cứu:

1. MF/CF có vượt mốc Popularity khi gợi ý game chưa được user review không?
2. Thêm description/tags có cải thiện Top-K và cold item không?
3. InfoNCE với nhiều negative có cải thiện so với hybrid train bằng BCE/BPR không?

Kết quả Phase 3 không được giả định trước. Chọn mô hình/cấu hình theo validation trên giao thức cố định; test chỉ đánh giá lựa chọn đó, kèm phân tích trade-off về tốc độ và cold start.

## 2. Dataset và giới hạn cần nhớ

| Tệp | Dữ liệu dùng | Lưu ý |
|---|---|---|
| `data/raw/recommendations.csv` | `user_id`, `app_id`, `date`, `is_recommended`, `hours`, `review_id` | Review `False` là negative xác nhận cho game đó; không có review là unknown |
| `data/raw/games.csv` | `app_id`, `title`, `date_release`, platform | `positive_ratio`, `rating`, `user_reviews` có nguy cơ rò rỉ thông tin thời gian |
| `data/raw/games_metadata.json` | `app_id`, `description`, `tags` | 20,39% thiếu description; 2,42% thiếu cả description và tags |
| `data/raw/users.csv` | `user_id`, `products`, `reviews` | `products` và `reviews` là **số lượng**, không phải danh sách game hoặc nội dung review |

Theo `data/dataset_report.txt`, có 41.154.794 review, trong đó 35.304.398 `True` và 5.850.396 `False`. Có 13.781.059 user và 37.610 game xuất hiện trong review; catalog có 50.872 game. Trung bình số review trên mỗi user có review xấp xỉ 3, nên phải báo cáo riêng hiệu quả với user ít lịch sử. Báo cáo hiện còn ghi đường dẫn cũ `archive/` bên trong; file dữ liệu thực tế đang nằm trong `data/raw/`.

Dataset **không có** danh sách toàn bộ game user đã sở hữu/chơi, click, session hoặc thuộc tính nhân khẩu học. Hệ thống có thể loại game user đã review, nhưng không thể cam kết loại toàn bộ game họ từng chơi. Không sử dụng Knowledge Graph hay session-based recommendation trong phạm vi chính.

## 3. Công việc chung trước ba phase

### 3.1. Tạo dữ liệu sạch có thể tái lập

- Hoàn tất kiểm tra toàn bộ bốn nguồn và xác định quy tắc xử lý bất thường theo [architecture.md, mục 3.1](architecture.md#31-điều-kiện-nạp-toàn-bộ-và-lưu-trữ-preprocess), rồi **nạp tất cả dữ liệu để preprocess toàn bộ**. Luồng chính không giới hạn dòng hoặc lấy mẫu; smoke là chế độ kiểm thử tùy chọn. Giữ các file gốc trong `data/raw/` nguyên trạng.
- Triển khai `scripts/prepare_data.py` với `configs/data.json`, package/dependencies trong `pyproject.toml` và các module `src/steamrec/data/{io,clean,validate,split,manifest}.py`. Theo thiết kế mục 3 của `architecture.md`: `load_file` đọc cả bốn nguồn, clean và validate trước, chỉ sau đó lưu các bảng `interactions`, `games`, `users`, `content` vào database bền vững. Không lưu bảng raw, không thêm hậu tố `_clean`, không yêu cầu thư mục `run_*`.
- Lưu bốn bảng riêng, không ghép toàn bộ cột thành một bảng interaction lớn. Dữ liệu interactions giữ review lặp; bước snapshot áp dụng dedup theo cutoff tại mục 3 của `architecture.md`, rồi tạo mapping ID và artifact phục vụ train/evaluate. `split.py` hiện có helper dedup; phần tạo snapshot đầy đủ chờ chọn `T1/T2` từ báo cáo tháng.
- Giữ Parquet cuối sau preprocess theo đường dẫn config; bảo toàn đầy đủ cột nguồn và thứ tự 8/13/3 của recommendations/games/users theo schema tại `architecture.md`, không thêm cờ vào ba bảng này. Test schema và giá trị các cột đã giữ, kiểm tra số dòng Parquet cuối; các trường có nguy cơ leakage được lưu nhưng không tự động dùng làm feature.
- Đối chiếu số dòng cả bốn nguồn với dữ liệu giữ lại/cách ly, mở lại database xác nhận bảng và số dòng. Ghi SHA-256 input, quy tắc xử lý, audit join/ngày/content, thống kê tháng và artifact vào manifest theo đường dẫn config. Kiểm thử pipeline trên fixture có nhãn trái nhau, ngày sai, ID trùng và content thiếu trước khi bàn giao mã; báo riêng việc preprocess dữ liệu thật đã chạy hay chưa.
- Không gán `0` cho tất cả ô trống của ma trận user-game. `hours` có thể thử làm confidence weight sau baseline; không thay thế nhãn `is_recommended`.

**Hoàn thành bước preprocess khi:** cả bốn nguồn đã được nạp đầy đủ vào bảng bền vững, dữ liệu sạch và báo cáo được tạo trên toàn bộ input, kiểm tra số dòng và khả năng mở lại database đạt yêu cầu, có manifest tái lập. Đây là tiêu chí hoàn thành cần thực hiện, không phải khẳng định pipeline hiện đã chạy toàn bộ.

### 3.2. Khóa split và evaluator

- Chọn hai mốc `T1 < T2` từ phân bố ngày review. Validation: train bằng review `date ≤ T1`, dự đoán positive `(T1,T2]`; chọn hyperparameter tại đây. Test: retrain **từng model với cùng cấu hình đã chọn** bằng review `date ≤ T2`, rồi dự đoán positive `date > T2`. Không dùng test để chỉnh cấu hình.
- Ở mỗi cutoff, chỉ dùng dữ liệu đã có để tính popularity, mapping ID, lịch sử user và negative. User đủ điều kiện có ít nhất một positive trước/đúng cutoff và một positive hợp lệ sau cutoff; đánh giá **mọi user đủ điều kiện**, không dùng cohort mẫu làm kết quả cuối.
- Với mỗi user, chấm điểm **toàn bộ catalog hợp lệ tại cutoff** cho mọi model: game đã phát hành trước/đúng cutoff, chưa được user review đến cutoff. Không lọc theo review tương lai. Positive target phát hành sau cutoff hoặc không có ngày phát hành hợp lệ không thể xếp hạng ở snapshot đó; báo cáo số bị loại.
- Tính `Recall@10/20`, `NDCG@10/20`, thêm HitRate@K và coverage. Popularity dùng cùng snapshot/candidate/evaluator. Chấm điểm theo batch, giữ Top-K, không tạo ma trận user-game đặc.

### 3.3. Khóa chiến lược negative

Thí nghiệm chính ghép mỗi positive `(u,p)` với: (a) game user đã review `False` trước cutoff, nếu có; (b) game chưa review lấy ngẫu nhiên từ catalog hợp lệ. Nguồn (b) chỉ là **mẫu âm giả định**, cho trọng số thấp hơn review `False`. Không sử dụng review tương lai để loại/chứng thực negative. Giữ cùng định nghĩa sampler, tỷ lệ nguồn và seed cho các model đối chứng; sinh mẫu xác định được theo snapshot/epoch/positive thay vì bắt buộc lưu toàn bộ negative pool trên đĩa.

Semantic semi-hard negative theo content là **ablation riêng sau baseline**: thử vùng tương đồng vừa phải, tránh game giống positive nhất vì nguy cơ false negative. Nếu so tác dụng kiến trúc/loss ở ablation này, chạy lại các đối chứng với cùng sampler semantic. Vùng top 5–20%, số lượng negative, tỷ lệ trộn và trọng số là hyperparameter chọn bằng validation; không trộn metric ablation với bảng chính.

**Hoàn thành phần chung khi:** có định nghĩa hai snapshot và dữ liệu theo cutoff, sampler tái lập được từ config/seed, thống kê sau xử lý, manifest và evaluator full-catalog chạy được với Popularity trên tất cả user đủ điều kiện.

## 4. Phase 1 — CF bằng Matrix Factorization

### Model và huấn luyện

Tạo hai bảng `U[num_users, d]`, `V[num_games, d]`, thử `d=64` trước. Điểm là `s1(u,i)=U[u]·V[i]/sqrt(d)`. Mỗi bước: lấy batch `(u,i,label,weight)`, tính score, tính loss, backpropagation rồi cập nhật `U,V` bằng optimizer. Các ô user-game không có review không được xem là nhãn thật 0.

Train ít nhất hai cấu hình **cùng model MF**:

- `MF+BCE`: weighted binary cross entropy trên positive, explicit negative và sampled unknown; review `False` đáng tin hơn sampled unknown.
- `MF+BPR`: với `(u,p,n)`, tối ưu `−log σ(s1(u,p)−s1(u,n))` để trực tiếp học thứ tự Top-K.

Popularity là baseline không cần train embedding. Chọn learning rate, regularization, embedding dimension và thời điểm dừng bằng validation. Dùng PyTorch `nn.Embedding`; chạy smoke test local trên tập nhỏ để phát hiện lỗi, nhưng job kết quả cuối phải dùng **toàn bộ review hợp lệ** trong cửa sổ train của snapshot trên Kaggle/máy khác. Với 13,8 triệu user, bảng embedding ID toàn bộ có thể tốn nhiều GB trước cả gradient/optimizer state: ước tính RAM/VRAM, đĩa tạm và thời gian từ benchmark nhỏ trước khi chạy; đọc dữ liệu theo batch và lưu checkpoint có thể tiếp tục sau gián đoạn. Không khẳng định một môi trường Kaggle bất kỳ đủ tài nguyên trước khi đo.

### Kiểm chứng và đầu ra

- Chứng minh loss giảm và điểm positive đã biết thường cao hơn negative trên validation.
- Đo Top-K cho Popularity, `MF+BCE`, `MF+BPR` trên cùng evaluator; validation dùng snapshot `T1`, test dùng model retrain đến `T2`.
- Lưu checkpoint, mapping ID theo snapshot, config/seed, số dòng train/user test, thời gian/bộ nhớ chạy, bảng metric và ví dụ Top-K đã loại game review đến cutoff.

**Câu trả lời Phase 1:** chỉ dùng collaborative signal có đủ mạnh làm baseline không? MF chưa xử lý được game/user hoàn toàn mới bằng ID embedding.

## 5. Phase 2 — Thêm content vào CF

### Tạo feature nội dung

Ghép description và tags của game thành văn bản, xử lý giá trị thiếu. Bắt đầu với TF-IDF + TruncatedSVD hoặc một Sentence Transformer có sẵn để có vector dense `c_i`/game; lưu cùng version encoder. Nếu fit TF-IDF/SVD, chỉ dùng game đủ điều kiện tại cutoff của snapshot; encoder pretrained chỉ dùng suy luận. Metadata chỉ là snapshot hiện tại nên vẫn phải ghi rõ giới hạn lịch sử. Có thể thêm platform ổn định; tạm tránh các trường tổng hợp review hoặc giá/discount thay đổi theo thời gian trong thí nghiệm chính.

### Model và huấn luyện

Giữ `U[u]`, `V[i]` từ cấu trúc Phase 1, thêm lớp chiếu `W`:

```text
g_i = V[i] + W c_i
s2(u,i) = U[u] · g_i / sqrt(d)
```

Train `U,V,W` với **cùng snapshot, định nghĩa sampler chính và BCE** của Phase 1; điều này cho phép so sánh `MF+BCE` với `Hybrid+BCE`. Nếu khởi tạo từ checkpoint Phase 1 rồi fine-tune, cho baseline Phase 1 train tiếp cùng số bước. **Bắt buộc chạy `Hybrid+BPR`** để có đối chứng ranking trước Phase 3. Thử ID dropout để nhánh content học cách dự đoán khi game không có embedding từ tương tác.

### Kiểm chứng và đầu ra

- Báo cáo `Hybrid+BCE − MF+BCE` và `Hybrid+BPR − MF+BPR` trên cùng user/candidate/metric.
- Đánh giá riêng nhóm game ít review và **cold item giả lập**: giấu interaction train của một nhóm game nhưng giữ description/tags, rồi đo khả năng tìm positive test của nhóm này.
- Lưu checkpoint hybrid, text encoder/version, content vectors và bảng ablation có/không có content.

**Câu trả lời Phase 2:** content cải thiện kết quả nào, và có giúp game mới/ít review không? Game thiếu cả description/tags cần fallback; cold user chưa được giải quyết bởi game content tower.

## 6. Phase 3 — Hybrid với contrastive learning

### Model và huấn luyện

Giữ **nguyên** `U[u]` và `g_i=V[i]+Wc_i` của Phase 2. Với một positive `p` và nhiều negative `N`, tối ưu:

```text
q(u,i) = s2(u,i) / τ
L = -log( exp(q(u,p)) /
          [exp(q(u,p)) + Σ(n∈N) w_n exp(q(u,n))] )
```

Thử `τ` và trọng số từng nguồn negative trên validation. Không yêu cầu mỗi user phải có explicit negative. Giữ nguồn sampler chính tương đương với Phase 2; nếu bổ sung số lượng mẫu, chạy đối chứng để tách tác dụng của sampler khỏi tác dụng của loss. Không dùng in-batch negatives chưa được lọc như một nhãn âm chắc chắn.

InfoNCE với một negative và trọng số 1 có dạng tương đương BPR sau khi thay thang điểm; vì vậy thí nghiệm chính phải dùng nhiều negative và so sánh với `Hybrid+BPR` đủ mạnh.

### Kiểm chứng và đầu ra

- Cùng evaluator, so sánh `Hybrid+InfoNCE` với `Hybrid+BCE` và `Hybrid+BPR` trên warm/sparse user, warm/cold item.
- Ablation riêng: explicit only khi có dữ liệu, semantic+random, mixed; thử khoảng similarity và temperature. Khi đổi sampler, chạy đối chứng Hybrid+BCE/BPR tương ứng. Báo cáo cả trường hợp Phase 3 không thắng.
- Lưu checkpoint, seed và phiên bản sampler, hyperparameter, manifest dữ liệu/snapshot và bảng metric cuối; không yêu cầu lưu vật lý mọi cặp negative.
- **Kiểm định ghép cặp (khai báo trước khi chạy, 2026-12-05):** so sánh chính là `Hybrid+InfoNCE` trừ `Hybrid+BPR` trên NDCG@10 của test, mức α = 0,05. Theo user: chênh lệch trung bình, khoảng tin cậy 95% bootstrap (1.000 lần lấy mẫu lại user), Wilcoxon signed-rank và paired t-test, số user thắng/hòa/thua. Theo seed: paired t-test và sign test chính xác. Recall@10, NDCG@20, Recall@20 và các cặp khác (`Hybrid+InfoNCE` so với `Hybrid+BCE`, `MF+BCE`; `Hybrid+BCE` so với `MF+BCE`; mọi model so với Popularity) là phụ, p-value hiệu chỉnh Holm theo từng metric; luôn báo cáo kể cả khi bất lợi. Công cụ: `scripts/paired_test.py` (`src/steamrec/evaluation/paired.py`). Test từ nay ghi metric từng user cạnh checkpoint (`<checkpoints>/<run>/test/<family>.per_user.npz`). Với các run đã có, metric từng user được tính lại từ bundle (vector user `float16`), sau đó đối chiếu trung bình với `test.csv`. Kiểm định chỉ báo cáo, không chọn lại cấu hình.
  - **Kết quả trên run chính** (`experiments/runs/paired-main-test-v1.json`; bundle `main-test-v1`, seed 42, InfoNCE τ=0,5 với 3 epoch; trung bình tính lại lệch `test.csv` dưới 3e-6): giả thuyết chính **không được ủng hộ**.
    - Theo user, NDCG@10 của InfoNCE trừ Hybrid+BPR là −0,00021, CI95 [−0,00030; −0,00012]. Paired t-test cho p = 1,6e-6; Wilcoxon cho p = 0,074.
    - Theo 3 seed: +0,00039, InfoNCE thắng 2/3 seed, t-test p = 0,35.
    - InfoNCE kém hơn rõ ở Recall@10 (−0,0018 theo user; thua cả 3/3 seed) và tốt hơn ở NDCG@20 (+0,00016, CI dương; thắng 3/3 seed).
    - Chưa có kiểm định theo user cho bản 6 epoch (τ=1), vì run đó chưa ghi metric từng user; run `phase3-tune` sẽ ghi.
- **Dò siêu tham số Phase 3 (validation, khai báo trước):** chạy hai run riêng với cùng ngân sách 6 epoch, seed 42, cache negative và learning rate của `phase3-e6`. (1) `phase3-tune`: `configs/hybrid-tune.yaml` cho **cả** `Hybrid+BPR` và `Hybrid+InfoNCE τ=1` cùng một lưới (`embedding_dimension` 32/128, `l2` 1e-6/1e-4), nên hai bên được dò ngang nhau. (2) `phase3-batchneg`: `configs/hybrid-batchneg.yaml` (in-batch negatives, logQ), có `Hybrid+BPR` dùng cùng negative làm đối chứng. Validation chọn (trial, epoch) theo NDCG@10 cho từng family; sau đó test chạy một lần. Số negative trong cache (2 explicit + 6 unknown) chưa đổi trong vòng này, vì đổi phải tạo lại cache cho mọi seed; in-batch negatives là cách tăng số negative không cần cache.
  - **`phase3-tune` không chạy (người dùng quyết định bỏ, 2026-12-07):** lần chạy đầu bị đầy ổ 20 GB vì resume state của trial d128, khi `hybrid-bpr-d32-e6` đã xong validation (NDCG@10 tốt nhất 0,0212 ở epoch 5). Lần sau Kaggle cấp T4 nên job dừng, không train gì. Lý do bỏ: lưới (d, l2) chỉ dò trên sampler cũ, trong khi in-batch negatives (`phase3-batchneg`) đã gần gấp đôi NDCG@10. Vì vậy chưa có kết quả dò `embedding_dimension`/`l2`; mọi model báo cáo dùng d = 64, l2 mặc định của protocol.
  - **Kết quả `phase3-batchneg`** (RTX PRO 6000, seed 42; `experiments/runs/phase3-batchneg/`, `experiments/runs/paired-phase3-batchneg-test.json`):
    - Validation chọn `hybrid-infonce-batch-t1-e6` epoch 5 (NDCG@10 0,0443) và `hybrid-bpr-batch-e6` epoch 5 (0,0406). LogQ làm giảm điểm (tốt nhất 0,0346), nên không được chọn.
    - Test NDCG@10 / Recall@10 / NDCG@20 / Recall@20: InfoNCE+batch 0,0393 / 0,0710 / 0,0490 / 0,1073; BPR+batch 0,0353 / 0,0630 / 0,0440 / 0,0954; InfoNCE sampler cũ (τ=1, 6 epoch) 0,0205 / 0,0423 / 0,0294 / 0,0760; BPR sampler cũ 0,0202 / 0,0433 / 0,0288 / 0,0755.
    - So sánh chính cùng nguồn negative (InfoNCE+batch − BPR+batch, theo user): NDCG@10 +0,0039 (CI95 [+0,0038; +0,0041], Wilcoxon p < 1e-300); Recall@10 +0,0080; NDCG@20 +0,0050; Recall@20 +0,0119, mọi CI dương.
    - Phụ (Holm): in-batch negatives tăng NDCG@10 so với sampler cũ +0,0188 (InfoNCE) và +0,0152 (BPR). InfoNCE sampler cũ 6 epoch − BPR sampler cũ: NDCG@10 +0,0003 (CI dương), Recall@10 −0,0009.
    - So với recent-60d (không khai báo trước là so sánh chính): InfoNCE+batch hơn ở NDCG@10 (+0,0020, CI [+0,0016; +0,0024]) và NDCG@20 (+0,0005), thua ở Recall@10 (−0,0057) và Recall@20 (−0,0115).
    - Giới hạn: một seed. Cần lặp lại seed 43/44 cho hai lựa chọn đã khoá (InfoNCE+batch, BPR+batch) trước khi kết luận theo seed.
  - **Lặp seed `phase3-batchneg` (khai báo trước khi chạy, 2026-12-07):** runs `phase3-batchneg-seed43`/`-seed44` = `run_experiments.py test --locked-run phase3-batchneg --seed N`. Mọi family đã khoá được train lại đến T2 rồi đánh giá một lần, không chọn lại. So sánh chính theo seed: InfoNCE+batch − BPR+batch trên NDCG@10 (seed 42, 43, 44), paired t-test và sign test chính xác như §6. Seed 43 giữ checkpoint `mf+bce`, `hybrid+bpr+batch`, `hybrid+infonce+batch` (`--save-checkpoints FAMILY...`) để export bundle demo `main-test-batchneg-seed43` (`export_bundle.py --seed 43`, manifest ghi `seed`). Bundle này là model seed 43, không phải model seed 42 trong bảng chính.
    - **Kết quả** (RTX PRO 6000; `experiments/runs/phase3-batchneg-seed43/`, `-seed44/`, `experiments/runs/paired-phase3-batchneg-seeds.json`): test NDCG@10 của InfoNCE+batch / BPR+batch là 0,0393 / 0,0353 (seed 42), 0,0399 / 0,0361 (seed 43), 0,0394 / 0,0359 (seed 44).
    - So sánh chính theo seed (InfoNCE+batch − BPR+batch, NDCG@10): +0,0039 / +0,0038 / +0,0035, trung bình +0,0037 (SD 0,0002), paired t-test p = 0,0013, thắng 3/3 seed. Sign test chính xác p = 0,25, vì 3 seed không bao giờ đạt mức 0,05 với sign test.
    - Recall@10 +0,0076, NDCG@20 +0,0048, Recall@20 +0,0117: thắng 3/3 seed ở mọi metric, mọi t-test p < 0,002.
    - In-batch negatives so với sampler cũ: +0,0191 (InfoNCE), +0,0159 (BPR) NDCG@10, thắng 3/3 seed.
    - InfoNCE sampler cũ − BPR sampler cũ (6 epoch): NDCG@10 +0,0005 (p = 0,047), Recall@10 −0,0007 (thua 3/3 seed). Sampler cũ cho chênh lệch nhỏ và đổi dấu theo metric.
    - Bundle `artifacts/bundles/main-test-batchneg-seed43` (`mf+bce`, `hybrid+bpr+batch`, `hybrid+infonce+batch`, 912.762 user) dùng cho demo; manifest chép vào `experiments/runs/bundle-main-test-batchneg-seed43-manifest.json`.

**Câu trả lời Phase 3:** học tương phản với nhiều negative có cải thiện Top-K trên cùng kiến trúc hybrid không?

## 7. Cold start và bản demo

| Tình huống | Cách xử lý trong MVP |
|---|---|
| User đã có embedding trong bundle | Dùng embedding user của model được chọn; loại game đã review đến cutoff của bundle |
| User mới không chọn gì | Popularity mặc định |
| User mới chọn 2–3 game/tags | Độ tương đồng cosine giữa các game theo vector item của model Hybrid trong bundle (ID embedding + content). Tag được thay bằng hướng trung bình (trọng số log độ phổ biến) của các game có tag đó. Không coi các game đã chọn là vector user đã train; chưa đánh giá offline |
| Game chưa có ID embedding, có content | Phase 2/3 dùng `g_i=Wc_i`; MF không có nhánh này nên cần fallback |
| Game thiếu cả content và review | Fallback theo catalog/metadata phù hợp; ghi rõ hạn chế |

Nếu muốn user mới được chấm bằng chính hybrid model, cần bổ sung user history encoder hoặc quy trình fold-in và đánh giá riêng. Dữ liệu hiện tại không có demographic, click hoặc session để huấn luyện các hướng đó. Không bắt user đánh giá các game họ chưa biết; cho họ chọn game/tags quen thuộc và vẫn có đường bỏ qua.

Sau khi chọn model, xuất **bundle phục vụ có version**, tách khỏi checkpoint train: user/item embeddings hoặc tham số tạo chúng, ánh xạ ID, catalog, content vectors/encoder tương ứng, lịch sử game đã review để lọc, popularity fallback và manifest cutoff/config/seed/phiên bản dữ liệu. Demo local đọc bundle thay vì quét lại CSV gốc; user embeddings lớn có thể đọc từng phần từ đĩa, chấm điểm trực tiếp catalog. Giao diện đơn giản và FastAPI chỉ là lựa chọn khi làm demo, chưa phải phần của ba thí nghiệm. FAISS, PostgreSQL/pgvector hoặc Qdrant chỉ bổ sung khi có số đo tốc độ/lưu trữ chứng minh cần thiết.

**Demo đã cài (theo yêu cầu trực tiếp của người dùng, ngoài phạm vi ba thí nghiệm):** `scripts/export_bundle.py` xuất bundle từ các checkpoint test đã khóa (train đến `T2`, có kiểm tra training identity) vào `artifacts/bundles/<tên>/`. Bundle chỉ chứa user đủ điều kiện của snapshot test (có review tích cực sau `T2`), vector user `float16`, vector item đã chia `sqrt(d)`. `scripts/serve_demo.py --config configs/demo.yaml` chạy trang kiểu cửa hàng (HTTP thư viện chuẩn, `src/steamrec/serving/`). Người dùng nhập `user_id` để xem: review của user (tách trước/sau cutoff, đọc read-only từ DuckDB) và top-K game của từng model, luôn loại game đã review đến cutoff; game user review tích cực sau cutoff được đánh dấu "trúng". User ngoài bundle nhận gợi ý popularity. Mục "Người chơi mới" (`/api/search`, `/api/tags`, `/api/onboard`; cấu hình `onboarding_model`, `min_tag_games` trong `configs/demo.yaml`) cho chọn tối đa 5 game và 5 tag. Chưa chọn gì thì hiện popularity; game đã chọn không bao giờ được gợi ý lại. Lý do không dùng content thuần: 743 game ứng viên của snapshot test (gồm hầu hết game phổ biến nhất như CS:GO, TF2, Witcher 3, Terraria, Hades) không có description lẫn tag trong dữ liệu gốc, nên vector content của chúng bằng 0. Hạn chế: chọn game rất phổ biến (ví dụ CS:GO + PUBG) cho kết quả kém; chỉ chọn tag thường ra game ít người chơi. Trang chỉ minh họa, không phải nguồn metric; số liệu báo cáo vẫn lấy từ `experiments/runs/`.

## 8. Bảng kết quả cuối cần bàn giao

| Model | Recall@10 | NDCG@10 | Recall@20 | Cold-item Recall@10 | Ghi chú |
|---|---:|---:|---:|---:|---|
| Popularity | | | | | Không cá nhân hóa |
| MF+BCE | | | | | CF baseline |
| MF+BPR | | | | | CF ranking baseline |
| Hybrid+BCE | | | | | Đo đóng góp của content |
| Hybrid+BPR | | | | | Đối chứng ranking cho Phase 3 |
| Hybrid+InfoNCE | | | | | Proposed model; kết quả cần kiểm chứng |

**Baseline theo thời gian (bổ sung, khai báo trước khi chạy, 2026-12-06).**
- Lý do:
  - 16,5% review tích cực thô từ tháng 10 đến tháng 12/2022 rơi vào game chưa có review nào trước `T2`.
  - 28,8% rơi vào game phát hành sau 2022-06-30.
  - Popularity toàn thời gian bỏ qua xu hướng này.
- Cách làm: `scripts/run_baselines.py` với `configs/baselines-recent.yaml` (run `baseline-recent`).
  - Đếm review True của tập train trong cửa sổ W ngày trước cutoff, hoặc cộng có suy giảm với chu kỳ bán rã H ngày.
  - Ngày lấy theo `review_id`, chỉ dùng review ≤ cutoff.
- Validation chọn cấu hình theo NDCG@10; test chạy một lần, kèm Popularity và metric từng user.
- Nếu baseline này mạnh hơn các model học được, bước tiếp theo là đưa thời gian vào model (trộn điểm với recent-popularity, chọn hệ số trên validation, hoặc tăng trọng số review gần cutoff). Bước đó sẽ khai báo riêng trước khi chạy.
- Kết quả (run `baseline-recent`, `experiments/runs/baseline-recent/`): validation chọn cửa sổ 60 ngày (NDCG@10 validation 0,02887).
  - Test (912.762 user): NDCG@10 0,03724, Recall@10 0,07675, NDCG@20 0,04853, Recall@20 0,11881; Popularity toàn thời gian 0,01814 / 0,03380 / 0,02932 / 0,07555.
  - Ghép cặp từng user (`experiments/runs/paired-baseline-recent-test.json`, so với các model seed 42 của bundle `main-test-v1`): recent-60d hơn MF+BCE +0,0163 NDCG@10 (CI 95% [+0,0160; +0,0166]) và hơn Hybrid+BPR, Hybrid+InfoNCE, Popularity trên cả 4 metric, mọi CI đều không chứa 0.
  - Kết luận: các model học được bỏ qua xu hướng thời gian; đây là giới hạn chính của bảng Phase 1–3.

**Trộn model với recent-popularity (khai báo trước khi chạy, 2026-12-06).**
- `scripts/run_blend.py` với `configs/blend-recent.yaml` (run `blend-recent`). Điểm = (1 − α)·z_u(điểm model) + α·z(log(1 + điểm recent-60d)); z_u chuẩn hoá theo từng user trên candidate, z chuẩn hoá prior trên candidate.
- Không chọn lại gì đã khoá: trial/epoch lấy từ `phase3/locked.json` (MF+BCE, Hybrid+BPR, Hybrid+InfoNCE τ=0,5, 3 epoch, seed 42); cửa sổ 60 ngày lấy từ `baseline-recent/locked.json`.
- Validation train lại từng model trên lịch sử ≤ `T1`, chọn α ∈ {0; 0,1; …; 0,9} theo NDCG@10 cho từng family. Test train lại trên lịch sử ≤ `T2`, báo một lần α = 0 (model riêng) và α đã khoá, kèm metric từng user.
- So sánh chính: blend Hybrid+InfoNCE so với recent-60d. Phụ: mỗi blend so với model của nó (α = 0), blend InfoNCE so với blend Hybrid+BPR; Holm cho các so sánh phụ.
- Chỉ báo cáo blend là cải tiến nếu hơn cả recent-60d lẫn model riêng trên test.
- Kết quả (run `blend-recent`, RTX PRO 6000; `experiments/runs/blend-recent/`, `experiments/runs/paired-blend-recent-test.json`):
  - Validation chọn α = 0,6 (MF+BCE), 0,8 (Hybrid+BPR), 0,7 (Hybrid+InfoNCE). Best blend validation NDCG@10 0,0335, cao hơn recent-60d (0,0289).
  - Test NDCG@10 / Recall@10 / NDCG@20 / Recall@20: MF+BCE blend 0,0352 / 0,0728 / 0,0473 / 0,1181; Hybrid+BPR blend 0,0357 / 0,0719 / 0,0502 / 0,1266; Hybrid+InfoNCE blend 0,0355 / 0,0725 / 0,0483 / 0,1210; recent-60d 0,0372 / 0,0767 / 0,0485 / 0,1188.
  - Blend hơn model riêng (α = 0) trên cả 4 metric, mọi CI không chứa 0 (InfoNCE: +0,0154 NDCG@10).
  - So sánh chính (blend InfoNCE − recent-60d): NDCG@10 −0,0018 (CI [−0,0020; −0,0016]), Recall@10 −0,0042, NDCG@20 −0,0002, Recall@20 +0,0022. Không đạt tiêu chí: blend **không** được báo cáo là cải tiến so với recent-60d.
  - Phụ: blend Hybrid+BPR hơn recent-60d ở @20 (NDCG@20 +0,0017, Recall@20 +0,0078) nhưng thua ở @10; blend InfoNCE thua blend Hybrid+BPR ở NDCG@10 (−0,0002), NDCG@20 (−0,0019) và Recall@20.
  - Coverage@10 của blend chỉ 0,005–0,007 (model riêng 0,035–0,164): blend gần như chỉ gợi ý game đang nổi.
  - Validation đánh giá blend cao hơn recent nhưng test thì ngược lại: xu hướng mới ở giai đoạn test mạnh hơn giai đoạn validation, nên α chọn trên validation vẫn chưa đủ nghiêng về recent.

Điều kiện bàn giao: bảng chính dùng cùng giao thức hai snapshot, sampler chính và evaluator full-catalog; train trên toàn bộ review hợp lệ đến từng cutoff và đánh giá tất cả user đủ điều kiện. Có config/seed và manifest để tái chạy, số lượng dữ liệu sau lọc, số user/target không đủ điều kiện, thời gian/bộ nhớ chạy, phân tích cold start và hạn chế của review-only dataset. Bảng semantic semi-hard ablation tách riêng. Demo local phải đọc được bundle đã xuất và xử lý user/game mới theo fallback đã nêu. Không tuyên bố hybrid hay contrastive hiệu quả hơn nếu metric chưa chứng minh.
