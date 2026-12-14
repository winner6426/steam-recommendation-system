# Online test: interleaving với người dùng thật (một buổi)

Module riêng `src/steamrec/online/`, tách khỏi pipeline offline và demo. Module chỉ **đọc** bundle và database, không sửa `serving/demo.py`. Đây là **thử nghiệm người dùng trực tiếp quy mô nhỏ**, không phải A/B test production. Kết quả của nó bổ sung cho đánh giá offline (Recall/NDCG trên test snapshot), không thay thế.

## Thiết kế (cố định trước khi chạy)

- **Phương pháp:** team-draft interleaving (Radlinski và cộng sự, 2008). Mỗi vòng, hai mô hình ("arm") lần lượt "chọn đội" để đưa game vào **một** danh sách 10 game. Một đồng xu quyết định bên nào chọn trước khi hai bên đang bằng số game. Người tham gia không biết game nào do mô hình nào đưa ra.
- **Người tham gia:** người mới, không có trong dữ liệu. Mỗi vòng họ chọn 1–5 game đã chơi và thích. Mỗi mô hình xếp hạng ứng viên theo độ tương đồng cosine giữa vector game của chính mô hình đó với các game đã chọn (`Bundle.similar`, cùng đường onboarding của demo). Game đã chọn và game đã hiện ở vòng trước của cùng người bị loại khỏi cả hai danh sách.
- **Phản hồi:** mỗi game được đánh giá 👍 *Muốn chơi/thích*, ✓ *Đã chơi rồi* hoặc 👎 *Không hứng thú*. Phải đánh giá đủ 10 game mới gửi được.
- **Phép thử chính:**
  - Đơn vị là người tham gia. Điểm của mỗi mô hình là tổng số 👍 trên các game mô hình đó đưa vào, cộng qua mọi vòng của người đó.
  - Người tham gia tính là "thắng" cho mô hình có điểm cao hơn; hòa thì bỏ.
  - Kiểm định bằng **sign test chính xác hai phía**.
  - Ví dụ: 30 người có kết quả thắng/thua (không hòa) thì cần ít nhất 21 người nghiêng về một mô hình để p < 0,05 (p = 0,043).
- **Phân tích phụ:**
  - Đơn vị là vòng. Các vòng của cùng một người không độc lập nên chỉ để tham khảo.
  - Tính điểm theo 👍 + ✓.
  - Tỉ lệ 👍/✓/👎 của từng mô hình.
  - Tỉ lệ 👍 theo vị trí.
  - Kết quả theo mức độ chơi game do người tham gia tự khai.
  - `overlap_top_k`: số game trùng giữa top-10 của hai mô hình.
- **Kiểm tra cân bằng (không phải kết quả):** mỗi mô hình chiếm khoảng 50% số game hiển thị, và mỗi mô hình được đứng vị trí 1 khoảng một nửa số vòng.

Thiết kế (các arm, k, pool, số vòng, số game được chọn, bundle) được ghi vào log ở lần chạy đầu. Chạy lại cùng tên `study` với thiết kế khác sẽ bị từ chối, nên muốn đổi thiết kế thì phải đặt tên `study` mới.

## Chọn cặp mô hình

| Config | Cặp so sánh | Số game trùng trong top-10* | Ghi chú |
|---|---|---|---|
| `configs/online.yaml` (mặc định) | `hybrid+infonce+batch` và `hybrid+bpr+batch` | ≈ 8,1/10 | Đúng câu hỏi của Phase 3, nhưng hai danh sách gần như giống nhau. Mỗi vòng chỉ khoảng 2 game khác nhau, nên một buổi khoảng 30 người **khó** cho ra khác biệt có ý nghĩa. |
| `configs/online-mf.yaml` | `hybrid+infonce+batch` và `mf+bce` | ≈ 0,02/10 | Hybrid gợi ý game cùng nội dung (Witcher 3 → Dragon Age). MF gợi ý game được cùng nhóm người review (Witcher 3 → Hades, Dark Souls III). Hai cách gợi ý khác hẳn nhau nên cùng số người dễ thấy khác biệt hơn. |

\*Đo trên 300 lần chọn ngẫu nhiên 1–3 game trong 2.000 game phổ biến nhất của bundle `main-test-batchneg-seed43`.

**Không cho chọn tag** (`allow_tags: false`). Khi kiểm tra thủ công, chọn tag (ví dụ Portal 2 + #Adventure) kéo danh sách của **cả hai** mô hình sang các game ít liên quan. Chọn game thì cho kết quả hợp lý: Portal 2 → Portal, Half-Life 2; Witcher 3 + Skyrim → Dragon Age, Oblivion, Fable.

## Chạy buổi test

1. **Chuẩn bị** (cần `artifacts/bundles/main-test-batchneg-seed43` và `data/processed/steamrec.duckdb`, giống demo):
   ```bash
   python -m pytest tests/test_online.py -q
   python scripts/simulate_online.py --participants 40   # chạy thử bằng bot, log riêng artifacts/online/sim-*/
   ```
2. **Mở server** cho người cùng Wi-Fi:
   ```bash
   python scripts/serve_online.py --host 0.0.0.0            # hoặc --config configs/online-mf.yaml
   ```
   Server in ra địa chỉ dạng `http://<IP-LAN>:8100`, gửi địa chỉ này cho người tham gia. Nếu Windows Firewall hỏi, cho phép Python trên mạng **Private**.

   Nếu người tham gia không cùng mạng, có thể tạm mở tunnel (`cloudflared tunnel --url http://localhost:8100`) và tắt ngay sau buổi.
3. **Trong buổi:**
   - Mỗi người dùng máy hoặc điện thoại của mình, làm 3 vòng, mất khoảng 5 phút.
   - Nhắc mỗi vòng chọn một nhóm game khác nhau và đánh giá theo cảm nhận thật.
   - Không nói cho người tham gia biết đang so sánh mô hình nào.
   - Xem tiến độ (chỉ có số đếm) tại `http://localhost:8100/api/online/status`.
4. **Sau buổi:** tắt server (Ctrl+C), rồi chạy:
   ```bash
   python scripts/analyze_online.py                         # hoặc --config configs/online-mf.yaml
   ```
   Lệnh này in tóm tắt và ghi `artifacts/online/<study>/analysis.json`. Log gốc nằm ở `artifacts/online/<study>/log.sqlite` (không commit). Nếu muốn lưu kết quả vào Git, chép **riêng** `analysis.json` vào `experiments/runs/online-<study>.json`.

## Báo cáo kết quả

- Ghi: số người tham gia, số vòng, cặp mô hình, số thắng/thua/hòa, Δ = (thắng A − thắng B)/tổng, p-value của sign test, tỉ lệ 👍 của từng mô hình và overlap top-10.
- p ≥ 0,05 **không** chứng minh hai mô hình như nhau, chỉ nói rằng mẫu chưa đủ để thấy khác biệt.
- Không gộp kết quả bot (`sim-*`, `smoke-*`) vào báo cáo; đó chỉ là kiểm tra pipeline.

## Giới hạn

- Người tham gia là sinh viên và bạn bè, không đại diện cho người dùng Steam (user-selection bias).
- 👍 là ý định ("muốn chơi"), không phải hành vi mua hay cài thật.
- Chỉ một buổi nên không đo được retention hay tác động dài hạn.
- Test so sánh **chế độ người mới** (độ tương đồng giữa vector game của mỗi mô hình), không phải đường gợi ý bằng vector user đã train mà Recall/NDCG offline đo. Vì vậy hai loại kết quả không so trực tiếp được với nhau.
- Mô hình train đến 30/09/2022 (cutoff T2), nên không có game phát hành sau mốc đó.
- Ô tìm kiếm hiện cả DLC, soundtrack và công cụ có trong catalog (ví dụ "Skyrim Soundtrack"). Cần nhắc người tham gia chọn game chính.
