# harnessbudget-lab

Mô hình exact (phân số `Fraction`, không ngẫu nhiên, thư viện chuẩn thuần) về
câu hỏi: **khi so sánh các harness tìm kiếm cho LLM-driven discovery, đơn vị
ngân sách và model backbone đổi thứ hạng đến mức nào?**

Lấy cảm hứng từ abstract của *When Does the Harness Matter for LLM-Driven
Discovery?* (Jia và cộng sự, arXiv:2612.36303, nộp 22/12/2026). Lab này chỉ
đọc abstract, **không tái lập** 11 harness / 5 nhiệm vụ / 2 model hay các số
liệu gốc (đổi đơn vị ngân sách đảo harness đứng đầu ở nửa số tổ hợp, đổi model
đảo 41% cặp — khẳng định của tác giả). Mọi số dưới đây là của mô hình tự hình
thức hoá trong repo này.

## Mô hình

- Landscape: điểm nguyên trên 6 vị trí xếp thành đường thẳng.
- Harness = kernel đề xuất ứng viên tiếp theo theo incumbent (ứng viên tốt
  nhất hiện tại): `independent` (lấy mẫu độc lập), `greedy` (hàng xóm),
  `tree` (nửa restart, nửa hàng xóm), `evolutionary` (đột biến theo khoảng
  cách), `agent` (prior theo feature quan sát được).
- Model backbone: `weak` làm phẳng kernel về uniform / prior đọc ngược
  feature; `strong` nghiêng đề xuất lên dốc / prior khớp feature nhưng chi
  phí API mỗi ứng viên gấp đôi.
- Chi phí mỗi ứng viên (weak): independent 1, greedy 2, tree 3,
  evolutionary 2, agent 4. Hai đơn vị ngân sách: số ứng viên vs tổng chi phí.
- Tính exact: điểm tốt nhất kỳ vọng (DP), phân phối incumbent cuối, xác suất
  chạm tối ưu, thời gian chạm kỳ vọng (giải hệ tuyến tính exact), batch song
  song, portfolio tuần tự, evaluator nhiễu, overhead cố định, dừng plateau,
  đa dạng giữa hai lần chạy.

## Phát hiện chính (exact)

- **Đơn vị ngân sách đảo hạng hàng loạt**: census đủ 720 landscape hoán vị
  điểm 0–5, đổi từ ngân sách 8 ứng viên sang ngân sách chi phí 16 làm harness
  đứng đầu thay đổi ở **453/720** landscape và đảo **3.113/7.200** cặp harness.
  Theo ứng viên, independent (4,7244) và tree (4,7103) dẫn đầu; theo chi phí
  independent (4,9444) là oracle trên **mọi** landscape ở tham số này, agent
  rơi xuống 4,1968 vì mỗi ứng viên đắt gấp 4.
- **Đổi model đảo hạng còn mạnh hơn theo ứng viên**: weak→strong đảo
  **3.117/7.200** cặp và đổi harness đứng đầu ở **580/720** landscape (theo
  chi phí: 884/7.200 cặp, 204/720 đứng đầu). Model mạnh chỉ giúp
  evolutionary theo ứng viên (4,6165→4,8395); nó làm greedy sụp
  (4,6280→4,2009) vì kernel lên dốc sắc bén kẹt đỉnh cục bộ, và làm
  independent/agent tệ đi vì prior tập trung vào feature không tương quan với
  điểm thật trên census — **tập trung chỉ tốt khi feature thật sự khớp**.
- **Chọn harness theo landscape đáng giá thật**: oracle từng landscape đạt
  4,7892 theo ứng viên, hơn harness cố định tốt nhất 0,065 điểm; nhưng theo
  chi phí oracle không hơn independent chút nào — ngân sách chi phí giết giá
  trị của việc chọn harness ở chế độ này.
- **Landscape quyết định tất cả**: trên centerpeak (feature khớp) mọi harness
  strong gần như chạm trần 5,0 với 8 ứng viên; trên needle (một điểm 10, còn
  lại 0) greedy strong chỉ 3,333 còn evolutionary strong 7,478; trên
  deceptive (đỉnh cục bộ 9, đỉnh toàn cục 10 phía bên kia thung lũng) greedy
  strong có **thời gian chạm tối ưu kỳ vọng vô hạn** (kẹt đỉnh cục bộ với xác
  suất dương), trong khi weak — nhờ làm phẳng kernel — thoát được với kỳ vọng
  9,44 ứng viên. Agent strong trên deceptive cần kỳ vọng 65,17 ứng viên.
- **Ngân sách nhỏ thì harness cấu trúc thắng, ngân sách lớn independent bắt
  kịp**: census theo ứng viên, greedy dẫn ở 2 ứng viên (3,5694), tree dẫn ở 4
  (4,2595), independent dẫn từ 8 trở đi; theo chi phí independent dẫn ở mọi
  mức 4–64 và chạm đúng 5,0 ở chi phí 64.
- **Batch song song không chỉ là mất mát**: trên slope/centerpeak batch càng
  lớn càng tệ ở cùng số ứng viên, nhưng trên deceptive greedy batch 3
  (9,7672) **thắng** tuần tự (9,7602) vì đề xuất song song từ cùng incumbent
  tránh việc incumbent nhảy sớm vào đỉnh cục bộ rồi kẹt. Trên needle tree,
  batch bất biến exact — mọi đề xuất đều từ incumbent ban đầu cho tới khi
  chạm kim.
- **Portfolio tuần tự thắng harness thuần khi feature khớp một phần**:
  centerpeak agent 3 + greedy 5 đạt 4,9093 so greedy thuần 4,8913; twinpeak
  independent 3 + greedy 5 đạt 8,8802 so 8,8660. Trên deceptive/needle
  portfolio tốt nhất chỉ là independent thuần.
- **Evaluator nhiễu + archive biến nhiễu thành khám phá**: deceptive, 12 ứng
  viên, greedy không archive sụp 9,7358→7,6332 khi eps=1/4; có archive giữ
  điểm tốt nhất từng thấy, eps=1/4 lại **tốt hơn** không nhiễu
  (9,7534 > 9,7358) vì nhiễu đẩy incumbent ra khỏi đỉnh cục bộ. Independent +
  archive bất biến exact theo eps.
- **Dừng plateau tiết kiệm mạnh nhưng cắt điểm**: patience 3 chi kỳ vọng
  5,535/20 ứng viên lấy 9,2281/9,9412 điểm; patience 5 chi 8,299 lấy 9,5978.
- **Cùng điểm, khác chương trình**: twinpeak hai đỉnh bằng nhau, hai lần chạy
  tree độc lập cho cùng điểm nhưng khác chương trình với xác suất 0,4688 —
  gần bằng xác suất ra đúng cùng chương trình (0,4712). Agent đa dạng nhất
  nhưng cũng lệch điểm nhất (E|chênh điểm| = 1,6479).
- **Overhead cố định là chi phí ẩn của harness đắt**: agent strong ngân sách
  chi phí 32 trên centerpeak: overhead 0→24 kéo điểm 4,8505→2,5000 (chỉ còn
  1 ứng viên).

## Chạy

```bash
python3 -m unittest discover -s tests   # 28 test exact
python3 -m benchmarks.run_benchmarks    # 10 bảng benchmark
```

## English summary

Exact rational (`Fraction`) models of search-harness comparison for
LLM-driven discovery, inspired by the abstract of arXiv:2612.36303 (not a
reproduction). Five proposal kernels (independent / greedy / tree /
evolutionary / agent-directed) × two model backbones (diffuse vs concentrated,
the latter at double API cost) on integer landscapes. Over the full census of
720 permutation landscapes, switching the budget unit from candidate count to
API cost changes the top harness on 453/720 landscapes and reverses
3,113/7,200 harness pairs; switching the model reverses 3,117/7,200 pairs
under a candidate budget. Concentration only pays when the observable feature
actually aligns with the landscape; sharp uphill greedy has infinite expected
hitting time on a deceptive landscape while the flattened weak kernel escapes.
Parallel batches can beat sequential proposals by avoiding early trapping,
evaluator noise plus a best-ever archive turns noise into exploration, and
sequential portfolios beat every pure harness on partially-aligned landscapes.

## Giấy phép

MIT — xem `LICENSE`.
