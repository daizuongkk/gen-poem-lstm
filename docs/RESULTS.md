# V3: kết quả thực thi và phạm vi đánh giá

## V2 thực tế của người dùng
Conditional test PPL 266.65, Vanilla 280.73, V2 Conditional Sampling topic proxy .4466 / D2 .9306; Planned Reranking .3978 / .2917. 22/24 planned outputs chứa “một mình”. Nguồn: hai JSON người dùng đã gửi, lưu trong docs. Không so trực tiếp với score mới khác prompt/scorer.

## Corpus V3
- test: 971 cặp, 255 khổ, keyword IDs có mặt ở 251 khổ; nhãn: {'abstain': 189, 'weak_v2_embedding': 20, 'weak_phrase': 30, 'weak_source_hint': 16}.
- val: 1745 cặp, 446 khổ, keyword IDs có mặt ở 444 khổ; nhãn: {'abstain': 362, 'weak_phrase': 65, 'weak_v2_embedding': 19}.
- train: 7079 cặp, 2331 khổ, keyword IDs có mặt ở 2271 khổ; nhãn: {'abstain': 1843, 'weak_phrase': 344, 'weak_v2_embedding': 139, 'weak_parent': 5}.
- Vocab train-only: 2988; thêm 84 cặp. Test hash khóa: `e4382ba7f7f33c0f93fd2047de58cc61c47547f8f71a2548272a2944bdf2ae45`.
- Snapshot này có `embedding_v3=False`: kế thừa V2 weak embeddings, gán nhãn phrase, weak TF-IDF và source hint; gán nhãn embedding V3 bổ sung phải chạy trên RTX với `--embedding --embedding-device cuda` nếu false. 0 nhãn human verified. Không coi label coverage là accuracy.

## Pilot thực thi thực tế trên V2 CPU reference (không phải checkpoint GPU người dùng)
Ba prompt validation, seed 101, 6 mode, pinned multilingual encoder local. Tổng 18/18 bài đúng form, 0 lỗi, khoảng 50 giây. Các mode legacy lấy cùng legacy pool; hai mode hybrid lấy cùng pool; proxy chung V3. Hybrid pool 22 unique/prompt (6 beam + 16 sample). Đây là kiểm tra cơ chế, không phải benchmark có đủ power thống kê.

| Mode | Strict | Topic | Coherence adjusted | Repetition | Distinct-2 | Warning rate |
|---|---:|---:|---:|---:|---:|---:|
| constrained_sample | 1.000 | 0.3534 | 0.3985 | 0.0000 | 0.7500 | 0.6667 |
| legacy_beam | 1.000 | 0.2667 | 0.5396 | 0.1648 | 0.5312 | 1.0000 |
| legacy_rerank | 1.000 | 0.2460 | 0.5796 | 0.2357 | 0.4792 | 1.0000 |
| beam_new_rank | 1.000 | 0.2599 | 0.5802 | 0.2480 | 0.4792 | 1.0000 |
| hybrid_lm | 1.000 | 0.2973 | 0.5881 | 0.0616 | 0.6146 | 0.6667 |
| hybrid_rerank | 1.000 | 0.3618 | 0.5828 | 0.0000 | 0.9896 | 0.6667 |

Keyword coverage bằng 0 ở tất cả mode. Hybrid rerank giảm repetition và tăng diversity so với legacy, nhưng 2/3 warning. Có thể thấy output thiếu liên kết và không đúng ngữ nghĩa; không kết luận chất lượng người đọc. Xem raw samples.json, candidate_scores.json, ablation.png, method_review.csv và human_review.csv. Điểm người đọc chưa có; tuyệt đối không tự điền.

## Thực nghiệm cần hoàn thành trên RTX
- Benchmark trực tiếp V2 GPU checkpoint cần best.pt và metadata.json người dùng. Chưa nhận hai file lúc chạy pilot.
- Bổ sung embedding labels V3, kiểm duyệt nhãn train/val; train baseline và hierarchical trên cùng V3 data. Thực hiện đầy đủ 8 validation prompts x 3 seeds, thêm training seeds độc lập. Human calibration và challenge độc lập sau freeze.
- Kiểm tra VRAM và thời gian GPU trên máy RTX thật; CPU reference nhỏ không đo được tốc độ/VRAM RTX.
- Không kết luận V3 đã vượt V2 về human semantic quality nếu chưa có paired blind human evaluation.

## Kiểm thử phần mềm
24/24 unit tests V2 + V3 đạt trên bản prepared: normalization, nguồn, leakage, vocabulary/padding, condition forward/backward, hybrid seed/dedup/form, warnings và cấm calibrate challenge. Log: unit_tests.log. Chưa đo full GPU V3; CPU V3 chưa có kết quả khóa test hoàn chỉnh nếu không tồn tại file language_test.json.
Notebook: nbformat validation và thực thi 9 code cells bằng Python local thành công với các cờ RUN_GPU tắt; không giả lập output GPU. Cấu hình GPU chưa chạy full ở đây.
