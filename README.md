# LucBat-LSTM V3 — Semantic quality optimization

Hệ thống sinh thơ lục bát bằng **LSTM duy nhất**. V3 giữ triển khai V2 trong package tương thích `lucbat_v2`, không ghi đè project V2. Encoder sentence embedding pretrained chỉ gán nhãn yếu và chấm điểm; không sinh hoặc viết lại thơ. Không cam kết rằng đúng luật hoặc cosine cao đồng nghĩa với thơ hay.

## Vì sao V3?
Kết quả GPU V2 của người dùng (Vanilla: best epoch 27; Conditional: 26) cho thấy Conditional LSTM PPL 266.65 so với Vanilla 280.73, nhưng Conditional Sampling có topic proxy .4466, distinct-2 .9306, so với Planned Reranking .3978 và .2917. Trong 24 bài planned, 22 chứa "một mình". Xem `docs/v2_gpu_evaluation.json` và `docs/v2_gpu_samples.json` (kết quả người dùng cung cấp). V3 cần đánh giá decoder **trước khi** tuyên bố đã cải thiện ngữ nghĩa.

## Pipeline
1. Nguồn V2 khóa + các snapshot thơ trữ tình bổ sung có provenance, revision, SHA-256.
2. Giữ nguyên text/ID/group của test V2; validation thêm Mai đình mộng ký và Trê Cóc vào Nhị độ mai, chuyển toàn group ra khỏi train. Giữ Câu hát góp và Tản Đà trong train.
3. Nhãn parent/subtopic có bằng chứng, abstain; nhãn keyword quan sát trong đoạn thơ (TF-IDF train-only nếu thiếu evidence taxonomy), intent từng dòng bằng từ khóa; embedding chỉ hỗ trợ abstention, không ép gán. CSV kiểm duyệt.
4. Vocab train-only; token syllable và learned parent/subtopic/keyword/line-stage embeddings kết hợp trong LSTM.
5. Cùng dữ liệu mới, train Vanilla, tùy chọn Parent-only, Hierarchical; lựa chọn checkpoint theo validation loss, ghi cấu hình và hash.
6. Hybrid pool = beam + batched temperature/top-k/top-p sampling có soft repetition penalty; strict masks; dedup exact; rescore mọi ứng viên bằng likelihood temperature=1, gồm newline/EOS và loại prefix khỏi điểm.
7. Score: topic suffix loại prefix, cosine kề câu giảm theo lexical overlap, intent alignment, keyword coverage, diversity, repetition, fragment heuristic, LM percentile. Trả bài form-pass tốt nhất và **cảnh báo** nếu proxy thấp/cao; không thay thế thơ bằng LLM.
8. Paired validation ablation, blind human review, fit weights/gates chỉ trên validation, challenge mới sau freeze. Không tự điền điểm người đọc.

## Cài trên Windows RTX 4050 6 GB
Python 3.11 hoặc 3.12; PowerShell ở thư mục project:
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Nếu NVIDIA driver hỗ trợ CUDA 12.6:
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e ".[semantic,notebook]"
python -c "import torch; print(torch.__version__,torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
python -m unittest discover -s tests -v
```
Cài wheel CUDA phù hợp driver tại https://pytorch.org/get-started/locally/. Pretrained encoder pin revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, tải ~450 MiB lần đầu, không kèm weights; default score encode CPU; data labeling supports --embedding-device cuda. `--local-only` nếu đã cache. Không có LLM API. `--backend lexical` là ablation rõ ràng, không tự fallback.

## Giai đoạn 1: Benchmark trực tiếp checkpoint V2 trên máy của bạn (không train lại)
Đường dẫn chứa `best.pt` và `metadata.json` đã train bằng V2:
```powershell
python -m lucbat_v3.benchmark --run "D:/LearningDocuments/DL/LucBat-LSTM-V2/runs/gpu01/conditional" --output runs/pilot_gpu_v2 --device cuda --split validation
```
Thêm `--quick` cho 3 validation prompts × 1 seed. Mặc định 8 prompts × 3 seeds (seed sinh, không phải seed train). 6 modes, same prompts/seed/lines. `legacy_beam`, `legacy_rerank`, `beam_new_rank` cùng legacy pool; `hybrid_lm` & `hybrid_rerank` cùng hybrid pool. Legacy rerank giữ thuật toán V2; scorer chung V3 đo topic excl. prefix. Checkpoint V2 chỉ nhận parent; keyword/intent V3 tác động reranking, không phải LSTM V2. Không so sánh trực tiếp proxy V2 cũ với V3 mới vì prompt và scorer khác.

## Giai đoạn 2: Chuẩn bị và kiểm duyệt dữ liệu V3
```powershell
python -m lucbat_v2.corpus
python -m lucbat_v3.data --embedding --embedding-device cuda --output data/processed_new
```
Đã kèm `data/processed/` với V2 weak embeddings kế thừa và nhãn keyword/intent V3, chưa gán bổ sung toàn bộ bằng encoder V3. Dùng lệnh GPU phía trên để tạo `data/processed_new` cho run chính thức; xem stats.json để xác nhận embedding_v3=true. Bản sẵn có dùng được cho smoke/ablation. Xem `stats.json`, `new_rejects.json`, `review.csv`. Chép review.csv ra file riêng. Chỉ dòng `review_status=verified` và đầy đủ `reviewed_parent`, `reviewed_subtopic` (hoặc khác), `reviewed_keywords` (phân cách |), `reviewed_stages` (một stage mỗi dòng thơ, phân cách |) được sử dụng làm nhãn đã duyệt. Giá trị hợp lệ trong topics/subtopics/stages.json. Đừng duyệt test để tinh chỉnh.
```powershell
python -m lucbat_v3.data --reviews reviews.csv --embedding --embedding-device cuda --output data/processed_reviewed
```
V3 thêm nguồn bằng `python -m lucbat_v3.register_source --help` (mỗi dòng một câu, ngăn bài bằng dòng trống). Cần metadata quyền sử dụng, URL, tác giả, nhóm nguyên tác, thể loại; không thêm group holdout. Chỉ nguồn có `source_version=v3` được thêm vào snapshot V2. `python -m lucbat_v3.collect` idempotent tải 4 trang Tản Đà pinned nếu chưa đăng ký. Không tự lấy text nguồn khác hoặc giả tạo dữ liệu.

## Giai đoạn 3: Train chính thức V3
```powershell
python -m lucbat_v3.pipeline --config configs/gpu_6gb.json --run runs/gpu_v3_01 --device cuda --data data/processed_new --parent-baseline --benchmark-baselines
```
100 max epochs, early stopping, AMP, gradient clip, AdamW, batch 32. GPU 6GB config đề xuất, chưa đo VRAM RTX 4050 trong môi trường này. Nếu OOM giảm batch size 16 hoặc 8. Có thể dùng `--data data/processed_reviewed`, `--quick` hoặc `--skip-generation`; parent baseline giúp isolate effect. Mỗi model độc lập, cùng vocab/targets và fixed data split. Model seed tách khỏi data seed; để nhiều training seeds, sao chép config và đổi `model_seed`, giữ `seed` cố định. Uniform sampling mặc định; genre_balanced với cap là tùy chọn thí nghiệm (khác số lần gặp mỗi mẫu), không được so sánh như cùng sample order. 
`language_test.json` gồm unknown controls, parent-only controls, oracle target-derived controls. So PPL trên cùng vocab, target, điều kiện phù hợp. Oracle có thông tin trích từ mục tiêu, không dùng để khẳng định ưu thế sinh tự do. Không so PPL V3 trực tiếp với V2 vì vocab khác. Test không dùng chọn checkpoint.

## Giai đoạn 4: Sinh thơ V3 hoặc V2 checkpoint
```powershell
python -m lucbat_v3.generate --run runs/gpu_v3_01/hierarchical --theme "tình cảm anh em" --topic "gia đình" --subtopic "gia đình/anh chị em" --keyword "anh em" --keyword "đùm bọc" --keyword "sẻ chia" --lines 8 --device cuda
```
Có thể thêm `--prefix "anh em"`, `--samples 96`, `--width 16`; 2–16 câu chẵn, dữ liệu train tối đa 8 dòng nên bài dài hơn là ngoại suy. Prefix 0–5 syllables và đúng tone. Nếu topic xung đột rõ với theme thì cần chọn lại. Model V3 chỉ học topic/keyword/stage embeddings, không phải full instruction following. OOV keyword được thông báo (chỉ dùng scoring). Nếu không có ứng viên đúng luật, báo lỗi chứ không nới luật; nếu có ứng viên đúng luật nhưng proxy không đạt, trả bài tốt nhất và cảnh báo theo quyết định của người dùng. Gate mặc định **provisional**, không phải điểm chất lượng người đọc. Không có cam kết 100% ngữ nghĩa.

## Giai đoạn 5: Hiệu chỉnh và challenge độc lập
Validation bank `configs/prompts.json` khác bộ test V2 cũ; challenge bank khóa trước khi tune, có cả chủ đề anh em và bài 8 câu. Không dùng challenge để chỉnh weights. 
- `runs/.../validation_hierarchical/human_review.csv` là mẫu chấm mù; mỗi người đọc sao chép file, điền ID ẩn danh và 4 tiêu chí 1–5. Tối thiểu 3 người/candidate, 12 candidates, 4 prompts có >=2 ứng viên chấm, cả mẫu đạt và không đạt. Không điền điểm giả.
- Sau khi chấm xong, calibrate bằng:
```powershell
python -m lucbat_v3.calibrate --evaluation runs/gpu_v3_01/validation_hierarchical --sheets reader_A.csv reader_B.csv reader_C.csv --output runs/gpu_v3_01/quality_profile.json
python -m lucbat_v3.benchmark --run runs/gpu_v3_01/hierarchical --output runs/gpu_v3_01/challenge_locked --split challenge --profile runs/gpu_v3_01/quality_profile.json --device cuda
```
Profile ghim checkpoint SHA256 + encoder revision + bank. Tham số tối ưu chỉ trên subset đã chấm validation; gate warning, không quyết định tính đúng nghĩa. Không coi điểm fitted validation là generalization. Blind review challenge và đối chứng với người đọc vẫn cần thiết. `--profile` dùng khi generate sau khi tune. Nếu chưa có profile, benchmark challenge chỉ là fixed heuristic, không tuyên bố calibrated.
 
## Reference và notebook
`runs/baseline_v2_cpu/` là V2 reference nhỏ từ lần bàn giao trước (không phải GPU của bạn). `runs/pilot_v2_cpu/` nếu có là benchmark decoder V3 trên checkpoint này, không so với kết quả GPU đã gửi. Nếu có `runs/reference_cpu_v3/` hoặc `runs/reference_cpu_lexical_v3/` với language_test.json, đó là technical reference nhỏ, không đại diện chất lượng huấn luyện GPU. Bản giao không kèm run đang dở. Xem docs/RESULTS.md về những lần thực thi thật. 
```powershell
python -m jupyter lab
```
Mở notebooks/03_lucbat_v3.ipynb; mặc định xem artifact thật, cấu hình chạy local GPU tùy chọn. Không đọc/ghi V2 gốc. Các output mới không ghi đè run đã có best.pt hoặc evaluation.json.

Đánh giá so sánh trực tiếp **các output được chọn của từng phương pháp**: `method_review.csv` là bản chấm mù, khác với candidate-review dùng calibrate. Chỉ công bố mode sau khi chấm; cùng bài/prompt/seed ở nhiều mode dùng chung rating, lỗi/mất điểm được ghi riêng.
```powershell
python -m lucbat_v3.review --key runs/gpu_v3_01/challenge_locked/method_review_key.json --sheets method_A.csv method_B.csv method_C.csv --output runs/gpu_v3_01/challenge_locked/human_scores.json
```
Tổng hợp mean/median và chênh lệch tuyệt đối giữa người đọc; không giả vờ là hệ số agreement hoặc bằng chứng ý nghĩa thống kê.
