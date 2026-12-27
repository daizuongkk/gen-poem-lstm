# LucBat-LSTM

Hệ thống sinh thơ lục bát tiếng Việt theo chủ đề sử dụng **Long Short-Term Memory (LSTM)**, kết hợp điều kiện ngữ nghĩa phân cấp và giải mã có ràng buộc thi luật.

Dự án được xây dựng bằng Python và PyTorch, phục vụ nghiên cứu và thực nghiệm về mô hình ngôn ngữ tự hồi quy. LSTM trực tiếp sinh toàn bộ phần thơ mới. Mô hình biểu diễn câu đa ngôn ngữ chỉ hỗ trợ gán nhãn dữ liệu và xếp hạng ứng viên; không sinh hoặc viết lại thơ.

## Tính năng

- Sinh thơ lục bát từ mô tả nội dung, chủ đề cha/con, từ khóa và tiền tố tùy chọn.
- Kiểm soát số tiếng, thanh bằng–trắc, liên kết vần chính tả và đối thanh câu bát.
- Giải mã lai bằng Beam Search và lấy mẫu Top-k/Top-p, kết hợp xếp hạng đa tiêu chí.
- Hỗ trợ ba kiến trúc LSTM đối chứng: Vanilla, Parent-only và Hierarchical.
- Quy trình dữ liệu có nguồn gốc truy vết, gán nhãn yếu, kiểm duyệt nhãn và phân chia theo nhóm tác phẩm.
- Huấn luyện trên CPU hoặc GPU NVIDIA, hỗ trợ AMP, Early Stopping và lưu checkpoint.
- Đánh giá tự động, so sánh phương pháp giải mã và xuất dữ liệu phục vụ đánh giá bởi người đọc.

## Kiến trúc hệ thống

```mermaid
flowchart TD
    A[Thu thập ngữ liệu] --> B[Tiền xử lý và gán nhãn]
    B --> C[Chia tập và xây dựng từ vựng]
    C --> D[Huấn luyện LSTM]
    E[Yêu cầu sinh thơ] --> F[Chủ đề, từ khóa và kế hoạch]
    D --> G[LSTM dự đoán tiếng tiếp theo]
    F --> G
    G --> H[Giải mã có ràng buộc]
    H --> I[Tập ứng viên Beam Search và Sampling]
    I --> J[Xếp hạng đa tiêu chí]
    K[Sentence Embedding] -. Chấm điểm .-> J
    J --> L[Bài thơ tốt nhất và cảnh báo chất lượng]
```

| Mô hình           | Điều kiện đầu vào                                      | Vai trò                          |
| ----------------- | ------------------------------------------------------ | -------------------------------- |
| Vanilla LSTM      | Embedding tiếng                                        | Mô hình cơ sở không điều kiện    |
| Parent-only LSTM  | Embedding tiếng và chủ đề cha                          | Đo tác động của điều kiện chủ đề |
| Hierarchical LSTM | Embedding tiếng, chủ đề cha/con, từ khóa, vai trò dòng | Mô hình đề xuất                  |

Bộ giải mã loại các token vi phạm ràng buộc thi luật trước khi lựa chọn. Tập ứng viên hợp lệ được loại trùng, tính lại log-likelihood và xếp hạng dựa trên độ liên quan chủ đề, liên kết dòng, kế hoạch nội dung, độ phủ từ khóa, đa dạng và độ lặp.

## Cài đặt

**Yêu cầu:** Python 3.10 trở lên (khuyến nghị 3.11 hoặc 3.12), PyTorch 2.6 đến dưới 3.0. GPU NVIDIA có CUDA là tùy chọn, nhưng được khuyến nghị khi huấn luyện. Cấu hình thực nghiệm sử dụng RTX 4050 6 GB, Python 3.12 và PyTorch 2.6.0+cu126.

Mở terminal tại thư mục gốc dự án, nơi có `pyproject.toml`.

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### Cài đặt thư viện

Nếu dùng GPU NVIDIA tương thích với CUDA 12.6, có thể sử dụng bản PyTorch đã dùng trong thực nghiệm:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
```

Chọn bản PyTorch phù hợp với hệ điều hành và driver tại [trang cài đặt PyTorch](https://pytorch.org/get-started/locally/). Với CPU, không cần cài wheel CUDA nói trên.

```bash
python -m pip install -e ".[semantic,notebook]"
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Mô hình chấm điểm `paraphrase-multilingual-MiniLM-L12-v2` được tải lần đầu qua Hugging Face. Khi đã có cache, sử dụng `--local-only` để chạy không cần tải lại. Không cần API key hay dịch vụ LLM.

## Chạy nhanh

### Sinh thơ từ mô hình đã huấn luyện

Thư mục checkpoint phải chứa cả `best.pt` và `metadata.json`. Ví dụ sử dụng Hierarchical LSTM từ một lần huấn luyện đã hoàn thành:

```bash
python -m lucbat_v3.generate --run runs/gpu_v3_01/hierarchical --theme "Tình cảm anh em, đùm bọc khi gặp khó khăn" --topic "gia đình" --subtopic "gia đình/anh chị em" --keyword "anh em" --keyword "đùm bọc" --lines 8 --device cuda --seed 42
```

Thay giá trị `--run` bằng đường dẫn checkpoint thực tế. Nếu chưa huấn luyện mô hình, thực hiện phần [chuẩn bị dữ liệu và huấn luyện](#chuẩn-bị-dữ-liệu-và-huấn-luyện) trước.

### Ví dụ sử dụng

Sinh thơ có tiền tố:

```bash
python -m lucbat_v3.generate --run runs/gpu_v3_01/hierarchical --theme "Nỗi nhớ quê hương khi đi học xa" --topic "quê hương" --subtopic "quê hương/nhớ quê" --prefix "quê nhà" --keyword "bến đò" --keyword "đồng quê" --lines 6 --device cuda
```

Tự động xác định chủ đề dựa vào mô tả:

```bash
python -m lucbat_v3.generate --run runs/gpu_v3_01/hierarchical --theme "Lòng biết ơn cha mẹ và công lao của mẹ hiền" --lines 4 --device cuda
```

| Tham số        | Ý nghĩa                                            | Mặc định                  |
| -------------- | -------------------------------------------------- | ------------------------- |
| `--run`        | Thư mục checkpoint và metadata                     | Bắt buộc                  |
| `--theme`      | Mô tả nội dung bài thơ                             | Bắt buộc                  |
| `--topic`      | Chủ đề cha, ví dụ `gia đình`                       | Tự định tuyến             |
| `--subtopic`   | Chủ đề con có dạng `gia đình/cha mẹ`               | Tự định tuyến             |
| `--keyword`    | Từ khóa gợi ý; có thể truyền nhiều lần             | Lấy gợi ý theo chủ đề con |
| `--prefix`     | Tiền tố câu đầu, 0–5 tiếng hợp lệ                  | Rỗng                      |
| `--lines`      | Số dòng chẵn, từ 2 đến 16                          | `4`                       |
| `--samples`    | Số quỹ đạo lấy mẫu, từ 1 đến 256                   | `48`                      |
| `--width`      | Độ rộng Beam Search                                | `12`                      |
| `--seed`       | Hạt giống ngẫu nhiên khi giải mã                   | `42`                      |
| `--device`     | `auto`, `cpu` hoặc `cuda`                          | `auto`                    |
| `--backend`    | Chấm điểm bằng `embedding` hoặc `lexical`          | `embedding`               |
| `--local-only` | Chỉ dùng encoder đã có trong cache                 | Tắt                       |
| `--profile`    | Hồ sơ xếp hạng đã hiệu chỉnh từ đánh giá người đọc | Không sử dụng             |

Danh sách chủ đề hợp lệ: [topics.json](data/processed/topics.json), [subtopics.json](data/processed/subtopics.json). Hệ thống trả về bài thơ, chủ đề được xác định, kế hoạch nội dung, số ứng viên, kết quả kiểm tra luật, điểm thành phần và cảnh báo. Từ khóa là điều kiện mềm, không bắt buộc xuất hiện nguyên văn. Nếu không tìm được ứng viên đúng luật, hệ thống báo lỗi thay vì tự nới ràng buộc.

## Chuẩn bị dữ liệu và huấn luyện

### 1. Chuẩn bị dữ liệu

Ngữ liệu được thu thập từ các tác phẩm lục bát, ca dao và truyện thơ có thông tin nguồn rõ ràng. Quy trình chuẩn hóa Unicode, tách tiếng, khôi phục cặp lục–bát, loại trùng, phân chia theo nhóm tác phẩm và xây dựng từ vựng chỉ từ tập huấn luyện. Bộ kiểm thử văn bản được cố định trước khi điều chỉnh mô hình.

| Tập dữ liệu |   Khổ thơ | Cặp lục bát | Token mục tiêu |
| ----------- | --------: | ----------: | -------------: |
| Training    |     2.331 |       7.079 |        115.595 |
| Validation  |       446 |       1.745 |         28.366 |
| Test        |       255 |         971 |         15.791 |
| **Tổng**    | **3.032** |   **9.795** |    **159.752** |

Từ vựng có 2.988 token, bao gồm các token đặc biệt. Số liệu trên mô tả bộ dữ liệu thực nghiệm có cùng cách chia tập; nhãn có thể thay đổi khi thực hiện kiểm duyệt hoặc gán nhãn bổ sung.

Kiểm tra dữ liệu nguồn và tạo dataset có nhãn bổ sung bằng sentence embedding:

```bash
python -m lucbat_v2.corpus
python -m lucbat_v3.data --embedding --embedding-device cuda --output data/processed_new
```

Thay `--embedding-device cuda` bằng `--embedding-device cpu` nếu không có GPU. Nếu đã có bộ dữ liệu xử lý hoàn chỉnh, có thể dùng ngay thư mục đó cho huấn luyện. Kiểm tra `stats.json` (trường `embedding_v3`) để biết đã chạy bước gán nhãn embedding bổ sung hay chưa. Bản dữ liệu đi kèm có thể chưa bật bước này.

**Kiểm duyệt nhãn (tùy chọn):** sao chép `review.csv` vào một tệp riêng, sửa các cột `reviewed_parent`, `reviewed_subtopic`, `reviewed_keywords`, `reviewed_stages` và đặt `review_status=verified` chỉ khi người đọc đã kiểm duyệt. Từ khóa và vai trò dòng phân cách bằng `|`; số vai trò phải bằng số dòng thơ. Sau đó tạo bộ dữ liệu mới:

```bash
python -m lucbat_v3.data --reviews reviews.csv --embedding --embedding-device cuda --output data/processed_reviewed
```

Không điều chỉnh nhãn trên tập kiểm thử để tối ưu kết quả. Xem [tài liệu dữ liệu](docs/DATA_V3.md) và [danh mục nguồn](data/sources.json) để biết quy tắc thêm nguồn hợp lệ. Các nguồn mới có thể đăng ký qua `python -m lucbat_v3.register_source --help`.

### 2. Huấn luyện và đánh giá đầy đủ

```bash
python -m lucbat_v3.pipeline --config configs/gpu_6gb.json --data data/processed_new --run runs/experiment_01 --device cuda --parent-baseline --benchmark-baselines
```

Lệnh trên huấn luyện cả ba mô hình trên cùng dữ liệu, chọn checkpoint theo validation loss, đánh giá dự đoán token trên tập kiểm thử và benchmark sinh thơ trên tập yêu cầu validation.

Chỉ huấn luyện Hierarchical LSTM:

```bash
python -m lucbat_v3.train --config configs/gpu_6gb.json --data data/processed_new --run runs/experiment_02/hierarchical --mode hierarchical --device cuda
```

Cấu hình tham khảo: [gpu_6gb.json](configs/gpu_6gb.json).

| Siêu tham số              | Giá trị |
| ------------------------- | ------: |
| Embedding size            |     128 |
| Hidden size / số lớp LSTM | 192 / 2 |
| Dropout                   |    0,25 |
| Batch size                |      32 |
| Max epochs                |     100 |
| Learning rate             |   0,002 |
| Weight decay              |  0,0001 |
| Gradient clipping         |     1,0 |
| Early stopping patience   |       9 |
| Data seed / Model seed    | 42 / 42 |
| AMP trên CUDA             |     Bật |

Sử dụng thư mục run mới cho mỗi thí nghiệm để tránh ghi đè checkpoint. Khi thay đổi dữ liệu, phải giữ cấu hình tiền xử lý nhất quán và huấn luyện lại trước khi so sánh với cùng tập kiểm thử. Nếu thiếu VRAM, tạo bản sao cấu hình và giảm `batch_size` xuống 16 hoặc 8. Thêm `--skip-generation` vào pipeline nếu chỉ muốn huấn luyện và đánh giá mô hình ngôn ngữ.

## Đánh giá

### Đánh giá mô hình đã huấn luyện

```bash
python -m lucbat_v3.benchmark --run runs/gpu_v3_01/hierarchical --output runs/benchmark_01 --split validation --device cuda --seeds 101 102 103
```

Thêm `--quick` để chạy kiểm tra ngắn (3 yêu cầu đầu tiên, 1 seed). Mặc định sử dụng 8 yêu cầu, 3 seed giải mã và 6 chiến lược cho mỗi mô hình.

| Chiến lược         | Nguyên tắc lựa chọn                          |
| ------------------ | -------------------------------------------- |
| Constrained Sample | Lấy mẫu có ràng buộc                         |
| Legacy Beam        | Beam search cơ sở                            |
| Legacy Rerank      | Xếp hạng cơ sở trên ứng viên beam            |
| Beam New Rank      | Xếp hạng đề xuất trên cùng ứng viên beam     |
| Hybrid LM          | Chọn ứng viên lai có log-likelihood cao nhất |
| Hybrid Rerank      | Chọn ứng viên lai theo điểm tổng đa tiêu chí |

Các chỉ số chính:

- **Strict:** tỷ lệ bài đạt đồng thời các ràng buộc số tiếng, thanh, vần chính tả và đối thanh theo bộ kiểm tra đã triển khai.
- **Perplexity (PPL):** chất lượng dự đoán token; so sánh trên cùng dữ liệu, từ vựng và điều kiện đầu vào.
- **Topic, Coherence, Plan, Coverage:** chỉ số tự động về chủ đề, liên kết dòng, kế hoạch và từ khóa.
- **Distinct-2, Repeat:** độ đa dạng bigram và mức độ lặp.
- **Warning rate:** tỷ lệ đầu ra bị cảnh báo do điểm chủ đề thấp hoặc mức lặp cao.

### Kết quả thực nghiệm

Kết quả của một lần huấn luyện trên NVIDIA RTX 4050 6 GB, cùng bộ dữ liệu và cấu hình cơ sở:

| Mô hình      |   Tham số | PPL (Unknown) ↓ | PPL (Parent) ↓ | PPL (Oracle) ↓ |
| ------------ | --------: | --------------: | -------------: | -------------: |
| Vanilla      | 1.502.892 |          274,34 |         274,34 |         274,34 |
| Parent-only  | 1.527.788 |          292,76 |         291,71 |         291,71 |
| Hierarchical | 1.679.308 |          306,27 |         303,86 |         260,02 |

Unknown ẩn mọi điều kiện; Parent chỉ cung cấp chủ đề cha; Oracle cung cấp các điều kiện yếu trích từ văn bản đích. Vì Oracle có thông tin mục tiêu, không dùng kết quả này để kết luận mô hình sinh tự do tốt hơn.

Trên tập yêu cầu validation, cả ba mô hình và sáu chiến lược tạo 432 lượt sinh; 432/432 lượt đạt bộ kiểm tra Strict. So sánh hai cách chọn từ **cùng tập ứng viên** của Hierarchical:

| Phương pháp   | Topic ↑ | Coherence ↑ | Coverage ↑ | Distinct-2 ↑ | Repeat ↓ | Cảnh báo ↓ |
| ------------- | ------: | ----------: | ---------: | -----------: | -------: | ---------: |
| Hybrid LM     |  0,3471 |      0,4807 |     0,0417 |       0,4381 |   0,0099 |      50,0% |
| Hybrid Rerank |  0,4871 |      0,4942 |     0,1250 |       0,7715 |   0,0030 |      12,5% |

Các số liệu trên là kết quả một lần chạy GPU đã lưu, không phải kết quả được tính từ checkpoint CPU tham khảo trong bản mã nguồn. Checkpoint và kết quả GPU cần được giữ cùng bộ dữ liệu tương ứng để tái lập. Chưa có đánh giá người đọc hoàn chỉnh hoặc kiểm chứng trên ngân hàng yêu cầu độc lập; các chỉ số tự động không chứng minh chất lượng văn học.

### Đánh giá bởi người đọc (tùy chọn)

Benchmark xuất `human_review.csv` cho hiệu chỉnh ứng viên và `method_review.csv` cho đánh giá mù bài thơ được chọn. Mỗi người đọc sử dụng bản sao riêng, điền bốn tiêu chí (tự nhiên, mạch lạc, đúng chủ đề, hình ảnh) trên thang 1–5.

Khi có điểm thật từ ít nhất ba người đọc/candidate, đủ tối thiểu 12 ứng viên, bốn yêu cầu với ít nhất hai ứng viên được chấm trên mỗi yêu cầu và có cả mẫu đạt/không đạt, có thể hiệu chỉnh trên validation:

```bash
python -m lucbat_v3.calibrate --evaluation runs/benchmark_01 --sheets reader_A.csv reader_B.csv reader_C.csv --output runs/quality_profile.json
python -m lucbat_v3.benchmark --run runs/gpu_v3_01/hierarchical --output runs/challenge_01 --split challenge --profile runs/quality_profile.json --device cuda
```

Cố định trọng số, ngưỡng và checkpoint trước khi đánh giá tập challenge trong [prompts.json](configs/prompts.json). Không dùng challenge để điều chỉnh mô hình. Sau khi thu thập điểm mù trên bài thơ challenge, tổng hợp qua:

```bash
python -m lucbat_v3.review --key runs/challenge_01/method_review_key.json --sheets method_A.csv method_B.csv method_C.csv --output runs/challenge_01/human_scores.json
```

<!--
## Giao diện web sinh thơ

Web demo dùng Gemini API ở phía máy chủ và trình bày trong giao diện như một công cụ sáng tác AI có kiểm tra luật lục bát; giao diện không tự nhận là LSTM. Điền khóa của bạn vào `.env` (tệp này được Git bỏ qua):

```dotenv
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_FALLBACK_MODEL=gemini-3.8-flash
``` -->

Khởi chạy tại thư mục gốc dự án:

```powershell
python -m lucbat_v3.webapp
```

<!-- Mở `http://127.0.0.1:8000`, nhập thi ý và thiết lập số dòng, đề tài, từ khóa cùng tiền tố. Khóa API chỉ được đọc ở phía máy chủ, không gửi xuống trình duyệt; biến môi trường hệ thống được ưu tiên hơn `.env`. Cấu hình mặc định dùng `gemini-3.5-flash-lite`, dự phòng `gemini-3.8-flash`; model chính được thử lại theo backoff khi gặp lỗi tạm thời. Có thể chỉnh số lượt, timeout tổng, timeout mỗi request, số lượt sinh/sửa và chế độ kiểm tra luật qua các biến `GEMINI_*` trong `.env`. Theo dõi hạn mức và thanh toán trong Google AI Studio. LSTM vẫn được dùng qua CLI sinh thơ hiện có. Máy chủ web chỉ lắng nghe trên máy hiện tại theo mặc định; có thể đổi cổng bằng `--port`. -->

## Cấu trúc dự án

```text
LucBat-LSTM-V3/
├── configs/                   # Cấu hình train và tập yêu cầu benchmark
├── data/
│   ├── raw/                   # Snapshot ngữ liệu gốc
│   ├── v2_locked/             # Dữ liệu nền đã khóa văn bản kiểm thử
│   ├── processed/             # Dữ liệu đã xử lý đi kèm
│   └── sources.json           # Metadata nguồn và quyền sử dụng
├── lucbat_v2/                 # Tiện ích dữ liệu, thi luật và tương thích checkpoint
├── lucbat_v3/
│   ├── data.py                # Tiền xử lý và gán nhãn
│   ├── webapp.py              # Máy chủ giao diện sinh thơ cục bộ
│   ├── gen/                   # Gemini API, retry/fallback, kiểm luật và sửa thơ
│   ├── taxonomy.py            # Phân cấp chủ đề, kế hoạch dòng
│   ├── model.py               # Kiến trúc LSTM
│   ├── train.py               # Huấn luyện, chọn checkpoint
│   ├── decode.py              # Giải mã có ràng buộc
│   ├── quality.py             # Chấm điểm và xếp hạng ngữ nghĩa
│   ├── generate.py            # CLI sinh thơ
│   ├── benchmark.py           # Đánh giá đối chứng
│   ├── calibrate.py           # Hiệu chỉnh từ phản hồi người đọc
│   ├── review.py              # Tổng hợp đánh giá mù
│   └── pipeline.py            # Quy trình thực nghiệm
├── notebooks/                 # Notebook thực nghiệm
├── web/                       # Giao diện web tĩnh
├── tests/                     # Unit tests
├── docs/                      # Tài liệu dữ liệu và ghi chép thực nghiệm
├── runs/                      # Checkpoint, metric và mẫu sinh
├── pyproject.toml             # Cấu hình package và thư viện
└── README.md
```

Một lần chạy đầy đủ tạo các kết quả chính sau:

```text
runs/experiment_01/
├── vanilla/
├── parent/
├── hierarchical/
│   ├── best.pt
│   ├── last.pt
│   ├── metadata.json
│   ├── history.json
│   └── training_summary.json
├── language_test.json
├── validation_vanilla/
├── validation_parent/
└── validation_hierarchical/
    ├── evaluation.json
    ├── samples.json
    ├── candidate_scores.json
    ├── ablation.png
    ├── human_review.csv
    └── method_review.csv
```

## Kiểm thử và notebook

Chạy bộ unit test:

```bash
python -m unittest discover -s tests -v
```

Nếu đã bổ sung script kiểm thử sinh thơ `test_generate_v3.py` vào thư mục gốc, có thể chạy nhiều chủ đề và seed rồi xuất JSON/CSV:

```bash
python test_generate_v3.py --run runs/gpu_v3_01/hierarchical --device cuda --seeds 42 101 2026
```

Mở [notebook thực nghiệm](notebooks/03_lucbat_v3.ipynb):

```bash
python -m jupyter lab
```

## Xử lý lỗi thường gặp

| Vấn đề                      | Cách xử lý                                                                               |
| --------------------------- | ---------------------------------------------------------------------------------------- |
| CUDA unavailable            | Cài PyTorch có CUDA phù hợp driver hoặc dùng `--device cpu`.                             |
| CUDA out of memory          | Giảm batch size khi train, giảm `--samples` hoặc `--width` khi sinh.                     |
| Không tìm thấy checkpoint   | Kiểm tra `--run`, bảo đảm có cả `best.pt` và `metadata.json`.                            |
| Topic/subtopic mismatch     | Chọn chủ đề cha/con tương thích với nhau và mô tả nội dung.                              |
| Prefix violates strict tone | Dùng tiền tố tối đa 5 tiếng, đúng vị trí thanh bắt buộc.                                 |
| Data mismatch               | Dùng đúng snapshot dữ liệu và cấu hình; không sửa dữ liệu đã xử lý tùy ý.                |
| Encoder chưa tải được       | Kiểm tra kết nối/cài nhóm `semantic`; chỉ dùng `--local-only` khi encoder đã được cache. |

Backend `lexical` có thể dùng cho kiểm tra kỹ thuật không cần encoder, nhưng kết quả không so sánh trực tiếp được với backend embedding.

## Hạn chế và hướng phát triển

- Ngữ liệu còn thiên về truyện thơ cổ; các nhãn chủ đề và vai trò dòng phần lớn là nhãn yếu, chưa được kiểm duyệt toàn bộ.
- Bộ kiểm tra dựa trên thi luật và khóa vần chính tả, không mô tả mọi biến thể âm vận trong văn học.
- Mô hình có thể tạo câu gượng, thiếu mạch ý hoặc không bám yêu cầu dù đạt Strict. Sentence embedding là phép đo đại diện, không thay thế đánh giá ngữ nghĩa của người đọc.
- Dữ liệu huấn luyện gồm khổ 2–8 dòng; sinh 10–16 dòng là ngoại suy, chưa được kiểm chứng đầy đủ.
- Hướng phát triển: mở rộng nguồn trữ tình phù hợp, kiểm duyệt nhãn, đánh giá mù bởi người đọc và lặp lại huấn luyện với nhiều model seed.

## Tài liệu tham khảo và quyền sử dụng

- [Tài liệu thiết kế dữ liệu](docs/DATA_V3.md).
- [Data card của ngữ liệu nền](data/DATA_CARD.md) và [danh mục nguồn](data/sources.json).
- [Ghi chép các thực nghiệm tham khảo trước đó](docs/RESULTS.md) — không phải bảng kết quả GPU cập nhật trong README này.
- [Sentence Transformers — paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2).

Ngữ liệu sử dụng các nguồn có thông tin quyền sử dụng được lưu trong manifest; cần giữ ghi công tác giả, URL, phiên bản và điều khoản áp dụng cho từng nguồn khi phân phối. Bản phiên âm và đóng góp từ Wikisource có thể thuộc [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Quyền của dữ liệu không đồng nhất với giấy phép của mã nguồn. Dự án chưa kèm tệp LICENSE riêng cho mã nguồn; không mặc định áp dụng giấy phép MIT, Apache hay GPL.
