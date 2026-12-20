# Data card — LucBat-LSTM V2

Nguồn: Truyện Kiều (Nguyễn Du; snapshot V1), Lục Vân Tiên, Nhị độ mai, Quan Âm Thị Kính, Bích Câu kỳ ngộ, Hoa tiên, Phan Trần, Trinh thử, Dương Từ - Hà Mậu, Mai đình mộng ký, Nữ tú tài, Trê Cóc và 18 trang ca dao dân gian. "raw_nonempty_lines" nghĩa là số dòng/record văn bản thô, không luôn tương ứng số câu thơ (Câu hát góp viết hai câu cùng một dòng). Mỗi trang đều được lưu metadata permalink/revision, tác phẩm, group, tác giả hoặc khuyết danh, SHA-256, dấu hiệu phạm vi công cộng trên trang cha. Nguồn cha có thông báo public domain; phần phiên âm/đóng góp Wikisource theo CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Giữ attribution mỗi trang, revision và giấy phép khi sử dụng/phân phối dataset hoặc bản chuẩn hóa. Không coi đây là xác nhận pháp lý cho mọi bản hiện đại. Dataset là dữ liệu nghiên cứu tiếng Việt; không tải từ trang thơ hiện đại không rõ bản quyền.

Nguồn gốc và quyền: `sources.json` là danh sách đầy đủ, không sử dụng dataset tổng hợp thơ hiện đại có quyền văn bản không rõ. Tác phẩm thuộc phạm vi công cộng là căn cứ nguồn, nhưng đóng góp phiên âm có thể có quyền riêng. Nội dung cổ có ngôn ngữ/lối diễn đạt lịch sử; có thể chứa quan điểm xã hội hoặc tôn giáo lỗi thời. Đây là corpus có thiên lệch, chưa đại diện thơ hiện đại. Không dùng kết quả sinh làm lời khuyên thực tế. Ngư Tiều y thuật vấn đáp được khảo sát nhưng không đưa vào corpus vì nội dung y thuật chuyên biệt không phù hợp trọng tâm semantically coherent poetry tổng quát.

## Xử lý và kiểm soát chất lượng
- Chỉ trích paragraph có break câu, remove DOM superscript/reference và counter, giữ dòng trống. Pinned revision + hash raw snapshot; nếu trang thay đổi bytes thì từ chối.
- Unicode NFC/casefold; tiếng cách trắng; giữ dấu thanh và nguyên âm. Không ghép qua dòng trống, dòng sai, nguồn hay chương. Riêng Câu hát góp gồm mục ca dao đánh số trên một dòng: chỉ nhận đúng 14 tiếng có dấu phân cách sau tiếng thứ 6, giữ mỗi mục thành một cặp/khổ độc lập; không ghép hai mục.
- Giữ cặp kề 6–8 có token syllable hợp lệ; lọc cấu trúc thanh thô đạt ít nhất 5/7; không dùng strict rhyme để xóa biến thể/điệu cổ vì rhyme evaluator là heuristic.
- Exact dedup và near-dedup: candidate share >=3 trigrams, SequenceMatcher token-level >=0.90. Loại trùng trước split. Không bảo đảm phát hiện tất cả paraphrase/near-duplicate.
- Holdout theo group; các tác phẩm Nguyễn Đình Chiểu chung group, các chương cùng group, dị bản cùng nguyên tác phải chung group. Ca dao khuyết danh nhóm theo trang tập hợp. Cố gắng cân bằng tỷ lệ khoảng 80/10/10 theo cặp; theo quyết định của người dùng, nhóm Câu hát góp được cố định trong train trước khi fit vocab/huấn luyện để corpus ca dao lớn thực sự đóng góp vào học mô hình. Giữ nguyên đoạn 2–8 câu, không vượt biên hoặc nối qua chỗ bỏ cặp.
- Vocab fit train-only với min_freq=2. OOV -> UNK. PPL chỉ so khi vocab, targets giống nhau.

## Nhãn
9 chủ đề có nghĩa và unknown "khác". Từ khóa fixed lexicon riêng, điểm tăng theo phrase, margin; chưa đủ bằng chứng -> abstain. Bổ sung nhãn yếu bằng frozen multilingual MiniLM cosine với mô tả chủ đề do nhóm thiết kế, chỉ nhận nếu score>=0.45 và margin>=0.08. Các ngưỡng là heuristic đề xuất, chưa calibrated theo người đọc. Mọi nhãn yếu lưu bằng chứng; unknown không bị ép gán. Chỉ nhãn được sửa và marked verified trong CSV mới coi là đã duyệt. Không tuyên bố accuracy nhãn. Chủ đề ngoài danh sách cần mở taxonomy và retrain.

## Trách nhiệm và hạn chế
- Corpus chủ yếu truyện thơ Nôm, không cân bằng chủ đề, phong cách cổ và ca dao ít. No human review yet. Mẫu source audit & topic review giúp người đọc kiểm tra.
- Với nguồn mới, một file UTF-8/câu một dòng; kiểm tra bản quyền, ghi công, ngày, link cố định; sử dụng group hợp lý để tránh leakage. Không đặt mục tiêu số lượng vượt chất lượng.
- Tập test holdout theo nguồn/tác giả có tên, không bảo đảm toàn bộ tác giả khuyết danh độc lập. Không dùng test để tinh chỉnh thresholds, weights hay checkpoint.

### Split coverage caveat
The accepted group split has 11 train groups, one validation group (Nhị độ mai), and 16 test groups. Group isolation takes precedence over exact ratios, so the resulting validation set is substantial in token count but not diverse in source style. Validation loss is consequently a source-specific proxy; prefer a predeclared multi-group validation or grouped cross-validation study before claiming generalization across authors and styles. Changing the split creates a new experiment and invalidates direct comparison to the current checkpoints.
