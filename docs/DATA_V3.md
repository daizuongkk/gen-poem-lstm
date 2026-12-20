# V3 data card

## Provenance
Giữ file sources.json và raw/ từ V2, thêm bốn trang Tản Đà trong tập *Thơ Tản Đà* (1925), cha revision 146020: https://vi.wikisource.org/w/index.php?title=Th%C6%A1_T%E1%BA%A3n_%C4%90%C3%A0&oldid=146020 . Mục lục xác nhận mỗi trang thuộc Điệu lục bát; tác giả mất 1939, trang cha ghi phạm vi công cộng tại Hoa Kỳ vì xuất bản trước 1931 và tại nơi thời hạn tối đa 80 năm sau khi tác giả mất. Bản phiên âm/đóng góp Wikisource cần ghi công và tuân thủ Creative Commons BY-SA tương ứng: https://creativecommons.org/licenses/by-sa/4.0/. Mỗi nguồn có revision, hash và bằng chứng; giữ attribution. Không phải xác nhận pháp lý toàn cầu. Không dùng thơ hiện đại chưa rõ quyền. Tập mới tăng độ đa dạng có giới hạn, vẫn nghiêng truyện thơ Nôm.

## Split và dedup
V2 test 971 cặp, nguyên văn, ID, thứ tự, group giữ khóa. Validation cũ Nhị độ mai, thêm toàn group Mai đình mộng ký và Trê Cóc từ train cũ (3 group); ca dao lớn Câu hát góp và Tản Đà giữ train. V3 thêm sources_version v3, giữ riêng từng tác phẩm, tone >=6/7 cho nguồn thêm, bỏ exact/near-duplicate với mọi split cũ và nguồn mới trước train. Không chọn ngưỡng dựa trên test. Việc thêm nguồn/split thay đổi vocab, nên PPL V2 cũ không trực tiếp so với V3 mới. Val đa nguồn nhưng vẫn là narrative; validation prompt bank riêng phục vụ đánh giá trữ tình, không đồng nhất với holdout LM.

## Weak labels
Taxonomy hierarchy, từ khóa đa âm tiết có evidence; abstain nếu ambiguous. Source title hint có status riêng; V2 pretrained weak labels được kế thừa khi thỏa ngưỡng cũ. V3 encoder-assisted abstention threshold .50 và margin .08 khi chạy; không phải probability. TF-IDF-style keyword extraction chọn phrase xuất hiện thật và document frequency từ train; một cụm từ tự động có thể không phải từ khóa semantic chuẩn. Line intent là weak lexical label, không phải chú giải diễn tiến văn học. Human review CSV có ID và nguồn, trạng thái verified chỉ do người đọc cung cấp.
Vocab fit train only. Training stage/context derived from target stanza, test oracle conditional likelihood có thông tin mục tiêu; báo riêng unknown/parent/oracle. Chất lượng chủ đề, sự tự nhiên và imagery phải được người đọc xác nhận.

## Rủi ro
Bản prepared mặc định chưa hoàn tất encoder V3 bổ sung; gán bổ sung bằng GPU và kiểm tra stats.embedding_v3. Không có kiểm duyệt nhãn thủ công trong bản bàn giao; dữ liệu lịch sử có thiên lệch phong cách, từ cổ và định kiến xã hội. Số lượng thêm nhỏ, không khắc phục hoàn toàn thiếu thơ hiện đại. Không tự tổng hợp thơ giả từ LLM. Các chỉ số automatic là proxy. Việc lặp cụm từ trong output vẫn có thể xảy ra. Corpus được phép sử dụng/ghi công theo bằng chứng đã lưu; người dùng cần đánh giá quyền nếu phân phối hoặc sử dụng ngoài phạm vi nghiên cứu.
