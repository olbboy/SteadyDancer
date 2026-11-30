# SteadyDancer trên MacBook M5 Pro — kết quả port

**Kết luận:** SteadyDancer đã chạy trọn trên máy Mac của anh, không cần CUDA. Một video 81 khung hình tạo xong
trong 13,7 phút, dùng tối đa 33,4 GB bộ nhớ, không phải dùng ổ cứng làm bộ nhớ tạm. Hình ra giữ đúng người
trong ảnh và làm đúng động tác của video mẫu.

## Từ chuyên môn dùng trong báo cáo (định nghĩa một lần)

- **MPS**: cách PyTorch chạy trên GPU của chip Apple. Thay cho **CUDA**, vốn chỉ chạy trên card Nvidia.
- **DiT**: mô hình chính, 14 tỷ tham số, khử nhiễu dần để thành video. Mỗi lần chạy mô hình qua một lượt gọi là
  **một lượt (pass)**.
- **int8**: lưu mỗi trọng số bằng 1 byte thay vì 2. Mô hình chính giảm từ 32,8 GB xuống khoảng 17 GB.
- **LoRA**: một tệp trọng số nhỏ cộng thêm vào mô hình. Ở đây dùng LoRA "LightX2V" để mô hình chỉ cần 4 bước thay vì 40.
- **Chế độ nhanh** (`--fast`): 4 bước, có LoRA. **Chế độ trung thực**: cách gốc của tác giả, 40 bước, không LoRA.
- **Pose**: khung xương người (vai, khuỷu, cổ tay, ngón tay) lấy từ video mẫu để mô hình bắt chước động tác.

## Số đo thật (đều tự chạy và tự đo trên máy anh)

| Lần chạy | Thời gian | Bộ nhớ đỉnh | Nguồn |
|---|---|---|---|
| Chế độ nhanh, 81 khung (5 giây video) | 13,7 phút (12,2 phút từ lần thứ hai) | 33,4 GB | `outputs/fast_81f.log` |
| Chế độ nhanh, 33 khung (2 giây) | 5,2 phút | 26,2 GB | `outputs/fast_33f.log` |
| Chế độ trung thực, 33 khung | 62 phút | 27,0 GB | `outputs/faithful_33f.log` |
| Trích pose cho video mẫu 226 khung | khoảng 25 giây | — | `preprocess/output/.../macos_run/*.log` |

Ví dụ cụ thể về chỗ tốn thời gian (81 khung, chế độ nhanh): 9 giây nạp bộ mã hoá chữ, 93 giây nạp và chạy bộ mã
hoá ảnh, 67 giây nạp mô hình chính, **505 giây cho 5 lượt mô hình chính** (101 giây mỗi lượt), 50 giây giải nén
ra video. Phần nặng nhất là 5 lượt mô hình chính.

## Đã kiểm thế nào

- **Mô hình chính giống bản gốc:** so với chính mã gốc của tác giả trên một mô hình nhỏ cùng kiến trúc, sai lệch dưới 1%.
  Đó là đúng mức làm tròn bf16 mà bản gốc trên CUDA cũng có.
- **Bộ nén video (VAE) trên GPU Mac** cho kết quả trùng với CPU (lệch 0,0002%) và nhanh hơn 19 lần.
- **Pose không cần mmcv:** mmcv là thư viện không cài được trên Mac. Tôi chạy cùng bộ trọng số DWPose bằng ONNX Runtime.
  So với khung xương do tác giả tạo trên CUDA cho cùng video, các nét trùng 94,5% (trung vị, dung sai 2 điểm ảnh).
  Tôi cũng đã thử hai cách khác để chắc mình chọn đúng: đổi thứ tự màu chỉ còn 69%, bỏ phép lật ảnh còn 83%.
- **96 bài test tự động** đều qua. Một bài khác bị bỏ qua vì cần CUDA.
- **Rà soát độc lập** bằng một tác tử review riêng không thấy lỗi chặn. Tôi đã sửa mọi điểm nó nêu, mỗi điểm có test riêng.
  Đáng kể nhất: LoRA không khớp mô hình giờ báo lỗi ngay, thay vì âm thầm cho ra video hỏng.
- **Xem bằng mắt** cả 3 video, đặt cạnh khung xương điều khiển: tay chỉ, ngửa lòng bàn tay, bắt chéo đều theo đúng.

## So sánh hai chế độ (cùng ảnh, cùng động tác, cùng seed, 33 khung)

| | Nhanh | Trung thực |
|---|---|---|
| Thời gian | 5,2 phút | 62 phút (gấp 12 lần) |
| Màu sắc | dịu, hơi mềm | đậm, tương phản cao hơn |
| Biểu cảm | tốt | sống động hơn (có nháy mắt) |
| Góc máy | đứng yên hơn (nền lệch so với ảnh gốc: 8,4) | xê dịch nhiều hơn (26,8) |
| Bám động tác | đúng | đúng |

Con số "nền lệch" là chênh lệch điểm ảnh trung bình ở dải trên cùng (đường, cây) so với ảnh gốc. Số càng nhỏ,
máy quay càng đứng yên.

## Điều chưa kiểm

- **Máy có card Nvidia (CUDA):** đã đọc lại mã và test trên CPU, nhưng chưa chạy thật vì không có máy.
- **Chế độ trung thực 81 khung:** chưa chạy. Ước tính khoảng 2,5 giờ, suy từ 101 giây mỗi lượt nhân khoảng 91 lượt.
- **Độ phân giải 720p:** chưa đo thời gian và bộ nhớ trên máy này.
- **LoRA LightX2V được huấn luyện cho Wan 2.1 gốc, không phải riêng SteadyDancer.** Kết quả nhìn tốt trên video mẫu,
  nhưng chưa thử với nhiều cặp ảnh và video khác.

## Việc dọn dẹp

`SteadyDancer-14B/.cache` đang chứa 12 GB tệp dở dang từ lần tải đầu bị ngắt. Xoá được an toàn, nhưng tôi chưa xoá:
đây là thao tác xoá dữ liệu, cần anh đồng ý. Toàn bộ thay đổi mã vẫn chưa commit.

## Chỗ trống cần điền

1. **Chế độ mặc định khi chạy:** (a) để mặc định là bản gốc 40 bước, ai muốn nhanh thì thêm `--fast` (như hiện tại);
   (b) đổi mặc định sang chế độ nhanh trên Mac.
2. **Commit:** (a) commit lên nhánh `macos-mps-port` thành vài commit theo phần (mô hình, bộ nạp, pipeline, pose, tài liệu);
   (b) gộp thành một commit; (c) chưa commit.
3. **Tệp dở dang 12 GB:** (a) xoá; (b) giữ lại.
4. **Bước tiếp:** (a) dừng ở đây; (b) chạy chế độ trung thực 81 khung, khoảng 2,5 giờ, để có bản chất lượng cao nhất;
   (c) thử với ảnh và video của chính anh.
