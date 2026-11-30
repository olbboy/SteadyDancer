# Review nhánh macos-mps-port (so với 866a721)

Phạm vi: toàn bộ `git diff 866a721` cùng các file mới. Đã chạy `pytest tests -q`: 76 pass. Tôi tự chạy thêm UniPC và DPM++ trên MPS so với CPU (lệch tối đa 5e-7), và đối chiếu bảng `COCO_WHOLEBODY_FLIP` với bố cục mmpose bằng tay (đúng). Checkpoint mới chỉ có VAE và file index trong `SteadyDancer-14B/`, nên chưa có gì chạy end-to-end.

## Kết luận
Toán học cốt lõi khớp upstream. Tôi đã đọc và kiểm các mục sau, không thấy lỗi:
- công thức guidance, cửa sổ `st < idx/n < end` (so sánh chặt như upstream), nhánh bỏ pass khi g=1
- mask 4n+1
- RoPE thực
- FP32 norm
- chuyển polar trong nhánh USP
- tên key state_dict

Lỗi chặn (blocker) thì không có. Có 1 lỗi nên sửa trước khi chạy 83 GB và vài điểm lệch so với upstream.

## Đã xác nhận (đọc code hoặc chạy thử)

**1. Cao: LoRA không khớp thì không báo lỗi, chỉ ghi log.**
- Vị trí: `wan/image2video_dancer.py:238`, `wan/utils/dit_loader.py:107`.
- Kịch bản: file LoRA dùng tiền tố khác (`lora_unet_...` kiểu kohya, hoặc `diff_m`). `lora_applied == 0` nhưng chạy vẫn tiếp tục. Với `--fast`, sampler 4 bước distill chạy trên trọng số chưa distill nên ra video rác, mà không có cảnh báo nào.
- Sửa: `raise` khi `lora_applied == 0`. Cảnh báo ở mức warning nếu `lora_unmatched` chiếm hơn khoảng 5%.

**2. Trung bình: cùng seed cho noise khác upstream trên CUDA.**
- Vị trí: `image2video_dancer.py:79-82`. Upstream dùng `torch.Generator(device=cuda)`, bản port dùng generator CPU.
- Hậu quả: mọi video CUDA đã tạo trước đây không tái lập được bằng cùng seed. Điều này vi phạm "hành vi giống upstream với tham số mặc định" (ý đồ số 3). Tôi đọc code để xác nhận, chưa chạy so sánh.
- Sửa: thêm tuỳ chọn (ví dụ `--noise_device cuda` hoặc tự chọn khi device là cuda), hoặc ghi rõ vào README là cố ý.

**3. Trung bình: `_resolve_lora` phân tích spec sai hoặc quá lỏng.** Đã chạy thử, vị trí `generate_dancer.py:64-85`.
- `hf://org/file.safetensors` (chỉ 2 đoạn) được tách thành repo=`org/file.safetensors`, filename=`""`, ra lỗi khó hiểu từ huggingface_hub.
- `:nan` và `:inf` được `float()` chấp nhận, trọng số bị merge thành NaN mà không báo lỗi. Cần `math.isfinite`.
- Filename `../../x` không bị kiểm. Không có ghim `revision`, nên `--fast` tải ~1.4 GB từ nhánh `main` của repo bên thứ ba. File là safetensors nên không có rủi ro chạy mã, chỉ là rủi ro nguồn cung.
- Sửa: bắt buộc đúng 3 đoạn trở lên, từ chối `..`, kiểm `isfinite`, cho phép `@revision`.

**4. Trung bình-thấp: LoRA giữ bản fp32 trong RAM thống nhất.**
- Vị trí: `dit_loader.py:64-78`. Các lambda giữ `up/down` đã `.float()`.
- Số liệu: rank256 (2.5 GB bf16) thành khoảng 5 GB nằm cạnh DiT trong lúc nạp. Rank64 mặc định thì khoảng 3 GB, chấp nhận được.
- Sửa: giữ bf16 và `.float()` ngay trong lambda.

**5. Thấp: text_cache.**
- Khoá băm (`image2video_dancer.py:161`) không chứa `t5_dtype` hay dấu vân tay của checkpoint. Thay file checkpoint cùng tên thì cache cũ vẫn trúng.
- Tên tạm cố định `path + ".tmp"` (`text_cache.py:48`) tạo race khi chạy hai tiến trình đồng thời.
- File cache hỏng thì ném lỗi, không tự ghi lại.
- Không có path traversal: tên file là sha256, dữ liệu là safetensors, không dùng pickle.

**6. Thấp: `--device` bị bỏ qua im lặng khi WORLD_SIZE>1.**
- `--dit_quant int8` với FSDP hoặc USP chưa được kiểm.
- Sửa: từ chối tổ hợp đó trong `_validate_args`.

**7. Thấp: `DEFAULT_MAX_CHUNK_BYTES`** đọc `int(os.environ[...])` lúc import. Giá trị sai làm import `wan` hỏng.

## Chưa kiểm, chỉ là nghi ngờ (không tính là lỗi)
- **T5 và CLIP `torch.load(mmap=True, weights_only=True)`** (`t5.py:498`, `clip.py:520`): chưa có file `.pth` thật. Nếu file là định dạng legacy không phải zip thì mmap sẽ lỗi. Nếu chứa đối tượng ngoài tensor thì `weights_only` sẽ lỗi. Cần chạy ngay khi tải xong.
- **ONNX pose so với mmpose:**
  - Port dùng argmax đơn nhãn, mmdet dùng multi-label.
  - Port bỏ bước `nms(…, 0.7)` thứ hai của upstream.
  - Kênh `visible` được giả định bằng `scores`.
  - `CoreMLExecutionProvider` có thể cho số khác CPU.
  - Test hiện chỉ dùng hộp giả và ảnh tham chiếu. Chưa có so keypoint với mmpose trên một ảnh thật.
- **`--fast`:** LoRA là bản 480p của Wan2.1-I2V. Chưa kiểm nó hợp với SteadyDancer 720p và nhánh điều kiện pose. Repo và tên file thì đã xác nhận có thật trên Hugging Face (rank64).
- **Int8Linear** giải lượng tử từng lớp ở mỗi lần forward (tạm 283 MB fp32 cho lớp ffn). Đây là chi phí tốc độ, không phải lỗi.
- **SDPA chunk 2 GB:** nó chỉ giới hạn ma trận score. Bộ nhớ tạm của softmax trên MPS có thể gấp 2-3 lần. Cần đo `driver_allocated_memory` khi chạy thật.

## Khoảng trống kiểm thử
`WanI2VDancer.generate`, `_encode_text` (nhánh cache trúng hoặc trượt), `_release` và nhánh USP chưa có test nào, trong khi `image2video_dancer.py` đổi hơn 600 dòng.
- Việc đáng làm: viết một smoke test với T5, CLIP, VAE, DiT giả cấu hình nhỏ, chạy 5 bước, so với `combine_guidance` đã tách.
- Bắt buộc trước khi chạy máy thật: chạy một lần `--fast --frame_num 5` với độ phân giải nhỏ.

## Việc nên làm, theo thứ tự
1. Chặn LoRA không khớp (mục 1).
2. Làm chặt `_resolve_lora` (mục 3).
3. Quyết định về noise CUDA (mục 2).
4. Smoke test `generate`.
5. Chạy kiểm T5 và CLIP khi tải xong.

Status: DONE_WITH_CONCERNS
Summary: Không có blocker. Lỗi đáng sửa nhất là LoRA không khớp chạy im lặng (nguy hiểm với `--fast`), kèm sai lệch noise seed trên CUDA và việc `_resolve_lora` kiểm tra quá lỏng. Phần checkpoint thật (T5, CLIP, DiT) và end-to-end vẫn chưa kiểm được.
