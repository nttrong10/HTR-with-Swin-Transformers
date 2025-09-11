# HTR-SwinV2

Nhận dạng chữ viết tay (HTR) sử dụng backbone Swin Transformer V2 kết hợp đầu CTC. Mã nguồn trong thư mục này đã được tinh gọn cho đồ án hiện tại, hỗ trợ cấu hình bằng YAML, tăng cường dữ liệu với Albumentations và đánh giá bằng CER/WER.

- Kiến trúc: Swin Transformer (phiên bản V2-style: logit scale, continuous relative positional bias) + head CTC (RNN và nhánh CNN song song khi `head_type='both'`).
- Cấu hình tập trung trong `config.yaml` (thay đổi bằng file hoặc override qua CLI).
- Đánh giá: CER, WER (NLTK tokenizer hoặc tách theo khoảng trắng).

## Cấu trúc dự án

- `models.py`: Định nghĩa Swin Transformer, đầu CTC và mô hình `HTRNet`.
- `trainer.py`: Huấn luyện (train), lưu checkpoint, đánh giá nhanh.
- `evaluate.py`: Đánh giá trên tập `val/test` với checkpoint đã huấn luyện.
- `demo.py`: Suy luận 1 ảnh dòng chữ.
- `prepare_iam.py`: Chuẩn bị dữ liệu IAM ở mức dòng từ forms + xml.
- `utils/`: Dataset, tiền xử lý, augment, tính chỉ số.
- `config.yaml`: Toàn bộ siêu tham số và đường dẫn.
- `requirements.txt`: Thư viện cần thiết.
- `saved_models/htrnet_swinv2.pt`: Checkpoint mẫu; có thể dùng để thử nghiệm.

## Cài đặt

Yêu cầu có sẵn PyTorch phù hợp với CUDA máy bạn (ví dụ CUDA 11.7). Môi trường tham chiếu Python 3.9:

```bash
conda create -n htr python=3.9
conda activate htr
pip install -r requirements.txt
```

Lưu ý Windows: đặt thiết bị bằng tham số `device='cuda:0'` (không dùng `CUDA_VISIBLE_DEVICES`). Nếu không có GPU, dùng `device='cpu'`.

## Chuẩn bị dữ liệu (IAM)

IAM là bộ dữ liệu chữ viết tay tiếng Anh. Đăng ký và tải ở: https://fki.tic.heia-fr.ch/databases/iam-handwriting-database

Tối thiểu cần:
- Ảnh forms (3 gói: `formsA-D.tgz`, `formsE-H.tgz`, `formsI-Z.tgz`) giải nén vào cùng thư mục ảnh.
- Ground-truth `xml.tgz` (giải nén thư mục xml).

Sau đó tạo tập dòng (line-level) bằng script:

```bash
python prepare_iam.py <path_to_forms> <path_to_xml> ./data/IAM/splits/ ./data/IAM/processed_lines
```

Trong repo đã có sẵn thư mục `./data/IAM/splits/`. Kết quả sẽ nằm ở `./data/IAM/processed_lines/{train,val,test}` và file `gt.txt` cho từng tập.

Khi huấn luyện lần đầu, danh sách ký tự (`classes.npy`) sẽ được sinh vào `data.path` (mặc định `./data/IAM/processed_lines`). Nếu bạn dùng checkpoint có sẵn để đánh giá/suy luận, cần đảm bảo `classes.npy` tồn tại trong thư mục dữ liệu này (có thể copy từ `saved_models/classes.npy` sang `./data/IAM/processed_lines/`).

## Cấu hình (`config.yaml`)

Các khóa quan trọng:
- `data.path`: đường dẫn thư mục dữ liệu đã xử lý (mặc định `./data/IAM/processed_lines`).
- `preproc.image_height`, `preproc.image_width`: kích thước ảnh đầu vào (H×W) sau tiền xử lý.
- `arch.*`: cấu hình kiến trúc SwinV2 + CTC
  - `img_size`, `in_chans`, `embed_dim`, `depths`, `num_heads`, `window_size`, `mlp_ratio`, `drop_path_rate`
  - `flattening`: `'maxpool'` (khuyến nghị)
  - `head_type`: `'both'` để dùng cả nhánh RNN (CTC) và CNN shortcut head
  - `rnn_type`: `'lstm'` hoặc `'gru'`, `rnn_layers`, `rnn_hidden_size`
- `train.*`: `lr`, `num_epochs`, `batch_size`, `scheduler` (`cosine`/`mstep`), lưu mỗi `save_every_k_epochs`, AMP, clip grad…
- `eval.*`: `batch_size`, `wer_mode` (`tokenizer` hoặc `space`).
- `device`: `cuda:0` hoặc `cpu`.

Tất cả tham số có thể override qua CLI, ví dụ:

```bash
python trainer.py config.yaml train.lr=1e-3 arch.head_type='both' train.num_epochs=200 device='cuda:0'
```

## Huấn luyện

```bash
python trainer.py config.yaml
```

- Đặt GPU: `python trainer.py config.yaml device='cuda:0'`
- Ví dụ thay đổi nhanh: `python trainer.py config.yaml train.lr=5e-4 train.batch_size=96`
- Mô hình và log: lưu vào `./saved_models/` mỗi `save_every_k_epochs`. Checkpoint cuối được đặt tên theo `save` trong `config.yaml` (mặc định `swinv2.pt`).

Trong quá trình huấn luyện, script sẽ in số tham số, loss, một ví dụ giải mã (decode) mẫu ở `val` và chạy đánh giá định kỳ nếu bật.

## Đánh giá

Sử dụng checkpoint có sẵn (`saved_models/htrnet_swinv2.pt`) hoặc checkpoint bạn huấn luyện:

```bash
python evaluate.py config.yaml resume=./saved_models/htrnet_swinv2.pt device='cuda:0'
```

Script sẽ báo CER/WER cho `val` và `test` (cấu hình batch-size/wer-mode lấy từ `config.yaml`).

## Suy luận 1 ảnh (demo)

```bash
python demo.py config.yaml resume=./saved_models/htrnet_swinv2.pt ./data/IAM/processed_lines/test/c04-165-05.png
```

Ảnh đầu vào là ảnh dòng chữ (grayscale). Pipeline sẽ nạp `classes.npy` từ `data.path` để giải mã chuỗi.

## Ghi chú

- NLTK sẽ tải gói `punkt` khi lần đầu tính WER theo tokenizer. Nếu máy không có mạng, có thể tải trước:

```bash
python -c "import nltk; nltk.download('punkt')"
```

- Trên Windows, nên truyền `device='cuda:0'`/`'cpu'` qua CLI thay vì `CUDA_VISIBLE_DEVICES`.

## Tham khảo / Trích dẫn

Mã nguồn được phát triển dựa trên thực hành tốt cho HTR. Nếu bạn sử dụng trong nghiên cứu, vui lòng trích dẫn:

```bibtex
@inproceedings{retsinas2022best,
  title={Best practices for a handwritten text recognition system},
  author={Retsinas, George and Sfikas, Giorgos and Gatos, Basilis and Nikou, Christophoros},
  booktitle={International Workshop on Document Analysis Systems},
  pages={247--259},
  year={2022},
  organization={Springer}
}
```

