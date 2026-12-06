
# BÁO CÁO KIỂM THỬ VÀ ĐÁNH GIÁ HỆ THỐNG - TUẦN 09

## 1. Thông tin hệ thống

- Bộ dữ liệu: OULAD
- Mô hình: LightGBM
- Ngưỡng cảnh báo: 0.25
- Số lượt dự đoán Test: 13512
- Số sinh viên Test: 4224
- Các tuần đánh giá: 4, 8, 12

## 2. Kết quả tại ngưỡng mặc định 0.50

- Accuracy: 0.797
- Precision: 0.748
- Recall: 0.531
- F1-score: 0.621

## 3. Kết quả tại ngưỡng cảnh báo 0.25

- Accuracy: 0.712
- Precision: 0.526
- Recall: 0.798
- F1-score: 0.635
- ROC-AUC: 0.829
- Average Precision (PR-AUC): 0.729
- Brier Score: 0.146

## 4. Phân tích Confusion Matrix

- True Positive: 3382
- True Negative: 6234
- False Positive: 3042
- False Negative: 854

## 5. Kết quả đánh giá theo tuần

 Tuan  Nguong  SoMau  SoSinhVien  Accuracy  Precision   Recall       F1  Specificity  ROC_AUC   PR_AUC  TyLeCanhBao   TP   FP  FN   TN  BrierScore
    4    0.25   4504        4224  0.657194   0.472081 0.790368 0.591102     0.596378 0.778806 0.647736     0.524867 1116 1248 296 1844    0.166031
    8    0.25   4504        4224  0.723357   0.539449 0.803824 0.645620     0.686611 0.837155 0.732892     0.467140 1135  969 277 2123    0.143606
   12    0.25   4504        4224  0.754440   0.578221 0.800992 0.671615     0.733182 0.863735 0.788962     0.434281 1131  825 281 2267    0.128282

## 6. Kiểm tra dữ liệu

- Số dòng trùng khóa dự đoán: 0
- Số đặc trưng đầu vào: 16
- Số sinh viên trùng Train/Test: 0

## 7. Kết luận

Hệ thống đã được kiểm thử trên tập Test OULAD
với mô hình LightGBM và ngưỡng cảnh báo đã chọn
từ tập Validation ở tuần 06.

Việc đánh giá bao gồm các chỉ số phân loại,
kết quả theo từng tuần, khả năng phát hiện trường
hợp trượt môn và phân tích cảnh báo nhầm, bỏ sót.

Các kết quả phản ánh hiệu quả trên bộ dữ liệu OULAD
được sử dụng trong nghiên cứu, chưa chứng minh
hiệu quả khi triển khai trên dữ liệu thời gian thực.

Lưu ý: Các dòng dự đoán theo tuần có thể thuộc
cùng một sinh viên. Đồng thời, quy trình lựa chọn
siêu tham số và ngưỡng cảnh báo còn có những
giới hạn phương pháp cần được nêu trong báo cáo.
