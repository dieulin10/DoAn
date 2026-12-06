
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap


# ==========================================
# 1. CẤU HÌNH DASHBOARD
# ==========================================

st.set_page_config(
    page_title="Cảnh báo sớm nguy cơ trượt môn",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 HỆ THỐNG CẢNH BÁO SỚM NGUY CƠ TRƯỢT MÔN")
st.caption("Dữ liệu OULAD | LightGBM | Explainable AI - SHAP")


# ==========================================
# 2. KHAI BÁO ĐƯỜNG DẪN
# ==========================================

duong_dan = (
    Path.home()
    / "Downloads"
    / "TTDN"
    / "DAA"
    / "open+university+learning+analytics+dataset"
)

thu_muc_tuan4 = duong_dan / "KetQua_Tuan4"
thu_muc_tuan5 = duong_dan / "KetQua_Tuan5"
thu_muc_tuan6 = duong_dan / "KetQua_Tuan6"
thu_muc_tuan7 = duong_dan / "KetQua_Tuan7"


# ==========================================
# 3. CÁC ĐẶC TRƯNG CỦA MÔ HÌNH
# ==========================================

cot_so = [
    "TuanDuDoan",
    "num_of_prev_attempts",
    "studied_credits",
    "module_presentation_length",
    "DiemTrungBinh",
    "DiemTichLuy",
    "DoLechDiem",
    "ChiSoTienBo",
    "TyLeDat",
    "SoBaiDaCo",
    "TongLuotClick",
    "SoTuanHoatDong"
]

cot_chu = [
    "code_module",
    "code_presentation",
    "highest_education",
    "age_band"
]

cot_dac_trung = cot_so + cot_chu


# ==========================================
# 4. ĐỌC MÔ HÌNH VÀ NGƯỠNG CẢNH BÁO
# ==========================================

@st.cache_resource
def tai_mo_hinh():

    mo_hinh = joblib.load(
        thu_muc_tuan6 / "LightGBM.pkl"
    )

    nguong = joblib.load(
        thu_muc_tuan6 / "NguongCanhBao.pkl"
    )

    return mo_hinh, float(nguong)


# ==========================================
# 5. ĐỌC DỮ LIỆU VÀ DỰ ĐOÁN
# ==========================================

@st.cache_data(show_spinner="Đang tính xác suất trượt môn...")
def tai_du_lieu():

    data = pd.read_csv(
        thu_muc_tuan4 / "FeatureInputs_Tuan4.csv"
    )

    sv_test = pd.read_csv(
        thu_muc_tuan5 / "SinhVien_Test.csv"
    )

    # Chỉ lấy tập Test giống tuần 06
    data = data[
        data["id_student"].isin(sv_test["id_student"])
    ].copy()

    data = data.reset_index(drop=True)

    mo_hinh, nguong = tai_mo_hinh()

    # Dự đoán xác suất trượt môn
    X = data[cot_dac_trung]

    data["XacSuatTruot"] = (
        mo_hinh.predict_proba(X)[:, 1]
    )

    # Áp dụng ngưỡng cảnh báo đã chọn
    data["TrangThai"] = np.where(
        data["XacSuatTruot"] >= nguong,
        "Cảnh báo",
        "Chưa cảnh báo"
    )

    return data


# ==========================================
# 6. KHỞI TẠO DỮ LIỆU
# ==========================================

try:

    mo_hinh, nguong_canh_bao = tai_mo_hinh()
    data = tai_du_lieu()

except (FileNotFoundError, KeyError, ValueError) as loi:

    st.error("Không thể đọc mô hình hoặc dữ liệu.")
    st.write("Chi tiết lỗi:", str(loi))
    st.stop()


# ==========================================
# 7. BỘ LỌC DASHBOARD
# ==========================================

st.sidebar.header("Bộ lọc dữ liệu")

tuan = st.sidebar.selectbox(
    "Chọn tuần dự đoán",
    [4, 8, 12]
)

# Chỉ lấy dữ liệu của tuần được chọn
data_loc = data[
    data["TuanDuDoan"] == tuan
].copy()

danh_sach_mon = (
    ["Tất cả"]
    + sorted(data_loc["code_module"].dropna().unique().tolist())
)

mon_hoc = st.sidebar.selectbox(
    "Chọn môn học",
    danh_sach_mon
)

if mon_hoc != "Tất cả":

    data_loc = data_loc[
        data_loc["code_module"] == mon_hoc
    ]

danh_sach_ky = (
    ["Tất cả"]
    + sorted(data_loc["code_presentation"].dropna().unique().tolist())
)

hoc_ky = st.sidebar.selectbox(
    "Chọn học kỳ",
    danh_sach_ky
)

if hoc_ky != "Tất cả":

    data_loc = data_loc[
        data_loc["code_presentation"] == hoc_ky
    ]

chi_canh_bao = st.sidebar.checkbox(
    "Chỉ hiển thị sinh viên được cảnh báo"
)

if chi_canh_bao:

    data_loc = data_loc[
        data_loc["TrangThai"] == "Cảnh báo"
    ]

st.sidebar.info(
    f"Ngưỡng cảnh báo từ Validation: {nguong_canh_bao:.2f}"
)


# ==========================================
# 8. THỐNG KÊ TỔNG QUAN
# ==========================================

st.header("1. Tổng quan nguy cơ trượt môn")

tong_luot = len(data_loc)

so_sinh_vien = data_loc["id_student"].nunique()

so_canh_bao = (
    data_loc["TrangThai"] == "Cảnh báo"
).sum()

ty_le_canh_bao = (
    so_canh_bao / tong_luot * 100
    if tong_luot > 0 else 0
)

cot1, cot2, cot3, cot4 = st.columns(4)

cot1.metric(
    "Lượt đăng ký học",
    f"{tong_luot:,}"
)

cot2.metric(
    "Số sinh viên",
    f"{so_sinh_vien:,}"
)

cot3.metric(
    "Số lượt cảnh báo",
    f"{so_canh_bao:,}"
)

cot4.metric(
    "Tỷ lệ cảnh báo",
    f"{ty_le_canh_bao:.1f}%"
)

st.caption(
    "Một sinh viên có thể có nhiều lượt đăng ký môn học. "
    "Các thống kê trên được tính từ tập Test OULAD."
)


# ==========================================
# 9. DANH SÁCH SINH VIÊN
# ==========================================

st.header("2. Danh sách dự đoán nguy cơ")

bang_hien_thi = data_loc.copy()

bang_hien_thi["NguyCo (%)"] = (
    bang_hien_thi["XacSuatTruot"] * 100
).round(1)

bang_hien_thi = bang_hien_thi[
    [
        "id_student",
        "code_module",
        "code_presentation",
        "TuanDuDoan",
        "NguyCo (%)",
        "TrangThai"
    ]
]

bang_hien_thi = bang_hien_thi.sort_values(
    "NguyCo (%)",
    ascending=False
)

st.dataframe(
    bang_hien_thi,
    use_container_width=True,
    hide_index=True
)

st.download_button(
    "Tải bảng dự đoán CSV",
    data=bang_hien_thi.to_csv(
        index=False
    ).encode("utf-8-sig"),
    file_name=f"CanhBao_Tuan{tuan}.csv",
    mime="text/csv"
)


# ==========================================
# 10. BIỂU ĐỒ THỐNG KÊ
# ==========================================

st.header("3. Biểu đồ thống kê")

bieu_do_1, bieu_do_2 = st.columns(2)

with bieu_do_1:

    st.subheader("Số lượt cảnh báo theo môn")

    data_bieu_do = data_loc.copy()

    data_bieu_do["CoCanhBao"] = (
        data_bieu_do["TrangThai"] == "Cảnh báo"
    ).astype(int)

    thong_ke_mon = (
        data_bieu_do.groupby("code_module")["CoCanhBao"]
        .sum()
        .sort_values(ascending=False)
    )

    st.bar_chart(thong_ke_mon)

with bieu_do_2:

    st.subheader("Phân bố xác suất trượt môn")

    if not data_loc.empty:

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.hist(
            data_loc["XacSuatTruot"],
            bins=20
        )

        ax.axvline(
            nguong_canh_bao,
            linestyle="--",
            label="Ngưỡng cảnh báo"
        )

        ax.set_xlabel("Xác suất trượt môn")
        ax.set_ylabel("Số lượt đăng ký")
        ax.legend()

        st.pyplot(fig)

        plt.close(fig)

    else:

        st.info("Không có dữ liệu phù hợp bộ lọc.")


# ==========================================
# 11. TRA CỨU SINH VIÊN
# ==========================================

st.header("4. Tra cứu sinh viên cụ thể")

if data_loc.empty:

    st.warning("Không có sinh viên phù hợp bộ lọc.")
    st.stop()

danh_sach_sv = sorted(
    data_loc["id_student"].unique().tolist()
)

ma_sinh_vien = st.selectbox(
    "Chọn mã sinh viên",
    danh_sach_sv
)

# Một sinh viên có thể học nhiều môn
ho_so_sv = data_loc[
    data_loc["id_student"] == ma_sinh_vien
].reset_index(drop=True)

vi_tri_sv = st.selectbox(
    "Chọn môn học và học kỳ cần giải thích",
    range(len(ho_so_sv)),
    format_func=lambda i: (
        f"{ho_so_sv.loc[i, 'code_module']} - "
        f"{ho_so_sv.loc[i, 'code_presentation']}"
    )
)

sinh_vien = ho_so_sv.iloc[vi_tri_sv]

xac_suat_sv = float(sinh_vien["XacSuatTruot"])

cot_a, cot_b, cot_c = st.columns(3)

cot_a.metric(
    "Mã sinh viên",
    str(int(sinh_vien["id_student"]))
)

cot_b.metric(
    "Nguy cơ trượt môn",
    f"{xac_suat_sv * 100:.1f}%"
)

cot_c.metric(
    "Tuần dự đoán",
    str(int(sinh_vien["TuanDuDoan"]))
)

if xac_suat_sv >= nguong_canh_bao:

    st.error(
        "CẢNH BÁO: Sinh viên được dự đoán có nguy cơ trượt môn."
    )

else:

    st.success(
        "Chưa phát hiện nguy cơ trượt môn tại ngưỡng hiện tại."
    )


# ==========================================
# 12. THÔNG TIN HỌC TẬP
# ==========================================

st.subheader("Thông tin học tập của sinh viên")

cot_thong_tin = [
    "DiemTrungBinh",
    "DiemTichLuy",
    "TongLuotClick",
    "SoBaiDaCo",
    "SoTuanHoatDong",
    "TyLeDat"
]

thong_tin = pd.DataFrame({
    "Đặc trưng": cot_thong_tin,
    "Giá trị": [
        sinh_vien[cot]
        for cot in cot_thong_tin
    ]
})

st.dataframe(
    thong_tin,
    hide_index=True,
    use_container_width=True
)


# ==========================================
# 13. GIẢI THÍCH DỰ ĐOÁN BẰNG SHAP
# ==========================================

st.header("5. Giải thích dự đoán bằng SHAP")

st.write(
    "SHAP cho biết đặc trưng nào đẩy dự đoán "
    "về hướng trượt môn hoặc không trượt môn."
)

if st.button("Phân tích SHAP cho sinh viên này"):

    try:

        bo_xu_ly = mo_hinh.named_steps["xu_ly"]
        lightgbm = mo_hinh.named_steps["model"]

        # Lấy đúng một dòng, giữ nguyên kiểu dữ liệu
        X_sv = ho_so_sv.loc[
            [vi_tri_sv],
            cot_dac_trung
        ].copy()

        # Tiền xử lý bằng Pipeline đã huấn luyện
        X_shap = bo_xu_ly.transform(X_sv)

        if hasattr(X_shap, "toarray"):
            X_shap = X_shap.toarray()

        # Lấy tên đặc trưng sau mã hóa
        ten_dac_trung = (
            bo_xu_ly.get_feature_names_out()
        )

        # Tạo SHAP Explainer
        explainer = shap.TreeExplainer(lightgbm)

        gia_tri = explainer.shap_values(X_shap)

        # Lấy SHAP cho lớp Fail = 1
        if isinstance(gia_tri, list):

            shap_sv = np.asarray(gia_tri[1])[0]

        else:

            gia_tri = np.asarray(gia_tri)

            if gia_tri.ndim == 3:
                shap_sv = gia_tri[0, :, 1]
            else:
                shap_sv = gia_tri[0]

        # Giá trị cơ sở
        gia_tri_goc = explainer.expected_value

        if isinstance(
            gia_tri_goc,
            (list, tuple, np.ndarray)
        ):

            gia_tri_goc = (
                np.asarray(gia_tri_goc)
                .reshape(-1)[-1]
            )

        # Vẽ Waterfall Plot
        giai_thich = shap.Explanation(
            values=shap_sv,
            base_values=float(gia_tri_goc),
            data=X_shap[0],
            feature_names=list(ten_dac_trung)
        )

        shap.plots.waterfall(
            giai_thich,
            max_display=12,
            show=False
        )

        fig = plt.gcf()

        st.pyplot(fig)

        plt.close(fig)

        # Bảng mức độ ảnh hưởng
        bang_shap = pd.DataFrame({
            "Đặc trưng": ten_dac_trung,
            "SHAP": shap_sv
        })

        bang_shap["Mức độ ảnh hưởng"] = (
            bang_shap["SHAP"].abs()
        )

        bang_shap = bang_shap.sort_values(
            "Mức độ ảnh hưởng",
            ascending=False
        ).head(10)

        st.subheader("10 đặc trưng ảnh hưởng mạnh nhất")

        st.dataframe(
            bang_shap,
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "SHAP dương đẩy dự đoán về hướng Fail = 1; "
            "SHAP âm đẩy về hướng Fail = 0. "
            "Các giá trị đầu vào trong biểu đồ đã được "
            "tiền xử lý, không phải điểm số gốc."
        )

    except Exception as loi:

        st.warning(
            "Không thể tạo giải thích SHAP cho sinh viên này."
        )

        st.write("Chi tiết:", str(loi))


# ==========================================
# 14. BIỂU ĐỒ SHAP TOÀN CỤC TUẦN 07
# ==========================================

st.header("6. Đặc trưng quan trọng toàn cục")

anh_shap = (
    thu_muc_tuan7
    / "SHAP_FeatureImportance_Tuan7.png"
)

if anh_shap.exists():

    st.image(
        str(anh_shap),
        caption="Feature Importance từ mẫu SHAP tuần 07",
        use_container_width=True
    )

else:

    st.info(
        "Chưa tìm thấy biểu đồ SHAP toàn cục của tuần 07."
    )


# ==========================================
# 15. THÔNG TIN HỆ THỐNG
# ==========================================

st.divider()

st.caption(
    "Dashboard phục vụ mục đích nghiên cứu và minh họa. "
    "Ngưỡng cảnh báo được chọn bằng Validation. "
    "Dự đoán không phải kết luận chắc chắn về kết quả học tập."
)
