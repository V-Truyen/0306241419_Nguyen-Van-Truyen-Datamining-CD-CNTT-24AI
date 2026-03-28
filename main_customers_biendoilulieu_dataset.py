import pandas as pd
import numpy as np

df = pd.read_csv("customers_biendoidulieu_dataset.csv")

# --- 1. Xử lý dữ liệu thiếu (Các cột cơ bản) ---
df['age'] = df['age'].fillna(df['age'].mean())
df['score'] = df['score'].fillna(df['score'].mean())
df['height'] = df['height'].fillna(df['height'].mean())
df['weight'] = df['weight'].fillna(df['weight'].median())

# --- 2. Xử lý cột income (Dữ liệu nhiễu) ---
df['income'] = df['income'].astype(str).str.replace('tr', '', regex=False)
df['income'] = pd.to_numeric(df['income'], errors='coerce')
df['income'] = df['income'].fillna(df['income'].median())

# Xử lý giá trị 0 trong order_value
df['order_value'] = df['order_value'].replace(0, np.nan)
df['order_value'] = df['order_value'].fillna(df['order_value'].median())

# --- 3. Xử lý Phần tử ngoại lai (Outliers) ---
# (Sau khi đã có income sạch để tính toán IQR chính xác)
Q1 = df['income'].quantile(0.25)
Q3 = df['income'].quantile(0.75)# 1. Đảm bảo tuổi đã được điền đầy đủ
df['age'] = df['age'].fillna(df['age'].median())

# 2. Chia nhóm tuổi theo logic 3 nhóm bạn muốn
df["age_group"] = pd.cut(
    df["age"], 
    bins=[0, 25, 50, 100], 
    labels=["Trẻ", "Trung niên", "Già"]
)
IQR = Q3 - Q1
upper = Q3 + 1.5 * IQR
lower = Q1 - 1.5 * IQR
df.loc[df['income'] > upper, 'income'] = upper
df.loc[df['income'] < lower, 'income'] = lower

# --- 4. Xử lý Dữ liệu trùng lặp ---
cols_check = [col for col in df.columns if col != 'customer_id']
df = df.drop_duplicates(subset=cols_check, keep='first')

#BIẾN ĐỖI DỮ LIỆU
#1. Chuẩn hóa cột order_date về dạng YYYY-MM-DD

from sklearn.preprocessing import MinMaxScaler

df['order_date'] = pd.to_datetime(df['order_date'], dayfirst=True)

df['order_date'] = df['order_date'].dt.strftime('%Y/%m/%d')

df['score'] = df['score'].fillna(df['score'].median())

scaler = MinMaxScaler()

df["score_norm"] = scaler.fit_transform(df[["score"]])


#2. Xử lý giá trị thiếu và sai định dạng
df["order_value_smooth"] = df["order_value"].rolling(window=3).mean()
df["order_value_smooth"] = df["order_value_smooth"].fillna(df["order_value"])

#3. Chuẩn hóa score về [0,1]
scaler = MinMaxScaler()
df["score_norm"] = scaler.fit_transform(df[["score"]])

#4. Rời rạc hóa income thành Thấp/Trung bình/Cao
df["income_group"] = pd.cut(
    df["income"], 
    bins=3, 
    labels=["Thấp", "Trung bình", "Cao"]
)

#5. Tạo cột BMI
df["BMI"] = df["weight"] / (df["height"] / 100)**2
df["BMI"] = df["BMI"].round(2)

#6. Tổng quát hóa quận → TP.HCM
df["location_general"] = df["district"] + ", " + df["city"]
df["city_standard"] = "TP. Hồ Chí Minh"

#7. Tính chi tiêu trung bình trượt 3 lần mua gần nhất
df = df.sort_values(by='order_date')
df["order_value_smooth"] = df["order_value"].rolling(window=3, min_periods=1).mean()
df["order_value_smooth"] = df["order_value_smooth"].round(0)

#8. Chuẩn hóa thu nhập bằng Min-Max
scaler_income = MinMaxScaler()
df["income_minmax"] = scaler_income.fit_transform(df[["income"]])

#9. Chia tuổi thành nhóm
df["age_group"] = pd.cut(
    df["age"], 
    bins=[0, 25, 50, 100], 
    labels=["Trẻ", "Trung niên", "Già"]
)

# --- 5. Lưu kết quả ---
df.to_csv('customers_biendoidulieu_dataset_cleaned.csv', index=False,encoding="utf-8-sig")
print("Xử lý hoàn tất!")