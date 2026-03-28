import pandas as pd
# Tải dữ liệu từ tệp CSV
df = pd.read_csv("Housing.csv")

#1. Xử lý dữ liệu thiếu
# Thay thế các giá trị thiếu bằng giá trị trung bình (mean) của cột đó
df['price'].fillna(df['price'].mean(), inplace=True)
df['area'].fillna(df['area'].mean(), inplace=True)
df['bedrooms'].fillna(df['bedrooms'].mean(), inplace=True)
df['bathrooms'].fillna(df['bathrooms'].mean(), inplace=True)
df['stories'].fillna(df['stories'].mean(), inplace=True)
df['parking'].fillna(df['parking'].mean(), inplace=True)
df['price'] = df['price'].replace(r'^\s*$', None, regex=True)
df['price'] = df['price'].fillna("Unknown")
df['area'] = df['area'].replace(r'^\s*$', None, regex=True)
df['area'] = df['area'].fillna("Unknown")


#2. Dữ liệu nhiễu
df['price'] = df['price'].astype(str).str.replace('tr', '', regex=False)
df['price'] = pd.to_numeric(df['price'], errors='coerce')
df['area'] = df['area'].astype(str).str.replace('tr', '', regex=False)
df['area'] = pd.to_numeric(df['area'], errors='coerce')

#Thay noisy bằng giá trị thống kê (mean/median)
median = df['price'].median()
df.loc[df['price'] > 50000000 , 'price'] = median

median = df['area'].median()
df.loc[df['area'] > 50000 , 'area'] = median

#3. Phần tử ngoại lai
#Bước 1: Tính IQR
Q1 = df['price'].quantile(0.25)
Q3 = df['price'].quantile(0.75)
IQR = Q3 - Q1
#Bước 2: Xác định ngưỡng
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
#Bước 3: Phát hiện
outliers = df[(df['price'] < lower) | (df['price'] > upper)]

# Nếu lương cao hơn trần, gán bằng trần
df.loc[df['price'] > upper, 'price'] = upper

# Nếu lương thấp hơn sàn, gán bằng sàn
df.loc[df['price'] < lower, 'price'] = lower



#4. Dữ liệu không nhất quán
"""mapping = {'nữ': 'Nu',
'female': 'Nu',
'male': 'Nam'
}
df['GioiTinh'] = df['GioiTinh'].str.lower().map(mapping)"""

#5. Dữ liệu trùng lặp
# --- BƯỚC CHUẨN BỊ ---
# Tạo danh sách tất cả các cột TRỪ cột 'ID' ra
# (Đây là bước quan trọng nhất để máy tính biết cần so sánh cái gì)
cols_check = [col for col in df.columns if col != 'price']


# --- BƯỚC 1: KIỂM TRA (CHỈ XEM, CHƯA XÓA) ---

# Kiểm tra dòng nào bị trùng nội dung (bỏ qua ID)
# Kết quả trả về True/False cho từng dòng
df.duplicated(subset=cols_check)

# Đếm tổng số lượng dòng bị trùng nội dung
num_dups = df.duplicated(subset=cols_check).sum()



# --- BƯỚC 2: XÓA TRÙNG LẶP (THAY ĐỔI DỮ LIỆU) ---

# Xóa các dòng trùng nội dung.
# keep='first': Giữ lại dòng xuất hiện đầu tiên (thường là dòng có ID nhỏ hơn/cũ hơn).
# keep='last': Giữ lại dòng xuất hiện cuối cùng (thường là dòng có ID lớn hơn/mới hơn).
df.drop_duplicates(subset=cols_check, keep='first', inplace=True)



df.to_csv('Housing_data_cleaned.csv', index=False)