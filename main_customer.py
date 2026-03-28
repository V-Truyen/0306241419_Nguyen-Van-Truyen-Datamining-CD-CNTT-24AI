import pandas as pd
# Tải dữ liệu từ tệp CSV
df = pd.read_csv("customer_data.csv")

# Xem vài dòng đầu
#print(df.head())

# Kiểm tra thông tin chung về dữ liệu
#print(df.tail()) # 5 dòng cuối

#print(df.info()) # Thông tin cột

#print(df.describe()) # Thống kê

#print(df.shape) # (số dòng, số cột)

#print(df.columns) # Tên cột


#1. Xử lý dữ liệu thiếu
# Kiểm tra tổng số giá trị thiếu trong mỗi cột
#print(df.isnull().sum())

# Thay thế các giá trị thiếu bằng giá trị trung bình (mean) của cột đó
df['SĐT'].fillna(df['SĐT'].mean(), inplace=True)
df['Tuổi'].fillna(df['Tuổi'].mean(), inplace=True)
df['Tuổi'] = df['Tuổi'].replace(r'^\s*$', None, regex=True)
df['Tuổi'] = df['Tuổi'].fillna("Unknown")
df['SĐT'] = df['SĐT'].replace(r'^\s*$', None, regex=True)
df['SĐT'] = df['SĐT'].fillna("Unknown")


#2. Dữ liệu nhiễu
# --- Bước 1: Làm sạch dữ liệu (Data Cleaning) ---
# Chuyển về dạng chuỗi để xử lý, sau đó thay thế 'tr' bằng rỗng
df['Lương (triệu)'] = df['Lương (triệu)'].astype(str).str.replace('tr', '', regex=False)

# --- Bước 2: Ép kiểu sang số (Convert to Numeric) ---
# errors='coerce' sẽ biến những giá trị không thể chuyển thành số (nếu còn sót) thành NaN (Not a Number)
# để không bị lỗi crash chương trình.
df['Lương (triệu)'] = pd.to_numeric(df['Lương (triệu)'], errors='coerce')


#Thay noisy bằng giá trị thống kê (mean/median)
median = df['Lương (triệu)'].median()
df.loc[df['Lương (triệu)'] > 50 , 'Lương (triệu)'] = median

#3. Phần tử ngoại lai
#Bước 1: Tính IQR
Q1 = df['Lương (triệu)'].quantile(0.25)
Q3 = df['Lương (triệu)'].quantile(0.75)
IQR = Q3 - Q1
#Bước 2: Xác định ngưỡng
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
#Bước 3: Phát hiện
outliers = df[(df['Lương (triệu)'] < lower) | (df['Lương (triệu)'] > upper)]

# Nếu lương cao hơn trần, gán bằng trần
df.loc[df['Lương (triệu)'] > upper, 'Lương (triệu)'] = upper

# Nếu lương thấp hơn sàn, gán bằng sàn
df.loc[df['Lương (triệu)'] < lower, 'Lương (triệu)'] = lower


#4. Dữ liệu không nhất quán
mapping = {
'nam': 'Nam',
'male': 'Nam',
'm': 'Nam',
'nữ': 'Nu',
'female': 'Nu',
'f': 'Nu'
}
df['Giới tính'] = df['Giới tính'].str.lower().map(mapping)

#5. Dữ liệu trùng lặp
# --- BƯỚC CHUẨN BỊ ---
# Tạo danh sách tất cả các cột TRỪ cột 'ID' ra
# (Đây là bước quan trọng nhất để máy tính biết cần so sánh cái gì)
cols_check = [col for col in df.columns if col != 'ID']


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



df.to_csv('customer_data_cleaned.csv', index=False)