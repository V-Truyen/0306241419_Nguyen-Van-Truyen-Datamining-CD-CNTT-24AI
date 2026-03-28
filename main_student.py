import pandas as pd
# Tải dữ liệu từ tệp CSV
df = pd.read_csv("student_dataset_100rows.csv")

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
df['SDT'].fillna(df['SDT'].mean(), inplace=True)
df['Tuoi'].fillna(df['Tuoi'].mean(), inplace=True)
df['Tuoi'] = df['Tuoi'].replace(r'^\s*$', None, regex=True)
df['Tuoi'] = df['Tuoi'].fillna("Unknown")
df['SDT'] = df['SDT'].replace(r'^\s*$', None, regex=True)
df['SDT'] = df['SDT'].fillna("Unknown")


#2. Dữ liệu nhiễu
df['Luong'] = df['Luong'].astype(str).str.replace('tr', '', regex=False)
df['Luong'] = pd.to_numeric(df['Luong'], errors='coerce')
df['Tuoi'] = df['Tuoi'].astype(str).str.replace('tr', '', regex=False)
df['Tuoi'] = pd.to_numeric(df['Tuoi'], errors='coerce')

#Thay noisy bằng giá trị thống kê (mean/median)
median = df['Luong'].median()
df.loc[df['Luong'] > 50 , 'Luong'] = median

median = df['Tuoi'].median()
df.loc[df['Tuoi'] > 50 , 'Tuoi'] = median

#3. Phần tử ngoại lai
#Bước 1: Tính IQR
Q1 = df['Luong'].quantile(0.25)
Q3 = df['Luong'].quantile(0.75)
IQR = Q3 - Q1
#Bước 2: Xác định ngưỡng
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
#Bước 3: Phát hiện
outliers = df[(df['Luong'] < lower) | (df['Luong'] > upper)]

# Nếu lương cao hơn trần, gán bằng trần
df.loc[df['Luong'] > upper, 'Luong'] = upper

# Nếu lương thấp hơn sàn, gán bằng sàn
df.loc[df['Luong'] < lower, 'Luong'] = lower



#4. Dữ liệu không nhất quán
mapping = {'nữ': 'Nu',
'female': 'Nu',
'male': 'Nam'
}
df['GioiTinh'] = df['GioiTinh'].str.lower().map(mapping)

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



df.to_csv('student_data_cleaned.csv', index=False)