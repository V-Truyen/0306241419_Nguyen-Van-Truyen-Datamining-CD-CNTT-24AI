import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
# Tải dữ liệu từ tệp CSV
df = pd.read_csv("student_scores_raw.csv")

df['City'] = df['City'].str.strip()
#============================================
#PHẦN 1: LÀM SẠCH DỮ LIỆU
#=============================================
#Câu 1.1: Phát hiện và xử lý Missing Data 
# a)phát hiện dữ liệu thiếu
# Kiểm tra tổng số giá trị thiếu trong mỗi cột
print(df.isnull().sum())

#Tính tỷ lệ % dữ liệu thiếu
missing_percentage = (df.isnull().sum() / len(df)) * 100
# Kết hợp số lượng và tỷ lệ vào một bảng để dễ quan sát
missing_summary = pd.DataFrame({
    'Số lượng thiếu': df.isnull().sum(),
    'Tỷ lệ (%)': missing_percentage
})
print(missing_summary)

#Liệt kê các dòng có dữ liệu thiếu
missing_rows = df[df.isnull().any(axis=1)]
print(f"Các dòng có dữ liệu thiếu:{missing_rows}")


#b) Xử lý dữ liệu thiếu
# Với cột Age: thay bằng median (trung vị)
age_median = df['Age'].median()
df['Age'] = df['Age'].fillna(age_median)
#Với cột Score_Math, Score_English, Score_Physics: thay bằng mean (trung bình)
df['Score_Math'] = df['Score_Math'].fillna(df['Score_Math'].mean())
df['Score_English'] = df['Score_English'].fillna(df['Score_English'].mean())
df['Score_Physics'] = df['Score_Physics'].fillna(df['Score_Physics'].mean())
#Với cột Income: thay bằng mean theo nhóm City
df['Income'] = pd.to_numeric(df['Income'], errors='coerce')
# Điền theo nhóm City, sau đó điền nốt bằng mean tổng
df['Income'] = df['Income'].fillna(df.groupby('City')['Income'].transform('mean'))
df['Income'] = df['Income'].fillna(df['Income'].mean())


#Câu 1.2: Phát hiện và xử lý Noisy Data
#a) Phát hiện dữ liệu nhiễu
# Tìm dữ liệu nhiễu
noise_age = df[(df['Age'] < 17) | (df['Age'] > 25)]
noise_scores = df[(df['Score_Math'] < 0) | (df['Score_Math'] > 10)]
print(f"Các dòng có tuổi bất thường: {noise_age}")
print(f"\nCác dòng có điểm Toán bất thường: {noise_scores}")

#b) Xử lý dữ liệu nhiễu
#Loại bỏ các dòng có Age < 0 hoặc Age > 100
df = df[(df['Age'] >0) & (df['Age'] <= 100)].copy()

#Với điểm số > 10: thay bằng median của cột đó
median = df['Score_Math'].median()
df.loc[df['Score_Math'] > 10 , 'Score_Math'] = median
median = df['Score_English'].median()
df.loc[df['Score_English'] > 10 , 'Score_English'] = median
median = df['Score_Physics'].median()
df.loc[df['Score_Physics'] > 10 , 'Score_Physics'] = median

#Với Attendance không hợp lý: thay bằng mean
df.loc[(df['Attendance'] < 0) | (df['Attendance'] > 100), 'Attendance'] = np.nan
attendance_mean = df['Attendance'].mean()
df['Attendance'] = df['Attendance'].fillna(attendance_mean)

#Câu 1.3: Phát hiện và xử lý Outliers
#a) Phát hiện ngoại lai bằng IQR
# 1. Tính toán các thông số IQR
Q1 = df['Income'].quantile(0.25)
Q3 = df['Income'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# 2. Liệt kê các giá trị ngoại lai
outliers = df[(df['Income'] < lower_bound) | (df['Income'] > upper_bound)]
print(f"Ngưỡng dưới: {lower_bound}, Ngưỡng trên: {upper_bound}")
print("Các dòng chứa giá trị ngoại lai của Income:")
print(outliers[['StudentID', 'Name', 'Income']])

#b) Xử lý ngoại lai 
# 1. Lưu lại phân bố trước khi xử lý để so sánh
income_before = df['Income'].copy()

# 2. Áp dụng giới hạn (Capping)
df['Income'] = df['Income'].clip(lower=lower_bound, upper=upper_bound)

# 3. So sánh kết quả
print("\nThống kê sau khi xử lý ngoại lai:")
print(df['Income'].describe())

#Câu 1.4: Xử lý Inconsistent Data
#a) Phát hiện và xử lý
# 1. Xử lý cột City: Loại bỏ khoảng trắng thừa (Trim)
df['City'] = df['City'].str.strip()

# 2. Xử lý cột Grade: Chuẩn hóa chữ hoa đầu (Capitalize)
df['Grade'] = df['Grade'].str.strip().str.capitalize()

# 3. Xử lý cột Gender: Chuẩn hóa về "Nam" hoặc "Nữ"
# Chuyển về chữ thường để dễ so sánh, sau đó dùng map hoặc replace
df['Grade'] = df['Grade'].str.strip().str.capitalize()
gender_map = {'nam': 'Nam', 'male': 'Nam', 'm': 'Nam', 'M': 'Nam', 'F': 'Nữ', 'nữ': 'Nữ', 'nu': 'Nữ', 'female': 'Nữ', 'f': 'Nữ','Ná»¯':'Nữ'}
df['Gender'] = df['Gender'].str.strip().str.lower().replace(gender_map)

#Câu 1.5: Loại bỏ Duplicate Data 
#a) Phát hiện và xử lý
duplicate_full = df[df.duplicated()]
print(f"Số lượng dòng trùng lặp hoàn toàn: {len(duplicate_full)}")
if len(duplicate_full) > 0:
    print("Các dòng trùng lặp hoàn toàn:")
    print(duplicate_full)

duplicate_id = df[df.duplicated(subset=['StudentID'], keep=False)]
print(f"\nSố lượng dòng trùng StudentID: {len(duplicate_id)}")
if len(duplicate_id) > 0:
    print("Các dòng bị trùng mã sinh viên:")
    print(duplicate_id)

df_cleaned = df.drop_duplicates(subset=['StudentID'], keep='first')

#========================================
#PHẦN 2: BIẾN ĐỔI DỮ LIỆU
#===============================================
#Câu 2.1: Aggregation - Kết hợp dữ liệu
# - Tạo cột Average_Score: trung bình cộng của 3 môn (Math, English, Physics)
# axis=1 nghĩa là tính trung bình theo hàng ngang cho từng sinh viên
df_cleaned['Average_Score'] = df_cleaned[['Score_Math', 'Score_English', 'Score_Physics']].mean(axis=1)

# -Tính tổng số sinh viên theo từng City
# Dùng count() để đếm số lượng StudentID trong mỗi nhóm City
city_student_count = df_cleaned.groupby("City")["StudentID"].count()

# -Tính điểm trung bình (Average_Score) theo từng Grade
# Gom nhóm theo Grade và tính trung bình của cột Average_Score vừa tạo
grade_avg_score = df_cleaned.groupby("Grade")["Average_Score"].mean()

#Câu 2.2: Generalization - Tổng quát hóa
#-Tạo cột Age_Group từ Age
def categorize_age(age):
    if 17 <= age <= 19:
        return "Teen"
    elif 20 <= age <= 22:
        return "Young Adult"
    elif 23 <= age <= 25:
        return "Adult"
    else:
        return "Other" # Dành cho các trường hợp ngoại lệ nếu có

# - Tạo cột Income_Level từ Income:
def categorize_income(income):
    if income < 5000000:
        return "Low"
    elif 5000000 <= income <= 10000000:
        return "Medium"
    else:
        return "High"

# Áp dụng hàm apply để tạo cột mới
df_cleaned['Age_Group'] = df_cleaned['Age'].apply(categorize_age)
df_cleaned['Income_Level'] = df_cleaned['Income'].apply(categorize_income)

#Câu 2.3: Normalization - Chuẩn hóa 
#a) Min-Max Normalization
# . Khởi tạo scaler
min_max_scaler = MinMaxScaler()

# . Danh sách các cột điểm cần chuẩn hóa
score_columns = ['Score_Math', 'Score_English', 'Score_Physics']

# . Thực hiện chuẩn hóa và tạo cột mới (hoặc đè lên cột cũ tùy yêu cầu)
# Ở đây ta tạo cột mới có hậu tố '_MinMax' để dễ so sánh
df_cleaned[[col + '_MinMax' for col in score_columns]] = min_max_scaler.fit_transform(df_cleaned[score_columns])

#b) Standardization (Z-score)
# . Khởi tạo scaler
std_scaler = StandardScaler()

# . Thực hiện chuẩn hóa Z-score cho cột Income
# fit_transform yêu cầu đầu vào là DataFrame (2D), nên ta dùng [[ ]]
df_cleaned['Income_Zscore'] = std_scaler.fit_transform(df_cleaned[['Income']])

print("\nKết quả sau Standardization (Z-score) cho Income:")
print(df_cleaned[['Income', 'Income_Zscore']].head())

#Câu 2.4: Feature Construction - Xây dựng thuộc tính
# 1. Performance_Index: Chỉ số hiệu suất học tập (có trọng số)
# Điểm Toán nhân hệ số 0.4, Anh và Lý nhân 0.3
df_cleaned['Performance_Index'] = (
    0.4 * df_cleaned['Score_Math'] + 
    0.3 * df_cleaned['Score_English'] + 
    0.3 * df_cleaned['Score_Physics']
)

# 2. Is_Excellent: Gắn nhãn sinh viên xuất sắc (Dạng nhị phân 0/1)
# Sử dụng thuộc tính .astype(int) để chuyển giá trị True/False về 1/0
df_cleaned['Is_Excellent'] = (df_cleaned['Average_Score'] >= 8.5).astype(int)

# 3. Attendance_Category: Phân loại mức độ chuyên cần
def classify_attendance(att):
    if att >= 85:
        return "High"
    elif 70 <= att < 85:
        return "Medium"
    else:
        return "Low"

df_cleaned['Attendance_Category'] = df_cleaned['Attendance'].apply(classify_attendance)

#============================
#PHẦN 3: GIẢM DỮ LIỆU
#=============================
#Câu 3.1: Data Selection - Chọn dữ liệu
# Lọc hàng: Chỉ giữ lại sinh viên có Attendance >= 70% và Average_Score >= 5.0
# Sử dụng toán tử & (and) để kết hợp hai điều kiện
df_final = df_cleaned[
    (df_cleaned['Attendance'] >= 70) & 
    (df_cleaned['Average_Score'] >= 5.0)
].copy()

# Lọc cột: Loại bỏ các cột không cần thiết
# Danh sách các cột muốn GIỮ LẠI
cols_to_keep = [
    'StudentID', 'Age', 'Age_Group', 'Gender', 'City', 
    'Income', 'Income_Level', 'Income_Zscore',
    'Attendance', 'Attendance_Category', 
    'Average_Score', 'Performance_Index', 'Is_Excellent', 'Grade'
]

# Hoặc dùng drop để loại bỏ các cột cụ thể
# df_final = df_final.drop(columns=['Name', 'Score_Math', 'Score_English', 'Score_Physics'])

df_final = df_final[cols_to_keep]

#Câu 3.2: Sampling - Lấy mẫu
# 1. Lấy mẫu ngẫu nhiên 70% dữ liệu cho Training set
# frac=0.7: lấy 70%
# random_state=42: đảm bảo mỗi lần chạy lại kết quả lấy mẫu luôn giống nhau
train_set = df_final.sample(frac=0.7, random_state=42)

# 2. Lấy 30% còn lại cho Test set
# Ta loại bỏ những dòng đã có trong train_set để lấy phần còn lại
test_set = df_final.drop(train_set.index)


df.to_csv('student_scores_cleaned.csv', index=False)