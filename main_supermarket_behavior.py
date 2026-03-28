import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler

# ============================================
# TẢI DỮ LIỆU
# ============================================

df = pd.read_csv("dirty_supermarket_behavior_dataset_1000_rows.csv")

# ============================================
# CHUẨN HÓA DỮ LIỆU BAN ĐẦU 
# ============================================

# loại bỏ khoảng trắng trong các cột text
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# thay các giá trị rỗng phổ biến
df.replace(["", " ", "NA", "N/A", "null", "None", "unknown"], np.nan, inplace=True)

# loại bỏ ký hiệu tiền
df["unit_price"] = df["unit_price"].astype(str).str.replace("$","", regex=False)

# chuyển cột sang numeric
numeric_columns = [
    "quantity",
    "unit_price",
    "item_total",
    "customer_age"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# chuẩn hóa ngày
df["purchase_date"] = pd.to_datetime(df["purchase_date"], errors="coerce")
# ============================================


print("5 dòng đầu của dataset:")
print(df.head())

print("\nDanh sách cột:")
print(df.columns)

# ============================================
# PHẦN 1: LÀM SẠCH DỮ LIỆU
# ============================================

# ============================================
# 1.1 Missing Data
# ============================================

print("\nKiểm tra dữ liệu thiếu:")
print(df.isnull().sum())

missing_percentage = (df.isnull().sum() / len(df)) * 100

missing_summary = pd.DataFrame({
    "Missing_Count": df.isnull().sum(),
    "Missing_%": missing_percentage
})

print(missing_summary)

missing_rows = df[df.isnull().any(axis=1)]
print("\nCác dòng có dữ liệu thiếu:")
print(missing_rows)

# Xử lý Missing

df['quantity'] = df['quantity'].fillna(df['quantity'].median())

df['unit_price'] = df['unit_price'].fillna(df['unit_price'].mean())

df['item_total'] = df['item_total'].fillna(
    df['quantity'] * df['unit_price']
)

df['payment_method'] = df['payment_method'].fillna("Unknown")

# ============================================
# 1.2 Noisy Data
# ============================================

noise_quantity = df[(df['quantity'] <= 0) | (df['quantity'] > 50)]
print("\nQuantity bất thường:")
print(noise_quantity)

noise_price = df[df['unit_price'] <= 0]
print("\nPrice bất thường:")
print(noise_price)

# xử lý

df.loc[df['quantity'] <= 0, 'quantity'] = df['quantity'].median()
df.loc[df['quantity'] > 50, 'quantity'] = df['quantity'].median()

df.loc[df['unit_price'] <= 0, 'unit_price'] = df['unit_price'].median()

# cập nhật lại tổng tiền

df['item_total'] = df['quantity'] * df['unit_price']
df = df.dropna(subset=["quantity","unit_price","item_total"])

# ============================================
# 1.3 Outliers (IQR)
# ============================================

Q1 = df['item_total'].quantile(0.25)
Q3 = df['item_total'].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[(df['item_total'] < lower) | (df['item_total'] > upper)]

print("\nOutliers:")
print(outliers)

df['item_total'] = df['item_total'].clip(lower, upper)

# ============================================
# 1.4 Inconsistent Data
# ============================================

df['product_category'] = df['product_category'].str.strip()

df['payment_method'] = df['payment_method'].str.strip().str.capitalize()

df['customer_gender'] = df['customer_gender'].str.strip().str.capitalize()

df['membership_level'] = df['membership_level'].str.strip().str.capitalize()

# ============================================
# 1.5 Duplicate Data
# ============================================

duplicate_full = df[df.duplicated()]
print("\nDuplicate rows:", len(duplicate_full))

duplicate_invoice = df[df.duplicated(subset=['invoice_id'], keep=False)]

print("\nDuplicate invoice:")
print(duplicate_invoice)

df_cleaned = df.drop_duplicates()

# ============================================
# PHẦN 2: KHÁM PHÁ DỮ LIỆU (EDA)
# ============================================

print("\n===== PHÂN TÍCH DỮ LIỆU =====")

# Doanh thu theo danh mục
revenue_by_category = df_cleaned.groupby("product_category")["item_total"].sum()
print("\nDoanh thu theo danh mục:")
print(revenue_by_category)

plt.figure()

revenue_by_category.plot(kind="bar")

plt.title("Doanh thu theo danh mục sản phẩm")
plt.xlabel("Danh mục sản phẩm")
plt.ylabel("Tổng doanh thu")

plt.tight_layout()

plt.show()

# Số lượng sản phẩm bán theo ngày
sales_by_day = df_cleaned.groupby("day_of_week")["quantity"].sum()
print("\nSố lượng bán theo ngày:")
print(sales_by_day)

plt.figure()

sales_by_day.plot(kind="bar")

plt.title("Tổng số sản phẩm bán theo ngày")
plt.xlabel("Ngày trong tuần")
plt.ylabel("Số lượng bán")

plt.tight_layout()

plt.show()

# Phương thức thanh toán
payment_stats = df_cleaned["payment_method"].value_counts()
print("\nPhương thức thanh toán:")
print(payment_stats)

plt.figure()

payment_stats.plot(kind="pie", autopct="%1.1f%%")

plt.title("Tỷ lệ phương thức thanh toán")

plt.ylabel("")

plt.tight_layout()

plt.show()

# ============================================
# PHẦN 3: BIẾN ĐỔI DỮ LIỆU
# ============================================

# ============================================
# 3.1 Aggregation
# ============================================

# Tổng doanh thu theo category

category_revenue = df_cleaned.groupby("product_category")["item_total"].sum()

print("\nRevenue by category:")
print(category_revenue)

# Tổng số lượng bán theo sản phẩm

product_sales = df_cleaned.groupby("product_name")["quantity"].sum()

print("\nProduct sales:")
print(product_sales)

# ============================================
# 3.2 Generalization
# ============================================

def categorize_price(price):

    if price < 50:
        return "Cheap"
    elif price < 200:
        return "Medium"
    else:
        return "Expensive"

df_cleaned["price_category"] = df_cleaned["unit_price"].apply(categorize_price)

def quantity_group(q):

    if q <= 2:
        return "Low"
    elif q <= 5:
        return "Medium"
    else:
        return "High"

df_cleaned["quantity_level"] = df_cleaned["quantity"].apply(quantity_group)

# ============================================
# 3.3 Normalization
# ============================================

minmax = MinMaxScaler()

df_cleaned[['quantity_MinMax','price_MinMax']] = minmax.fit_transform(
    df_cleaned[['quantity','unit_price']]
)

standard = StandardScaler()

df_cleaned['total_zscore'] = standard.fit_transform(
    df_cleaned[['item_total']]
)

# ============================================
# 3.4 Feature Construction
# ============================================

df_cleaned["revenue_per_item"] = df_cleaned["item_total"] / df_cleaned["quantity"]

df_cleaned["big_shopper"] = (df_cleaned["item_total"] > 300).astype(int)

# ============================================
# PHẦN 4: GIẢM DỮ LIỆU
# ============================================

df_final = df_cleaned[
    (df_cleaned["quantity"] >= 1) &
    (df_cleaned["item_total"] > 10)
]

cols_keep = [

"invoice_id",
"customer_id",
"product_category",
"product_name",
"quantity",
"unit_price",
"item_total",
"price_category",
"quantity_level",
"revenue_per_item",
"big_shopper",
"payment_method",
"customer_age",
"customer_gender",
"membership_level"

]

df_final = df_final[cols_keep]

# ============================================
# 4.2 Sampling
# ============================================

train_set = df_final.sample(frac=0.7, random_state=42)

test_set = df_final.drop(train_set.index)

print("\nTrain size:", len(train_set))
print("Test size:", len(test_set))

# ============================================
# PHẦN 5: CLUSTERING KHÁCH HÀNG
# ============================================

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# chọn biến để clustering
X = df_cleaned[["customer_age","quantity","item_total"]]

# xử lý missing
X = X.fillna(X.median())

# chuẩn hóa dữ liệu
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# chạy KMeans
kmeans = KMeans(n_clusters=3, random_state=42)

df_cleaned["cluster"] = kmeans.fit_predict(X_scaled)

print("\nSố lượng khách hàng mỗi nhóm:")
print(df_cleaned["cluster"].value_counts())


# ============================================
# PHẦN 6: ASSOCIATION RULE (APRIORI)
# ============================================

from mlxtend.frequent_patterns import apriori
from mlxtend.frequent_patterns import association_rules

# tạo bảng giỏ hàng
basket = df_cleaned.groupby(['invoice_id','product_name'])['quantity'] \
.sum().unstack().fillna(0)

# chuyển sang dạng 0/1
basket = (basket > 0).astype(int)

# tìm frequent itemsets
frequent_items = apriori(basket, min_support=0.005, use_colnames=True)

# tạo luật kết hợp
rules = association_rules(frequent_items, metric="lift", min_threshold=1)

print("\nAssociation Rules:")
print(rules.head())


# ============================================
# PHẦN 6B: PHÂN TÍCH SẢN PHẨM MUA CÙNG NHAU
# ============================================

from itertools import combinations

transactions = df_cleaned.groupby("invoice_id")["product_name"].apply(list)

pair_count = {}

for items in transactions:

    items = list(set(items))

    for pair in combinations(items,2):

        pair = tuple(sorted(pair))

        pair_count[pair] = pair_count.get(pair,0) + 1


pair_df = pd.DataFrame(
    pair_count.items(),
    columns=["product_pair","count"]
)

pair_df["support"] = pair_df["count"] / len(transactions)

pair_df = pair_df.sort_values(by="support",ascending=False)

print("\nTop sản phẩm thường mua cùng nhau:\n")
print(pair_df.head(10))

# =====================================
# ĐỀ XUẤT NHÓM SẢN PHẨM BÁN CHUNG
# =====================================

print("\n===== NHÓM SẢN PHẨM ĐỀ XUẤT BÁN CHUNG =====")

for i,row in pair_df.head(5).iterrows():

    print(f"Nhóm {i+1}: {row['product_pair']} (support={row['support']:.2f})")

# ============================================
# PHẦN 7: PREDICTION (LINEAR REGRESSION)
# ============================================

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X = df_cleaned[["quantity","unit_price","customer_age"]]

y = df_cleaned["item_total"]

# xử lý missing
X = X.fillna(X.median())
y = y.fillna(y.median())

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.3,random_state=42
)

model = LinearRegression()

model.fit(X_train,y_train)

predictions = model.predict(X_test)

print("\nDự đoán 10 giá trị đầu:")
print(predictions[:10])

# ============================================
# LƯU FILE
# ============================================

df_final.to_csv("supermarket_cleaned.csv", index=False)

print("\nHoàn thành tiền xử lý dữ liệu.")

