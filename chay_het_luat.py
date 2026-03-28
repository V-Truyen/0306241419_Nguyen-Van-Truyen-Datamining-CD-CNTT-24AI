# ==============================
# TỰ ĐỘNG SINH TẤT CẢ LUẬT KẾT HỢP
# ==============================

from itertools import combinations

# Dataset (mỗi phần tử là 1 giao dịch)
transactions = [
    {"Facebook", "Messenger"},
    {"Facebook", "YouTube"},
    {"Facebook", "Messenger", "YouTube"},
    {"YouTube", "TikTok"},
    {"Facebook", "Messenger"}
]

# --------- Hàm tính support ----------
def support(itemset, transactions):
    count = 0
    for t in transactions:
        if itemset.issubset(t):
            count += 1
    return count / len(transactions)


# --------- Lấy tất cả item duy nhất ----------
all_items = set()
for t in transactions:
    all_items.update(t)

print("Các sản phẩm trong dataset:", all_items)
print("\n===== DANH SÁCH TẤT CẢ LUẬT =====\n")

# --------- Sinh tất cả tập mục có thể ----------
for r in range(2, len(all_items) + 1):
    for itemset in combinations(all_items, r):
        itemset = set(itemset)

        # Tạo các luật A -> B
        for i in range(1, len(itemset)):
            for left in combinations(itemset, i):

                A = set(left)
                B = itemset - A

                support_A = support(A, transactions)
                support_B = support(B, transactions)
                support_AB = support(itemset, transactions)

                if support_A > 0:
                    confidence = support_AB / support_A
                else:
                    confidence = 0

                if support_B > 0:
                    lift = confidence / support_B
                else:
                    lift = 0

                # In kết quả
                print(f"{A} → {B}")
                print("Support =", round(support_AB, 3))
                print("Confidence =", round(confidence, 3))
                print("Lift =", round(lift, 3))
                print("-" * 40)