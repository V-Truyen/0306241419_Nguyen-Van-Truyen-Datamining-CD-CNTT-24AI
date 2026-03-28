import msvcrt   # Thư viện bắt phím (Windows)

# ==========================================
# KHAI PHÁ LUẬT KẾT HỢP (DẠNG LIST)
# Nhấn phím bất kỳ để tiếp tục
# Nhấn ESC để thoát
# ==========================================

def contains(transaction, items):
    for item in items:
        if item not in transaction:
            return False
    return True


def calculate_support(transactions, items):
    count = 0
    for transaction in transactions:
        if contains(transaction, items):
            count += 1
    return count / len(transactions)


def association_rule(transactions, left, right):
    union = left + right

    support_union = calculate_support(transactions, union)
    support_left = calculate_support(transactions, left)
    support_right = calculate_support(transactions, right)

    if support_left == 0:
        return None

    confidence = support_union / support_left

    if support_right == 0:
        lift = 0
    else:
        lift = confidence / support_right

    return support_union, confidence, lift


# ==============================
# NHẬP DỮ LIỆU
# ==============================

transactions = []

n = int(input("Nhập số lượng giao dịch: "))

for i in range(n):
    items = input(f"Nhập sản phẩm giao dịch T{i+1} (cách nhau bằng dấu phẩy): ")
    item_list = items.split(",")
    
    clean_items = []
    for item in item_list:
        clean_items.append(item.strip())

    transactions.append(clean_items)

print("\n=== DỮ LIỆU ĐÃ LƯU ===\n")

# ==============================
# VÒNG LẶP TÍNH LUẬT
# ==============================

while True:
    print("Nhập luật cần tính:")

    left_input = input("Vế trái: ")
    right_input = input("Vế phải: ")

    left = [item.strip() for item in left_input.split(",")]
    right = [item.strip() for item in right_input.split(",")]

    result = association_rule(transactions, left, right)

    if result:
        support, confidence, lift = result

        print("\n===== KẾT QUẢ =====")
        print("Support =", round(support, 4))
        print("Confidence =", round(confidence, 4))
        print("Lift =", round(lift, 4))

        if lift > 1:
            print("→ Có liên quan dương")
        elif lift == 1:
            print("→ Độc lập")
        else:
            print("→ Liên quan âm")
    else:
        print("Không thể tính (Support vế trái = 0)")

    print("\nNhấn phím bất kỳ để tiếp tục...")
    print("Nhấn ESC để thoát chương trình.")

    key = msvcrt.getch()

    # ESC có mã b'\x1b'
    if key == b'\x1b':
        print("\nĐã thoát chương trình.")
        break

    print("\n---------------------------------\n")