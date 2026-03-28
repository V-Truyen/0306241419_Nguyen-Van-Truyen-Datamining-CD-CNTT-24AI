from efficient_apriori import apriori

transactions = [
    {"Facebook", "Messenger"},
    {"Facebook", "YouTube"},
    {"Facebook", "Messenger", "YouTube"},
    {"YouTube", "TikTok"},
    {"Facebook", "Messenger"}
]

transactions2 = [
    {"Sữa", "Bánh mì","Bơ","Trứng"},
    {"Sữa", "Bánh mì","Bơ"},
    {"Sữa", "Bánh mì","Trứng"},
    { "Bánh mì","Bơ", "Trứng"},
    {"Sữa","Bánh mì", "Bơ","Trứng"}
]

transactions3 = [
    {"Sữa", "Bánh mì","Bơ"},
    {"Sữa", "Bánh mì","Tã"},
    {"Sữa", "Bánh mì", "Bơ"},
    {"Bánh mì", "Bơ"}  
]

transactions4 = [
    {"Sữa", "Bánh mì"},
    {"Sữa","Tã"},
    {"Sữa", "Bánh mì", "Bơ"},
    {"Bánh mì", "Bơ"}  
]

itemsets, rules = apriori(transactions4, min_support=0.5, min_confidence=0.5)

print(rules)

