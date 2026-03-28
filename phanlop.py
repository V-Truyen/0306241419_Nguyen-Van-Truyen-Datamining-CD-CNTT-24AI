import numpy as np 
from collections import Counter

class KNN:
    def __init__(self,k=3):
        self.k = k

    #==== Chuẩn hóa min-max
    def _normalize(self,X):
        self.X_min = X.min(axis=0)
        self.X_max = X.max(axis=0)
        return (X-self.X_min) / (self.X_max - self.X_min +1e-9)

    def fit(self,X,y):
        self.X_train = self._normalize(X)
        self.y_train = y
    #Hàm tính khoản cách Euclidean
    def _distance(x1,x2):
        return np.sqrt(np.sum((x1-x2)** 2))
    
    def _predict(self,x):
        x = (x-self.X_min) / (self.X_max -self.X_min +1e-9)

        distances = [self._distance(x,x_train) for x_train in self.X_train]

        k_indices = np.argsort(distances)[:self.k]
        k_labels = [self.y_train[i] for i in k_indices]

        return Counter (k_labels).most_common(1)[0][0]
    
    def predict(self,X):
        return [self._predict(x) for x in X]
        
    

if __name__=="__main__":
    #Nhập liệu
    X=np.array([
        [170,5],
        [180,6],
        [160,50]
    ])

    y = np.array(["Thấp","Thấp","Cao"])

    #tạo model
    model = KNN(k=1)
    model.fit(X,y)
    #Nhập điểm cần dự đoán
    X_test = np.array([
        [175,7],
        [160,10]
    ])

    #dự đoán 
    predictions = model.predict(X_test)

    #In kết quả 
    for i in range(len(X_test)):
        print(f"Điểm{X_test[i]} => {predictions[i]}")