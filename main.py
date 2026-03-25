import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


df = pd.read_csv("data/placement.csv")
df = df.iloc[:, 1:]

# step 1
x = df.iloc[:, 0:2]
y = df.iloc[:, -1]

# print(y.shape)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.1)

# print(x_test, y_test)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
# print(x_test)

# model training
clf = LogisticRegression()
clf.fit(x_train, y_train)

# evaluate  OR testing
y_pred = clf.predict(x_test)
# print(y_pred)
# print(y_test)

# print(accuracy_score(y_test, y_pred))




while(1):
 
    # take input from user
    cgpa = float(input("\nEnter CGPA: "))
    iq = float(input("Enter IQ: "))

    # convert to array
    user_data = pd.DataFrame([[cgpa, iq]], columns=x.columns)

    # scale it (VERY IMPORTANT)
    user_data = scaler.transform(user_data)

    # predict
    result = clf.predict(user_data)
    # print(result)
    # output
    if result[0] == 1:
        print("Placed ✅")
    else:
        print("Not Placed ❌")