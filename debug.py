import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
import numpy as np
import os
from pandarallel import pandarallel


data_path = 'data'
traindata_path = os.path.join(data_path, 'train-v2.xlsx')
validdata_path = os.path.join(data_path, 'valid-v2.xlsx')
testdata_path = os.path.join(data_path, 'test-reindex-test-v2.1.xlsx')
os.makedirs(data_path, exist_ok=True)


# find all unique values in column "鄉鎮市區"
def get_unique_values(column_name):
    df_train = pd.read_excel(traindata_path)
    df_valid = pd.read_excel(validdata_path)
    df_test = pd.read_excel(testdata_path)
    unique_values = set(df_train[column_name].dropna().unique())
    unique_values.update(set(df_valid[column_name].dropna().unique()))

    unique_values_test = set(df_test[column_name].dropna().unique())
    return list(unique_values), list(unique_values_test)

def get_data_len():
    df = pd.read_excel(testdata_path)
    # print(df.head())
    # print(df.tail())
    # df[df["編號"] != df.index + 1]
    print(df[df["編號"] != df.index + 1])
    return len(df)

print("Test data length:", get_data_len())
# city, city_test = get_unique_values("鄉鎮市區")

# print("Unique values in '鄉鎮市區':", city)
# print("length:", len(city))

# print("Unique values in '鄉鎮市區' in test:", city_test)
# print("length:", len(city_test))

# diff = set(city) - set(city_test)
# print("Difference between city and city_test:", diff)


