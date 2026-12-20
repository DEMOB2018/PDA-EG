import pandas as pd

file = r"D:\Budget MDP\excel\dataset_WEO.xlsx"

df = pd.read_excel(file)

print("Colonnes :")
print(df.columns.tolist())

print("\nAperçu :")
print(df.head(10))

print("\nDimensions :")
print(df.shape)