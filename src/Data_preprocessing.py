import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("C:/Users/saleh/Documents/ML_hotel_project/.venv/data/hotel_bookings.csv")
#print(df)
print(df.describe())
print(df.isna().sum())
#df = df.drop(columns=['company'], inplace=True)
print("duplicate")
print(df.duplicated().sum())
df.drop_duplicates(inplace=True)
print("duplicate")
print(df.duplicated().sum())
df['children'] = df['children'].fillna(0)

print(df['children'].value_counts())
df['country'] = df['country'].fillna(df['country'].mode()[0])

df['agent'] = df['agent'].fillna(0)

df = df.drop(columns=['company'])
print(df.isna().sum())

print((df.select_dtypes(include='number') < 0).sum())
df['adr'] = df['adr'].abs()
def identify_outliers_zscore(col):
    mean = col.mean()
    std = col.std()

    if std == 0:
        return

    z_score = (col - mean) / std

    outliers = col[abs(z_score) > 3]

    print("column:", col.name)
    print("Mean:", mean)
    print("Standard Deviation:", std)
    print("outliers:", len(outliers))
    print("percentage of outliers:", len(outliers) / len(col) * 100, "%")


for col in df.select_dtypes(include=np.number).columns:
    identify_outliers_zscore(df[col])

'''
def show_box_plot(col, method):
    if method == 'before':
        plt.figure()
        plt.boxplot(col)
        plt.title(col.name+" Before handel Outlier")
        plt.show()
    elif method == "after":
        plt.figure()
        plt.boxplot(col)
        plt.title(col.name+" After handel Outlier")
        plt.show()
for col in df.select_dtypes(include='number').columns:
    show_box_plot(df[col].dropna(), 'before')
    '''

print("Before cleaning")
print(((df['adults'] + df['children'] + df['babies']) == 0).sum())
# Remove bookings with zero guests
df = df[(df['adults'] + df['children'] + df['babies']) > 0].copy()
# Check after cleaning
print("After cleaning")
print(((df['adults'] + df['children'] + df['babies']) == 0).sum())

print(df.shape)