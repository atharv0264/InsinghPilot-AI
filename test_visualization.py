import pandas as pd

from visualization import show_ranking_chart


df = pd.read_csv(
    "sample_salse.csv"
)

print(df.head())

result = (
    df
    .groupby("Product")["Quantity"]
    .sum()
    .sort_values(
        ascending=False
    )
)

print("\nSales by Product:")
print(result)