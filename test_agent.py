import pandas as pd

from agent_engine import DataAnalystAgent


df = pd.read_csv("sample_salse.csv")

agent = DataAnalystAgent(df)

print("\nDATASET SUMMARY")
print(agent.dataset_summary())

print("\nSALES BY PRODUCT")

result = agent.find_top_value(
    "Product",
    "Quantity"
)

print(result)

print("\nTOP PRODUCT")

print(result.index[0])
print("Units:", result.iloc[0])