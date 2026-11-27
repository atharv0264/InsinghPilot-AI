import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


class DataAnalystAgent:

    def __init__(self, dataframe):
        self.df = dataframe.copy()

    def dataset_summary(self):
        return {
            "rows": len(self.df),
            "columns": list(self.df.columns),
            "numeric_columns": list(
                self.df.select_dtypes(include=np.number).columns
            ),
            "categorical_columns": list(
                self.df.select_dtypes(exclude=np.number).columns
            )
        }

    def find_top_value(self, group_column, value_column):
        result = (
            self.df
            .groupby(group_column)[value_column]
            .sum()
            .sort_values(ascending=False)
        )

        return result

    def find_bottom_value(self, group_column, value_column):
        result = (
        self.df
        .groupby(group_column)[value_column]
        .sum()
        .sort_values(ascending=True)
    )

        return result

    def create_ranking_chart_data(
    self,
    group_column,
    value_column,
    ascending=False
):
        result = (
        self.df
        .groupby(group_column)[value_column]
        .sum()
        .sort_values(
            ascending=ascending
        )
    )

        chart_data = (
        result
        .reset_index()
    )

        return chart_data

    def calculate_statistics(self, column):
        return {
            "sum": float(self.df[column].sum()),
            "mean": float(self.df[column].mean()),
            "minimum": float(self.df[column].min()),
            "maximum": float(self.df[column].max())
        }

    def search_column(self, keyword):
        """
        Find columns whose names contain the keyword.
        """

        keyword = keyword.lower()

        matches = [
            column
            for column in self.df.columns
            if keyword in column.lower()
        ]

        return matches

    def get_column_info(self):
        """
        Return useful information about every column.
        """

        info = {}

        for column in self.df.columns:

            info[column] = {
                "dtype": str(self.df[column].dtype),
                "missing": int(self.df[column].isna().sum()),
                "unique_values": int(
                    self.df[column].nunique()
                )
            }

        return info

    def execute(self, operation, group_column=None, value_column=None):
        """
        Central tool used by the agent.
        """

        if operation == "top":

            if not group_column or not value_column:
                raise ValueError(
                    "group_column and value_column are required."
                )

            return self.find_top_value(
                group_column,
                value_column
            )

        elif operation == "bottom":
            if not group_column or not value_column:
                raise ValueError(
                    "group_column and value_column are required."
        )

            return self.find_bottom_value(
                group_column,
                value_column
    )

        elif operation == "statistics":

            if not value_column:
                raise ValueError(
                    "value_column is required."
                )

            return self.calculate_statistics(
                value_column
            )

        elif operation == "summary":

            return self.dataset_summary()

        else:

            raise ValueError(
                f"Unknown operation: {operation}"
            )