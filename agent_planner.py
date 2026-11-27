import json
import re


class AgentPlanner:

    def __init__(self, client, model="gemini-3.5-flash"):
        self.client = client
        self.model = model

    def create_plan(self, question, dataframe):


        columns = list(dataframe.columns)

        prompt = f"""
You are the planning component of an AI Data Analyst Agent.

Dataset columns:
{columns}

User question:
{question}

Your job is to decide exactly what data operation is required.

IMPORTANT RULES:

- If the user asks for the HIGHEST, MOST, TOP, BEST, MAXIMUM value
  of something grouped by a column, use operation "top".

- If the user asks for the LOWEST, LEAST, BOTTOM, WORST, MINIMUM value
  of something grouped by a column, use operation "bottom".

- "which product sold the most" means operation "top".

- "which product sold the least" means operation "bottom".

- "which region has the highest revenue" means operation "top".

- "which region has the lowest revenue" means operation "bottom".

- "top product" means operation "top".

- "bottom product" means operation "bottom".

- If the user asks for an average, sum, minimum, maximum, count,
  or other numerical statistic WITHOUT asking which group/product/region
  has that value, use operation "statistics".

- If the user asks to describe or understand the dataset, use operation
  "summary".

Allowed operations:

1. top

Use when the user asks for:
- highest
- most
- top
- best
- maximum
- largest
- greatest
- highest selling
- sold the most

Required:
group_column
value_column

2. bottom

Use when the user asks for:
- lowest
- least
- bottom
- worst
- minimum
- smallest
- lowest selling
- sold the least

Required:
group_column
value_column

3. statistics

Use when the user asks for:
- average
- total
- sum
- minimum value
- maximum value
- mean
- median
- count
- statistics

Required:
value_column

4. summary

Use when the user asks for:
- describe dataset
- dataset information
- columns
- overview
- dataset summary

Required:
group_column = null
value_column = null

COLUMN SELECTION RULES:

Choose group_column as the column containing the categories being compared.

For example:
- "which product sold the most" -> group_column = "Product"
- "which region has the highest revenue" -> group_column = "Region"

Choose value_column as the numerical column being measured.

For example:
- "which product sold the most" -> value_column = "Quantity"
- "which region has the highest revenue" -> value_column = "Revenue"

Return ONLY valid JSON.

Return exactly this structure:

{{
    "operation": "top",
    "group_column": null,
    "value_column": null,
    "reason": "short explanation"
}}

The operation MUST be exactly one of:
"top"
"bottom"
"statistics"
"summary"

Do not include markdown.
Do not include ```json.
Do not include any text before or after the JSON.
"""

        response = self.client.models.generate_content(
        model=self.model,
        contents=prompt
    )

        text = response.text.strip()

    # Remove accidental markdown fences
        text = re.sub(r"```json", "", text)
        text = re.sub(r"```", "", text)

        plan = json.loads(text)

        return plan