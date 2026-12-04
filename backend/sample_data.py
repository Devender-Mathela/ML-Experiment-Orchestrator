"""Makes a messy demo CSV:  python sample_data.py  ->  sample.csv"""
import numpy as np
import pandas as pd


def make_messy(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.normal(40, 10, n).round()
    income = rng.normal(50000, 12000, n).round()
    city = rng.choice(["Delhi", "Mumbai", "Pune"], n, p=[0.5, 0.3, 0.2]).astype(object)
    churn = (rng.random(n) < 1 / (1 + np.exp(-(-3 + (age - 40) / 10 + (income < 40000))))).astype(int)
    df = pd.DataFrame({"age": age, "income": income, "city": city, "churn": churn})
    df.loc[rng.choice(n, 5, replace=False), "income"] = 900000          # outliers
    df.loc[rng.choice(n, 40, replace=False), "age"] = np.nan            # missing numbers
    df.loc[rng.choice(n, 20, replace=False), "city"] = None             # missing text
    typos = {"Delhi": ["delhi ", "DELHI", "Dehli"], "Mumbai": ["mumbai", "Mumbay"], "Pune": ["pune ", "Puné"]}
    for i in rng.choice(n, 60, replace=False):
        if df.at[i, "city"] in typos:
            df.at[i, "city"] = rng.choice(typos[df.at[i, "city"]])
    return pd.concat([df, df.sample(15, random_state=1)], ignore_index=True)  # duplicates


if __name__ == "__main__":
    make_messy().to_csv("sample.csv", index=False)
    print("wrote sample.csv")
