"""Look inside a dataset before training:  python -m app.ai.inspect_csv data\\datasets\\file.csv
Prints the columns, a sample row and the values of short label-like columns."""
import argparse
import sys

from app.ai.train_priority import read_csv


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--sep", default=",")
    a = p.parse_args(argv)
    try:
        df = read_csv(a.csv, sep=a.sep)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    print(f"\nFile   : {a.csv}")
    print(f"Rows   : {len(df)}")
    print(f"Columns: {len(df.columns)}\n")
    for col in df.columns:
        print(f"- {col!r}  type={df[col].dtype}  filled={int(df[col].notna().sum())}  unique={df[col].nunique()}")

    print("\nFirst row (long text is cut to 120 characters):")
    if len(df):
        for col, val in df.iloc[0].items():
            text = str(val).replace("\n", " ")
            print(f"  {col}: {text[:120]}")

    print("\nColumns with 12 or fewer different values (possible label columns):")
    for col in df.columns:
        if df[col].nunique() <= 12:
            print(f"\n  {col!r}")
            for value, count in df[col].value_counts(dropna=False).items():
                print(f"    {value!r}: {count}")
    print()


if __name__ == "__main__":
    main()
