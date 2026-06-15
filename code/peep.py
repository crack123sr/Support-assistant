import pandas as pd

df = pd.read_csv("support_tickets/output.csv")

for i, row in df.iterrows():

    print("=" * 100)

    print(f"Ticket #{i+1}")

    print("\nIssue:")
    print(row["issue"])

    print("\nSubject:")
    print(row["subject"])

    print("\nCompany:")
    print(row["company"])

    print("\nStatus:")
    print(row["status"])

    print("\nProduct Area:")
    print(row["product_area"])

    print("\nRequest Type:")
    print(row["request_type"])

    print("\nResponse:")
    print(row["response"])

    print("\nJustification:")
    print(row["justification"])

    input("\nPress Enter for next ticket...")
    