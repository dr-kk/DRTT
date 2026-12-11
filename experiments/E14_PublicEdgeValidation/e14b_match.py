import pandas as pd

p = pd.read_csv(
    "experiments/E14_PublicEdgeValidation/e14a_sampled_event_links.csv"
)

ids = {"316418", "318424", "362801"}

cols = [
    "parent_source",
    "parent_destination",
    "child_source",
    "child_destination"
]

mask = p[cols].astype(str).isin(ids).any(axis=1)

matched = p[mask]

print("Total predicted relationships:", len(p))
print("Report-associated relationships:", len(matched))

if len(matched):
    print(matched.to_string(index=False))

matched.to_csv(
    "experiments/E14_PublicEdgeValidation/e14b_report_matches.csv",
    index=False
)
