from app import retrieve

CASES = [
    ("How many annual leave days?", "HR-01"),
    ("Where to return laptops?", "IT-02"),
    ("Travel receipts and expense reports", "FIN-03"),
    ("Report a lost device", "SEC-04"),
    ("Remote work schedule", "HR-05"),
    ("Vendor renewal approvals", "OPS-06"),
    ("Quarterly hiring forecast", "OPS-07"),
    ("Cafeteria breakfast menu", None)
]


def evaluate():
    correct = 0
    for question, expected in CASES:
        hits = retrieve(question, "manager")
        actual = hits[0][0].split("#")[0] if hits else None
        correct += actual == expected
    return correct, len(CASES)


if __name__ == "__main__":
    print("Top-1 or abstention: %d/%d" % evaluate())
