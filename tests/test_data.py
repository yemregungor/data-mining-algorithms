import pandas as pd


def test_golf_data_matches_book_table():
    golf = pd.read_csv("data/golf.csv")
    assert golf.shape == (14, 5)
    assert golf["play"].value_counts().to_dict() == {"yes": 9, "no": 5}
    assert golf["outlook"].value_counts().to_dict() == {"sunny": 5, "rainy": 5, "overcast": 4}
