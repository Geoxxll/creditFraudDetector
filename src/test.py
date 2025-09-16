from data_loader import load_creditcard_df

def main():
    X, y, feature_names = load_creditcard_df()
    print(f"The type of X is: {type(X)}")
    print(X[:10])

main()