import pandas as pd

def load_training_data(
    transaction_path : str,
    identity_path : str
) -> pd.DataFrame:
    transaction_df = pd.read_csv(transaction_path)
    identity_df = pd.read_csv(identity_path)

    merged_df = transaction_df.merge(identity_df, on='TransactionID', how='left')

    return merged_df

def load_inference_data(
    transaction_data: dict,
    identity_data: dict = None
) -> pd.DataFrame:

    transaction_df = pd.DataFrame([transaction_data])
    
    if identity_data:
        identity_df = pd.DataFrame([identity_data])
        merged_df = transaction_df.merge(identity_df, on='TransactionID', how='left')
    else:
        merged_df = transaction_df
    
    return merged_df