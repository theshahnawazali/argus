import pandas as pd


class MissingvalueHandler:
    def __init__(self, threshold_high=90, threshold_low=40):
        self.threshold_high = threshold_high
        self.threshold_low = threshold_low

    def handle_missing_numerical(self, df, columns):
        new_cols  = {}
        
        for col in columns:
            missing_pct = df[col].isna().mean() * 100

            if missing_pct == 0:
                continue
            elif missing_pct > :
                df.drop(columns=[col], inplace=True)
            elif missing_pct < self.threshold_high:
                df[col] = df[col].fillna(df[col].median())
            else:
                if missing_pct >= self.threshold_low:
                    new_cols[f'{col}_was_missing'] = df[col].isna().astype(int)
                    
                df[col] = df[col].fillna(df[col].median())
                
        if new_cols:
            df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
            
        return df

    def handle_missing_categorical(self, df, columns):
        new_cols  = {}
        
        for col in columns:
            missing_pct = df[col].isna().mean() * 100
            
            if missing_pct == 0:
                continue
            elif missing_pct > self.threshold_high:
                df.drop(columns=[col], inplace=True)
            elif missing_pct < self.threshold_low:
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                new_cols[f'{col}_was_missing'] = df[col].isna().astype(int)
                df[col] = df[col].fillna("missing")

        df = pd.concat([df, pd.DataFrame(new_cols)], axis=1)
        
        return df