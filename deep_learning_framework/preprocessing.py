import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import List

class DataPreprocessor:
    def __init__(self, features: List[str], target: str):
        self.features = features
        self.target = target
        self.scaler = StandardScaler()

    def preprocess_data(self, data: pd.DataFrame) -> pd.DataFrame:
        scaled_data = self.scaler.fit_transform(data[self.features])
        scaled_df = pd.DataFrame(scaled_data, columns=self.features)
        scaled_df[self.target] = data[self.target]
        return scaled_df
