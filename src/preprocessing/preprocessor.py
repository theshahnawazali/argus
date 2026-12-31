from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from src.preprocessing.missing_values import MissingHandler
from src.preprocessing.mapping import ManualMapping
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from config.config import (
    MAPPING_DICT,
    Tf_COLS,
    FOUND_COL,
    OD,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

class PreprocessorBuilder:
    def __init__(
        self,
        numerical_cols,
        categorical_cols,
    ):
        self.numerical_cols = numerical_cols
        self.categorical_cols = categorical_cols

        self.missing_value = MissingHandler()
        self.pipeline = None
        self.preprocessor = None

    def build(self) -> ColumnTransformer:

        numerical_pipeline = Pipeline([
            ("missing", MissingHandler(
                threshold_high=90,
                threshold_low=40,
                strategy="median"
            ))
        ])
        logger.info("Build numerical pipeline")

        ordinal_pipeline = Pipeline([
            ("missing", MissingHandler(
                threshold_high=90,
                threshold_low=40,
                strategy="categorical"
            )),
            ("encoder", OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            ))
        ])
        logger.info("Build ordinal pipeline")

        mapping_pipeline = Pipeline([
            ("missing", MissingHandler(
                threshold_high=90,
                threshold_low=40,
                strategy="categorical"
            )),
            ("mapping", ManualMapping(MAPPING_DICT))
        ])
        logger.info("Build mapping pipeline")

        mapping_cols = Tf_COLS + FOUND_COL

        nominal_cols = [
            col for col in self.categorical_cols
            if col not in OD and col not in mapping_cols
        ]

        nominal_pipeline = Pipeline([
            ("missing", MissingHandler(
                threshold_high=90,
                threshold_low=40,
                strategy="categorical"
            )),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore"
            ))
        ])

        logger.info("Build nominal pipeline")
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, self.numerical_cols),

                ("ordinal", ordinal_pipeline, OD),

                ("mapping", mapping_pipeline, mapping_cols),

                ("nominal", nominal_pipeline, nominal_cols)
            ],
            remainder="drop"
        )

        logger.info("Build column transformer")

        return self.preprocessor

