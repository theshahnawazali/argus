from src.utils.logger import get_logger, configured_logging

configured_logging()

logger = get_logger(__name__)

logger.info("ML Project Started")
logger.warning("Dataset has missing values")
logger.error("Model training failed")