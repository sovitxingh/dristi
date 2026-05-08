import sys
import logging
from logging.handlers import RotatingFileHandler

def setup_logging(log_file):
    logger = logging.getLogger(__name__)
    if logger.hasHandlers():
        return logger
    logger.setLevel(logging.DEBUG)

    # Console handler
    c_handler = logging.StreamHandler(sys.stdout)
    c_handler.setLevel(logging.INFO)

    # File handler
    f_handler = RotatingFileHandler(log_file, mode='w', maxBytes=5*1024*1024, backupCount=3)
    f_handler.setLevel(logging.DEBUG)

    c_format = logging.Formatter('%(name)s - %(levelname)s - %(message)s')
    f_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    c_handler.setFormatter(c_format)
    f_handler.setFormatter(f_format)

    logger.addHandler(c_handler)
    logger.addHandler(f_handler)

    return logger