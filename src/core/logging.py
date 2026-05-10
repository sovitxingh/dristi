import sys
import logging
from logging.handlers import RotatingFileHandler

def setup_logging(log_file):
    # Get the ROOT logger (no name) so all modules inherit these settings
    root_logger = logging.getLogger() 
    
    if root_logger.hasHandlers():
        return root_logger
        
    root_logger.setLevel(logging.DEBUG)

    # Console handler
    c_handler = logging.StreamHandler(sys.stdout)
    c_handler.setLevel(logging.INFO)

    # File handler
    f_handler = RotatingFileHandler(log_file, mode='a', maxBytes=5*1024*1024, backupCount=3)
    f_handler.setLevel(logging.DEBUG)

    # Formats
    c_format = logging.Formatter('%(name)s - %(levelname)s - %(message)s')
    f_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    c_handler.setFormatter(c_format)
    f_handler.setFormatter(f_format)

    # Add handlers to the ROOT logger
    root_logger.addHandler(c_handler)
    root_logger.addHandler(f_handler)

    return root_logger