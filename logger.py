import logging
import logging.handlers
from pathlib import Path
import datetime

class CustomFormatter(logging.Formatter):
    grey = "\x1b[38;20m"
    yellow = "\x1b[33;20m"
    red = "\x1b[31;20m"
    bold_red = "\x1b[31;1m"
    reset = "\x1b[0m"
    
    base_format = "[%(asctime)s] [%(levelname)s] [PID:%(process)d] [%(module)s:%(lineno)d] - %(message)s"

    FORMATS = {
        logging.DEBUG: grey + base_format + reset,
        logging.INFO: grey + base_format + reset,
        logging.WARNING: yellow + base_format + reset,
        logging.ERROR: red + base_format + reset,
        logging.CRITICAL: bold_red + base_format + reset
    }

    def format(self, record):
        log_fmt = self.FORMATS.get(record.levelno)
        formatter = logging.Formatter(log_fmt, datefmt="%Y-%m-%d %H:%M:%S")
        return formatter.format(record)

def beijing(sec, what):
    beijing_time = datetime.datetime.now() + datetime.timedelta(hours=8)
    return beijing_time.timetuple()

def setup_logging(
    log_dir: str = "logs",
    console_level: str = "INFO",
    file_level: str = "DEBUG",
    max_bytes: int = 10*1024*1024,
    backup_count: int = 200
):
    """
    Configure console and rotating file logging.
    
    :param log_dir: Directory for log files.
    :param console_level: Console logging level.
    :param file_level: File logging level.
    :param max_bytes: Maximum size of each log file.
    :param backup_count: Number of rotated log files to retain.
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    logging.Formatter.converter = beijing

    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    
    if logger.handlers:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
    
    file_formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [PID:%(process)d] [%(module)s:%(lineno)d] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, console_level))
    console_handler.setFormatter(CustomFormatter())
    
    file_handler = logging.handlers.RotatingFileHandler(
        filename=Path(log_dir) / "1.log",
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8"
    )
    file_handler.setLevel(getattr(logging, file_level))
    file_handler.setFormatter(file_formatter)
    
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


class ProjectLogger:
    def __init__(self, name: str = __name__):
        self.logger = logging.getLogger(name)
    
    def get_logger(self) -> logging.Logger:
        return self.logger

default_logger = ProjectLogger(__name__).get_logger()
