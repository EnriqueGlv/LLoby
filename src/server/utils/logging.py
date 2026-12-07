import logging


class RoutePrefixFilter(logging.Filter):

    def __init__(self, prefixes=[], name=''):
        self.prefixes = prefixes
        super().__init__(name)

    def filter(self, record: logging.LogRecord) -> bool:
        # uvicorn access logs store request info in record.args:
        # (client_addr, method, full_path, http_version, status_code)

        if "client disconnected" in record.getMessage().lower():
            return False

        try:
            path = record.args[2]
        except Exception:
            return True

        for prefix in self.prefixes:
            if str(path).startswith(prefix):
                return False

        return True


def init_filtered_logger(prefixes_to_filter = []):
    """ Loads uvicorn logger with a filter on path prefixes. """

    prefixFilter = RoutePrefixFilter(prefixes=prefixes_to_filter)
    logging.getLogger("uvicorn.access").addFilter(prefixFilter)
    logger = logging.getLogger("uvicorn.error")
    return logger

