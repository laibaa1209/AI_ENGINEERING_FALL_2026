"""Project root marker so pytest can import the packages."""

import os

os.environ.setdefault("RUBIK_NO_FILE_LOG", "1")  # tests never write data/requests.log
