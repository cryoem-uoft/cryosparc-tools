# THIS FILE IS AUTO-GENERATED, DO NOT EDIT DIRECTLY
# SEE dev/api_generate_models.py
from typing import Literal

LoggingService = Literal[
    "app", "database", "cache", "api", "scheduler", "command_vis", "app_api", "search", "supervisord", "cli"
]
"""
Same as Service, but also includes supervisord and cli.
"""
