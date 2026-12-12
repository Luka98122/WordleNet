"""Public hosted web app: /projects portfolio + WordleNet game with run analytics."""

from wordlenet.web.analytics import AnalyticsStore
from wordlenet.web.app import create_web_app

__all__ = ["AnalyticsStore", "create_web_app"]
