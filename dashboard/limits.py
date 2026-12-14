"""Usage limits for the Gemini chat on a public site.

Every "Ask the inventory agent" question is a paid Gemini call (about a cent), so the
dashboard caps them:

  CHAT_ENABLED                 "true" (default) or "false" to turn the chat off entirely
  CHAT_LIMIT_PER_VISITOR_HOUR  questions one visitor (IP address) may ask per hour (default 10)
  CHAT_LIMIT_PER_HOUR          questions all visitors together may ask per hour (default 60)
  CHAT_LIMIT_PER_DAY           questions all visitors together may ask per UTC day (default 150)

Counters live in memory, so each Cloud Run instance keeps its own. With --max-instances=3 the
true ceiling is at most three times these numbers; `make dashboard-deploy` keeps instances low.
The visitor key is the client IP from X-Forwarded-For, which a determined user can vary, so the
hourly and daily totals are the hard safety net.
"""
import os
import threading
import time
from collections import defaultdict, deque


def _env_int(name, default):
    try:
        return max(int(os.environ.get(name, default)), 0)
    except ValueError:
        return default


class ChatLimiter:
    def __init__(self):
        self.enabled = os.environ.get("CHAT_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}
        self.per_visitor_hour = _env_int("CHAT_LIMIT_PER_VISITOR_HOUR", 10)
        self.per_hour = _env_int("CHAT_LIMIT_PER_HOUR", 60)
        self.per_day = _env_int("CHAT_LIMIT_PER_DAY", 150)
        self._lock = threading.Lock()
        self._visitors = defaultdict(deque)
        self._all = deque()
        self._day = None
        self._day_count = 0

    @staticmethod
    def visitor_key(request):
        forwarded = request.headers.get("X-Forwarded-For", "")
        ip = forwarded.split(",")[0].strip() if forwarded else (request.remote_addr or "unknown")
        return ip

    def _prune(self, now):
        cutoff = now - 3600
        while self._all and self._all[0] < cutoff:
            self._all.popleft()
        for key in list(self._visitors):
            q = self._visitors[key]
            while q and q[0] < cutoff:
                q.popleft()
            if not q:
                del self._visitors[key]
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        if day != self._day:
            self._day, self._day_count = day, 0

    def status(self, key):
        with self._lock:
            self._prune(time.time())
            return {"enabled": self.enabled, "per_visitor_hour": self.per_visitor_hour,
                    "remaining": max(self.per_visitor_hour - len(self._visitors.get(key, ())), 0)}

    def check(self, key):
        """Record one question. Returns (allowed, message, remaining_for_visitor)."""
        if not self.enabled:
            return False, "The inventory agent chat is turned off on this site.", 0
        now = time.time()
        with self._lock:
            self._prune(now)
            mine = self._visitors[key]
            if len(mine) >= self.per_visitor_hour:
                wait = int((mine[0] + 3600 - now) // 60) + 1
                return False, (f"You've reached the limit of {self.per_visitor_hour} questions per hour. "
                               f"Please try again in about {wait} minute{'s' if wait != 1 else ''}."), 0
            if len(self._all) >= self.per_hour:
                return False, "The chat is busy right now (hourly limit reached). Please try again later.", 0
            if self._day_count >= self.per_day:
                return False, "The chat has reached today's limit. It resets at midnight UTC.", 0
            mine.append(now)
            self._all.append(now)
            self._day_count += 1
            return True, "", self.per_visitor_hour - len(mine)
