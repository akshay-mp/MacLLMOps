"""Keep one local model family resident while allowing same-model worker sessions."""
from collections import deque
from contextlib import contextmanager
from threading import Condition


class ModelPool:
    def __init__(self, factory):
        self.factory = factory
        self.condition = Condition()
        self.waiting = deque()
        self.name = None
        self.manager = None
        self.service = None
        self.users = 0

    def _release_model(self):
        if self.manager:
            self.manager.__exit__(None, None, None)
        self.name = self.manager = self.service = None

    @contextmanager
    def use(self, name):
        ticket = object()
        with self.condition:
            self.waiting.append(ticket)
            try:
                self.condition.wait_for(lambda: self.waiting[0] is ticket and
                                        (self.users == 0 or self.name == name))
                if name != self.name:
                    self._release_model()
                    candidate = self.factory(name)
                    try:
                        service = candidate.__enter__()
                    except BaseException:
                        self.name = self.manager = self.service = None
                        raise
                    self.service = service
                    self.manager = candidate
                    self.name = name
                self.users += 1
            finally:
                self.waiting.remove(ticket)
                self.condition.notify_all()
        try:
            yield self.service
        finally:
            with self.condition:
                self.users -= 1
                self.condition.notify_all()

    def close(self):
        with self.condition:
            self.condition.wait_for(lambda: not self.users)
            self._release_model()
