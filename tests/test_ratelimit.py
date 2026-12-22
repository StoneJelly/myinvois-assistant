from app.ratelimit import RateLimiter


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_per_minute_limit_then_recovers():
    clock = Clock()
    rl = RateLimiter(per_minute=2, per_day=100, global_per_day=100, clock=clock)
    assert rl.check("a") is None
    assert rl.check("a") is None
    assert rl.check("a") is not None
    clock.t = 61
    assert rl.check("a") is None


def test_limits_are_per_visitor():
    rl = RateLimiter(per_minute=1, per_day=100, global_per_day=100, clock=Clock())
    assert rl.check("a") is None
    assert rl.check("b") is None


def test_daily_and_global_limits():
    clock = Clock()
    rl = RateLimiter(per_minute=100, per_day=2, global_per_day=3, clock=clock)
    assert rl.check("a") is None
    assert rl.check("a") is None
    assert "today" in rl.check("a")
    assert rl.check("b") is None
    assert "daily limit" in rl.check("c")
    clock.t = 86_401
    assert rl.check("c") is None


def test_refused_requests_do_not_count():
    clock = Clock()
    rl = RateLimiter(per_minute=1, per_day=100, global_per_day=100, clock=clock)
    rl.check("a")
    for _ in range(5):
        rl.check("a")
    clock.t = 61
    assert rl.check("a") is None
