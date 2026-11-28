"""Turn people counts into estimates the user cares about."""

BUSYNESS_LEVELS = ("Quiet", "Moderate", "Busy", "Packed")

# Where "Moderate", "Busy" and "Packed" start. (can be changed, this is just a guess)
CAPACITY_THRESHOLDS = (0.25, 0.5, 0.8)  # share of capacity in use
COUNT_THRESHOLDS = (5, 15, 30)  # number of people, when no capacity is given by user


def check_count(name: str, value: int) -> None:
    """Raise ``ValueError`` unless ``value`` is a whole number of 0 or more."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a whole number")
    if value < 0:
        raise ValueError(f"{name} cannot be negative")


def estimate_wait_minutes(people_in_line: int, avg_service_minutes: float) -> float:
    """Estimated wait for someone joining the back of the line."""
    check_count("people_in_line", people_in_line)
    if isinstance(avg_service_minutes, bool) or not isinstance(
        avg_service_minutes, (int, float)
    ):
        raise ValueError("avg_service_minutes must be a number")
    if avg_service_minutes < 0:
        raise ValueError("avg_service_minutes cannot be negative")
    return float(people_in_line * avg_service_minutes)


def busyness_level(people_count: int, capacity: int | None = None) -> str:
    """Return one of BUSYNESS_LEVELS.

    Uses ``people_count / capacity`` when the user gives a capacity,
    otherwise falls back to fixed count thresholds.
    """
    check_count("people_count", people_count)
    if capacity is None:
        value = people_count
        thresholds = COUNT_THRESHOLDS
    else:
        check_count("capacity", capacity)
        if capacity == 0:
            raise ValueError("capacity must be at least 1")
        value = people_count / capacity
        thresholds = CAPACITY_THRESHOLDS

    level = 0
    for threshold in thresholds:
        if value >= threshold:
            level += 1
    return BUSYNESS_LEVELS[level]
