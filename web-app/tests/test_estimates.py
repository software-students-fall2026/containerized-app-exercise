"""Tests for the wait-time and busyness estimates."""

import pytest

from app.estimates import busyness_level, estimate_wait_minutes


@pytest.mark.parametrize(
    "people, minutes, expected",
    [
        (6, 2, 12.0),
        (3, 1.5, 4.5),
        (0, 2, 0.0),
        (5, 0, 0.0),
    ],
)
def test_wait_is_people_times_service_time(people, minutes, expected):
    """The wait is everyone ahead in line times the time per person."""
    assert estimate_wait_minutes(people, minutes) == expected


def test_wait_is_a_float():
    """Whole-number inputs still give a float back."""
    assert isinstance(estimate_wait_minutes(2, 3), float)


@pytest.mark.parametrize("people", [-1, 1.5, "3", True, None])
def test_wait_rejects_bad_people_count(people):
    """The number of people must be a whole number of 0 or more."""
    with pytest.raises(ValueError, match="people_in_line"):
        estimate_wait_minutes(people, 2)


@pytest.mark.parametrize("minutes", [-0.5, "2", True, None])
def test_wait_rejects_bad_service_time(minutes):
    """The service time must be a number of 0 or more."""
    with pytest.raises(ValueError, match="avg_service_minutes"):
        estimate_wait_minutes(3, minutes)


@pytest.mark.parametrize(
    "people, capacity, expected",
    [
        (0, 40, "Quiet"),
        (9, 40, "Quiet"),  # 22.5% full
        (10, 40, "Moderate"),  # exactly 25%
        (19, 40, "Moderate"),  # 47.5%
        (20, 40, "Busy"),  # exactly 50%
        (31, 40, "Busy"),  # 77.5%
        (32, 40, "Packed"),  # exactly 80%
        (50, 40, "Packed"),  # over capacity
    ],
)
def test_busyness_with_capacity(people, capacity, expected):
    """With a capacity, the level depends on how full the room is."""
    assert busyness_level(people, capacity) == expected


@pytest.mark.parametrize(
    "people, expected",
    [
        (0, "Quiet"),
        (4, "Quiet"),
        (5, "Moderate"),
        (14, "Moderate"),
        (15, "Busy"),
        (29, "Busy"),
        (30, "Packed"),
        (100, "Packed"),
    ],
)
def test_busyness_without_capacity(people, expected):
    """Without a capacity, the level depends on the number of people."""
    assert busyness_level(people) == expected


@pytest.mark.parametrize("people", [-1, 2.5, "3", True])
def test_busyness_rejects_bad_people_count(people):
    """The number of people must be a whole number of 0 or more."""
    with pytest.raises(ValueError, match="people_count"):
        busyness_level(people, 40)


@pytest.mark.parametrize("capacity", [0, -5, 2.5, "40", True])
def test_busyness_rejects_bad_capacity(capacity):
    """A capacity, if given, must be a whole number of 1 or more."""
    with pytest.raises(ValueError, match="capacity"):
        busyness_level(10, capacity)
