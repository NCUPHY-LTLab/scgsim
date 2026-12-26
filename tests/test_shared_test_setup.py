"""What ``conftest.py`` sets for every test."""

from __future__ import annotations

import pytest


@pytest.mark.parametrize("tolerance", [{}, {"rel": 1e-9}])
def test_two_capacitances_in_farads_are_compared(tolerance):
    """100 fF is not 101 fF; the ``pytest.approx`` of a session without the setting calls them equal."""
    assert 100e-15 != pytest.approx(101e-15, **tolerance)
    assert [100e-15] != pytest.approx([101e-15], **tolerance)
    assert 101e-15 * (1 + 1e-12) == pytest.approx(101e-15, **tolerance)
