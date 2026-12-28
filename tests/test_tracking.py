"""Choosing which hand is yours, and the handedness the tracker reports."""

from so101_teleop.tracking import Seen, _hand_for, measure


def hand():
    return [[0.5, 0.5, 0.0]] * 21


def test_hand_mode_uses_the_hand_on_your_side():
    """Both hands in view: --side picks the right one, not just the first the model returned."""
    seen = Seen(None, None, [hand(), hand()], [hand(), hand()], ("left", "right"))
    assert measure(seen, "hand", "right")[1] == 1
    assert measure(seen, "hand", "left")[1] == 0


def test_hand_mode_without_handedness_keeps_the_first_hand():
    """Old recordings and a missing handedness answer behave as before."""
    seen = Seen(None, None, [hand(), hand()], [hand(), hand()])
    assert _hand_for(seen, "right") == 0
    seen = Seen(None, None, [hand()], [hand()], ("left",))
    assert _hand_for(seen, "right") == 0  # the only hand there is, whatever its side
    assert measure(seen, "hand", "right")[1] == 0
