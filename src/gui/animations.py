"""Small animation helpers used across the app."""

from PyQt6.QtCore import QEasingCurve, QPropertyAnimation, QSequentialAnimationGroup
from PyQt6.QtWidgets import QGraphicsOpacityEffect

EASE_OUT = QEasingCurve.Type.OutCubic


def fade_in(widget, duration=260, delay=0):
    """Fade a widget from invisible to visible, optionally after a delay.

    The opacity effect is removed when done, so the widget renders normally
    (and at full speed) afterwards. Calling it again restarts the fade.
    """
    old = getattr(widget, "_fade_group", None)
    if old is not None:
        old.stop()
        old.deleteLater()

    effect = QGraphicsOpacityEffect(widget)
    effect.setOpacity(0.0)
    widget.setGraphicsEffect(effect)

    animation = QPropertyAnimation(effect, b"opacity")
    animation.setDuration(duration)
    animation.setStartValue(0.0)
    animation.setEndValue(1.0)
    animation.setEasingCurve(EASE_OUT)

    group = QSequentialAnimationGroup(widget)
    if delay:
        group.addPause(delay)
    group.addAnimation(animation)

    def finished():
        if widget.graphicsEffect() is effect:
            widget.setGraphicsEffect(None)

    group.finished.connect(finished)
    widget._fade_group = group
    group.start()
