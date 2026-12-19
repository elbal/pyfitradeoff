from PySide6.QtCore import QEasingCurve, QEvent, QObject, QPoint, QPropertyAnimation, Qt
from PySide6.QtGui import QMouseEvent, QResizeEvent
from PySide6.QtWidgets import QApplication, QPushButton, QWidget


class ImprovementOrder(QWidget):
    """Order concrete improvements with movable cards and displaced-row animation.

    Notes
    -----
    Criterion indices remain attached to cards as their order changes. All
    animation runs on the GUI thread and does not access the numerical engine.
    The containing setup scroll area handles lists taller than the window.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._items: list[tuple[int, QPushButton, QPropertyAnimation]] = []
        self._selected: QPushButton | None = None
        self._pressed: QPushButton | None = None
        self._dragging = False
        self._press_position = QPoint()
        self._offset = 0
        self._row_height = 72

    @property
    def order(self) -> list[int]:
        """Return original criterion indices in current preference order."""
        return [criterion_idx for criterion_idx, _, _ in self._items]

    def set_improvements(self, descriptions: list[str], order: list[int]) -> None:
        """Replace cards while retaining the supplied preference order.

        Parameters
        ----------
        descriptions : list[str]
            Two-line labels indexed by original criterion position.
        order : list[int]
            Permutation of those positions, most preferred first.
        """
        for _, button, animation in self._items:
            animation.stop()
            button.hide()
            button.deleteLater()
        self._items.clear()
        self._pressed = None
        self._dragging = False
        self._row_height = max(72, 2 * self.fontMetrics().lineSpacing() + 30)
        for row_idx, criterion_idx in enumerate(order):
            button = QPushButton(descriptions[criterion_idx], self)
            button.setObjectName("improvement")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.OpenHandCursor)
            button.setStyleSheet("""
                QPushButton#improvement { text-align: left; padding: 10px 16px;
                    color: #25252a; background: #ffffff; border: 1px solid #dddde2; border-radius: 4px; }
                QPushButton#improvement:checked { color: #25252a; background: #eef0f3;
                    border: 1px solid #747982; }
                QPushButton#improvement:hover { border-color: #93021f; }
                QPushButton#improvement:focus { outline: none; }
            """)
            button.setGeometry(
                0, row_idx * self._row_height, self.width(), self._row_height - 8
            )
            button.installEventFilter(self)
            animation = QPropertyAnimation(button, b"pos", button)
            animation.setDuration(140)
            animation.setEasingCurve(QEasingCurve.Type.OutCubic)
            self._items.append((criterion_idx, button, animation))
            button.show()
        self._selected = self._items[0][1] if self._items else None
        if self._selected is not None:
            self._selected.setChecked(True)
        self.setFixedHeight(len(order) * self._row_height)

    def move_selected(self, offset: int) -> None:
        """Move the selected card by one position when that position exists."""
        for row_idx, (_, button, _) in enumerate(self._items):
            if button is self._selected:
                target_idx = row_idx + offset
                if 0 <= target_idx < len(self._items):
                    self._items.insert(target_idx, self._items.pop(row_idx))
                    self._animate_positions()
                return

    def _animate_positions(self) -> None:
        for row_idx, (_, button, animation) in enumerate(self._items):
            if self._dragging and button is self._pressed:
                continue
            animation.stop()
            animation.setStartValue(button.pos())
            animation.setEndValue(QPoint(0, row_idx * self._row_height))
            animation.start()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        for row_idx, (_, button, animation) in enumerate(self._items):
            animation.stop()
            button.setGeometry(
                0, row_idx * self._row_height, self.width(), self._row_height - 8
            )

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if not isinstance(event, QMouseEvent):
            return super().eventFilter(watched, event)

        if (
            event.type() == QEvent.Type.MouseButtonPress
            and event.button() == Qt.MouseButton.LeftButton
        ):
            self._pressed = watched
            self._selected = watched
            self._press_position = event.globalPosition().toPoint()
            self._offset = event.position().toPoint().y()
            for _, button, animation in self._items:
                button.setChecked(button is watched)
                if button is watched:
                    animation.stop()
            return True
        if event.type() == QEvent.Type.MouseMove and self._pressed is watched:
            position = self.mapFromGlobal(event.globalPosition().toPoint())
            if not self._dragging:
                if (
                    event.globalPosition().toPoint() - self._press_position
                ).manhattanLength() < QApplication.startDragDistance():
                    return True
                self._dragging = True
                watched.setCursor(Qt.CursorShape.ClosedHandCursor)
                watched.raise_()
            top = max(
                0,
                min(
                    position.y() - self._offset,
                    (len(self._items) - 1) * self._row_height,
                ),
            )
            watched.move(0, top)
            current_idx = next(
                idx
                for idx, (_, button, _) in enumerate(self._items)
                if button is watched
            )
            target_idx = min(
                len(self._items) - 1, (top + self._row_height // 2) // self._row_height
            )
            if current_idx != target_idx:
                self._items.insert(target_idx, self._items.pop(current_idx))
                self._animate_positions()
            return True
        if event.type() == QEvent.Type.MouseButtonRelease and self._pressed is watched:
            self._pressed = None
            self._dragging = False
            watched.setCursor(Qt.CursorShape.OpenHandCursor)
            self._animate_positions()
            return True
        return super().eventFilter(watched, event)
