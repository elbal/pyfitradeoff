from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QModelIndex, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QShortcut,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from ..original_fitradeoff import FITradeoff
from ..questions import TradeoffQuestion
from ._views import EngineView, engine_view


@dataclass(slots=True)
class _PlotLine:
    coordinates: np.ndarray[tuple[int, int], np.dtype[np.float64]]
    pen: QPen


def _line_segment(
    slope: float, intercept: float, limit: float
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    """Clip an affine boundary to the displayed nonnegative weight square."""
    lower, upper = 0.0, limit
    if slope > 0:
        lower, upper = (
            max(lower, -intercept / slope),
            min(upper, (limit - intercept) / slope),
        )
    elif slope < 0:
        lower, upper = (
            max(lower, (limit - intercept) / slope),
            min(upper, -intercept / slope),
        )
    elif intercept < 0 or intercept > limit:
        return np.empty((0, 2))
    if lower > upper:
        return np.empty((0, 2))
    horizontal = np.array([lower, upper])
    return np.column_stack(
        (horizontal, np.clip(slope * horizontal + intercept, 0.0, limit))
    )


class _WeightCanvas(QWidget):
    """Paint cached cross-marker paths and boundary segments with native Qt."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(260)
        self.setToolTip("Wheel to zoom; drag to pan; double-click to reset.")
        self.bounds = (0.0, 1.0, 0.0, 1.0)
        self.limit = 1.0
        self._points = (np.empty((0, 2)), np.empty((0, 2)))
        self._lines = []
        self._labels = ("", "")
        self._cache_key = None
        self._paths = []
        self._drag_position = None
        self._point_pens = (
            QPen(QColor(87, 112, 147, 80), 1.0),
            QPen(QColor(147, 2, 31, 150), 1.0),
        )

    def set_data(
        self,
        points: tuple[
            np.ndarray[tuple[int, int], np.dtype[np.float64]],
            np.ndarray[tuple[int, int], np.dtype[np.float64]],
        ],
        lines: list[_PlotLine],
        labels: tuple[str, str],
        limit: float,
    ) -> None:
        """Replace display data and invalidate the cached marker paths.

        Parameters
        ----------
        points : tuple[numpy.ndarray, numpy.ndarray]
            Other-candidate and target-candidate coordinates, each (n, 2).
            Arrays are retained without copying and must not be mutated.
        lines : list[_PlotLine]
            Clipped boundaries and constraint segments with their pens.
        labels : tuple[str, str]
            Horizontal and vertical criterion labels.
        limit : float
            Initial upper bound for both weight axes, between zero and one.
        """
        self._points, self._lines, self._labels, self.limit = (
            points,
            lines,
            labels,
            limit,
        )
        self.bounds = (0.0, limit, 0.0, limit)
        self._cache_key = None
        self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(
            88.0, 15.0, max(1.0, self.width() - 110.0), max(1.0, self.height() - 77.0)
        )

    def paintEvent(self, event: QPaintEvent) -> None:
        """Render cached samples in two native draw calls, clipping to valid axes."""
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("white"))
        rectangle = self._plot_rect()
        left, right, bottom, top = self.bounds
        scale_x, scale_y = (
            rectangle.width() / (right - left),
            rectangle.height() / (top - bottom),
        )
        key = (self.width(), self.height(), self.bounds)
        if key != self._cache_key:
            self._paths = []
            for points in self._points:
                visible = points[
                    (points[:, 0] >= left)
                    & (points[:, 0] <= right)
                    & (points[:, 1] >= bottom)
                    & (points[:, 1] <= top)
                ]
                coordinates = (visible - [left, bottom]) * [scale_x, -scale_y]
                coordinates += [rectangle.left(), rectangle.bottom()]
                path = QPainterPath()
                for horizontal, vertical in coordinates:
                    path.moveTo(horizontal - 2.0, vertical - 2.0)
                    path.lineTo(horizontal + 2.0, vertical + 2.0)
                    path.moveTo(horizontal - 2.0, vertical + 2.0)
                    path.lineTo(horizontal + 2.0, vertical - 2.0)
                self._paths.append(path)
            self._cache_key = key
        for fraction in np.linspace(0.0, 1.0, 6):
            horizontal = rectangle.left() + fraction * rectangle.width()
            vertical = rectangle.bottom() - fraction * rectangle.height()
            painter.setPen(QPen(QColor("#e8ebee"), 1.0))
            painter.drawLine(
                QPointF(horizontal, rectangle.top()),
                QPointF(horizontal, rectangle.bottom()),
            )
            painter.drawLine(
                QPointF(rectangle.left(), vertical),
                QPointF(rectangle.right(), vertical),
            )
            painter.setPen(QColor("#555b64"))
            painter.drawText(
                QRectF(horizontal - 36.0, rectangle.bottom() + 5.0, 72.0, 20.0),
                Qt.AlignmentFlag.AlignHCenter,
                f"{left + fraction * (right - left):.3g}",
            )
            painter.drawText(
                QRectF(12.0, vertical - 9.0, 67.0, 20.0),
                Qt.AlignmentFlag.AlignRight,
                f"{bottom + fraction * (top - bottom):.3g}",
            )
        painter.save()
        painter.setClipRect(rectangle)
        for path, pen in zip(self._paths, self._point_pens):
            painter.setPen(pen)
            painter.drawPath(path)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for line in self._lines:
            if not len(line.coordinates):
                continue
            coordinates = (line.coordinates - [left, bottom]) * [scale_x, -scale_y]
            coordinates += [rectangle.left(), rectangle.bottom()]
            painter.setPen(line.pen)
            painter.drawLine(QPointF(*coordinates[0]), QPointF(*coordinates[1]))
        painter.restore()
        painter.setPen(QColor("#69727b"))
        painter.drawRect(rectangle)
        painter.drawText(
            QRectF(
                rectangle.left(), rectangle.bottom() + 30.0, rectangle.width(), 22.0
            ),
            Qt.AlignmentFlag.AlignHCenter,
            self.fontMetrics().elidedText(
                self._labels[0], Qt.TextElideMode.ElideRight, int(rectangle.width())
            ),
        )
        painter.save()
        painter.translate(15.0, rectangle.center().y())
        painter.rotate(-90.0)
        painter.drawText(
            QRectF(-rectangle.height() / 2.0, 0.0, rectangle.height(), 22.0),
            Qt.AlignmentFlag.AlignHCenter,
            self.fontMetrics().elidedText(
                self._labels[1], Qt.TextElideMode.ElideRight, int(rectangle.height())
            ),
        )
        painter.restore()
        painter.end()

    def wheelEvent(self, event: QWheelEvent) -> None:
        rectangle = self._plot_rect()
        if not rectangle.contains(event.position()):
            return
        factor = 0.8 if event.angleDelta().y() > 0 else 1.25
        left, right, bottom, top = self.bounds
        fractions = (
            (event.position().x() - rectangle.left()) / rectangle.width(),
            (rectangle.bottom() - event.position().y()) / rectangle.height(),
        )
        updated = []
        for lower, upper, fraction in (
            (left, right, fractions[0]),
            (bottom, top, fractions[1]),
        ):
            width = min(1.0, max(1e-9, (upper - lower) * factor))
            lower = max(
                0.0,
                min(1.0 - width, lower + fraction * (upper - lower) - fraction * width),
            )
            updated.extend((lower, lower + width))
        self.bounds = tuple(updated)
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_position = event.position()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_position is None:
            return
        rectangle = self._plot_rect()
        movement = event.position() - self._drag_position
        self._drag_position = event.position()
        left, right, bottom, top = self.bounds
        horizontal = max(
            0.0,
            min(
                1.0 - (right - left),
                left - movement.x() / rectangle.width() * (right - left),
            ),
        )
        vertical = max(
            0.0,
            min(
                1.0 - (top - bottom),
                bottom + movement.y() / rectangle.height() * (top - bottom),
            ),
        )
        self.bounds = (
            horizontal,
            horizontal + right - left,
            vertical,
            vertical + top - bottom,
        )
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_position = None

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.bounds = (0.0, self.limit, 0.0, self.limit)
        self.update()


class _PlotLegend(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.entries: list[tuple[str, QPen, bool] | None] = []
        self.setMinimumWidth(170)
        self.setMaximumWidth(190)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QColor("#343b44"))
        for row_idx, entry in enumerate(self.entries):
            if entry is None:
                continue
            label, pen, marker = entry
            height = 20.0 + row_idx * 32.0
            painter.setPen(pen)
            if marker:
                painter.drawLine(QPointF(12, height - 4), QPointF(20, height + 4))
                painter.drawLine(QPointF(12, height + 4), QPointF(20, height - 4))
            else:
                painter.drawLine(QPointF(0, height), QPointF(32, height))
            painter.setPen(QColor("#343b44"))
            painter.drawText(QPointF(40, height + 5), label)


class _PairDelegate(QStyledItemDelegate):
    """Render model-owned pair colors consistently in the label and popup."""

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        painter.save()
        highlighted = bool(option.state & QStyle.StateFlag.State_Selected)
        painter.fillRect(option.rect, QColor("#e4e7ec" if highlighted else "#ffffff"))
        painter.setPen(index.data(Qt.ItemDataRole.ForegroundRole) or QColor("#25252a"))
        painter.setFont(index.data(Qt.ItemDataRole.FontRole) or option.font)
        rectangle = option.rect.adjusted(8, 0, -8, 0)
        text = painter.fontMetrics().elidedText(
            index.data(), Qt.TextElideMode.ElideRight, rectangle.width()
        )
        painter.drawText(
            rectangle, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text
        )
        painter.restore()


class BoundaryView(QWidget):
    """Browse eligible adjacent weight pairs using numeric engine snapshots."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = None
        self._criteria = ()
        self._pairs = []
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        previous, following = QPushButton("←"), QPushButton("→")
        previous.clicked.connect(self._previous_pair)
        following.clicked.connect(self._next_pair)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self).activated.connect(
            self._previous_pair
        )
        QShortcut(QKeySequence(Qt.Key.Key_Right), self).activated.connect(
            self._next_pair
        )
        self.pair = QComboBox()
        self.pair.setItemDelegate(_PairDelegate(self.pair))
        self.pair.setLabelDrawingMode(QComboBox.LabelDrawingMode.UseDelegate)
        self.pair.currentIndexChanged.connect(self._render)
        controls.addWidget(QLabel("Variable pair"))
        controls.addWidget(previous)
        controls.addWidget(self.pair, 1)
        controls.addWidget(following)
        layout.addLayout(controls)
        plot_row = QHBoxLayout()
        self.plot = _WeightCanvas()
        plot_row.addWidget(self.plot, 1)
        self._legend = _PlotLegend()
        plot_row.addWidget(self._legend)
        layout.addLayout(plot_row, 1)
        self.caption = QLabel("")
        self.caption.setWordWrap(True)
        layout.addWidget(self.caption)

    def set_state(self, state: EngineView, criteria: tuple[str, ...]) -> None:
        """Display a numeric snapshot without accessing the engine.

        Parameters
        ----------
        state : EngineView
            Independent numeric snapshot, retained for pair navigation.
        criteria : tuple[str, ...]
            Criterion labels in engine order. Only adjacent pairs can be asked.
            The current question's pair opens first and is red while pending.
        """
        self._state, self._criteria = state, criteria
        self._pairs = [
            (criterion_idx, criterion_idx + 1)
            for criterion_idx in range(len(criteria) - 1)
        ]
        self.pair.hidePopup()
        self.pair.blockSignals(True)
        self.pair.clear()
        self.pair.addItems(
            [f"{criteria[first]} / {criteria[second]}" for first, second in self._pairs]
        )
        active_idx = self._pairs.index(
            (state.question.criterion_idx, state.question.criterion_idx + 1)
        )
        if state.winner is None:
            self.pair.setItemData(
                active_idx, QColor("#93021f"), Qt.ItemDataRole.ForegroundRole
            )
            font = QFont()
            font.setBold(True)
            self.pair.setItemData(active_idx, font, Qt.ItemDataRole.FontRole)
        self.pair.setCurrentIndex(active_idx)
        self.pair.blockSignals(False)
        self._render()

    def clear_state(self) -> None:
        """Remove the previous session's geometry before a new initial comparison."""
        self._state = None
        self.caption.setVisible(True)
        self.pair.clear()
        self._legend.entries = []
        self._legend.update()
        self.plot.set_data((np.empty((0, 2)), np.empty((0, 2))), [], ("", ""), 1.0)

    def _previous_pair(self) -> None:
        if self.pair.count():
            self.pair.setCurrentIndex(
                (self.pair.currentIndex() - 1) % self.pair.count()
            )

    def _next_pair(self) -> None:
        if self.pair.count():
            self.pair.setCurrentIndex(
                (self.pair.currentIndex() + 1) % self.pair.count()
            )

    def _render(self) -> None:
        if self._state is None or self.pair.currentIndex() < 0:
            return
        state = self._state
        first, second = self._pairs[self.pair.currentIndex()]
        diagnostics = state.diagnostics
        if diagnostics is None or not len(diagnostics.weights):
            weights = state.supporting_weights
            positive = np.zeros(len(weights), dtype=np.bool_)
        else:
            weights, positive = diagnostics.weights, diagnostics.positive
        limit = min(1.0, float(weights[:, [first, second]].max()) * 1.05)
        points = (
            weights[~positive][:, [first, second]],
            weights[positive][:, [first, second]],
        )
        lines = []
        legend: list[tuple[str, QPen, bool] | None] = [None] * 5
        active_pair = (first, second) == (
            state.question.criterion_idx,
            state.question.criterion_idx + 1,
        )
        pending_bound = active_pair and state.winner is None
        for bound_idx, (ratio, label, color, style) in enumerate(
            (
                (
                    state.lower_ratio_bounds[first],
                    "Lower bound",
                    "#087e79",
                    Qt.PenStyle.DashLine,
                ),
                (
                    state.upper_ratio_bounds[first],
                    "Upper bound",
                    "#bd6b12",
                    Qt.PenStyle.DotLine,
                ),
            )
        ):
            pen = QPen(QColor(color), 2.3, style)
            lines.append(_PlotLine(_line_segment(float(ratio), 0.0, limit), pen))
            legend[bound_idx] = (label, pen, False)
        if pending_bound:
            coordinates = _line_segment(state.question.ratio, 0.0, limit)
            pen = QPen(QColor("#93021f"), 3.0)
            lines.append(_PlotLine(coordinates, QPen(QColor("#ffffff"), 5.5)))
            lines.append(_PlotLine(coordinates, pen))
            legend[2] = ("New bound", pen, False)
        legend[3] = (
            "LP vectors" if diagnostics is None else "Other candidates",
            QPen(QColor("#577093"), 1.4),
            True,
        )
        if positive.any():
            legend[4] = ("Target candidate", QPen(QColor("#93021f"), 1.4), True)
        self._legend.entries = legend
        self._legend.update()
        self.plot.set_data(
            points,
            lines,
            (
                f"w{first + 1} · {self._criteria[first]}",
                f"w{second + 1} · {self._criteria[second]}",
            ),
            limit,
        )
        self.caption.clear()
        self.caption.setVisible(False)
        self.plot.setToolTip(
            "Bounds summarize accepted adjacent-weight comparisons. The red proposed bound is applied after you answer."
        )


def show_question(
    engine: FITradeoff, question: TradeoffQuestion, criteria: tuple[str, ...]
) -> None:
    """Open a native Qt diagnostic dialog only for an explicit CLI plot request.

    Parameters
    ----------
    engine : FITradeoff
        Engine with a generated pending question.
    question : TradeoffQuestion
        Question to inspect before answering in the terminal.
    criteria : tuple[str, ...]
        Criterion labels in engine order.
    """
    application = QApplication.instance()
    if application is None:
        application = QApplication([])
        application.setQuitOnLastWindowClosed(False)
    dialog = QDialog()
    dialog.setWindowTitle("FITradeoff · Boundary inspection")
    dialog.resize(1000, 700)
    layout = QVBoxLayout(dialog)
    view = BoundaryView(dialog)
    layout.addWidget(view)
    view.set_state(engine_view(engine, question), criteria)
    dialog.exec()
    application.processEvents()
