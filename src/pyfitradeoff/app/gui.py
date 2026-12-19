import argparse
import csv
import importlib.metadata  # noqa: F401 — Load metadata support before Qt installs its import hook.
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import hopsy  # noqa: F401 — Load numerical dependencies before Qt installs its import hook.
import numpy as np
from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtGui import QCloseEvent, QColor, QPalette, QResizeEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import Pattern, TradeoffQuestion
from ..problem import LinearProblem
from ._qt_plots import BoundaryView
from ._ranking import ImprovementOrder
from ._session import ComputeSession
from ._views import EngineView


def _fit_table(table: QTableWidget) -> None:
    """Show up to eight rows without stretching empty table space.

    Parameters
    ----------
    table : QTableWidget
        Table after its row count has changed. Additional rows and columns
        remain accessible through the table's own scroll bars.
    """
    table.ensurePolished()
    height = (
        table.horizontalHeader().sizeHint().height()
        + table.verticalHeader().defaultSectionSize() * min(table.rowCount(), 8)
        + table.horizontalScrollBar().sizeHint().height()
        + 2 * table.frameWidth()
    )
    table.setFixedHeight(height)
    table.horizontalHeader().resizeSections(QHeaderView.ResizeMode.Stretch)
    table.viewport().update()


class DecisionWindow(QMainWindow):
    """Collect raw data and live preferences with weight-space views.

    Notes
    -----
    Each session selects one original/LR/FR engine. The user establishes
    linear value functions and the swing ordering before elicitation starts.
    No reference criterion weights are requested. Engine work runs off the
    Qt event thread; plotting consumes the completed numeric diagnostics.
    """

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("FITradeoff · Preference elicitation")
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1040, screen.width()), min(760, screen.height()))
        palette = QPalette()
        for role, color in (
            (QPalette.ColorRole.Window, "#f6f6f7"),
            (QPalette.ColorRole.WindowText, "#25252a"),
            (QPalette.ColorRole.Base, "#ffffff"),
            (QPalette.ColorRole.AlternateBase, "#f5f5f7"),
            (QPalette.ColorRole.Text, "#25252a"),
            (QPalette.ColorRole.Button, "#f0f0f2"),
            (QPalette.ColorRole.ButtonText, "#25252a"),
            (QPalette.ColorRole.Highlight, "#93021f"),
            (QPalette.ColorRole.HighlightedText, "#ffffff"),
            (QPalette.ColorRole.ToolTipBase, "#ffffff"),
            (QPalette.ColorRole.ToolTipText, "#25252a"),
            (QPalette.ColorRole.PlaceholderText, "#67676f"),
            (QPalette.ColorRole.Light, "#ffffff"),
            (QPalette.ColorRole.Midlight, "#ededf0"),
            (QPalette.ColorRole.Dark, "#b5b5bc"),
            (QPalette.ColorRole.Mid, "#cdCDD2"),
            (QPalette.ColorRole.Shadow, "#85858d"),
            (QPalette.ColorRole.Accent, "#93021f"),
        ):
            palette.setColor(role, QColor(color))
        for role in (
            QPalette.ColorRole.WindowText,
            QPalette.ColorRole.Text,
            QPalette.ColorRole.ButtonText,
        ):
            palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#777780"))
        QApplication.instance().setPalette(palette)
        self._state = None
        self._problem = None
        self._order = None
        self._question = None
        self._busy = False
        self._closing = False
        self._stop_requested = False
        self._releasing = False
        self._initial_comparison = False
        self._uninitialized_criteria: set[int] = set()
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="fitradeoff"
        )
        self._session = ComputeSession()
        self._future = None
        self._poller = QTimer(self)
        self._poller.setInterval(20)
        self._poller.timeout.connect(self._poll)
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(18, 14, 18, 14)
        content = QWidget()
        self.content = content
        content.setMaximumSize(1120, 860)
        content.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        outer.addWidget(content, 1, Qt.AlignmentFlag.AlignCenter)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        title = QLabel("FITradeoff")
        title.setObjectName("title")
        layout.addWidget(title)
        self.pages = QStackedWidget()
        self.pages.setObjectName("panel")
        layout.addWidget(self.pages, 1)
        setup = QWidget()
        self.pages.addWidget(setup)
        setup_layout = QVBoxLayout(setup)
        self.setup_heading = QLabel()
        self.setup_heading.setObjectName("section")
        setup_layout.addWidget(self.setup_heading)
        self.setup_pages = QStackedWidget()
        setup_layout.addWidget(self.setup_pages, 1)
        data_page, preferences_page = QWidget(), QWidget()
        for page in (data_page, preferences_page):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QScrollArea.Shape.NoFrame)
            scroll.setWidget(page)
            self.setup_pages.addWidget(scroll)
        data_layout = QVBoxLayout(data_page)
        load = QPushButton("Open CSV…")
        load.setToolTip(
            "CSV: alternative names in the first column, criterion names in the header, numeric performances below."
        )
        load.clicked.connect(self._open_csv)
        data_layout.addWidget(load, 0, Qt.AlignmentFlag.AlignLeft)
        counts = QHBoxLayout()
        self.alternative_count = QSpinBox()
        self.alternative_count.setRange(2, 1000)
        self.alternative_count.setValue(4)
        self.criterion_count = QSpinBox()
        self.criterion_count.setRange(2, 100)
        self.criterion_count.setValue(3)
        for counter in (self.alternative_count, self.criterion_count):
            counter.setFixedWidth(90)
            counter.setMinimumHeight(32)
        counts.addWidget(QLabel("Alternatives"))
        counts.addWidget(self.alternative_count)
        counts.addSpacing(16)
        counts.addWidget(QLabel("Criteria"))
        counts.addWidget(self.criterion_count)
        counts.addStretch()
        description = QLabel(
            "Open a CSV or enter one alternative per row. Double-click cells to edit."
        )
        description.setWordWrap(True)
        data_layout.addWidget(description)
        data_layout.addLayout(counts)
        self.performances = QTableWidget()
        self.performances.horizontalHeader().setMinimumSectionSize(110)
        self.performances.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.performances.horizontalHeader().setStretchLastSection(False)
        data_layout.addWidget(self.performances)
        description = QLabel(
            "Choose higher or lower is better, or Already v(x). Check the Worst and Best levels."
        )
        description.setWordWrap(True)
        data_layout.addWidget(description)
        self.criteria = QTableWidget(0, 4)
        self.criteria.horizontalHeader().setMinimumSectionSize(110)
        self.criteria.setHorizontalHeaderLabels(
            ("Criterion and units", "Values", "Worst", "Best")
        )
        self.criteria.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        data_layout.addWidget(self.criteria)
        observed = QPushButton("Reset to observed ranges")
        observed.clicked.connect(self._observed_ranges)
        data_layout.addWidget(observed, 0, Qt.AlignmentFlag.AlignLeft)
        data_layout.addStretch()
        preferences_layout = QVBoxLayout(preferences_page)
        description = QLabel(
            "Start with everything at its worst. Put the improvement you value most at the top. Drag to reorder."
        )
        description.setWordWrap(True)
        preferences_layout.addWidget(description)
        self.ranking = ImprovementOrder()
        preferences_layout.addWidget(self.ranking)
        rank_controls = QHBoxLayout()
        for label, offset in (("Move up", -1), ("Move down", 1)):
            button = QPushButton(label)
            button.clicked.connect(partial(self._move_improvement, offset))
            rank_controls.addWidget(button)
        rank_controls.addStretch()
        reset = QPushButton("Reset order")
        reset.clicked.connect(partial(self._refresh_ranking, True))
        rank_controls.addWidget(reset)
        preferences_layout.addLayout(rank_controls)
        method_row = QHBoxLayout()
        method_row.addWidget(QLabel("Method"))
        self.method = QComboBox()
        self.method.addItem("Full recall", "FR")
        self.method.addItem("Logistic regression", "LR")
        self.method.addItem("Original FITradeoff", "original")
        method_row.addWidget(self.method)
        method_row.addStretch()
        preferences_layout.addLayout(method_row)
        preferences_layout.addStretch()
        self.setup_feedback = QLabel()
        self.setup_feedback.setObjectName("feedback")
        self.setup_feedback.setWordWrap(True)
        setup_layout.addWidget(self.setup_feedback)
        navigation = QHBoxLayout()
        self.setup_back = QPushButton("Back")
        self.setup_back.clicked.connect(partial(self._change_setup_page, -1))
        navigation.addWidget(self.setup_back)
        navigation.addStretch()
        self.setup_next = QPushButton("Next")
        self.setup_next.setObjectName("primary")
        self.setup_next.clicked.connect(partial(self._change_setup_page, 1))
        navigation.addWidget(self.setup_next)
        self.start = QPushButton("Start questions")
        self.start.setObjectName("primary")
        self.start.clicked.connect(self._start)
        navigation.addWidget(self.start)
        setup_layout.addLayout(navigation)
        self._change_setup_page(0)
        decision = QWidget()
        self.pages.addWidget(decision)
        decision_layout = QVBoxLayout(decision)
        self.status = QLabel("Complete setup to begin.")
        self.status.setObjectName("section")
        self.status.setWordWrap(True)
        decision_layout.addWidget(self.status)
        self.candidates = QLabel("")
        self.candidates.setWordWrap(True)
        self.candidates.setStyleSheet(
            "font-size: 19px; font-weight: 600; color: #26435d; padding: 8px 0;"
        )
        decision_layout.addWidget(self.candidates)
        self.hint = QLabel(
            "Which profile do you prefer? Blue values show the improvements."
        )
        self.hint.setWordWrap(True)
        decision_layout.addWidget(self.hint)
        self.profiles = QTableWidget(0, 3)
        self.profiles.setMinimumHeight(120)
        self.profiles.setStyleSheet(
            "QTableWidget { font-size: 16px; } QHeaderView::section { font-size: 14px; }"
        )
        self.profiles.verticalHeader().setDefaultSectionSize(38)
        self.profiles.verticalHeader().hide()
        self.profiles.setCornerButtonEnabled(False)
        self.profiles.setFrameShape(QTableWidget.Shape.NoFrame)
        self.profiles.setHorizontalHeaderLabels(("Criterion", "Profile A", "Profile B"))
        self.profiles.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.profiles.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.profiles.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.profiles.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        decision_layout.addWidget(self.profiles)
        answers = QHBoxLayout()
        self.first = QPushButton("Choose A")
        self.second = QPushButton("Choose B")
        self.first.setObjectName("primary")
        self.second.setObjectName("primary")
        self.first.setStyleSheet("font-size: 16px;")
        self.second.setStyleSheet("font-size: 16px;")
        self.first.clicked.connect(partial(self._answer, True))
        self.second.clicked.connect(partial(self._answer, False))
        answers.addWidget(self.first, 1)
        answers.addWidget(self.second, 1)
        self.stop = QPushButton("Stop session")
        self.stop.setObjectName("stop")
        self.stop.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.stop.clicked.connect(self._stop_session)
        answers.addWidget(self.stop)
        decision_layout.addLayout(answers)
        self.boundaries = BoundaryView()
        graphs = QScrollArea()
        graphs.setWidgetResizable(True)
        graphs.setFrameShape(QScrollArea.Shape.NoFrame)
        graphs.setWidget(self.boundaries)
        decision_layout.addWidget(graphs, 1)
        self.alternative_count.valueChanged.connect(self._resize_tables)
        self.criterion_count.valueChanged.connect(self._resize_tables)
        self.criteria.cellChanged.connect(self._criterion_edited)
        self.performances.cellChanged.connect(self._update_setup)
        self._resize_tables()
        self.first.setEnabled(False)
        self.second.setEnabled(False)
        self.setStyleSheet("""
            QWidget { font-family: "Segoe UI"; font-size: 14px; }
            QLabel#title { font-size: 24px; font-weight: 600; color: #93021f; }
            QLabel#section { font-size: 18px; font-weight: 600; padding: 8px 0; }
            QStackedWidget#panel { background: #ffffff; border: 1px solid #dddde2; }
            QLabel#feedback { color: #854d0e; background: #fff6df; padding: 7px; border-radius: 4px; }
            QPushButton#stop { color: #93021f; border-color: #bd8c96; }
            QPushButton#stop:hover { background: #f0f1f3; }
            QPushButton { padding: 8px 18px; border: 1px solid #d3d3d8; border-radius: 4px; background: #ffffff; color: #25252a; }
            QPushButton:hover { background: #f0f1f3; border-color: #93021f; }
            QPushButton#primary { background: #93021f; color: #ffffff; border-color: #93021f; }
            QPushButton#primary:hover { background: #740219; }
            QPushButton:disabled, QPushButton#primary:disabled { background: #ededf0; color: #777780; border-color: #dddde2; }
            QTableWidget { background: #ffffff; color: #25252a; border: 1px solid #dddde2; gridline-color: #ededf0; selection-background-color: #e4e7ec; selection-color: #25252a; }
            QHeaderView::section { background: #f0f0f3; color: #45454d; padding: 6px; border: none; border-bottom: 1px solid #dddde2; }
            QComboBox, QLineEdit { padding: 5px; background: #ffffff; color: #25252a; }
            QComboBox QAbstractItemView { background: #ffffff; color: #25252a; selection-background-color: #e4e7ec; selection-color: #25252a; }
        """)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.content.setFixedSize(
            min(1120, self.centralWidget().width() - 36),
            min(860, self.centralWidget().height() - 28),
        )
        for table in (self.performances, self.criteria, self.profiles):
            _fit_table(table)

    @Slot(int)
    def _change_setup_page(self, offset: int) -> None:
        current_idx = self.setup_pages.currentIndex()
        if offset > 0 and self._setup_error(1) is not None:
            self._update_setup()
            return
        page_idx = current_idx + offset
        self.setup_pages.setCurrentIndex(page_idx)
        self.setup_heading.setText(
            ("Data and criteria", "Which improvement comes first?")[page_idx]
        )
        self.setup_next.setText("Compare full improvements →")
        self.setup_back.setVisible(page_idx > 0)
        self.setup_next.setVisible(page_idx == 0)
        self.start.setVisible(page_idx == 1)
        self._update_setup()

    def _setup_error(self, page_idx: int) -> str | None:
        """Return the first actionable input error for the requested setup step.

        Parameters
        ----------
        page_idx : int
            Zero checks alternative names and finite numeric performances.
            Later steps also check criterion names, directions and anchors.

        Returns
        -------
        str or None
            Message for the inline setup prompt, or None when ready to proceed.
        """
        n_criteria = self.criteria.rowCount()
        minima = np.full(n_criteria, np.inf)
        maxima = np.full(n_criteria, -np.inf)
        for alternative_idx in range(self.performances.rowCount()):
            name = self.performances.item(alternative_idx, 0)
            if name is None or not name.text().strip():
                return f"Enter an alternative name in row {alternative_idx + 1}."
            for criterion_idx in range(n_criteria):
                item = self.performances.item(alternative_idx, criterion_idx + 1)
                location = f"row {alternative_idx + 1}, column {criterion_idx + 2}"
                if item is None or not item.text().strip():
                    return f"Enter the missing performance in {location}."
                try:
                    value = float(item.text())
                except ValueError:
                    return f"Enter a number in {location}."
                if not np.isfinite(value):
                    return f"Enter a finite number in {location}."
                minima[criterion_idx] = min(minima[criterion_idx], value)
                maxima[criterion_idx] = max(maxima[criterion_idx], value)
        if page_idx == 0:
            return None
        for criterion_idx in range(n_criteria):
            name = self.criteria.item(criterion_idx, 0).text().strip()
            if not name:
                return f"Name the criterion in row {criterion_idx + 1}."
            try:
                worst = float(self.criteria.item(criterion_idx, 2).text())
                best = float(self.criteria.item(criterion_idx, 3).text())
            except ValueError:
                return f"{name}: enter numeric worst and best reference levels."
            if not np.isfinite(worst) or not np.isfinite(best):
                return f"{name}: enter finite reference levels."
            if worst == best:
                return f"{name}: worst and best must be different."
            minimize = self.criteria.cellWidget(criterion_idx, 1).currentIndex() == 1
            if (best < worst) != minimize:
                return (
                    f"{name}: reference levels must agree with the selected direction."
                )
            if (
                min(worst, best) > minima[criterion_idx]
                or max(worst, best) < maxima[criterion_idx]
            ):
                return (
                    f"{name}: worst and best must cover all performances in the table."
                )
        return None

    @Slot()
    def _update_setup(self) -> None:
        if self._uninitialized_criteria and self._setup_error(0) is None:
            pending = sorted(self._uninitialized_criteria)
            self._uninitialized_criteria.clear()
            for criterion_idx in pending:
                self._set_observed_range(criterion_idx)
        error = self._setup_error(1)
        self.setup_feedback.setText(error or "")
        self.setup_feedback.setVisible(error is not None)
        self.setup_next.setEnabled(error is None)
        self.start.setEnabled(error is None)

    @Slot()
    def _resize_tables(self) -> None:
        self.criteria.blockSignals(True)
        self.performances.blockSignals(True)
        n_criteria = self.criterion_count.value()
        self._uninitialized_criteria.intersection_update(range(n_criteria))
        self.performances.setRowCount(self.alternative_count.value())
        self.performances.setColumnCount(n_criteria + 1)
        self.criteria.setRowCount(n_criteria)
        for criterion_idx in range(n_criteria):
            if self.criteria.item(criterion_idx, 0) is None:
                self._uninitialized_criteria.add(criterion_idx)
                self.criteria.setItem(
                    criterion_idx, 0, QTableWidgetItem(f"Criterion {criterion_idx + 1}")
                )
                self.criteria.setItem(criterion_idx, 2, QTableWidgetItem("0"))
                self.criteria.setItem(criterion_idx, 3, QTableWidgetItem("1"))
                direction = QComboBox()
                direction.addItems(("Maximize", "Minimize", "Already v(x)"))
                direction.setProperty("criterion_idx", criterion_idx)
                direction.currentIndexChanged.connect(self._direction_changed)
                self.criteria.setCellWidget(criterion_idx, 1, direction)
        for alternative_idx in range(self.performances.rowCount()):
            if self.performances.item(alternative_idx, 0) is None:
                self.performances.setItem(
                    alternative_idx,
                    0,
                    QTableWidgetItem(f"Alternative {alternative_idx + 1}"),
                )
        self.criteria.blockSignals(False)
        self.performances.blockSignals(False)
        self._refresh_ranking()
        self._update_setup()
        _fit_table(self.performances)
        _fit_table(self.criteria)

    @Slot(int, int)
    def _criterion_edited(self, row: int, column: int) -> None:
        self._refresh_ranking()
        self._update_setup()

    @Slot()
    def _refresh_ranking(self, reset: bool = False) -> None:
        existing = [] if reset else self.ranking.order
        order = [
            criterion_idx
            for criterion_idx in existing
            if criterion_idx < self.criteria.rowCount()
        ]
        order.extend(
            criterion_idx
            for criterion_idx in range(self.criteria.rowCount())
            if criterion_idx not in order
        )
        names = [
            self.criteria.item(criterion_idx, 0).text()
            for criterion_idx in range(self.criteria.rowCount())
        ]
        self.performances.setHorizontalHeaderLabels(("Alternative", *names))
        descriptions = []
        for criterion_idx, name in enumerate(names):
            worst = self.criteria.item(criterion_idx, 2).text()
            best = self.criteria.item(criterion_idx, 3).text()
            descriptions.append(
                f"{name}\nImprove from {worst} (worst) to {best} (best)."
            )
        self.ranking.set_improvements(descriptions, order)

    @Slot(int)
    def _move_improvement(self, offset: int) -> None:
        self.ranking.move_selected(offset)

    @Slot()
    def _open_csv(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open raw performance table", "", "CSV files (*.csv)"
        )
        if filename:
            try:
                path = Path(filename)
                with path.open(encoding="utf-8-sig", newline="") as source:
                    header = next(csv.reader(source), [])
                if not header:
                    raise ValueError("CSV needs column names.")
                dialog = QDialog(self)
                dialog.setWindowTitle("Choose CSV columns")
                dialog.resize(560, 430)
                layout = QVBoxLayout(dialog)
                layout.addWidget(
                    QLabel("Choose the alternative names and criteria to include.")
                )
                columns = QTableWidget(len(header), 2)
                columns.setHorizontalHeaderLabels(("CSV column", "Use as"))
                columns.horizontalHeader().setSectionResizeMode(
                    QHeaderView.ResizeMode.Stretch
                )
                columns.horizontalHeader().setStretchLastSection(False)
                for column_idx, name in enumerate(header):
                    item = QTableWidgetItem(name)
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    columns.setItem(column_idx, 0, item)
                    role = QComboBox()
                    role.addItems(
                        ("Criterion", "Already v(x)", "Alternative names", "Ignore")
                    )
                    role.setCurrentIndex(2 if column_idx == 0 else 0)
                    columns.setCellWidget(column_idx, 1, role)
                layout.addWidget(columns)
                feedback = QLabel()
                feedback.setWordWrap(True)
                layout.addWidget(feedback)
                buttons = QDialogButtonBox(
                    QDialogButtonBox.StandardButton.Ok
                    | QDialogButtonBox.StandardButton.Cancel
                )
                buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Import")
                buttons.accepted.connect(dialog.accept)
                buttons.rejected.connect(dialog.reject)
                layout.addWidget(buttons)
                while dialog.exec() == QDialog.DialogCode.Accepted:
                    roles = [
                        columns.cellWidget(idx, 1).currentIndex()
                        for idx in range(len(header))
                    ]
                    if roles.count(2) != 1:
                        feedback.setText(
                            "Choose exactly one column for alternative names."
                        )
                        continue
                    if sum(role in (0, 1) for role in roles) < 2:
                        feedback.setText("Include at least two criteria.")
                        continue
                    try:
                        problem = LinearProblem.from_csv(
                            path,
                            alternative_column=header[roles.index(2)],
                            exclude=tuple(
                                name for name, role in zip(header, roles) if role == 3
                            ),
                            value_columns=tuple(
                                name for name, role in zip(header, roles) if role == 1
                            ),
                        )
                    except ValueError as error:
                        feedback.setText(str(error))
                        continue
                    self.load_problem(problem)
                    break
            except (ValueError, OSError) as error:
                QMessageBox.warning(self, "Unable to load data", str(error))

    def load_problem(self, problem: LinearProblem) -> None:
        """Populate selected data and its raw or supplied-value reference levels.

        Parameters
        ----------
        problem : LinearProblem
            Selected raw performances, supplied marginal-value columns and
            their anchors. Loading does not start elicitation.
        """
        self.alternative_count.setValue(len(problem.alternatives))
        self.criterion_count.setValue(len(problem.criteria))
        self.criteria.blockSignals(True)
        self.performances.blockSignals(True)
        for criterion_idx, criterion in enumerate(problem.criteria):
            direction = self.criteria.cellWidget(criterion_idx, 1)
            direction.blockSignals(True)
            direction.setCurrentIndex(
                2
                if criterion in problem.value_columns
                else int(problem.best[criterion_idx] < problem.worst[criterion_idx])
            )
            direction.blockSignals(False)
            self.criteria.item(criterion_idx, 0).setText(criterion)
            self.criteria.item(criterion_idx, 2).setText(
                str(float(problem.worst[criterion_idx]))
            )
            self.criteria.item(criterion_idx, 3).setText(
                str(float(problem.best[criterion_idx]))
            )
            for column_idx in (2, 3):
                item = self.criteria.item(criterion_idx, column_idx)
                item.setFlags(
                    item.flags() & ~Qt.ItemFlag.ItemIsEditable
                    if criterion in problem.value_columns
                    else item.flags() | Qt.ItemFlag.ItemIsEditable
                )
        for alternative_idx, alternative in enumerate(problem.alternatives):
            self.performances.item(alternative_idx, 0).setText(alternative)
            for criterion_idx in range(len(problem.criteria)):
                self.performances.setItem(
                    alternative_idx,
                    criterion_idx + 1,
                    QTableWidgetItem(
                        str(float(problem.performances[alternative_idx, criterion_idx]))
                    ),
                )
        self.criteria.blockSignals(False)
        self.performances.blockSignals(False)
        self._uninitialized_criteria.clear()
        self._refresh_ranking()
        self._update_setup()

    @Slot()
    def _observed_ranges(self) -> None:
        try:
            for criterion_idx in range(self.criteria.rowCount()):
                self._set_observed_range(criterion_idx)
        except (ValueError, AttributeError):
            QMessageBox.warning(
                self,
                "Raw performances required",
                "Enter numeric performances before choosing observed reference ranges.",
            )

    @Slot(int)
    def _direction_changed(self, selected: int) -> None:
        criterion_idx = self.sender().property("criterion_idx")
        try:
            self._set_observed_range(criterion_idx)
        except (ValueError, AttributeError):
            pass

    def _set_observed_range(self, criterion_idx: int) -> None:
        """Set observed anchors for raw criteria, or identity anchors for v(x)."""
        mode = self.criteria.cellWidget(criterion_idx, 1).currentIndex()
        if mode == 2:
            worst, best = 0.0, 1.0
        else:
            values = [
                float(self.performances.item(alternative_idx, criterion_idx + 1).text())
                for alternative_idx in range(self.performances.rowCount())
            ]
            worst, best = min(values), max(values)
            if mode == 1:
                worst, best = best, worst
        for column_idx in (2, 3):
            item = self.criteria.item(criterion_idx, column_idx)
            item.setFlags(
                item.flags() & ~Qt.ItemFlag.ItemIsEditable
                if mode == 2
                else item.flags() | Qt.ItemFlag.ItemIsEditable
            )
        self.criteria.item(criterion_idx, 2).setText(str(worst))
        self.criteria.item(criterion_idx, 3).setText(str(best))

    @Slot()
    def _start(self) -> None:
        if self._setup_error(1) is not None:
            self.setup_pages.setCurrentIndex(0)
            self._change_setup_page(0)
            return
        try:
            self._problem = LinearProblem(
                tuple(
                    self.performances.item(alternative_idx, 0).text()
                    for alternative_idx in range(self.performances.rowCount())
                ),
                tuple(
                    self.criteria.item(criterion_idx, 0).text()
                    for criterion_idx in range(self.criteria.rowCount())
                ),
                np.array(
                    [
                        [
                            float(
                                self.performances.item(
                                    alternative_idx, criterion_idx + 1
                                ).text()
                            )
                            for criterion_idx in range(self.criteria.rowCount())
                        ]
                        for alternative_idx in range(self.performances.rowCount())
                    ]
                ),
                np.array(
                    [
                        float(self.criteria.item(criterion_idx, 2).text())
                        for criterion_idx in range(self.criteria.rowCount())
                    ]
                ),
                np.array(
                    [
                        float(self.criteria.item(criterion_idx, 3).text())
                        for criterion_idx in range(self.criteria.rowCount())
                    ]
                ),
                tuple(
                    self.criteria.item(criterion_idx, 0).text()
                    for criterion_idx in range(self.criteria.rowCount())
                    if self.criteria.cellWidget(criterion_idx, 1).currentIndex() == 2
                ),
            )
            self._order = np.array(self.ranking.order, dtype=np.int64)
            values = self._problem.values(self._order)
        except (ValueError, AttributeError) as error:
            QMessageBox.warning(self, "Check decision data", str(error))
            return
        first, second = self._problem.profiles(
            TradeoffQuestion(0, 0.5), self._order[[0, -1]]
        )
        self.stop.setText("Stop session")
        self.stop.setEnabled(True)
        self.profiles.setVisible(True)
        self.first.setVisible(True)
        self.second.setVisible(True)
        self.hint.setText(
            "Which profile do you prefer? Blue values show the improvements."
        )
        self.candidates.setStyleSheet(
            "font-size: 19px; font-weight: 600; color: #26435d; padding: 8px 0;"
        )
        self._initial_comparison = True
        self._show_profiles(first, second)
        self._set_status("Initial comparison", "question")
        self.candidates.setText("Choose between these two improvements")
        self.first.setEnabled(True)
        self.second.setEnabled(True)
        self.boundaries.clear_state()
        self.boundaries.caption.setText(
            "The graph appears after this first comparison."
        )
        self._session_method = self.method.currentData()
        self._values = values
        self._state = None
        self.pages.setCurrentIndex(1)

    @Slot(bool)
    def _answer(self, prefer_first: bool) -> None:
        if self._initial_comparison:
            self._initial_comparison = False
            self._pattern = Pattern.MODAL if prefer_first else Pattern.UNIFORM
            self._submit(None)
        else:
            self._submit(prefer_first)

    @Slot()
    def _stop_session(self) -> None:
        """Discard answers after pending work finishes, retaining input data and order."""
        self._stop_requested = True
        self.first.setEnabled(False)
        self.second.setEnabled(False)
        self.stop.setEnabled(False)
        self._set_status("Stopping session…", "working")
        self._busy = True
        if self._future is None:
            self._releasing = True
            self._future = self._executor.submit(self._session.close)
        self._poller.start()

    def _submit(self, answer: bool | None) -> None:
        """Queue one operation; only the compute thread accesses the engine."""
        self._busy = True
        self.pages.widget(0).setEnabled(False)
        self.first.setEnabled(False)
        self.second.setEnabled(False)
        self._set_status("Computing the next question…", "working")
        if answer is None:
            self._future = self._executor.submit(
                self._session.begin,
                self._values,
                self._pattern,
                self._session_method,
                100_000,
                42,
                False,
            )
        else:
            self._future = self._executor.submit(self._session.answer, answer)
        self._poller.start()

    @Slot()
    def _poll(self) -> None:
        """Consume completed numeric views on Qt's main thread without blocking it."""
        if not self._future.done():
            return
        self._poller.stop()
        if self._closing:
            self._future.result()
            self._future = None
            self._executor.shutdown(wait=False)
            self.close()
            return
        if self._stop_requested:
            self._future.result()
            if not self._releasing:
                self._releasing = True
                self._future = self._executor.submit(self._session.close)
                self._poller.start()
                return
            self._future = None
            self._stop_requested = False
            self._releasing = False
            self._initial_comparison = False
            self._state = None
            self._question = None
            self._busy = False
            self.pages.widget(0).setEnabled(True)
            self.pages.setCurrentIndex(0)
            self._update_setup()
            self.setup_feedback.setText(
                "Session stopped. Previous answers were discarded. You can start again with these inputs."
            )
            self.setup_feedback.setVisible(True)
            return
        result = self._future.result()
        self._future = None
        if result.view is not None:
            self._ready(result.view)
        if result.error is not None:
            if result.rejected:
                self._rejected(result.error)
            else:
                self._failed(result.error)

    def _ready(self, state: EngineView) -> None:
        """Render numeric state without accessing a native solver in the GUI."""
        self._state, self._question = state, state.question
        self._busy = False
        self.pages.widget(0).setEnabled(True)
        self.boundaries.setEnabled(True)
        self.candidates.setText(
            "Remaining candidates: "
            + ", ".join(
                self._problem.alternatives[candidate] for candidate in state.candidates
            )
            + "."
        )
        ordered_criteria = tuple(
            self._problem.criteria[criterion_idx] for criterion_idx in self._order
        )
        if state.question is not None:
            self.boundaries.set_state(state, ordered_criteria)
        if state.winner is not None:
            self.stop.setText("Start again")
            self._set_status("Decision complete", "complete")
            self.candidates.setText(
                f"Best alternative: {self._problem.alternatives[state.winner]}"
            )
            self.candidates.setStyleSheet(
                "font-size: 26px; font-weight: 600; color: #24583c; padding: 10px 0;"
            )
            self.hint.setText(
                f"Completed in {state.steps} elicitation step{'s' if state.steps != 1 else ''}."
            )
            self.profiles.setVisible(False)
            self.first.setVisible(False)
            self.second.setVisible(False)
            self.first.setEnabled(False)
            self.second.setEnabled(False)
            return
        self._show_profiles(*self._problem.profiles(state.question, self._order))
        self._set_status(f"Question {state.steps + 1}", "question")
        self.first.setEnabled(True)
        self.second.setEnabled(True)

    def _set_status(self, text: str, phase: str) -> None:
        """Show a question, working or completion state using semantic colors."""
        background, foreground = {
            "question": ("#eef3f8", "#26435d"),
            "working": ("#fff6df", "#854d0e"),
            "complete": ("#eaf4ed", "#24583c"),
        }[phase]
        self.status.setText(text)
        self.status.setStyleSheet(
            f"background: {background}; color: {foreground}; font-size: 20px; font-weight: 600; padding: 10px; border-radius: 4px;"
        )

    def _show_profiles(
        self,
        first: np.ndarray[tuple[int], np.dtype[np.float64]],
        second: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> None:
        """Display raw profiles for the initial and subsequent comparisons.

        Parameters
        ----------
        first, second : numpy.ndarray
            Raw criterion outcomes in the original data-column order.
            Improvements over the established worst levels are highlighted.
        """
        self.profiles.setRowCount(len(self._problem.criteria))
        _fit_table(self.profiles)
        for criterion_idx, criterion in enumerate(self._problem.criteria):
            label = (
                f"{criterion} (value)"
                if criterion in self._problem.value_columns
                else criterion
            )
            for column_idx, text in enumerate(
                (label, f"{first[criterion_idx]:g}", f"{second[criterion_idx]:g}")
            ):
                item = QTableWidgetItem(text)
                if column_idx and float(text) != self._problem.worst[criterion_idx]:
                    item.setBackground(QColor("#dbeafe"))
                    item.setForeground(QColor("#123d6a"))
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.profiles.setItem(criterion_idx, column_idx, item)

    @Slot(str)
    def _rejected(self, message: str) -> None:
        self._busy = False
        self.pages.widget(0).setEnabled(True)
        self.boundaries.setEnabled(True)
        self.first.setEnabled(True)
        self.second.setEnabled(True)
        self.status.setText(
            "Answer rejected · previous preference information retained."
        )
        QMessageBox.warning(self, "Inconsistent preference", message)

    @Slot(str)
    def _failed(self, message: str) -> None:
        self._busy = False
        self.pages.widget(0).setEnabled(True)
        self.boundaries.setEnabled(True)
        self.status.setText("The computation stopped. No recommendation was produced.")
        QMessageBox.warning(self, "Computation stopped", message)

    def closeEvent(self, event: QCloseEvent) -> None:
        """Release the engine on its owner thread before closing Qt widgets."""
        if self._busy:
            event.ignore()
            self.status.setText(
                "Wait for the current computation to finish before closing."
            )
            return
        if not self._closing:
            self._closing = True
            self._future = self._executor.submit(self._session.close)
            self._poller.start()
            event.ignore()
        else:
            event.accept()


def main() -> None:
    """Launch an empty decision setup; CSV files are opened inside the GUI."""
    parser = argparse.ArgumentParser(description="FITradeoff decision-maker interface.")
    parser.parse_args()
    application = QApplication(sys.argv[:1])
    application.setStyle("Fusion")
    window = DecisionWindow()
    window.show()
    raise SystemExit(application.exec())


if __name__ == "__main__":
    main()
