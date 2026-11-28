"""Home: one card per job. Each card opens the right workspace with the user's image or a sample."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from presets import SOLUTIONS
from widgets.common import column, scrolling
from workspaces.base import Workspace


class SolutionCard(QFrame):
    def __init__(self, key: str):
        super().__init__()
        self.key = key
        self.setObjectName("solutionCard")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumHeight(150)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(4)
        self.sector = QLabel()
        self.sector.setObjectName("eyebrow")
        self.title = QLabel()
        self.title.setObjectName("cardTitle")
        self.text = QLabel()
        self.text.setObjectName("muted")
        self.text.setWordWrap(True)
        for widget in (self.sector, self.title, self.text):
            layout.addWidget(widget)
        layout.addStretch()
        row = QHBoxLayout()
        self.own_button = QPushButton()
        self.own_button.setObjectName("primary")
        self.sample_button = QPushButton()
        self.sample_button.setObjectName("quiet")
        for button in (self.own_button, self.sample_button):
            button.setCursor(Qt.PointingHandCursor)
        row.addWidget(self.own_button)
        row.addWidget(self.sample_button)
        row.addStretch()
        layout.addLayout(row)


class HomeWorkspace(Workspace):
    key, title, glyph = "home", "Home", "⌂"
    tip = "Start a job"
    full_page = True
    needs_image = False
    roi_enabled = False

    def build_controls(self) -> QWidget:
        content, outer = column((36, 26, 36, 26), 10)
        outer.addStretch(1)
        self.heading = QLabel()
        self.heading.setObjectName("welcomeTitle")
        self.subtitle = QLabel()
        self.subtitle.setObjectName("muted")
        self.subtitle.setWordWrap(True)
        outer.addWidget(self.heading)
        outer.addWidget(self.subtitle)
        outer.addSpacing(10)
        grid = QGridLayout()
        grid.setSpacing(14)
        self.cards: dict[str, SolutionCard] = {}
        for index, solution in enumerate(item for item in SOLUTIONS if item.on_card):
            card = SolutionCard(solution.key)
            card.own_button.clicked.connect(lambda _checked=False, key=solution.key: self.host.run_solution(key, own_image=True))
            card.sample_button.clicked.connect(lambda _checked=False, key=solution.key: self.host.run_solution(key, own_image=False))
            grid.addWidget(card, index // 2, index % 2)
            self.cards[solution.key] = card
        outer.addLayout(grid)
        outer.addSpacing(6)
        self.hint = QLabel()
        self.hint.setObjectName("muted")
        outer.addWidget(self.hint)
        outer.addStretch(2)
        return scrolling(content)

    def retranslate(self):
        t = self.t
        self.heading.setText(t("What do you want to do?"))
        self.subtitle.setText(t("Pick a job. Start with your own image, or try it on a sample first."))
        for solution in SOLUTIONS:
            card = self.cards.get(solution.key)
            if card is not None:
                card.sector.setText(t(solution.sector).upper())
                card.title.setText(t(solution.title))
                card.text.setText(t(solution.description))
                card.own_button.setText(t("Use my image…"))
                card.sample_button.setText(t("Try the sample"))
        self.hint.setText(t("Tip: drop an image anywhere in the window to open it in the current workspace."))
