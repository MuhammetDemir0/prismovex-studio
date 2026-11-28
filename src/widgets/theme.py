"""Colour tokens and Qt style sheets for the dark and light themes."""

from __future__ import annotations


def _style(c: dict[str, str]) -> str:
    return f"""
QWidget {{ color: {c['text']}; font-family: 'Segoe UI'; font-size: 10pt; }}
QMainWindow, QWidget#root {{ background: {c['window']}; }}
QLabel {{ background: transparent; }}
QFrame#card {{ background: {c['card']}; border: 1px solid {c['border']}; border-radius: 10px; }}
QFrame#panelCard {{ background: {c['panel']}; border: 1px solid {c['border']}; border-radius: 10px; }}
QFrame#card[section="tools"], QFrame#panelCard[panel="Original"] {{ border-top: 2px solid {c['blue']}; }}
QFrame#card[section="histogram"], QFrame#panelCard[panel="Result"] {{ border-top: 2px solid {c['purple']}; }}
QTreeWidget, QListWidget {{ background: transparent; border: none; outline: none; show-decoration-selected: 0; }}
QTreeWidget::item {{ padding: 5px 7px; border-radius: 5px; }}
QListWidget::item {{ padding: 5px 7px; border-radius: 5px; margin: 1px 2px; }}
QTreeWidget::item:hover, QListWidget::item:hover {{ background: {c['hover']}; }}
QTreeWidget::item:selected, QListWidget::item:selected {{ background: {c['selected']}; color: {c['selected_text']}; }}
QPushButton {{ background: {c['button']}; color: {c['text']}; border: 1px solid {c['button_border']}; border-radius: 6px; padding: 6px 11px; font-weight: 600; }}
QPushButton:hover {{ background: {c['button_hover']}; border-color: {c['focus']}; }}
QPushButton:disabled {{ color: {c['disabled_text']}; background: {c['disabled']}; border-color: {c['disabled_border']}; }}
QPushButton#primary {{ background: {c['primary']}; color: {c['primary_text']}; border-color: {c['primary']}; }}
QPushButton#primary:hover {{ background: {c['primary_hover']}; border-color: {c['primary_hover']}; }}
QPushButton#primary:disabled {{ background: {c['disabled']}; color: {c['disabled_text']}; border-color: {c['disabled']}; }}
QPushButton#viewMode:checked, QPushButton#quiet:checked {{ background: {c['checked']}; color: {c['checked_text']}; border-color: {c['focus']}; }}
QPushButton#quiet {{ background: transparent; border-color: {c['button_border']}; padding: 4px 8px; }}
QPushButton::menu-indicator {{ width: 0; }}
QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit {{ background: {c['input']}; color: {c['text']}; border: 1px solid {c['input_border']}; border-radius: 6px; padding: 4px 7px; min-width: 62px; selection-background-color: {c['selection']}; }}
QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{ color: {c['disabled_text']}; background: {c['disabled']}; }}
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QLineEdit:focus {{ border-color: {c['focus']}; }}
QComboBox QAbstractItemView, QMenu {{ background: {c['input']}; color: {c['text']}; selection-background-color: {c['selected']}; border: 1px solid {c['border']}; }}
QMenu::item {{ padding: 6px 18px; }}
QMenu::item:selected {{ background: {c['selected']}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QGraphicsView {{ background: {c['canvas']}; border: 1px solid {c['canvas_border']}; border-radius: 5px; }}
QLabel#muted, QCheckBox#muted {{ color: {c['muted']}; }}
QLabel:disabled {{ color: {c['disabled_text']}; }}
QLabel#eyebrow {{ color: {c['eyebrow']}; font-weight: 700; font-size: 9pt; }}
QLabel#eyebrow[panel="Result"] {{ color: {c['eyebrow_result']}; }}
QLabel#section {{ color: {c['section']}; font-weight: 700; font-size: 10pt; }}
QLabel#badge {{ color: {c['badge_text']}; background: {c['badge']}; border-radius: 8px; padding: 1px 8px; font-size: 8pt; font-weight: 600; }}
QLabel#info {{ color: {c['eyebrow']}; font-weight: 600; }}
QSplitter::handle {{ background: {c['splitter']}; width: 5px; height: 5px; border-radius: 2px; }}
QTreeView::branch, QTreeView::branch:selected, QTreeView::branch:hover {{ background: {c['card']}; }}
QSlider::groove:horizontal {{ background: {c['groove']}; height: 4px; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {c['handle']}; border: 1px solid {c['handle_border']}; width: 13px; margin: -5px 0; border-radius: 7px; }}
QSlider::handle:horizontal:disabled {{ background: {c['disabled_text']}; border-color: {c['disabled_text']}; }}
QScrollBar:vertical {{ background: transparent; width: 9px; border: none; margin: 0; }}
QScrollBar::handle:vertical {{ background: {c['scroll']}; border-radius: 4px; min-height: 25px; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; border: none; margin: 0; }}
QScrollBar::handle:horizontal {{ background: {c['scroll']}; border-radius: 4px; min-width: 25px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; border: none; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QProgressBar {{ border: 1px solid {c['border']}; border-radius: 5px; background: {c['input']}; text-align: center; }}
QProgressBar::chunk {{ background: {c['primary']}; border-radius: 4px; }}
QToolTip {{ color: {c['text']}; background: {c['card']}; border: 1px solid {c['border']}; padding: 4px; }}
QTabWidget::pane {{ background: {c['card']}; border: 1px solid {c['border']}; border-radius: 6px; top: -1px; }}
QTabWidget > QWidget > QWidget {{ background: {c['card']}; }}
QTabBar::tab {{ background: transparent; color: {c['muted']}; padding: 6px 14px; border: 1px solid transparent; border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px; font-weight: 600; }}
QTabBar::tab:selected {{ background: {c['card']}; color: {c['eyebrow']}; border-color: {c['border']}; border-bottom-color: {c['card']}; }}
QTabBar::tab:hover:!selected {{ color: {c['text']}; }}
QTableWidget {{ background: {c['input']}; alternate-background-color: {c['panel']}; gridline-color: {c['border']}; border: 1px solid {c['border']}; border-radius: 6px; selection-background-color: {c['selected']}; selection-color: {c['selected_text']}; }}
QHeaderView::section {{ background: {c['button']}; color: {c['text']}; border: none; border-right: 1px solid {c['border']}; padding: 4px 6px; font-weight: 600; }}
QLabel#verdict {{ font-size: 20pt; font-weight: 800; border-radius: 10px; padding: 6px 14px; color: {c['muted']}; background: {c['button']}; }}
QLabel#verdict[state="pass"] {{ color: #FFFFFF; background: #1E8A4A; }}
QLabel#verdict[state="fail"] {{ color: #FFFFFF; background: #C62F2F; }}
QLabel#verdict[state="found"] {{ color: #1A1400; background: #F2B53A; }}
QCheckBox#section {{ font-weight: 700; }}
QLabel#metric {{ font-size: 20pt; font-weight: 700; color: {c['text']}; }}
QLabel#welcomeTitle {{ font-size: 22pt; font-weight: 700; color: {c['text']}; }}
QPushButton#solutionCard {{ background: {c['card']}; border: 1px solid {c['border']}; border-radius: 12px; padding: 0; text-align: left; }}
QPushButton#solutionCard:hover {{ border: 1px solid {c['focus']}; background: {c['hover']}; }}
QLabel#cardTitle {{ font-size: 13pt; font-weight: 700; color: {c['text']}; }}
QFrame#rail {{ background: {c['panel']}; border-right: 1px solid {c['border']}; }}
QPushButton#railButton {{ background: transparent; border: none; border-radius: 9px; padding: 0; }}
QPushButton#railButton:hover {{ background: {c['hover']}; }}
QPushButton#railButton:checked {{ background: {c['checked']}; }}
QLabel#railGlyph {{ font-size: 15pt; color: {c['muted']}; }}
QLabel#railText {{ font-size: 8pt; font-weight: 600; color: {c['muted']}; }}
QLabel#railGlyph[active="true"], QLabel#railText[active="true"] {{ color: {c['checked_text']}; }}
QFrame#topbar {{ background: {c['window']}; border-bottom: 1px solid {c['border']}; }}
QLabel#fileName, QPushButton#fileName {{ font-size: 11pt; font-weight: 700; color: {c['text']}; }}
QPushButton#fileName {{ background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 3px 4px 3px 8px; text-align: left; min-width: 0px; }}
QPushButton#fileName:hover {{ background: {c['hover']}; border-color: {c['button_border']}; }}
QPushButton#fileName::menu-indicator {{ image: none; width: 0px; }}
QToolButton#samplesArrow {{ background: transparent; border: 1px solid transparent; border-radius: 6px; color: {c['muted']}; font-size: 11pt; padding: 0 4px; }}
QToolButton#samplesArrow:hover {{ background: {c['hover']}; color: {c['text']}; }}
QToolButton#samplesArrow::menu-indicator {{ image: none; width: 0px; }}
QPushButton#closeFile {{ background: transparent; border: 1px solid transparent; border-radius: 13px; padding: 0; color: {c['muted']}; font-size: 10pt; }}
QPushButton#closeFile:hover {{ background: #C62F2F; border-color: #C62F2F; color: #FFFFFF; }}
QFrame#controls {{ background: {c['card']}; border: 1px solid {c['border']}; border-radius: 10px; }}
QFrame#drawer {{ background: {c['card']}; border: 1px solid {c['border']}; border-radius: 10px; }}
QLabel#stepNumber {{ color: {c['primary_text']}; background: {c['primary']}; border-radius: 10px; font-weight: 700; font-size: 9pt; }}
QLabel#stepTitle {{ color: {c['section']}; font-weight: 700; font-size: 10pt; }}
QLabel#tip {{ color: {c['eyebrow']}; font-weight: 700; }}
QLabel#pageTitle {{ font-size: 18pt; font-weight: 700; color: {c['text']}; }}
QLabel#warning {{ color: #F2B53A; font-weight: 600; }}
QLabel#success {{ color: #4CC38A; font-weight: 600; }}
QFrame#solutionCard {{ background: {c['card']}; border: 1px solid {c['border']}; border-radius: 12px; }}
QFrame#solutionCard:hover {{ border-color: {c['focus']}; }}
QPushButton#link {{ background: transparent; border: none; color: {c['eyebrow']}; padding: 2px 0; text-align: left; }}
QPushButton#link:hover {{ text-decoration: underline; }}
"""


DARK = dict(
    text="#E6EFF9", window="#0D1420", card="#172231", panel="#15202E", border="#304257", blue="#6FAAE2",
    purple="#9A8AD5", hover="#23364B", selected="#294C70", selected_text="#F2F8FF", button="#223246",
    button_border="#3B536D", button_hover="#2D4560", focus="#82B8EC", disabled="#1B2A3A",
    disabled_text="#6F869C", disabled_border="#2F4358", primary="#79B8EF", primary_text="#0B1A2A",
    primary_hover="#A0CDF5", checked="#27466A", checked_text="#DDEFFF", input="#1C2C3D",
    input_border="#435B73", selection="#4A719B", canvas="#0B1320", canvas_border="#2B4055", muted="#98AFC5",
    eyebrow="#8BC7FA", eyebrow_result="#B8A7F0", section="#CDE5FA", badge="#3A3366", badge_text="#D9CFFF",
    splitter="#2A3C50", groove="#41566E", handle="#87BEF0", handle_border="#B8DAFA", scroll="#58718A",
)
LIGHT = dict(
    text="#252B42", window="#DFE2ED", card="#F5F6FB", panel="#F0F2F9", border="#C5CBDF", blue="#527DDD",
    purple="#9473CC", hover="#E5EAF7", selected="#D8E3FA", selected_text="#2649A5", button="#EBEEF7",
    button_border="#BAC3DD", button_hover="#DEE6FA", focus="#5D7ED5", disabled="#EAECF3",
    disabled_text="#98A1B4", disabled_border="#D2D7E3", primary="#395FC8", primary_text="#FFFFFF",
    primary_hover="#2F50B2", checked="#D8E4FC", checked_text="#284DA8", input="#F9FAFE",
    input_border="#B9C4D9", selection="#C2D4F8", canvas="#363C4B", canvas_border="#4D596D", muted="#5F6A82",
    eyebrow="#395DB1", eyebrow_result="#7956BA", section="#3C4C75", badge="#E3D9FA", badge_text="#5B3FA0",
    splitter="#C3CADB", groove="#B6C2DA", handle="#496DD0", handle_border="#3155B0", scroll="#9AA8C4",
)
STYLE = _style(DARK)
LIGHT_STYLE = _style(LIGHT)
CANVAS = {"dark": DARK["canvas"], "light": LIGHT["canvas"]}


def palette(theme: str):
    """A Fusion palette matching the style sheet (check boxes, menus and selections use it)."""
    from PySide6.QtGui import QColor, QPalette

    c = LIGHT if theme == "light" else DARK
    result = QPalette()
    roles = {
        QPalette.Window: c["window"], QPalette.WindowText: c["text"], QPalette.Base: c["input"],
        QPalette.AlternateBase: c["panel"], QPalette.Text: c["text"], QPalette.Button: c["button"],
        QPalette.ButtonText: c["text"], QPalette.Highlight: c["selected"], QPalette.HighlightedText: c["selected_text"],
        QPalette.ToolTipBase: c["card"], QPalette.ToolTipText: c["text"], QPalette.PlaceholderText: c["muted"],
        QPalette.Light: c["border"], QPalette.Mid: c["button_border"], QPalette.Dark: c["window"],
    }
    for role, value in roles.items():
        result.setColor(role, QColor(value))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        result.setColor(QPalette.Disabled, role, QColor(c["disabled_text"]))
    return result
