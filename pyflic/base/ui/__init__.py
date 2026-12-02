"""Shared themed-UI primitives for pyflic Qt apps."""

from .icons import app_icon, apply_app_identity, icon, render_app_badge
from .theme import (
    Category,
    ThemeMode,
    apply_theme,
    blocked_color,
    category_color,
    current_mode,
    resolved_mode,
    surface_colors,
)
from .widgets import (
    ActionButton,
    Card,
    CardGroup,
    NoWheelComboBox,
    NoWheelDoubleSpinBox,
    NoWheelSpinBox,
    OutputLog,
    PlotDock,
    SidebarNav,
    TopBar,
)
from .zoom import ZoomableImageView, ZoomableMarkdownView, ZoomableTextView

__all__ = [
    "ActionButton",
    "Card",
    "CardGroup",
    "NoWheelComboBox",
    "NoWheelDoubleSpinBox",
    "NoWheelSpinBox",
    "Category",
    "OutputLog",
    "PlotDock",
    "SidebarNav",
    "ThemeMode",
    "TopBar",
    "ZoomableImageView",
    "ZoomableMarkdownView",
    "ZoomableTextView",
    "app_icon",
    "apply_app_identity",
    "apply_theme",
    "blocked_color",
    "category_color",
    "current_mode",
    "icon",
    "render_app_badge",
    "resolved_mode",
    "surface_colors",
]
