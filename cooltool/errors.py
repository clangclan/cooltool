"""Errors carrying a message key so the GUI/CLI can show them in the selected language."""


class InputError(Exception):
    """Bad user input or geometry the tool refuses to analyse. key -> i18n message, kw -> format fields."""

    def __init__(self, key, **kw):
        self.key = key
        self.kw = kw
        super().__init__(self.text('en'))

    def text(self, lang='ko'):
        from .i18n import tr
        return tr(self.key, lang, **self.kw)


class SolverError(InputError):
    """The solver could not produce a valid answer (no convergence, property range left, ...)."""
