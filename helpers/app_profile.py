"""
What distinguishes VisoPupil inside the modules shared by every VisoSuite
application (stats/run.py, report/stats_report.py): its name, the word
for the unit measured, the colours of its statistical report and, when
its measurement columns carry a level in their name, how to read it.
The only file of that layer that differs between applications.
"""

APP_NAME = "VisoPupil"
SUBJECT_WORD = "animal"
BRAND = {"primary": "#7E4A00", "dark": "#523000", "light": "#F6F2ED", "data": "#A86200"}

# Column added to stats_summary.csv with the level of each measurement
# ({level}_{metric} columns), or None.
LEVEL_COLUMN = "Condition"


def level_of(variable) -> str:
    """The level named in a measurement column, or ""."""
    from condition_families import parse_condition_col
    parsed = parse_condition_col(str(variable))
    return parsed[0] if parsed else ""


def extra_methods(summary) -> str:
    """A sentence added to the methods paragraph of the report, or ""."""
    return ""


def measure_base(column) -> str:
    """The measure a column belongs to, without its level (the name of
    its repeated-measures family), so that each measure is offered once
    on the Design step's list of primary measures."""
    from condition_families import parse_condition_col
    parsed = parse_condition_col(str(column))
    return parsed[1] if parsed else str(column)
