"""Shared Palace figure styling, themes, cards, tables, the benchmark's time figures and notebook display adapters."""

from __future__ import annotations

import html
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

from scgsim.palace.mesh.summary import MeshSummary
from scgsim.palace.results.inspection_records import PassCostRecord, pass_number
from scgsim.palace.results.phase_cost import OTHER, PHASE_GROUPS
from scgsim.presentation.notebook import Card
from scgsim.refusal import ENVIRONMENT, Declared, found_text

_WHERE_SHOW_CALL = "the arguments of the show_ call"

COLORWAY = (
    "#56B4E9",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#0072B2",
    "#D55E00",
    "#F0E442",
)


_PLOTLY_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


_PLOT_HEIGHT = 460


_PLOT_FONT = 16


_PLOT_TITLE_FONT = 18


_PLOT_AXIS_FONT = 16


PLOT_TICK_FONT = 14


_PLOT_LEGEND_FONT = 15


ReportTheme = Literal["light", "dark"]


@dataclass(frozen=True)
class PlotTheme:
    """Resolved colors shared by Palace figure backgrounds, labels, grids and hover cards."""

    paper_bgcolor: str
    plot_bgcolor: str
    font: str
    muted: str
    grid: str
    hover_bg: str
    hover_border: str
    hover_font: str


_THEMES = {
    "light": PlotTheme(
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f6f8fa",
        font="#1f2328",
        muted="#59636e",
        grid="rgba(31, 35, 40, 0.12)",
        hover_bg="#ffffff",
        hover_border="#d0d7de",
        hover_font="#1f2328",
    ),
    "dark": PlotTheme(
        paper_bgcolor="#0d1117",
        plot_bgcolor="#161b22",
        font="#e6edf3",
        muted="#8b949e",
        grid="rgba(139, 148, 158, 0.22)",
        hover_bg="#161b22",
        hover_border="#30363d",
        hover_font="#e6edf3",
    ),
}


def yaxis_type(name: str) -> str:
    """Choose the logarithmic or linear scale for a named physical quantity."""
    lowered = name.lower()
    if any(
        marker in lowered
        for marker in ("error", "q", "norm", "minimum", "maximum", "mean")
    ):
        return "log"
    return "linear"


class Trace(NamedTuple):
    """One plotted series: its legend label and one value per x position, None where nothing was recorded."""

    label: str
    values: Sequence[float | None]


class TraceGroup(NamedTuple):
    """The traces one figure draws, under the label the figure is named after."""

    label: str
    traces: list[Trace]


class ReferenceLine(NamedTuple):
    """A horizontal line drawn across a figure at ``value``, with the label it is annotated with."""

    value: float
    label: str


@dataclass(frozen=True)
class LinePlot:
    """Trace data and axis/theme choices that travel together into a convergence figure."""

    title: str
    xlabel: str
    ylabel: str
    xs: Sequence[int | float | None]
    traces: Sequence[Trace]
    point_labels: Sequence[str] | None = None
    yaxis_type: str = "linear"
    hlines: Sequence[ReferenceLine] = ()
    theme: ReportTheme = "light"

    def figure(self) -> Any | None:
        """Render available paired points, labels and an optional configured reference line."""
        tokens = theme_tokens(self.theme)
        go = plotly()
        fig = go.Figure()
        # A responsive width does not reclaim the fixed gutter for an outside legend.
        FigureStyle(
            title=self.title,
            margin={"l": 84, "r": 36, "t": 116, "b": 64},
            theme=self.theme,
        ).apply(fig)
        fig.update_layout(
            legend={
                "orientation": "h",
                "x": 0,
                "xanchor": "left",
                "y": 1.04,
                "yanchor": "bottom",
            },
        )
        plotted = False
        for name, ys in self.traces:
            plot_ys = _positive_or_none(ys) if self.yaxis_type == "log" else list(ys)
            pairs: list[tuple[int | float, float]] = []
            labels: list[str] = []
            for index, (x_value, y_value) in enumerate(
                zip(self.xs, plot_ys, strict=False)
            ):
                if x_value is None or y_value is None:
                    continue
                pairs.append((x_value, y_value))
                if self.point_labels is not None and index < len(self.point_labels):
                    labels.append(self.point_labels[index])
            if not pairs:
                continue
            plot_x = [item[0] for item in pairs]
            plot_y = [item[1] for item in pairs]
            trace: dict[str, Any] = {
                "x": plot_x,
                "y": plot_y,
                "mode": "lines+markers+text" if labels else "lines+markers",
                "name": name,
                "line": {"width": 3},
                "marker": {"size": 10, "line": {"width": 0}},
                "hovertemplate": "%{y:.6g}<extra>%{fullData.name}</extra>",
            }
            if labels:
                trace["text"] = labels
                trace["textposition"] = "top center"
                trace["textfont"] = {"size": PLOT_TICK_FONT, "color": tokens.muted}
            fig.add_trace(go.Scatter(**trace))
            plotted = True
        if not plotted:
            return None
        for line in self.hlines:
            self._draw_reference_line(fig, line, tokens)
        fig.update_xaxes(title=axis_title(self.xlabel, tokens))
        fig.update_yaxes(title=axis_title(self.ylabel, tokens), type=self.yaxis_type)
        _maybe_integer_xticks(fig, self.xs)
        return fig

    def _draw_reference_line(self, fig: Any, line: ReferenceLine, tokens: Any) -> None:
        """Draw the dotted line at ``line.value`` and its label just above its right end.

        Plotly places an annotation on a log axis by the exponent, so the label is given ``log10`` of the
        value there; given the value itself it sits at ``10**value`` and stretches the axis up to it.
        """
        on_log_axis = self.yaxis_type == "log"
        if on_log_axis and line.value <= 0:
            return
        fig.add_hline(
            y=line.value, line_dash="dot", line_color=tokens.muted, line_width=1.5
        )
        fig.add_annotation(
            x=1,
            xref="x domain",
            xanchor="right",
            y=math.log10(line.value) if on_log_axis else line.value,
            yref="y",
            yanchor="bottom",
            text=line.label,
            showarrow=False,
            font={"size": PLOT_TICK_FONT, "color": tokens.muted},
        )


@dataclass(frozen=True)
class FigureStyle:
    """Reusable Palace colors, layout, legend and hover choices for one figure."""

    title: str
    height: int = _PLOT_HEIGHT
    margin: dict[str, int] | None = None
    hovermode: str = "x unified"
    showlegend: bool = True
    theme: ReportTheme = "light"

    def apply(self, fig: Any) -> None:
        """Apply the selected Palace layout and theme to an existing Plotly figure."""
        margin = self.margin
        tokens = theme_tokens(self.theme)
        if margin is None:
            margin = (
                {"l": 84, "r": 168, "t": 72, "b": 64}
                if self.showlegend
                else {"l": 72, "r": 36, "t": 72, "b": 64}
            )
        fig.update_layout(
            template="none",
            paper_bgcolor=tokens.paper_bgcolor,
            plot_bgcolor=tokens.plot_bgcolor,
            font={
                "family": "ui-sans-serif, system-ui, sans-serif",
                "size": _PLOT_FONT,
                "color": tokens.font,
            },
            title={
                "text": self.title,
                "font": {"size": _PLOT_TITLE_FONT, "color": tokens.font},
                "x": 0,
                "xanchor": "left",
                "y": 0.98,
                "yanchor": "top",
                "pad": {"t": 12, "b": 12, "l": 16, "r": 0},
            },
            colorway=list(COLORWAY),
            hovermode=self.hovermode,
            hoverlabel={
                "bgcolor": tokens.hover_bg,
                "bordercolor": tokens.hover_border,
                "font": {"color": tokens.hover_font, "size": PLOT_TICK_FONT},
            },
            legend={
                "orientation": "v",
                "xref": "paper",
                "yref": "paper",
                "yanchor": "top",
                "y": 1,
                "xanchor": "left",
                "x": 1.02,
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "font": {"size": _PLOT_LEGEND_FONT, "color": tokens.font},
                "tracegroupgap": 6,
                "itemsizing": "constant",
                "itemwidth": 36,
            },
            height=self.height,
            margin=margin,
            showlegend=self.showlegend,
        )
        axis = {
            "showgrid": True,
            "gridcolor": tokens.grid,
            "zeroline": False,
            "showline": False,
            "ticks": "",
            "automargin": False,
            "tickfont": {"size": PLOT_TICK_FONT, "color": tokens.muted},
        }
        fig.update_xaxes(**axis)
        fig.update_yaxes(**axis)


def axis_title(text: str, tokens: PlotTheme) -> dict[str, Any]:
    """Style an axis label using the same resolved theme as its figure."""
    return {
        "text": text,
        "font": {"size": _PLOT_AXIS_FONT, "color": tokens.font},
        "standoff": 8,
    }


def _maybe_integer_xticks(fig: Any, xs: Sequence[int | float | None]) -> None:
    """Use integer ticks when the recorded horizontal values are all integral."""
    numeric = [float(value) for value in xs if isinstance(value, (int, float))]
    if not numeric or not all(value.is_integer() for value in numeric):
        return
    span = max(numeric) - min(numeric)
    if span <= 24:
        fig.update_xaxes(dtick=1)


def show_figure(fig: Any) -> None:
    """Display a detached Plotly figure with the shared Palace interaction configuration."""
    fig.show(config=_PLOTLY_CONFIG)


def plotly() -> Any:
    """Load optional Plotly rendering only when a caller requests a figure."""
    try:
        import plotly.graph_objects as go  # noqa: PLC0415 -- Defer heavy Plotly loading until a figure is requested.
    except ImportError as exc:
        raise RuntimeError(
            Declared("plotly", ENVIRONMENT).refusal(
                "is not available; install plotly to render Palace trustworthiness figures"
            )
        ) from exc
    return go


def html_cell(tag: str, text: str) -> str:
    """Escape a table cell value while retaining the requested HTML cell tag."""
    return (
        f"<{tag} style='border:1px solid var(--border,#d0d7de);"
        f"padding:0.35rem 0.65rem;text-align:left'>{html.escape(text)}</{tag}>"
    )


def card_html(label: str, value: Any) -> str:
    """Escape and render one identity or cost label/value card."""
    return (
        "<div style='min-width:11rem;flex:1 1 11rem;border:1px solid var(--border,#d0d7de);"
        "border-radius:8px;padding:0.6rem 0.75rem;margin:0.25rem;'>"
        f"<div style='font-size:0.75rem;opacity:0.7'>{html.escape(str(label))}</div>"
        "<div style='font-size:0.95rem;font-weight:600;overflow-wrap:anywhere'>"
        f"{html.escape(str(value))}</div></div>"
    )


def cards_html(cards: Sequence[Card]) -> str:
    """One wrapping row of cards, leaving out a card whose value was not recorded (None or empty)."""
    items = "".join(
        card_html(str(label), value)
        for label, value in cards
        if value not in {None, ""}
    )
    return f"<div style='display:flex;flex-wrap:wrap'>{items}</div>"


def table_html(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """A bordered table of escaped text: ``headers`` over one row of cells each."""
    head = "".join(html_cell("th", name) for name in headers)
    body = "".join(
        "<tr>" + "".join(html_cell("td", cell) for cell in row) + "</tr>"
        for row in rows
    )
    return (
        "<table style='border-collapse:collapse;font-size:0.9rem'>"
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    )


# The Palace timers the benchmark draws, in Palace's order; a timer Palace did not run (zero) is left out.
# ``PROMConstruction`` and ``PROMSolve`` are the adaptive fast sweep's reduced model of a Driven run.
_DURATION_BARS = (
    "MeshPreprocessing",
    "Setup",
    "Construction",
    "OperatorConstruction",
    "Preconditioner",
    "LinearSolve",
    "EigenvalueSolve",
    "Div.-FreeProjection",
    "Solve",
    "PROMConstruction",
    "PROMSolve",
    "Adaptation",
    "Rebalancing",
    "Postprocessing",
    "Paraview",
    "DiskIO",
)


def elapsed_time_figure(durations: Mapping[str, float], theme: ReportTheme) -> Any:
    """Palace's recorded elapsed time by timer as bars, or a line saying the folder records none."""
    labels: list[str] = []
    values: list[float] = []
    for name in _DURATION_BARS:
        duration = durations.get(name)
        if duration is None or duration <= 0:
            continue
        labels.append(name)
        values.append(duration)
    if not labels:
        return (
            "<p style='opacity:0.75'>Palace elapsed-time timers are unavailable "
            "in this run folder.</p>"
        )
    tokens = theme_tokens(theme)
    go = plotly()
    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker={"color": COLORWAY[0], "opacity": 0.88},
                text=[fmt_seconds(value) for value in values],
                textposition="outside",
                textfont={"color": tokens.muted, "size": PLOT_TICK_FONT},
                # The longest bar's label ("2.42 min") lies past the axis, in the right margin.
                cliponaxis=False,
                hovertemplate="%{x:.3g} s<extra>%{y}</extra>",
            )
        ]
    )
    FigureStyle(
        title="Elapsed time by Palace timer",
        height=max(320, 42 * len(labels) + 110),
        margin={"l": 196, "r": 96, "t": 56, "b": 52},
        hovermode="closest",
        showlegend=False,
        theme=theme,
    ).apply(fig)
    fig.update_xaxes(title=axis_title("seconds", tokens), rangemode="tozero")
    fig.update_yaxes(categoryorder="total ascending")
    return fig


# Each group of Palace phases keeps one color in every run.  COLORWAY has seven hues for the eight named groups,
# so field output takes an eighth, olive, which stays apart from the yellow below it in the stack; ``other``
# takes the theme's gray.
_PHASE_COLORS = dict(zip(PHASE_GROUPS, (*COLORWAY, "#999933"), strict=True))


def phase_time_figure(
    records: Sequence[PassCostRecord], theme: ReportTheme
) -> Any | None:
    """Each AMR pass's seconds by group of Palace phases, stacked in the record's order; None if no pass splits.

    A group draws a segment only where it has seconds: a group that did not run in a pass, and every group of
    a pass whose time is not split, draw nothing, never a 0.  A pass without a split is marked on the axis,
    with the reason on hover.
    """
    if not any(_split_seconds(record) for record in records):
        return None
    tokens = theme_tokens(theme)
    go = plotly()
    fig = go.Figure()
    for group in (*PHASE_GROUPS, OTHER):
        segments = [
            (pass_number(record.pass_index), record.phases[group])
            for record in records
            if record.phases is not None and record.phases[group].seconds is not None
        ]
        if not segments:
            continue
        fig.add_trace(
            go.Bar(
                x=[number for number, _ in segments],
                y=[cost.seconds for _, cost in segments],
                name=group.replace("_", " ").capitalize(),
                marker={
                    "color": tokens.muted if group == OTHER else _PHASE_COLORS[group],
                    # A thin line in the background's color keeps neighbouring segments apart.
                    "line": {"color": tokens.plot_bgcolor, "width": 1},
                },
                customdata=[", ".join(cost.palace_phases) for _, cost in segments],
                hovertemplate="%{y:.3g} s (%{customdata})<extra>%{fullData.name}</extra>",
            )
        )
    for record in records:
        if not _split_seconds(record):
            fig.add_annotation(
                x=pass_number(record.pass_index),
                y=0,
                yanchor="bottom",
                text="not split",
                hovertext=_no_split_reason(record),
                showarrow=False,
                font={"size": PLOT_TICK_FONT, "color": tokens.muted},
            )
    FigureStyle(
        title="Time by phase per AMR pass",
        margin={"l": 84, "r": 236, "t": 72, "b": 64},
        theme=theme,
    ).apply(fig)
    # The legend lists the groups top down, as the stack shows them.
    fig.update_layout(barmode="stack", bargap=0.35, legend={"traceorder": "reversed"})
    numbers = [pass_number(record.pass_index) for record in records]
    fig.update_xaxes(
        title=axis_title("AMR pass", tokens),
        tickvals=numbers,
        range=[min(numbers) - 0.5, max(numbers) + 0.5],
    )
    fig.update_yaxes(title=axis_title("seconds", tokens), rangemode="tozero")
    return fig


def _split_seconds(record: PassCostRecord) -> bool:
    """Whether some group of the pass has seconds, so the pass draws at least one segment."""
    return record.phases is not None and any(
        cost.seconds is not None for cost in record.phases.values()
    )


def _no_split_reason(record: PassCostRecord) -> str:
    """Why a pass draws no segment, in words: Palace recorded no split, or the split of this pass cannot be told.

    A pass's seconds by phase are the difference from the pass before, so they cannot be told when the time
    of the pass cannot (``elapsed_pass_reason`` says why) or when the pass before recorded no split.
    """
    if record.phases is None:
        return "Palace recorded no time by phase for this pass."
    if record.elapsed_pass_reason is None:
        return "The time of this pass by phase cannot be told: the pass before it recorded none."
    reason = record.elapsed_pass_reason.replace("_", " ")
    return f"The time of this pass cannot be told ({reason})."


def checked_theme(theme: str) -> ReportTheme:
    """Accept the supported light/dark display choices without changing report data."""
    if theme == "light" or theme == "dark":
        return theme
    raise ValueError(
        Declared("theme must be 'light' or 'dark'", _WHERE_SHOW_CALL).refusal(
            found_text(theme)
        )
    )


def checked_ranking_limit(value: int | None) -> int | None:
    """Require an optional positive integer limit for individual-surface ranking."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            Declared(
                "ranking_limit must be a positive integer or None", _WHERE_SHOW_CALL
            ).refusal(found_text(value))
        )
    return value


def checked_show_details(value: bool) -> bool:
    """Require an explicit boolean choice for expanded report metadata."""
    if not isinstance(value, bool):
        raise TypeError(
            Declared("show_details must be a bool", _WHERE_SHOW_CALL).refusal(
                found_text(value)
            )
        )
    return value


def theme_tokens(theme: str) -> PlotTheme:
    """Resolve the supported theme into the shared figure color palette."""
    return _THEMES[checked_theme(theme)]


def fmt(value: Any) -> str:
    """Format readable numerical card values while preserving unavailable observations."""
    if value is None:
        return "unavailable"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def fmt_seconds(value: Any) -> str:
    """Format elapsed seconds as seconds, or minutes for durations of at least 120 seconds."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "unavailable"
    seconds = float(value)
    if seconds >= 120:
        return f"{seconds / 60:.2f} min"
    return f"{seconds:.3g} s"


def _positive_or_none(values: Sequence[float | None]) -> list[float | None]:
    """Retain positive values for logarithmic plots and mask other observations."""
    return [None if value is None or value <= 0 else value for value in values]


def fmt_mb(value: Any) -> str:
    """Format recorded memory with the report's MiB/GiB labels and 1024 scaling."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "unavailable"
    mb = float(value)
    if mb >= 1024:
        return f"{mb / 1024:.2f} GiB"
    return f"{mb:.3g} MiB"


def mesh_summary_html(
    summary: MeshSummary, *, card_html: Callable[[str, Any], str]
) -> str:
    """Keep the meshing record (recipe, mesher, quality) distinct from native solver measurements."""
    meshing = summary["meshing"]
    # The status is "recorded" exactly when the manifest has a meshing record.
    if summary["status"] == "not_recorded" or meshing is None:
        return "<section><h4>Geometry mesh</h4><p>Mesh observations were not recorded in this manifest.</p></section>"
    stats, recipe = meshing["statistics"], meshing["recipe"]
    items = "".join(
        card_html(label, value) for label, value in _mesh_cards(summary, meshing)
    )
    rows = _region_rows(stats["physical_regions"])
    header = "".join(html_cell("th", label) for label in _REGION_COLUMNS)
    types = ", ".join(
        f"{record['name']}: {record['count']}" for record in stats["element_types"]
    )
    parameters = ", ".join(
        f"{key}={value}" for key, value in recipe["parameters"].items()
    )
    return (
        "<section><h4>Geometry mesh</h4>"
        f'<div style="display:flex;flex-wrap:wrap">{items}</div>'
        "<p>The ND estimate uses the configured FEM order and tetrahedral primary-corner topology before boundary constraints; it is not actual solver DOF. Electrostatic H1 estimation is unavailable. Quality is measured on the linear mesh, before any elevation to the geometry order.</p>"
        "<details><summary>Physical regions and mesh discretization</summary>"
        f"<p>Gmsh {html.escape(str(meshing['gmsh_version']))}. {html.escape(types)}.</p>"
        f"<p>Recipe {html.escape(recipe['name'])} ({html.escape(str(recipe['version']))}): {html.escape(parameters or 'no parameters')}.</p>"
        "<p>Edge statistics count unique PRIMARY CORNER CHORDS within each region, not curved arc lengths. Point regions have no edges.</p>"
        f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        "<p>Full controls, repair policy, the quality report hash and the provenance remain available in mesh_summary() and report data.</p>"
        "</details></section>"
    )


def _mesh_cards(summary: MeshSummary, meshing: Mapping[str, Any]) -> list[Card]:
    """The (label, value) cards of a recorded mesh: recipe, orders, sizes, algorithms, quality and repair."""
    estimate = summary["dof_estimate"]
    stats, mesher = meshing["statistics"], meshing["mesher"]
    linear = meshing["linear_mesh"]
    recipe, budgets = meshing["recipe"], meshing["budgets"]
    return [
        ("Sizing recipe", f"{recipe['name']} ({recipe['version']})"),
        (
            "Geometry / FEM order",
            f"{mesher['geometry_order']} / {fmt(summary['finite_element_order'])}",
        ),
        (
            "Native nodes / elements",
            f"{stats['node_count']} / {stats['element_count']}",
        ),
        (
            "3D / 2D algorithm",
            f"{mesher['algorithm_3d']} / {fmt(mesher['algorithm_2d'] or 'Gmsh default')}",
        ),
        (
            "HighOrder optimization",
            "applied"
            if mesher["high_order_optimize"] and mesher["geometry_order"] > 1
            else "not applied",
        ),
        (
            "Quality threshold (min SICN)",
            f"{fmt(meshing['threshold'])} ({meshing['quality_measure']})",
        ),
        (
            "Min SICN / elements below threshold",
            f"{fmt(linear['min_quality'])} / {linear['bad_count']}",
        ),
        (
            "Repair loop",
            f"{meshing['stop']} after {meshing['rounds']} of {budgets['max_rounds']} rounds",
        ),
        (
            "Tetrahedra / budget",
            f"{linear['tetrahedra']} / {budgets['max_tetrahedra']}",
        ),
        ("ND topological DOF estimate", fmt(estimate.get("value"))),
    ]


_REGION_COLUMNS = (
    "Region",
    "Dim",
    "Elements",
    "Gmsh type: count",
    "Edges",
    "Min",
    "Mean",
    "Max",
    "Unit",
)


def _region_rows(regions: Sequence[Mapping[str, Any]]) -> list[str]:
    """One table row per physical region: its element counts and its corner-chord edge statistics."""
    rows = []
    for region in regions:
        chords = region.get("corner_chord_edge_lengths")
        values = [
            region["name"],
            region["dimension"],
            region["element_count"],
            ", ".join(
                f"{code}: {count}" for code, count in region["element_types"].items()
            ),
        ]
        values.extend(
            [
                chords["count"],
                *(fmt(chords[key]) for key in ("minimum", "mean", "maximum")),
                chords["unit"],
            ]
            if chords is not None
            else ["not recorded"] * 5
        )
        rows.append(
            "<tr>" + "".join(html_cell("td", str(value)) for value in values) + "</tr>"
        )
    return rows
