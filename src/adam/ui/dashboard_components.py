"""Small, reusable HTML components for the research dashboard."""

from base64 import b64encode
from html import escape
from math import ceil, cos, floor, log10, pi, sin
from adam.ui.dashboard_data import number

GOLD, GREEN, BLUE = "#d8c477", "#76bb90", "#8ba6bf"
COLORS = (GOLD, GREEN, BLUE)
ICONS = {
    "table": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 9h18M10 9v11M3 14h18"/>',
    "growth": '<path d="m3 17 7-7 4 4 7-10m-7 0h7v7"/>',
    "percent": '<circle cx="7" cy="7" r="3"/><circle cx="17" cy="17" r="3"/><path d="M4 20 20 4"/>',
    "bars": '<path d="M3 21h19M6 17v-6m5 6V7m5 10V3m5 14V9"/>',
    "layers": '<path d="m12 3 10 6-10 6L2 9zM2 13l10 6 10-6M2 17l10 6 10-6"/>',
    "calculator": '<rect x="5" y="3" width="14" height="18" rx="2"/><path d="M8 7h8M8 11h1m6 0h1m-8 4h1m6 0h1m-8 4h1m6 0h1"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="m10 3-.8 3-2.7 1-2.8-1.1L2 9l2.2 2-.1 2.8L2 16l2 3 2.8-1.1 2.7 1 1 3h4l1-3 2.6-1 2.8 1.1 2-3-2.1-2.2-.1-2.8L22 9l-1.7-3.1L17.5 7l-2.7-1-.8-3z"/>',
    "pie": '<path d="M12 2v10h10A10 10 0 0 0 12 2zM9 3a10 10 0 1 0 12 12H9z"/>',
    "shield": '<path d="M12 3 3 7v5c0 5 4 8 9 10 5-2 9-5 9-10V7z"/>',
    "shield_check": '<path d="M12 3 3 7v5c0 5 4 8 9 10 5-2 9-5 9-10V7zM8 12l3 3 5-6"/>',
    "globe": '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"/>',
    "document": '<path d="M5 3h10l4 4v14H5zM14 3v5h5M8 12h8M8 16h8"/>',
    "database": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14a8 3 0 0 0 16 0V5M4 12a8 3 0 0 0 16 0"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-8h.1"/>',
}


def _image(svg, cls, alt):
    encoded = b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img class="{cls}" alt="{escape(alt, quote=True)}" src="data:image/svg+xml;base64,{encoded}">'


def card(title, icon, body, extra=""):
    """Build a styled, accessible card using existing ADAM CSS."""
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
           'stroke="#e8edf2" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">'
           + ICONS[icon] + '</svg>')
    return (f'<section class="adam-card adam-detail-card {extra}">'
            f'<h2 class="adam-card-title">{_image(svg, "adam-icon", "")}{escape(title)}</h2>'
            f'{body}</section>')


def grid(cards, layout="two"):
    return '<div class="adam-detail-grid adam-grid-' + layout + '">' + "".join(cards) + '</div>'


def paragraph(value, cls=""):
    return f'<p class="{cls}">{escape(str(value))}</p>'


def bullets(values, fallback, green=False):
    items = [str(value).strip() for value in values if isinstance(value, str) and value.strip()]
    if not items:
        return paragraph(fallback, "adam-detail-muted")
    return ('<ul class="adam-bullets' + (' adam-mitigations' if green else '') + '">'
            + "".join(f'<li>{escape(value)}</li>' for value in items) + '</ul>')


def fmt_money(value, currency="", compact=True):
    n = number(value)
    if n is None:
        return "N/A"
    if compact:
        for unit, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
            if abs(n) >= unit:
                return f"{currency} {n / unit:,.1f}{suffix}".strip()
    return f"{currency} {n:,.2f}".strip()


def fmt_pct(value, signed=False):
    n = number(value)
    return "N/A" if n is None else format(n, "+.1f" if signed else ".1f") + "%"


def fmt_ratio(value):
    n = number(value)
    return "N/A" if n is None else f"{n:.2f}×"


def metric_table(rows, emphasize_last=False):
    markup = ['<table class="adam-metrics adam-detail-metrics"><tbody>']
    for index, (label, value) in enumerate(rows):
        cls = ' class="adam-emphasis"' if emphasize_last and index == len(rows) - 1 else ""
        status = ' class="adam-na"' if value == "N/A" else ""
        markup.append(f"<tr{cls}><td>{escape(label)}</td><td{status}>{escape(str(value))}</td></tr>")
    return "".join(markup) + "</tbody></table>"


def data_table(headers, rows, links=False, signed_last=False):
    """Render a compact table; only callers may construct trusted link markup."""
    markup = ['<div class="adam-table-scroll"><table class="adam-detail-table"><thead><tr>']
    markup.extend(f"<th scope=\"col\">{escape(str(header))}</th>" for header in headers)
    markup.append("</tr></thead><tbody>")
    for row in rows:
        markup.append("<tr>")
        for index, value in enumerate(row):
            if links and index == len(row) - 1:
                markup.append(f"<td>{value}</td>")
            else:
                text = str(value)
                color = ""
                if signed_last and index == len(row) - 1:
                    color = (' class="adam-positive"' if text.startswith("+") else
                             ' class="adam-negative"' if text.startswith("-") else "")
                if text == "N/A":
                    color = ' class="adam-na"'
                markup.append(f"<td{color}>{escape(text)}</td>")
        markup.append("</tr>")
    return "".join(markup) + "</tbody></table></div>"


def link(url, label):
    if not url:
        return "N/A"
    return f'<a href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{escape(label)} ↗</a>'


def _legend(series, colors=COLORS):
    return '<div class="adam-detail-legend">' + "".join(
        f'<span><i style="background:{color}"></i>{escape(name)}</span>'
        for (name, _), color in zip(series, colors)
    ) + "</div>"


def _bar_label(value):
    """Use one decimal in the chart unit, without rounding small nonzero values to zero."""
    return f"{value:.2g}" if 0 < abs(value) < .05 else f"{value:,.1f}"


def chart(labels, series, unit, *, line=False, height=235, legend_last=False):
    """Draw deterministic charts with zero baseline, gaps and negative values."""
    series = [(name, [number(v) for v in values]) for name, values in series]
    if not labels or not any(v is not None for _, values in series for v in values):
        return paragraph("No recorded observations for this chart.", "adam-detail-muted")
    if any(len(values) != len(labels) for _, values in series):
        raise ValueError("Chart data must align with its period labels.")
    observed = [v for _, values in series for v in values if v is not None]
    low, high = min(0, *observed), max(0, *observed)
    if low == high:
        high = low + 1
    span = high - low
    # Round axes to readable ticks while keeping zero and all observed points.
    raw = span / 4
    magnitude = 10 ** floor(log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw)
    low, high = floor(low / step) * step, ceil(high / step) * step
    if low == high:
        high += step
    # Give dense grouped charts the available card width. Keep line charts unchanged.
    width = max(460, 63 * len(labels) + 60) if not line and len(series) > 1 else 460
    left, right = 49, width - 14
    plot_width = right - left
    group = plot_width / len(labels)
    bar = min(54, group * .72 / len(series))
    separation = min(60, group * .88 / len(series))
    font_size = 11
    # Reserve room for the longest label. Rotate dense labels rather than shrinking
    # them to illegibility or allowing adjacent series' labels to overlap.
    label_width = max(len(_bar_label(v)) for v in observed) * font_size * .58
    rotated = not line and label_width > (separation if len(series) > 1 else group) - 2
    label_depth = ceil(label_width) if rotated else font_size
    top = 15 if line else max(15, label_depth + 7)
    bottom = height - 31
    if not line and low < 0:
        bottom -= label_depth + 4
    plot_height = bottom - top
    annotations = []
    def y(v):
        return top + (high - v) / (high - low) * plot_height
    baseline = y(0)
    def x(i):
        return left + (i + .5) * plot_width / len(labels)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
             'font-family="Arial,sans-serif" font-size="12" fill="#cbd4dd">']
    for i in range(round((high-low)/step) + 1):
        tick = low + i * step
        pos = y(tick)
        tick_label = f"{tick:,.2f}".rstrip("0").rstrip(".") if abs(tick) < 100 else f"{tick:,.0f}"
        if abs(tick) < 1e-12:
            tick_label = "0"
        parts.append(f'<path d="M{left} {pos:.2f}H{right}" stroke="#2b3844" stroke-width=".8"/>'
                     f'<text x="{left-6}" y="{pos+4:.2f}" text-anchor="end">{tick_label}</text>')
    parts.append(f'<path d="M{left} {baseline:.2f}H{right}" stroke="#9eacb9" stroke-width=".8"/>')
    for index, label in enumerate(labels):
        if len(labels) <= 10 or index % ceil(len(labels)/8) == 0 or index == len(labels)-1:
            parts.append(f'<text x="{x(index):.2f}" y="{height-9}" text-anchor="middle" '
                         f'font-size="{10 if len(labels)>7 else 11}">{escape(str(label))}</text>')
    for series_index, (name, values) in enumerate(series):
        color = COLORS[series_index % len(COLORS)]
        if line:
            path = []
            for index, value in enumerate(values):
                if value is None:
                    if path:
                        parts.append(f'<path d="{" ".join(path)}" fill="none" stroke="{color}" stroke-width="2.4"/>')
                        path = []
                    continue
                path.append(f'{"L" if path else "M"}{x(index):.2f} {y(value):.2f}')
                parts.append(f'<circle cx="{x(index):.2f}" cy="{y(value):.2f}" r="3.7" fill="{color}"/>')
            if path:
                parts.append(f'<path d="{" ".join(path)}" fill="none" stroke="{color}" stroke-width="2.4"/>')
        else:
            for index, value in enumerate(values):
                if value is None:
                    continue
                center = x(index) + (series_index - (len(series)-1)/2)*separation
                end_y = y(value)
                parts.append(f'<rect x="{center-bar/2:.2f}" y="{min(end_y,baseline):.2f}" '
                             f'width="{max(1,bar-1):.2f}" height="{abs(end_y-baseline):.2f}" fill="{color}"/>')
                text = escape(_bar_label(value))
                if rotated:
                    label_y = end_y - 4 if value >= 0 else end_y + 4
                    anchor = "start" if value >= 0 else "end"
                    annotations.append(
                        f'<text class="adam-chart-value" x="0" y="0" '
                        f'transform="translate({center:.2f} {label_y:.2f}) rotate(-90)" '
                        f'dominant-baseline="central" text-anchor="{anchor}" '
                        f'font-size="{font_size}" fill="#edf1f5">{text}</text>'
                    )
                else:
                    label_y = end_y - 4 if value >= 0 else end_y + font_size + 3
                    annotations.append(
                        f'<text class="adam-chart-value" x="{center:.2f}" y="{label_y:.2f}" '
                        f'font-size="{font_size}" text-anchor="middle" fill="#edf1f5">{text}</text>'
                    )
    parts.extend(annotations)
    parts.append('</svg>')
    alt = unit + "; " + "; ".join(name + ": " + ", ".join(
        f"{label} {value:,.2f}" if value is not None else f"{label} unavailable"
        for label, value in zip(labels, values)) for name, values in series)
    legend = [(f"{name} · {fmt_pct(values[-1])}", values) for name, values in series] if legend_last else [
        (name if any(v is not None for v in values) else f"{name} · N/A", values)
        for name, values in series
    ]
    return (f'<div class="adam-detail-chart-caption"><span>{escape(unit)}</span>{_legend(legend)}</div>'
            + _image("".join(parts), "adam-detail-chart", alt))


def _ring_sectors(values, colors, *, outer=79.5, inner=50.5):
    """Draw exact annular sectors, without stroke-dash seams or wraparound."""
    total = sum(values)
    if total <= 0 or any(value < 0 for value in values):
        return []
    positive = [(value, colors[i % len(colors)]) for i, value in enumerate(values) if value > 0]
    if len(positive) == 1:
        return [f'<circle cx="100" cy="100" r="{(outer + inner)/2}" fill="none" '
                f'stroke="{positive[0][1]}" stroke-width="{outer-inner}"/>']

    def point(radius, angle):
        return f"{100 + radius*cos(angle):.8f} {100 + radius*sin(angle):.8f}"

    parts = []
    accumulated = 0.0
    start = -pi/2
    for index, (value, color) in enumerate(positive):
        accumulated += value
        end = 3*pi/2 if index == len(positive)-1 else -pi/2 + 2*pi*accumulated/total
        large = int(end - start > pi)
        parts.append(
            f'<path fill="{color}" d="M {point(outer, start)} '
            f'A {outer} {outer} 0 {large} 1 {point(outer, end)} '
            f'L {point(inner, end)} A {inner} {inner} 0 {large} 0 {point(inner, start)} Z"/>'
        )
        start = end
    return parts


def donut(values, center_label, center_value):
    values = [(name, number(value)) for name, value in values]
    if not values or any(v is None or v < 0 for _, v in values):
        return paragraph("No reconciled valuation components were recorded.", "adam-detail-muted")
    total = sum(v for _, v in values)
    if total <= 0:
        return paragraph("No reconciled valuation components were recorded.", "adam-detail-muted")
    colors = (GOLD, BLUE, GREEN)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200" '
             'font-family="Arial,sans-serif">']
    parts.extend(_ring_sectors([v for _, v in values], colors))
    legend = []
    for index, (name, value) in enumerate(values):
        color = colors[index % len(colors)]
        portion = value / total
        legend.append(f'<div><i style="background:{color}"></i><span>{escape(name)}</span>'
                      f'<strong>{portion*100:.1f}%</strong></div>')
    parts.append(f'<text x="100" y="89" text-anchor="middle" font-size="12" fill="#cbd4dd">{escape(center_label)}</text>'
                 f'<text x="100" y="110" text-anchor="middle" font-size="15" font-weight="bold" fill="#eef2f6">'
                 f'{escape(center_value)}</text></svg>')
    return ('<div class="adam-detail-donut">' + _image("".join(parts), "adam-detail-donut-img", center_label)
            + '<div class="adam-detail-donut-legend">' + "".join(legend) + "</div></div>")

def _growth_chart(values):
    series = [(end, value / 1e9) for end, value in values[-10:]]
    low = min(0.0, *(n for _, n in series))
    high = max(0.0, *(n for _, n in series))
    if low == high:
        high = low + 1
    span = high - low
    top, height = 16, 120
    baseline = top + high / span * height
    step = 310 / len(series)
    width = min(52, step * .7)
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" class="adam-growth-chart" width="704" height="320" viewBox="0 0 352 160" role="img" aria-label="Historical growth, billions">',
        '<defs><linearGradient id="adam-bar" x1="0%" y1="0%" x2="0%" y2="100%">'
        '<stop offset="0%" stop-color="#ead48a"/><stop offset="100%" stop-color="#a78b43"/></linearGradient></defs>',
    ]
    for index in range(5):
        value = high - span * index / 4
        y = top + height * index / 4
        elements.append(f'<path d="M34 {y:.2f}H346" stroke="#2a3540" stroke-width=".65"/>')
        elements.append(f'<text fill="#cbd4dd" font-family="Arial, sans-serif" font-size="10" x="30" y="{y+4:.2f}" text-anchor="end">{value:.1f}</text>')
    elements.append(f'<path d="M34 {baseline:.2f}H346" fill="none" stroke="#a9b5c1" stroke-width=".8"/>')
    for index, (end, value) in enumerate(series):
        center = 35 + (index + .5) * step
        y = top + (high - value) / span * height
        elements.append(f'<rect x="{center-width/2:.2f}" y="{min(y,baseline):.2f}" width="{width:.2f}" height="{abs(y-baseline):.2f}" fill="url(#adam-bar)"/>')
        elements.append(f'<text fill="#cbd4dd" font-family="Arial, sans-serif" font-size="10" x="{center:.2f}" y="153" text-anchor="middle">{escape(end[:4])}</text>')
        label = _bar_label(value)
        font_size = min(10, (step - 2) / max(1, len(label) * .62))
        label_y = max(10, min(145, y - 4 if value >= 0 else y + 12))
        elements.append(f'<text fill="#f0f3f5" font-family="Arial, sans-serif" font-size="{font_size:.2f}" font-weight="600" class="adam-chart-value" x="{center:.2f}" y="{label_y:.2f}" text-anchor="middle">{label}</text>')
    elements.append("</svg>")
    return "".join(elements)
