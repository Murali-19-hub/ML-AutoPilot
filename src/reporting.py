"""Downloadable HTML/PDF report generation and model export helpers."""

from datetime import datetime
from html import escape
import io
import pandas as pd


def has_reportlab() -> bool:
    """Check whether reportlab is available for native PDF export."""
    try:
        import reportlab  # noqa: F401
        return True
    except ImportError:
        return False


def build_pdf_report(meta_lines: list[str], leaderboard: pd.DataFrame) -> bytes:
    """Generate a PDF summary report using reportlab."""
    from xml.sax.saxutils import escape as xml_escape
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    styles = getSampleStyleSheet()
    rows = [list(leaderboard.columns)] + leaderboard.round(4).astype(str).values.tolist()
    table = Table(rows)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ]
        )
    )
    elements = [Paragraph("ML AutoPilot — Experiment Report", styles["Title"]), Spacer(1, 10)]
    elements += [Paragraph(xml_escape(line), styles["Normal"]) for line in meta_lines]
    elements += [Spacer(1, 14), table]
    SimpleDocTemplate(buf).build(elements)
    return buf.getvalue()


def build_html_report(
    dataset_name: str,
    target: str,
    problem_type: str,
    best_model: str,
    metrics: dict[str, str],
    leaderboard: pd.DataFrame,
    best_params: dict | None = None,
) -> bytes:
    """Build a polished, self-contained HTML performance report (zero external dependencies)."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    metric_cards = "".join(
        f'<div class="mcard"><div class="mlabel">{escape(k)}</div><div class="mval">{escape(v)}</div></div>'
        for k, v in metrics.items()
    )
    headers = "".join(f"<th>{escape(str(c))}</th>" for c in leaderboard.columns)
    rows_html = ""
    for _, row in leaderboard.round(4).iterrows():
        cells = "".join(f"<td>{escape(str(v))}</td>" for v in row.values)
        rows_html += f"<tr>{cells}</tr>"

    params_block = (
        f"<p><strong>Tuned Parameters:</strong> <code>{escape(str(best_params))}</code></p>"
        if best_params
        else ""
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ML AutoPilot Report — {escape(dataset_name)}</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #f3f6fb; color: #0f172a; margin: 0; padding: 36px; }}
  .wrap {{ max-width: 960px; margin: 0 auto; background: #fff; border-radius: 18px; padding: 32px 36px; box-shadow: 0 12px 32px rgba(15,23,42,.08); }}
  .banner {{ background: linear-gradient(120deg, #1e3a8a, #4338ca); color: #fff; padding: 24px 28px; border-radius: 14px; margin-bottom: 24px; }}
  .banner h1 {{ margin: 0 0 6px; font-size: 24px; }}
  .banner p {{ margin: 0; opacity: .9; font-size: 14px; }}
  .meta {{ display: flex; flex-wrap: wrap; gap: 18px; margin-bottom: 20px; font-size: 14px; color: #334155; }}
  .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px; margin-bottom: 24px; }}
  .mcard {{ background: #f8fafc; border: 1px solid #e2e8f0; border-top: 4px solid #2563eb; border-radius: 12px; padding: 14px; }}
  .mlabel {{ font-size: 12px; color: #64748b; font-weight: 600; }}
  .mval {{ font-size: 22px; font-weight: 800; color: #0f172a; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }}
  th {{ background: #1e3a8a; color: #fff; text-align: left; padding: 10px 12px; }}
  td {{ padding: 9px 12px; border-bottom: 1px solid #e2e8f0; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  code {{ background: #eef2ff; color: #3730a3; padding: 3px 8px; border-radius: 6px; }}
</style>
</head>
<body>
  <div class="wrap">
    <div class="banner">
      <h1>ML AutoPilot — Performance Report</h1>
      <p>Generated on {escape(timestamp)}</p>
    </div>
    <div class="meta">
      <div><strong>Dataset:</strong> {escape(dataset_name)}</div>
      <div><strong>Target:</strong> {escape(target)}</div>
      <div><strong>Task:</strong> {escape(problem_type)}</div>
      <div><strong>Selected Model:</strong> {escape(best_model)}</div>
    </div>
    {params_block}
    <h3>Evaluation Metrics</h3>
    <div class="metrics">{metric_cards}</div>
    <h3>Model Leaderboard</h3>
    <table><thead><tr>{headers}</tr></thead><tbody>{rows_html}</tbody></table>
  </div>
</body>
</html>"""
    return html.encode("utf-8")
