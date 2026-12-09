"""Aurora Glass visual theme, animated SVG artwork, and layout components."""

from html import escape
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

AURORA_THEME = {
    "dark": True,
    "bg": "#060913",
    "bg_mesh": (
        "radial-gradient(circle at 12% 18%, rgba(6, 182, 212, 0.16), transparent 36%), "
        "radial-gradient(circle at 86% 14%, rgba(139, 92, 246, 0.18), transparent 38%), "
        "radial-gradient(circle at 68% 82%, rgba(244, 63, 94, 0.12), transparent 40%)"
    ),
    "sidebar_bg": "linear-gradient(185deg, #070b18 0%, #0e1329 55%, #161130 100%)",
    "card": "rgba(15, 23, 42, 0.72)",
    "card_alt": "rgba(24, 34, 58, 0.78)",
    "ink": "#f1f5f9",
    "muted": "#94a3b8",
    "edge": "rgba(148, 163, 184, 0.18)",
    "accent": "#22d3ee",
    "accent2": "#a78bfa",
    "accent_grad": "linear-gradient(120deg, #06b6d4, #8b5cf6, #ec4899)",
    "btn_grad": "linear-gradient(95deg, #0891b2, #7c3aed)",
    "hero_bg": "linear-gradient(125deg, rgba(14, 24, 52, 0.92), rgba(38, 22, 72, 0.88), rgba(10, 42, 56, 0.9))",
    "hero_edge": "rgba(56, 189, 248, 0.28)",
    "hero_title": "#f8fafc",
    "hero_sub": "#cbd5e1",
    "success_bg": "rgba(16, 185, 129, 0.14)",
    "success_edge": "rgba(52, 211, 153, 0.42)",
    "success_ink": "#6ee7b7",
    "info_bg": "rgba(56, 189, 248, 0.10)",
    "info_edge": "rgba(56, 189, 248, 0.32)",
    "shadow": "0 16px 40px rgba(2, 6, 23, 0.55)",
    "palette": ["#22d3ee", "#a78bfa", "#fb7185", "#34d399", "#fbbf24", "#60a5fa"],
    "color_scale": "Tealgrn",
}

PALETTE = AURORA_THEME["palette"]


def get_active_palette(_theme_name: str | None = None) -> list[str]:
    """Return the Aurora Glass Plotly color sequence."""
    return PALETTE


def configure_plotly() -> None:
    """Register and activate the Aurora Glass Plotly chart template."""
    t = AURORA_THEME
    look = go.layout.Template(pio.templates["plotly_dark"])
    look.layout.update(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=t["palette"],
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", size=12.5, color=t["ink"]),
        title=dict(font=dict(family="Outfit, Plus Jakarta Sans, sans-serif", size=15.5, color=t["ink"])),
        bargap=0.14,
        xaxis=dict(gridcolor="rgba(148,163,184,0.14)", zerolinecolor="rgba(148,163,184,0.22)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.14)", zerolinecolor="rgba(148,163,184,0.22)"),
        hoverlabel=dict(bgcolor="#0f172a", font_color="#ffffff", bordercolor=t["accent"]),
    )
    pio.templates["autopilot"] = look
    px.defaults.template = "autopilot"
    px.defaults.color_discrete_sequence = t["palette"]
    px.defaults.color_continuous_scale = t["color_scale"]


def render_chart(target, fig: go.Figure, height: int | None = None) -> None:
    """Render a Plotly figure with uniform styling and smooth transitions."""
    if height is not None:
        fig.update_layout(height=height)
    fig.update_layout(template="autopilot", transition_duration=550, transition_easing="cubic-in-out")
    target.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False})


def inject_css() -> None:
    """Inject the Aurora Glass stylesheet with unified tile geometry and animations."""
    t = AURORA_THEME
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

        html, body, .stApp {{
            font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
            color: {t['ink']};
        }}
        .stApp {{
            background-color: {t['bg']} !important;
            background-image: {t['bg_mesh']} !important;
            background-size: 135% 135% !important;
            background-attachment: fixed !important;
            animation: meshDrift 18s ease-in-out infinite alternate;
        }}
        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}
        [data-testid="stToolbar"] {{
            visibility: hidden;
        }}
        [data-testid="stMainBlockContainer"] {{
            max-width: 1300px;
            padding-top: 1rem;
            padding-bottom: 3.2rem;
        }}
        [data-testid="stMain"] :is(h1, h2, h3, h4, p, label, summary, span, div) {{
            color: {t['ink']};
        }}
        [data-testid="stCaptionContainer"] p {{
            color: {t['muted']} !important;
        }}
        code {{
            font-family: 'JetBrains Mono', monospace !important;
        }}

        /* Sidebar Pipeline Rail */
        [data-testid="stSidebar"] {{
            background: {t['sidebar_bg']} !important;
            border-right: 1px solid rgba(255, 255, 255, 0.09);
        }}
        [data-testid="stSidebar"] * {{
            color: #e2e8f0;
        }}

        .sb-brand {{
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 4px 2px 14px 2px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
            margin-bottom: 14px;
        }}
        .sb-orb {{
            width: 44px;
            height: 44px;
            border-radius: 14px;
            background: {t['accent_grad']};
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 0 22px rgba(56, 189, 248, 0.35);
            flex-shrink: 0;
            animation: pulseGlow 3.6s ease-in-out infinite;
        }}
        .sb-title {{
            font-family: 'Outfit', sans-serif;
            font-size: 1.2rem;
            font-weight: 800;
            color: #ffffff !important;
            letter-spacing: -0.01em;
            line-height: 1.15;
        }}
        .sb-sub {{
            font-size: 0.7rem;
            color: #94a3b8 !important;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin-top: 2px;
        }}
        .sb-prog-wrap {{
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 14px;
            padding: 11px 13px;
            margin-bottom: 16px;
        }}
        .sb-prog-top {{
            display: flex;
            justify-content: space-between;
            font-size: 0.74rem;
            font-weight: 700;
            color: #cbd5e1 !important;
            margin-bottom: 7px;
        }}
        .sb-prog-pct {{
            font-family: 'JetBrains Mono', monospace;
            color: {t['accent']} !important;
        }}
        .sb-prog-bar {{
            height: 6px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.12);
            overflow: hidden;
        }}
        .sb-prog-fill {{
            height: 100%;
            border-radius: 999px;
            background: {t['accent_grad']};
            background-size: 200% 100%;
            transition: width 0.55s cubic-bezier(0.22, 1, 0.36, 1);
            animation: gradientFlow 3.5s linear infinite;
        }}

        .sb-step {{
            display: flex;
            align-items: flex-start;
            gap: 12px;
            min-height: 52px;
            position: relative;
            padding: 4px 6px;
            border-radius: 10px;
            transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1), background 0.2s ease;
        }}
        .sb-step:hover {{
            background: rgba(255, 255, 255, 0.06);
            transform: translateX(4px);
        }}
        .sb-step:not(.last)::before {{
            content: "";
            position: absolute;
            left: 19px;
            top: 31px;
            bottom: -4px;
            width: 2px;
            background: rgba(148, 163, 184, 0.24);
        }}
        .sb-step.done:not(.last)::before {{
            background: linear-gradient(180deg, #22c55e, {t['accent']});
        }}
        .sb-dot {{
            width: 28px;
            height: 28px;
            border-radius: 50%;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            font-weight: 700;
            color: #ffffff !important;
            flex-shrink: 0;
            z-index: 1;
        }}
        .sb-dot.done {{
            background: linear-gradient(135deg, #10b981, #059669);
            box-shadow: 0 3px 12px rgba(16, 185, 129, 0.35);
        }}
        .sb-dot.active {{
            position: relative;
            background: {t['btn_grad']};
            box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.28);
        }}
        .sb-dot.active::after {{
            content: "";
            position: absolute;
            inset: -3px;
            border-radius: 50%;
            border: 2px solid {t['accent']};
            animation: sonarPulse 2.1s cubic-bezier(0.22, 1, 0.36, 1) infinite;
        }}
        .sb-dot.todo {{
            background: rgba(255, 255, 255, 0.08);
            color: #94a3b8 !important;
            border: 1px solid rgba(255, 255, 255, 0.14);
        }}
        .sb-step-name {{
            font-size: 0.85rem;
            font-weight: 700;
            color: #f8fafc !important;
            line-height: 1.25;
        }}
        .sb-step-sub {{
            font-size: 0.72rem;
            color: #94a3b8 !important;
            margin-top: 2px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            max-width: 175px;
        }}

        /* Top Brand Bar */
        .top-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            padding: 2px 2px 10px 2px;
        }}
        .top-brand-left {{
            display: flex;
            align-items: center;
            gap: 14px;
        }}
        .top-icon {{
            width: 50px;
            height: 50px;
            border-radius: 14px;
            background: {t['accent_grad']};
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 10px 24px rgba(0, 0, 0, 0.24);
            flex-shrink: 0;
            transition: transform 0.35s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.3s ease;
        }}
        .top-icon:hover {{
            transform: rotate(10deg) scale(1.07);
            box-shadow: 0 12px 28px rgba(56, 189, 248, 0.35);
        }}
        .top-kicker {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: {t['accent']} !important;
        }}
        .top-title {{
            font-family: 'Outfit', sans-serif;
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            color: {t['ink']};
            line-height: 1.1;
        }}
        .top-sub {{
            font-size: 0.88rem;
            color: {t['muted']} !important;
            margin-top: 2px;
        }}
        .top-badge {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            font-weight: 700;
            padding: 7px 14px;
            border-radius: 999px;
            background: {t['card']};
            border: 1px solid {t['edge']};
            color: {t['accent']} !important;
            backdrop-filter: blur(12px);
            white-space: nowrap;
        }}

        /* Hero Banner */
        .hero-banner {{
            position: relative;
            overflow: hidden;
            background: {t['hero_bg']};
            border: 1px solid {t['hero_edge']};
            border-radius: 20px;
            padding: 20px 26px;
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 24px;
            box-shadow: {t['shadow']};
            backdrop-filter: blur(18px);
            animation: riseIn 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
        }}
        .hero-banner::before {{
            content: "";
            position: absolute;
            top: -50%;
            left: -40%;
            width: 35%;
            height: 200%;
            background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.08), transparent);
            transform: rotate(22deg);
            transition: left 0.85s ease;
            pointer-events: none;
        }}
        .hero-banner:hover::before {{
            left: 120%;
        }}
        .hero-banner::after {{
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: {t['accent_grad']};
            background-size: 200% 100%;
            animation: gradientFlow 5s linear infinite;
        }}
        .hero-svg {{
            flex-shrink: 0;
            animation: floatSlow 4.8s ease-in-out infinite;
        }}
        .synapse-line {{
            stroke-dasharray: 6 5;
            animation: synapseFlow 1.8s linear infinite;
        }}
        .pulse-ring {{
            transform-origin: 78px 31px;
            animation: ringExpand 2.4s ease-out infinite;
        }}
        .hero-left {{
            display: flex;
            align-items: center;
            gap: 22px;
        }}
        .hero-h {{
            font-family: 'Outfit', sans-serif;
            font-size: 1.48rem;
            font-weight: 800;
            color: {t['hero_title']} !important;
            letter-spacing: -0.02em;
            margin-bottom: 4px;
        }}
        .hero-p {{
            font-size: 0.91rem;
            color: {t['hero_sub']} !important;
            margin: 0;
        }}
        .hero-chips {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            justify-content: flex-end;
        }}
        .hero-chip {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            font-weight: 700;
            padding: 6px 13px;
            border-radius: 999px;
            background: {t['card']};
            border: 1px solid {t['edge']};
            color: {t['ink']} !important;
            white-space: nowrap;
            transition: transform 0.2s cubic-bezier(0.34, 1.56, 0.64, 1), border-color 0.2s ease;
        }}
        .hero-chip:hover {{
            transform: translateY(-2px) scale(1.04);
            border-color: {t['accent']};
        }}

        /* Telemetry KPI Strip — symmetrical 4-card grid */
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 14px;
            margin: 4px 0 14px 0;
        }}
        .kpi-tile {{
            background: {t['card']};
            border: 1px solid {t['edge']};
            border-radius: 18px;
            padding: 15px 18px;
            min-height: 106px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            backdrop-filter: blur(16px);
            box-shadow: {t['shadow']};
            position: relative;
            overflow: hidden;
            transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease, box-shadow 0.25s ease;
            animation: riseIn 0.48s cubic-bezier(0.22, 1, 0.36, 1) both;
        }}
        .kpi-tile::before {{
            content: "";
            position: absolute;
            top: 0;
            left: 16px;
            right: 16px;
            height: 2px;
            border-radius: 999px;
            background: {t['accent_grad']};
            opacity: 0.85;
        }}
        .kpi-tile:nth-child(1) {{ animation-delay: 0.04s; }}
        .kpi-tile:nth-child(2) {{ animation-delay: 0.11s; }}
        .kpi-tile:nth-child(3) {{ animation-delay: 0.18s; }}
        .kpi-tile:nth-child(4) {{ animation-delay: 0.25s; }}
        .kpi-tile:hover {{
            transform: translateY(-4px) scale(1.015);
            border-color: {t['accent']};
            box-shadow: 0 18px 36px rgba(2, 6, 23, 0.55);
        }}
        .kpi-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }}
        .kpi-label {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {t['muted']} !important;
        }}
        .kpi-badge {{
            width: 26px;
            height: 26px;
            border-radius: 8px;
            background: rgba(34, 211, 238, 0.12);
            border: 1px solid rgba(34, 211, 238, 0.25);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 0.8rem;
            flex-shrink: 0;
        }}
        .kpi-val {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.38rem;
            font-weight: 700;
            color: {t['ink']} !important;
            margin-top: 6px;
            line-height: 1.15;
        }}
        .kpi-note {{
            font-size: 0.75rem;
            color: {t['accent']} !important;
            margin-top: 4px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}

        /* Glass Cards */
        [class*="st-key-card"] {{
            background: {t['card']};
            border: 1px solid {t['edge']};
            border-radius: 18px;
            padding: 22px 24px;
            backdrop-filter: blur(16px);
            box-shadow: {t['shadow']};
            transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease, box-shadow 0.28s ease;
            animation: riseIn 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
        }}
        [class*="st-key-card"]:hover {{
            border-color: {t['accent']};
            transform: translateY(-2px);
        }}
        [class*="st-key-card"]:hover .step-pill {{
            transform: scale(1.1) rotate(-4deg);
        }}
        .card-head {{
            display: flex;
            align-items: center;
            gap: 11px;
            margin-bottom: 4px;
        }}
        .step-pill {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            min-width: 30px;
            height: 30px;
            padding: 0 8px;
            border-radius: 10px;
            background: {t['accent_grad']};
            color: #ffffff !important;
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            font-size: 0.82rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
            transition: transform 0.28s cubic-bezier(0.34, 1.56, 0.64, 1);
        }}
        .card-title {{
            font-family: 'Outfit', sans-serif;
            font-size: 1.14rem;
            font-weight: 700;
            color: {t['ink']} !important;
        }}
        .card-sub {{
            font-size: 0.84rem;
            color: {t['muted']} !important;
            margin-bottom: 14px;
        }}

        /* Status Boxes */
        .status-ok {{
            background: {t['success_bg']};
            border: 1px solid {t['success_edge']};
            border-radius: 14px;
            padding: 15px 18px;
            margin-top: 6px;
            animation: popIn 0.42s cubic-bezier(0.34, 1.56, 0.64, 1) both;
        }}
        .status-ok-head {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-family: 'Outfit', sans-serif;
            font-weight: 700;
            font-size: 1rem;
            color: {t['success_ink']} !important;
            margin-bottom: 6px;
        }}
        .status-ok-body {{
            font-size: 0.86rem;
            color: {t['ink']} !important;
            line-height: 1.55;
        }}
        .status-wait {{
            background: {t['info_bg']};
            border: 1px dashed {t['info_edge']};
            border-radius: 14px;
            padding: 16px 18px;
            font-size: 0.86rem;
            color: {t['muted']} !important;
        }}

        /* Pill Tabs */
        [role="tabpanel"] {{
            animation: tabSlide 0.36s cubic-bezier(0.22, 1, 0.36, 1) both;
        }}
        .st-key-phases [role="tablist"] {{
            gap: 10px;
            margin-bottom: 10px;
            border-bottom: none;
        }}
        .st-key-phases [role="tab"] {{
            background: {t['card']};
            border: 1px solid {t['edge']};
            border-radius: 999px;
            padding: 9px 22px;
            height: auto;
            font-weight: 700;
            backdrop-filter: blur(12px);
            transition: transform 0.22s cubic-bezier(0.34, 1.56, 0.64, 1), background 0.25s ease, box-shadow 0.25s ease;
        }}
        .st-key-phases [role="tab"]:hover {{
            transform: translateY(-2px);
        }}
        .st-key-phases [role="tab"][aria-selected="true"] {{
            background: {t['btn_grad']};
            border-color: transparent;
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.25);
        }}
        .st-key-phases [role="tab"][aria-selected="true"] p {{
            color: #ffffff !important;
        }}

        /* Buttons, Inputs & Metrics */
        [data-testid="stMain"] button[kind="primary"] {{
            position: relative;
            overflow: hidden;
            background: {t['btn_grad']};
            border: none;
            border-radius: 12px;
            font-weight: 700;
            box-shadow: 0 8px 20px rgba(0, 0, 0, 0.2);
            transition: transform 0.2s cubic-bezier(0.34, 1.56, 0.64, 1), filter 0.2s ease, box-shadow 0.2s ease;
        }}
        [data-testid="stMain"] button[kind="primary"]::before {{
            content: "";
            position: absolute;
            top: 0;
            left: -100%;
            width: 60%;
            height: 100%;
            background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.26), transparent);
            transform: skewX(-22deg);
            transition: left 0.55s ease;
        }}
        [data-testid="stMain"] button[kind="primary"]:hover::before {{
            left: 140%;
        }}
        [data-testid="stMain"] button[kind="primary"] p {{
            color: #ffffff !important;
        }}
        [data-testid="stMain"] button[kind="primary"]:hover {{
            transform: translateY(-2px);
            filter: brightness(1.08);
        }}
        [data-testid="stMain"] button[kind="primary"]:active {{
            transform: translateY(0) scale(0.98);
        }}
        [data-testid="stMain"] button[kind="secondary"] {{
            background: {t['card_alt']};
            border: 1px solid {t['edge']};
            border-radius: 12px;
            font-weight: 600;
            transition: transform 0.2s cubic-bezier(0.34, 1.56, 0.64, 1), border-color 0.2s ease;
        }}
        [data-testid="stMain"] button[kind="secondary"]:hover {{
            transform: translateY(-2px);
            border-color: {t['accent']};
        }}
        .st-key-auto button {{
            background: {t['accent_grad']} !important;
            background-size: 200% 200% !important;
            padding: 15px 22px !important;
            border-radius: 14px !important;
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.28) !important;
            animation: gradientFlow 5s ease infinite;
        }}
        .st-key-auto button p {{
            font-family: 'Outfit', sans-serif !important;
            font-size: 1.02rem !important;
            font-weight: 800 !important;
            letter-spacing: 0.02em;
        }}
        [data-testid="stMetric"] {{
            background: {t['card_alt']};
            border: 1px solid {t['edge']};
            border-top: 2px solid {t['accent']};
            border-radius: 14px;
            padding: 13px 15px;
            transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.22s ease;
        }}
        [data-testid="stMetric"]:hover {{
            transform: translateY(-3px);
            border-color: {t['accent2']};
        }}
        [data-testid="stMetricValue"] {{
            font-family: 'JetBrains Mono', monospace !important;
        }}
        [data-testid="stFileUploaderDropzone"] {{
            border-radius: 14px;
            border: 2px dashed {t['edge']};
            background: {t['card_alt']};
            transition: border-color 0.25s ease, transform 0.25s ease;
        }}
        [data-testid="stFileUploaderDropzone"]:hover {{
            border-color: {t['accent']};
            transform: scale(1.005);
        }}

        @keyframes riseIn {{
            from {{ opacity: 0; transform: translateY(14px) scale(0.99); }}
            to {{ opacity: 1; transform: translateY(0) scale(1); }}
        }}
        @keyframes tabSlide {{
            from {{ opacity: 0; transform: translateY(8px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes popIn {{
            from {{ opacity: 0; transform: scale(0.95); }}
            to {{ opacity: 1; transform: scale(1); }}
        }}
        @keyframes floatSlow {{
            0%, 100% {{ transform: translateY(0px); }}
            50% {{ transform: translateY(-5px); }}
        }}
        @keyframes synapseFlow {{
            to {{ stroke-dashoffset: -22; }}
        }}
        @keyframes ringExpand {{
            0% {{ transform: scale(1); opacity: 0.75; }}
            100% {{ transform: scale(1.95); opacity: 0; }}
        }}
        @keyframes sonarPulse {{
            0% {{ transform: scale(1); opacity: 0.85; }}
            100% {{ transform: scale(1.55); opacity: 0; }}
        }}
        @keyframes meshDrift {{
            0% {{ background-position: 0% 0%; }}
            100% {{ background-position: 100% 100%; }}
        }}
        @keyframes pulseGlow {{
            0%, 100% {{ box-shadow: 0 0 16px rgba(56, 189, 248, 0.3); }}
            50% {{ box-shadow: 0 0 28px rgba(167, 139, 250, 0.6); }}
        }}
        @keyframes gradientFlow {{
            0%, 100% {{ background-position: 0% 50%; }}
            50% {{ background-position: 100% 50%; }}
        }}
        @media (max-width: 900px) {{
            .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
            .hero-banner {{ flex-direction: column; align-items: flex-start; }}
            .top-header {{ flex-direction: column; align-items: flex-start; }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            * {{ animation: none !important; transition: none !important; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_top_header() -> None:
    """Render the full-width ML AutoPilot header with Aurora Glass badge."""
    st.markdown(
        """
        <div class="top-header">
            <div class="top-brand-left">
                <div class="top-icon">
                    <svg width="28" height="28" viewBox="0 0 24 24" fill="none">
                        <path d="M12 2L20 7V17L12 22L4 17V7L12 2Z" stroke="#ffffff" stroke-width="1.8" fill="rgba(255,255,255,0.14)"/>
                        <circle cx="12" cy="12" r="3" fill="#ffffff"/>
                        <path d="M12 2V9M12 15V22M4 7L9.5 10.5M20 7L14.5 10.5M4 17L9.5 13.5M20 17L14.5 13.5" stroke="rgba(255,255,255,0.75)" stroke-width="1.3"/>
                    </svg>
                </div>
                <div>
                    <div class="top-kicker">AutoML Workbench</div>
                    <div class="top-title">ML AutoPilot</div>
                    <div class="top-sub">Visual exploration, automated feature pipelines, hyperparameter search & live inference</div>
                </div>
            </div>
            <div class="top-badge">🌌 Aurora Glass</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero_banner(
    dataset_name: str | None = None,
    row_count: int | None = None,
    best_score_label: str | None = None,
) -> None:
    """Render the animated hero banner with neural-network SVG and live status chips."""
    chips = []
    if dataset_name:
        chips.append(f'<span class="hero-chip">📁 {escape(dataset_name)}</span>')
    if row_count is not None:
        chips.append(f'<span class="hero-chip">🔢 {row_count:,} rows</span>')
    if best_score_label:
        chips.append(f'<span class="hero-chip">🏆 {escape(best_score_label)}</span>')
    if not chips:
        chips.append('<span class="hero-chip">✨ Ready for CSV · Excel · Parquet · JSON</span>')

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-left">
                <svg class="hero-svg" width="96" height="64" viewBox="0 0 92 62" fill="none">
                    <path class="synapse-line" d="M19 16L40 12M19 16L40 31M19 46L40 31M19 46L40 50M52 12L71 31M52 31L71 31M52 50L71 31" stroke="rgba(148,163,184,0.75)" stroke-width="1.8" stroke-linecap="round"/>
                    <circle class="pulse-ring" cx="78" cy="31" r="8" stroke="#38bdf8" stroke-width="1.6" fill="none"/>
                    <circle cx="14" cy="16" r="5" fill="#22d3ee"/>
                    <circle cx="14" cy="46" r="5" fill="#a78bfa"/>
                    <circle cx="46" cy="12" r="5.5" fill="#34d399"/>
                    <circle cx="46" cy="31" r="6" fill="#f472b6"/>
                    <circle cx="46" cy="50" r="5.5" fill="#fbbf24"/>
                    <circle cx="78" cy="31" r="7" fill="#38bdf8"/>
                </svg>
                <div>
                    <div class="hero-h">From Raw Data to Tuned Intelligence</div>
                    <p class="hero-p">Explore distributions, build leak-free preprocessing pipelines, benchmark algorithms, and export ready-to-serve models.</p>
                </div>
            </div>
            <div class="hero-chips">{"".join(chips)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_telemetry_strip(tiles: list[tuple[str, str, str, str]]) -> None:
    """Render a 4-column glassmorphic KPI telemetry strip with icon badges."""
    cards = "".join(
        f'<div class="kpi-tile">'
        f'<div class="kpi-head"><span class="kpi-label">{escape(label)}</span>'
        f'<span class="kpi-badge">{escape(icon)}</span></div>'
        f'<div class="kpi-val">{escape(value)}</div>'
        f'<div class="kpi-note">{escape(note)}</div>'
        f"</div>"
        for icon, label, value, note in tiles
    )
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


def render_card_header(step_num: int | str, title: str, subtitle: str = "") -> None:
    """Render a styled numbered card title and subtitle."""
    st.markdown(
        f"""
        <div class="card-head">
            <span class="step-pill">{escape(str(step_num))}</span>
            <span class="card-title">{escape(title)}</span>
        </div>
        """
        + (f'<div class="card-sub">{escape(subtitle)}</div>' if subtitle else ""),
        unsafe_allow_html=True,
    )


def render_status_box(title: str, body_html: str, ready: bool = True) -> None:
    """Render a styled completion card or waiting placeholder."""
    if ready:
        st.markdown(
            f"""
            <div class="status-ok">
                <div class="status-ok-head"><span>✦</span><span>{escape(title)}</span></div>
                <div class="status-ok-body">{body_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="status-wait"><strong>{escape(title)}</strong><br>{body_html}</div>',
            unsafe_allow_html=True,
        )


def render_sidebar_stepper(steps: list[tuple[str, str, bool]]) -> None:
    """Render the sidebar branding, pipeline progress bar, and 8-step vertical tracker."""
    completed = sum(1 for _, _, done in steps if done)
    pct = int(round((completed / max(1, len(steps))) * 100))
    first_pending = next((idx for idx, (_, _, done) in enumerate(steps) if not done), -1)

    html = [
        f"""
        <div class="sb-brand">
            <div class="sb-orb">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                    <path d="M12 3L19 7V17L12 21L5 17V7L12 3Z" stroke="#ffffff" stroke-width="2"/>
                    <circle cx="12" cy="12" r="2.6" fill="#ffffff"/>
                </svg>
            </div>
            <div>
                <div class="sb-title">ML AutoPilot</div>
                <div class="sb-sub">Automate • Explore • Predict</div>
            </div>
        </div>
        <div class="sb-prog-wrap">
            <div class="sb-prog-top">
                <span>Pipeline Progress</span>
                <span class="sb-prog-pct">{completed}/{len(steps)} · {pct}%</span>
            </div>
            <div class="sb-prog-bar">
                <div class="sb-prog-fill" style="width:{pct}%;"></div>
            </div>
        </div>
        """
    ]

    for idx, (name, sub, done) in enumerate(steps):
        cls_step = "sb-step"
        if done:
            cls_step += " done"
        if idx == len(steps) - 1:
            cls_step += " last"

        if done:
            dot_cls, glyph = "sb-dot done", "✓"
        elif idx == first_pending:
            dot_cls, glyph = "sb-dot active", f"0{idx + 1}"
        else:
            dot_cls, glyph = "sb-dot todo", f"0{idx + 1}"

        html.append(
            f'<div class="{cls_step}">'
            f'<span class="{dot_cls}">{glyph}</span>'
            f'<div><div class="sb-step-name">{escape(name)}</div>'
            f'<div class="sb-step-sub">{escape(sub)}</div></div>'
            f"</div>"
        )

    st.sidebar.markdown("".join(html), unsafe_allow_html=True)
