"""Octopus Energy V13 — Streamlit Cloud entry point for seminar_official.

Uses the original V13 dashboard and the flat repository export. No changes
are made to the checked-in Python modules, datasets or scientific checks.
"""
from __future__ import annotations

import ast
import gzip
import hashlib
import json
import logging
import os
import re
import runpy
import shutil
import sys
import tempfile
from pathlib import Path, PurePosixPath

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

REPO = Path(__file__).resolve().parent
PROJECT = "Octopus Energy Project"
APP = "octopus_dashboard_v13.py"
HELPER = "octopus_v13_components.py"
RENDER = "octopus_v13_render.py"
MANIFEST = "approved_silver_manifest.json"
CLOUD_MANIFEST = "approved_silver_manifest.cloud.json"
ANNUAL = "dashboard_analytics.npz"
MONTHLY = "monthly_household_outcomes.npz"
MATRIX = "household_consumption_2013.npy"
MAP = "file_path_map.json"
PARTS = "household_parts.json"
N, T = 3955, 17520
ORIGINAL_SIZE = 554332928
PART_COUNT = 25
BLOCK = 1024 * 1024
LOGGER = logging.getLogger("octopus.cloud")

# Original V11 approved chart styling and UI refinements.
V11_PRESENTATION = '\n# V11 presentation only: existing calculations remain untouched.\n_old_theme_control = theme_control\n\ndef theme_control():\n    _old_theme_control()\n    st.markdown(\'\\n<style>\\n[data-testid="stHeader"] {background: transparent;}\\n[data-testid="stMetric"] {padding: 14px 16px; border: 1px solid color-mix(in srgb,currentColor 14%,transparent); border-radius: 12px; background: color-mix(in srgb,currentColor 4%,transparent);}\\n[data-testid="stMetricLabel"] {white-space: normal;}\\n[data-testid="stMetricValue"] {font-weight: 650; font-variant-numeric: tabular-nums;}\\n[data-testid="stMarkdownContainer"] p {line-height: 1.65; overflow-wrap: break-word;}\\n[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {line-height: 1.45;}\\n[data-testid="stPlotlyChart"] {border: 1px solid color-mix(in srgb,currentColor 13%,transparent); border-radius: 12px; padding: 8px;}\\n[data-testid="stExpander"] details {border-radius: 10px;}\\n</style>\\n\', unsafe_allow_html=True)\n\n_old_green_colour = green_colour\n\ndef green_colour(value):\n    value = _old_green_colour(value)\n    if not isinstance(value, str):\n        return value\n    # Keep numerical scales, semantic warning hues and opacity.\n    if re.fullmatch(r"#[0-9a-fA-F]{6}", value):\n        rgb = [int(value[i:i+2],16)/255 for i in (1,3,5)]\n        h,l,s = colorsys.rgb_to_hls(*rgb)\n        if .24 <= h <= .48 and s >= .18:\n            l = .43 + .19 * l\n            rgb = colorsys.hls_to_rgb(.39,l,min(.50,max(.24,s)))\n            return \'#\' + \'\'.join(f\'{round(x*255):02x}\' for x in rgb)\n    return value\n\n\ndef _neutral_layout(obj):\n    if isinstance(obj, dict):\n        for k,v in list(obj.items()):\n            if k in (\'bgcolor\',\'bordercolor\',\'gridcolor\',\'zerolinecolor\',\'linecolor\',\'tickcolor\'):\n                obj.pop(k,None)\n            elif isinstance(v,(dict,list)):\n                _neutral_layout(v)\n    elif isinstance(obj,list):\n        for v in obj:\n            _neutral_layout(v)\n\n\ndef plot(figure,*args,**kwargs):\n    obj = go.Figure(figure).to_plotly_json()\n    layout = obj.setdefault(\'layout\',{})\n    layout.pop(\'template\',None)\n    visual(obj)\n    inherit_fonts(layout)\n    _neutral_layout(layout)\n    for trace in obj.get(\'data\',[]):\n        inherit_fonts(trace)\n    # Transparent plot surfaces + native active theme for fonts and axes.\n    layout[\'paper_bgcolor\'] = \'rgba(0,0,0,0)\'\n    layout[\'plot_bgcolor\'] = \'rgba(0,0,0,0)\'\n    kwargs[\'theme\'] = \'streamlit\'\n    return st.plotly_chart(go.Figure(obj),*args,**kwargs)\n'

# Final presentation refinements only (no data or palette changes).
FINAL_LAYOUT_CSS = r'''
/* Compact only the page heading and its subtitle. */
:is([data-testid="stMainBlockContainer"], .block-container)
[data-testid="stMarkdownContainer"]:has(h1) h1 {
    padding-top: 0 !important;
    padding-bottom: .15rem !important;
    margin-top: 0 !important;
    margin-bottom: .15rem !important;
}
:is([data-testid="stMainBlockContainer"], .block-container)
[data-testid="stMarkdownContainer"]:has(h1) p {
    margin-top: 0 !important;
    margin-bottom: 0 !important;
    line-height: 1.4 !important;
}
/* Tighten section headings only when directly followed by a subtitle. */
:is([data-testid="stMainBlockContainer"], .block-container)
:is([data-testid="stElementContainer"], .element-container):has(h2, h3):has(+ :is([data-testid="stElementContainer"], .element-container) [data-testid="stCaptionContainer"])
:is(h2, h3) {
    padding-bottom: 0 !important;
    margin-bottom: 0 !important;
}
:is([data-testid="stMainBlockContainer"], .block-container)
:is([data-testid="stElementContainer"], .element-container):has(h2, h3)
+ :is([data-testid="stElementContainer"], .element-container):has([data-testid="stCaptionContainer"]) {
    margin-top: -.35rem !important;
}
/* Keep numerical slider readouts on one horizontal line, without
   modifying the slider track, handle size, range, step or value. */
[data-testid="stSlider"] :is([data-testid="stThumbValue"], [data-testid="stSliderThumbValue"], [data-testid="stTickBarMin"], [data-testid="stTickBarMax"]) {
    white-space: nowrap !important;
    overflow-wrap: normal !important;
    word-break: normal !important;
    width: max-content !important;
    min-width: max-content !important;
    max-width: none !important;
    text-align: center !important;
}
[data-testid="stSlider"] :is([data-testid="stThumbValue"], [data-testid="stSliderThumbValue"], [data-testid="stTickBarMin"], [data-testid="stTickBarMax"]) * {
    white-space: nowrap !important;
    overflow-wrap: normal !important;
    word-break: normal !important;
}
'''
# The existing presentation source contains an escaped CSS string literal.
# Add the rules inside its existing <style> block.
require_style_anchor = r"\n</style>"
assert V11_PRESENTATION.count(require_style_anchor) == 1
V11_PRESENTATION = V11_PRESENTATION.replace(
    require_style_anchor,
    r"\n" + FINAL_LAYOUT_CSS.strip().replace("\n", r"\n") + require_style_anchor,
    1,
)

FINAL_TEXT_RENDERING = r'''
# Final presentation only. Original V13 text/HTML handling is retained.
# The original renderer's header detection still receives the unmodified
# input; only the displayed header constant loses its version paragraph.
HEADER = (
    "# Agile Energy Analytics\n\n"
    "Octopus Energy | Flexibility, Sustainability and Distributive Justice"
)

_final_original_renderer = renderer
_final_version_label = re.compile(
    r"(?:(?:academic\s+)?research\s+)?dashboard\s*"
    r"(?:[—–:\-]\s*)?(?:version\s*|v\s*)\d+(?:\.\d+)*",
    re.IGNORECASE,
)


def _final_is_removed_label(value):
    if not isinstance(value, str):
        return False
    plain = re.sub(r"<[^>]+>", "", value)
    plain = " ".join(plain.split()).strip(" #*_`\t")
    return bool(_final_version_label.fullmatch(plain)) or (
        plain.casefold().startswith("appearance: light / dark")
        and "native menu" in plain.casefold()
    )


def _final_clean_display_text(value):
    if not isinstance(value, str):
        return value
    # Keep header detection and the original embedded CSS/JS intact.
    if is_header(value) or re.search(
        r"<(?:style|script|pre|textarea)\b|```|~~~", value, re.I
    ):
        return value
    if _final_is_removed_label(value):
        return None
    # Remove a version label or appearance caption when it is a separate
    # HTML paragraph inside a larger display-only block.
    cleaned = re.sub(
        r"<(?P<tag>p|small|span|div)\b[^>]*>[^<>]*</(?P=tag)\s*>",
        lambda m: "" if _final_is_removed_label(m.group(0)) else m.group(0),
        value,
        flags=re.I,
    )
    # Preserve any surrounding text, including source notes and links.
    cleaned = "".join(
        line for line in cleaned.splitlines(keepends=True)
        if not _final_is_removed_label(line)
    )
    if cleaned != value and not cleaned.strip():
        return None
    return cleaned


# Research/methodology presentation only: use ordinary native Markdown instead
# of indented Python-style code blocks. No data or calculations are changed.
from contextlib import contextmanager as _final_contextmanager
from contextvars import ContextVar as _FinalContextVar
from textwrap import dedent as _final_dedent

_final_methodology_active = _FinalContextVar("octopus_methodology_active", default=False)

_FINAL_DATA_PROVENANCE = """
#### Data sources and analytical use

- **Octopus Energy — Agile Octopus historical tariff data (2025):** Half-hourly unit rates for London (Region C; E-1R-AGILE-24-10-01-C) and daily standing charges. Used for electricity price analysis, Agile bills, demand-shifting scenarios and the Flexibility Premium. [Octopus Energy API](https://developer.oegb-kraken.energy/guides/rest/api-endpoints/)
- **Ofgem — Energy Price Cap: Default Tariff Levels (2025):** Quarterly conventional electricity rates and standing charges for the applicable region. Used as the conventional tariff benchmark for annual and monthly bills, the Agile Adoption Benefit and savings comparisons. This is a price-cap benchmark, not an observed individual supplier contract. [Ofgem price cap](https://www.ofgem.gov.uk/energy-regulation/domestic-and-non-domestic/energy-pricing-rules/energy-price-cap/energy-price-cap-default-tariff-levels)
- **Low Carbon London — Smart Meter Data, Refactored (2013):** Half-hourly household consumption (3,955 profiles, 881 fully observed). Used for the empirical baseline, household expenditure distribution, mean/median outcomes and the flexibility simulation. [4TU Research Data](https://doi.org/10.4121/FBBE775B-48D8-469F-A39B-B64488BFD6FD)
- **NESO — Historic Demand Data (2025):** National electricity demand. Used to examine demand patterns and their relationship with Agile prices. [NESO demand data](https://www.neso.energy/data-portal/historic-demand-data)
- **NESO — Historic Generation Mix (2025):** Electricity generation by source, including solar and wind. Used to examine renewable generation and its relationship with Agile prices. [NESO generation mix](https://www.neso.energy/data-portal/historic-generation-mix)
- **NESO — Carbon Intensity API (2025):** Half-hourly electricity carbon intensity. Combined with consumption and tariff data to estimate consumption-associated emissions and compare cost, carbon and balanced flexibility strategies. [Carbon Intensity API](https://carbonintensity.org.uk/)
- **Ofgem & Ipsos — Flexibility and Net Zero Survey (FANZ) 2025 and linked smart meter data (June 2024–May 2025):** Household characteristics, technology ownership and observed consumption patterns (920 households in the final analytical sample). Used for the distributive justice comparisons, including technology adoption, income, financial vulnerability, geographical deprivation and housing tenure. [Ofgem FANZ research](https://www.ofgem.gov.uk/research/tracking-energy-consumers-use-low-carbon-and-flexible-products-and-services-2025)

#### How the evidence is combined

**Electricity market:** Octopus Agile and the Ofgem benchmark are compared with NESO demand and generation data. **Environmental sustainability:** Carbon intensity and generation data are combined with tariff and household consumption data. **Household outcomes and flexibility simulation:** Low Carbon London consumption profiles are aligned to the 2025 tariff calendar and evaluated against Agile and the conventional benchmark. **Distributive justice:** The FANZ survey and its linked smart meter records are analysed separately to compare observed peak-hour consumption shares across household groups.

The 2013 Low Carbon London profiles and the 2024–2025 FANZ households are independent samples and are not merged at household level. The bill and flexibility results are historical counterfactual simulations, not observed 2025 Agile customer bills. FANZ comparisons are descriptive associations, not causal estimates of flexibility, savings or ability to shift demand. The Flexibility Premium and other analytical metrics are original project calculations derived from these data sources.
""".strip()


def _final_methodology_marker(value):
    if not isinstance(value, str):
        return False
    return bool(re.search(
        r"(?im)^\s*(?:#{1,6}\s+|\*\*)?(?:research question|research methodology(?:, data quality and limitations)?|methodological note|methodology note|methodological assumptions and limitations|reference research scenarios|flexibility simulation|data sources and references|data sources and analytical use)\s*(?:\*\*)?\s*[:.]?\s*$",
        value,
    ))


def _final_main_research_body(value):
    if not isinstance(value, str):
        return False
    return bool(re.search(r"(?im)^\s*(?:#{1,6}\s+|\*\*)?research question(?:\*\*)?\s*:?\s*$", value)) and bool(
        re.search(r"(?im)^\s*(?:#{1,6}\s+|\*\*)?(?:household consumption|electricity bills)(?:\*\*)?\s*:?\s*$", value)
    )


def _final_methodology_prose(value):
    if not isinstance(value, str) or re.search(r"<(?:style|script|textarea)\b", value, re.I):
        return value
    # A whole fenced prose block may have been used solely for presentation.
    # Genuine fenced code is kept as code.
    fenced = re.fullmatch(r"\s*(`{3,}|~{3,})[^\n]*\n(.*?)\n[ \t]*\1\s*", value, re.S)
    if fenced:
        body = fenced.group(2)
        if _final_methodology_marker(body) or not re.search(
            r"(?m)^\s*(?:def |class |import |from \S+ import |for .+?:|if .+?:|[A-Za-z_]\w*\s*=(?!=))",
            body,
        ):
            value = body
        else:
            return value
    value = _final_dedent(value).strip("\n")
    # Markdown interprets four spaces as a code block. These sections contain
    # prose, so remove source-code indentation, even if the opening line had none.
    lines = [line.lstrip(" \t").rstrip() for line in value.splitlines()]
    # The original long prose was hard-wrapped, sometimes with a blank line
    # between every fragment. Rejoin incomplete sentences, preserving headings,
    # bullets, and genuine paragraph boundaries.
    result = []
    pending = ""
    for line in lines:
        if not line:
            if pending and pending.endswith((".", "?", "!", ":")):
                result.extend((pending, ""))
                pending = ""
            elif not pending and result and result[-1] != "":
                result.append("")
            continue
        structural = bool(re.match(r"(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|\||>\s|`{3,}|~{3,}|\*\*.+\*\*\s*$)", line))
        if structural:
            if pending:
                result.append(pending)
                pending = ""
            result.append(line)
            if not line.startswith(("- ", "* ", "+ ", "|")):
                result.append("")
        else:
            if pending and pending.endswith((".", "?", "!", ":")):
                result.extend((pending, ""))
                pending = ""
            pending = (pending + " " + line).strip()
    if pending:
        result.append(pending)
    return "\n".join(result).strip()


@_final_contextmanager
def _final_methodology_scope(add_sources=False):
    token = _final_methodology_active.set(True)
    try:
        yield
        if add_sources:
            import streamlit as st
            st.markdown(_FINAL_DATA_PROVENANCE)
    finally:
        _final_methodology_active.reset(token)


def _final_note_renderer(fn, name):
    # Only used on the text directly following a named methodological note.
    # Keep the original target container and let the scoped renderer choose Markdown.
    def call(*args, **kwargs):
        with _final_methodology_scope():
            a, k = list(args), dict(kwargs)
            if a and isinstance(a[0], str):
                value = _final_methodology_prose(a[0])
                a[0] = value
            elif not a:
                key = next((x for x in ("body", "text") if isinstance(k.get(x), str)), None)
                if key is not None:
                    value = _final_methodology_prose(k[key])
                    k[key] = value
            return fn(*a, **k)
    return call

def _final_quality_summary(value):
    """Recognize only the internal validation record shown in methodology."""
    if isinstance(value, str):
        try:
            import json as _quality_json
            value = _quality_json.loads(value)
        except (ValueError, TypeError):
            return None
    if not isinstance(value, dict):
        return None
    required = {"silver_run", "market_intervals", "household_profiles",
                "fully_observed_profiles", "approved_manifest"}
    if not required <= value.keys():
        return None
    # The run identifier and temporary filesystem path are internal diagnostics,
    # not research findings. Keep the substantive data-quality information.
    def number(key):
        return f"{int(value[key]):,}"
    try:
        return ("#### Data quality and validation\n\n"
                f"The validated dataset contains **{number('market_intervals')}** half-hourly market intervals "
                f"and **{number('household_profiles')}** household consumption profiles, "
                f"of which **{number('fully_observed_profiles')}** are fully observed. "
                "The analysis uses the approved Silver data manifest.")
    except (ValueError, TypeError, OverflowError):
        return None


def _final_metadata_display(receiver, name):
    """Intercept the specific research record, not general JSON or tables."""
    fn = getattr(receiver, name)
    def call(*args, **kwargs):
        if name == "write" and args:
            if any(_final_quality_summary(v) is not None for v in args):
                result = receiver
                for v in args:
                    summary = _final_quality_summary(v)
                    result = receiver.markdown(summary) if summary is not None else fn(v, **kwargs)
                return result
        value = args[0] if args else next((kwargs[k] for k in ("body", "obj", "data") if k in kwargs), None)
        summary = _final_quality_summary(value)
        if summary is not None:
            return receiver.markdown(summary)
        return fn(*args, **kwargs)
    return call


def renderer(fn, name):
    original = _final_original_renderer(fn, name)
    target = getattr(fn, "__self__", None)
    if not isinstance(target, DeltaGenerator) or name not in (
        "markdown", "caption", "write", "text", "html", "code", "json"
    ):
        return original

    def call(*args, **kwargs):
        a, k = list(args), dict(kwargs)
        if name in ("json", "write", "markdown", "text", "code"):
            if name == "write" and a and any(_final_quality_summary(v) is not None for v in a):
                for v in a:
                    summary = _final_quality_summary(v)
                    if summary is not None:
                        target.markdown(summary)
                    else:
                        original(v, **k)
                return target
            record = a[0] if a else next((k[x] for x in ("body", "obj", "data", "text") if x in k), None)
            summary = _final_quality_summary(record)
            if summary is not None:
                return target.markdown(summary)
            if name == "json":
                return original(*a, **k)
        # Bypass the old text reflow only for research/methodology prose.
        # This leaves real code, CSS/JS, charts and unrelated display calls alone.
        value = a[0] if a else next((k[x] for x in ("body", "text") if x in k), None)
        scoped = _final_methodology_active.get()
        selected = scoped or _final_main_research_body(value) or (
            _final_methodology_marker(value) and isinstance(value, str) and
            (name in ("text", "code") or bool(re.search(r"(?m)^[ \t]{4,}\S", value)))
        )
        if selected and isinstance(value, str) and name != "html" and not re.search(
            r"<(?:style|script|textarea)\b", value, re.I
        ):
            cleaned = _final_clean_display_text(value)
            if cleaned is None:
                return target
            cleaned = _final_methodology_prose(cleaned)
            if not scoped and _final_main_research_body(value) and "Data sources and analytical use" not in cleaned:
                # Fallback for an expander whose label is generated dynamically.
                cleaned += "\n\n" + _FINAL_DATA_PROVENANCE
            if name in ("text", "code", "caption"):
                if name == "code" and not _final_methodology_marker(cleaned) and re.search(
                    r"(?m)^\s*(?:def |class |import |from \S+ import |for .+?:|if .+?:|[A-Za-z_]\w*\s*=(?!=))", cleaned
                ):
                    return original(*a, **k)
                # A normal Streamlit Markdown element inherits the active theme.
                # Do not convert an actual fenced programming example.
                if re.match(r"^\s*(`{3,}|~{3,})", cleaned) and not _final_methodology_marker(cleaned):
                    return original(*a, **k)
                return target.markdown(cleaned)
            if a:
                a[0] = cleaned
            else:
                key = next(x for x in ("body", "text") if x in k)
                k[key] = cleaned
            if name == "write" and len(a) > 1:
                a = [_final_methodology_prose(v) if isinstance(v, str) else v for v in a]
            return fn(*a, **k)
        if name == "code":
            return original(*a, **k)
        if name == "write" and a:
            # st.write may contain multiple display arguments. Only the
            # specifically removed text is suppressed; other objects remain.
            kept = []
            for value in a:
                cleaned = _final_clean_display_text(value)
                if isinstance(value, str) and cleaned is None:
                    continue
                kept.append(cleaned)
            if not kept:
                return target
            return original(*kept, **k)
        if a:
            value = a[0]
            cleaned = _final_clean_display_text(value)
            if isinstance(value, str) and cleaned is None:
                return target
            a[0] = cleaned
        else:
            key = next((x for x in ("body", "text") if x in k), None)
            if key is not None:
                value = k[key]
                cleaned = _final_clean_display_text(value)
                if isinstance(value, str) and cleaned is None:
                    return target
                k[key] = cleaned
        return original(*a, **k)

    return call
'''

# Exact names and Silver manifest keys from the actual exported path map.
SILVER = {
    "complete_households": "complete_household_sample.csv",
    "consumer_behaviour": "consumer_behaviour_evidence.csv",
    "household_matrix": MATRIX,
    "household_registry": "household_registry.csv",
    "integrated_market": "electricity_market_2025.csv",
    "peak_consumption": "peak_consumption_evidence.csv",
    "social_comparisons": "social_group_comparisons.csv",
    "source_interval_index": "source_interval_index.npy",
    "standing_charges": "tariff_standing_charges_2025.csv",
}
REQUIRED = {APP, HELPER, RENDER, MANIFEST, ANNUAL, MONTHLY, *SILVER.values()}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def log(message):
    print(f"[Octopus V13 Cloud] {message}", flush=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(BLOCK), b""):
            h.update(block)
    return h.hexdigest()


def relative_path(value):
    p = PurePosixPath(str(value).replace("\\", "/"))
    require(bool(p.parts) and not p.is_absolute() and ".." not in p.parts
            and ":" not in str(p), "Invalid path in file_path_map.json.")
    return Path(*p.parts)


def existing_file(repo, name):
    require(Path(name).name == name and not any(c in name for c in "/\\:"),
            f"Invalid repository filename: {name}")
    path = repo / name
    if name == "config.toml" and (repo / ".streamlit/config.toml").is_file():
        path = repo / ".streamlit/config.toml"
    if not path.is_file():
        raise FileNotFoundError(f"Missing repository file: {name}")
    with path.open("rb") as f:
        require(not f.read(50).startswith(b"version https://git-lfs.github.com/spec/v1"),
                f"Unresolved Git LFS pointer: {name}")
    return path


def discover(repo):
    map_path = existing_file(repo, MAP)
    meta_path = existing_file(repo, PARTS)
    mapping = read_json(map_path)
    meta = read_json(meta_path)
    require(mapping.get("dashboard_version") == "V13", "Expected V13 export.")
    entries = mapping["files"]
    require(REQUIRED <= set(entries),
            "Missing path-map entries: " + ", ".join(sorted(REQUIRED - set(entries))))
    require(all(mapping["silver_manifest_keys"].get(k) == v for k, v in SILVER.items()),
            "Silver file mapping differs from the V13 export.")
    require(meta.get("original_filename") == MATRIX and meta.get("compression") == "gzip",
            "household_parts.json does not describe the original household matrix.")
    require(meta.get("parts") == [f"household_consumption_part_{i:03d}.gz" for i in range(1, PART_COUNT + 1)],
            "The expected 25 household parts are missing or out of order.")
    require(meta.get("original_size") == ORIGINAL_SIZE,
            "Unexpected original household matrix byte size.")
    require(isinstance(meta.get("sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", meta["sha256"]),
            "Invalid household checksum.")
    # The uncompressed matrix must never be required in the repository.
    assets = {name: existing_file(repo, name) for name in sorted(REQUIRED - {MATRIX})}
    parts = [existing_file(repo, name) for name in meta["parts"]]
    paths = {name: relative_path(entries[name]) for name in REQUIRED}
    require(len(set(paths.values())) == len(paths), "Duplicate destinations in path map.")
    require(paths[APP] == Path("dashboard") / APP and
            paths[HELPER] == Path("dashboard") / HELPER and
            paths[RENDER] == Path("dashboard") / RENDER and
            paths[MANIFEST] == Path("data/silver") / MANIFEST and
            paths[ANNUAL] == Path("data/gold/step_3_dashboard_v3") / ANNUAL and
            paths[MONTHLY] == Path("data/gold/step_3_justice_v6") / MONTHLY,
            "Unexpected V13 source or Gold destination in path map.")
    return paths, meta, assets, parts, [map_path, meta_path, *assets.values(), *parts]


def original_manifest(assets):
    import numpy as np
    with np.load(assets[ANNUAL], allow_pickle=False) as a, np.load(assets[MONTHLY], allow_pickle=False) as m:
        expected = str(a["manifest_digest"].item())
        require(expected == str(m["manifest_digest"].item()),
                "Annual and monthly Gold use different Silver manifests.")
        require(sha_file(assets[ANNUAL]) == str(m["annual_gold_digest"].item()),
                "Annual Gold checksum differs from the one recorded in monthly Gold.")
    # Only accept a byte representation with the exact archived SHA256.
    # Git may normalize CRLF to LF. BOM and final newline variants are tested
    # without changing any JSON data, and only the cryptographic match is used.
    raw = assets[MANIFEST].read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    candidates = [raw]
    for base in (lf, lf.removeprefix(b"\xef\xbb\xbf")):
        for end in (base, base.rstrip(b"\n"), base.rstrip(b"\n") + b"\n"):
            for bom in (end, b"\xef\xbb\xbf" + end.removeprefix(b"\xef\xbb\xbf")):
                candidates.extend((bom, bom.replace(b"\n", b"\r\n")))
    for b in dict.fromkeys(candidates):
        if hashlib.sha256(b).hexdigest() == expected:
            manifest = json.loads(b.decode("utf-8-sig"))
            require(manifest.get("status") == "PASS" and manifest.get("silver_frozen") is True
                    and manifest.get("ready_for_step_3") is True,
                    "Silver manifest is not approved.")
            log("Original Silver SHA256 and annual/monthly Gold SHA256: PASS")
            return b, manifest
    raise ValueError("Silver SHA256 differs from both Gold archives. Restore the original approved_silver_manifest.json without editing its contents.")


def restore_matrix(meta, parts, target):
    import numpy as np
    require(shutil.disk_usage(target.parent).free > meta["original_size"] + 32 * BLOCK,
            "Not enough temporary disk space for the household matrix.")
    h = hashlib.sha256()
    written = 0
    temp = target.with_suffix(".npy.tmp")
    try:
        with temp.open("wb") as out:
            for i, part in enumerate(parts, 1):
                with gzip.open(part, "rb") as src:
                    for block in iter(lambda: src.read(BLOCK), b""):
                        written += len(block)
                        require(written <= meta["original_size"], "Household data exceeds original size.")
                        h.update(block)
                        out.write(block)
                if i % 5 == 0:
                    log(f"Household decompression: {i}/{PART_COUNT} parts")
        require(written == meta["original_size"] and h.hexdigest() == meta["sha256"],
                "Household matrix SHA256 or byte size mismatch.")
        os.replace(temp, target)
        matrix = np.load(target, mmap_mode="r", allow_pickle=False)
        require(matrix.shape == (N, T) and matrix.dtype.kind == "f" and matrix.dtype.itemsize == 8,
                "Unexpected household matrix shape or dtype.")
        del matrix
        log("Household matrix: SHA256, shape and dtype PASS (memory mapped)")
    finally:
        temp.unlink(missing_ok=True)


def relocate(value, root):
    if isinstance(value, dict):
        return {k: relocate(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [relocate(v, root) for v in value]
    if isinstance(value, str):
        normal = value.replace("\\", "/")
        marker = PROJECT + "/"
        pos = normal.lower().find(marker.lower())
        if pos >= 0:
            tail = normal[pos + len(marker):]
            return str(root / relative_path(tail)) if tail else str(root)
    return value


def _final_methodology_source(source):
    """Scope presentation edits to named research/methodology areas only."""
    tree = ast.parse(source)
    raw = source.encode("utf-8")
    offsets = [0]
    for line in raw.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    edits = []
    render_module = Path(RENDER).stem

    def span(node):
        return (offsets[node.lineno - 1] + node.col_offset,
                offsets[node.end_lineno - 1] + node.end_col_offset)

    def literal(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        return None

    def body(call):
        if not isinstance(call, ast.Call):
            return None
        if call.args:
            return literal(call.args[0])
        return next((literal(k.value) for k in call.keywords
                     if k.arg in ("label", "body", "text")), None)

    def method(call):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
            return call.func.attr
        return None

    def note_heading(value):
        return isinstance(value, str) and re.fullmatch(
            r"[ #*\t]*(?:methodological note|methodology note|research methodology|methodological notes)[ #*:\t.]*",
            value.strip(), re.I,
        ) is not None

    def expander_label(value):
        if not isinstance(value, str):
            return False
        label = " ".join(value.casefold().split())
        return (label in {"research", "methodology", "research and methodology",
                          "methodological note", "methodological notes",
                          "methodology note", "data sources and references"}
                or ("methodology" in label and any(x in label for x in
                    ("research", "data quality", "data sources", "limitations"))))

    # Insert a context manager *after* entering the existing expander, so its
    # original layout/label/expanded state are untouched and added prose stays inside it.
    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            for item in node.items:
                call = item.context_expr
                label = body(call)
                if method(call) == "expander" and expander_label(label):
                    normalized = " ".join(label.casefold().split())
                    add_sources = ("research" in normalized or "data sources" in normalized
                                   or "data quality" in normalized or normalized == "methodology")
                    _, end = span(item.optional_vars or item.context_expr)
                    insertion = (f", __import__({render_module!r})"
                                 f"._final_methodology_scope({add_sources!r})")
                    edits.append((end, end, insertion.encode("utf-8")))

    # Individual window notes can be a heading followed by a caption. Keep the
    # note text itself and render it as normal Markdown, not a monospace block.
    for node in ast.walk(tree):
        for _, statements in ast.iter_fields(node):
            if not isinstance(statements, list):
                continue
            for first, second in zip(statements, statements[1:]):
                if not (isinstance(first, ast.Expr) and isinstance(second, ast.Expr)):
                    continue
                if method(first.value) not in ("markdown", "write", "caption", "text", "subheader", "header"):
                    continue
                if not note_heading(body(first.value)):
                    continue
                name = method(second.value)
                if name not in ("markdown", "write", "caption", "text", "code"):
                    continue
                fn = second.value.func
                start, end = span(fn)
                original = raw[start:end].decode("utf-8")
                replacement = (f"__import__({render_module!r})._final_note_renderer("
                               f"{original}, {name!r})")
                edits.append((start, end, replacement.encode("utf-8")))
    for start, end, replacement in sorted(set(edits), reverse=True):
        raw = raw[:start] + replacement + raw[end:]
    return raw.decode("utf-8")


def _final_quality_source(source):
    tree = ast.parse(source)
    raw = source.encode("utf-8")
    offsets = [0]
    for line in raw.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    edits = []
    render_module = Path(RENDER).stem
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        fn = node.func
        if fn.attr not in ("json", "write"):
            continue
        # st.json/st.write are presentation calls, not JSON file parsing.
        if not isinstance(fn.value, ast.Name) or fn.value.id not in ("st", "streamlit"):
            continue
        start = offsets[fn.lineno - 1] + fn.col_offset
        end = offsets[fn.end_lineno - 1] + fn.end_col_offset
        replacement = (f"__import__({render_module!r})._final_metadata_display("
                       f"{fn.value.id}, {fn.attr!r})")
        edits.append((start, end, replacement.encode("utf-8")))
    for start, end, replacement in sorted(edits, reverse=True):
        raw = raw[:start] + replacement + raw[end:]
    return raw.decode("utf-8")


def portable_source(source, home, name):
    """Keep the ORIGINAL manifest at MANIFEST. Redirect only operational reads.

    This leaves both original SHA256 calculations in V13 untouched.
    The helper's explicit manifest path must point to the operational copy too.
    """
    tree = ast.parse(source)
    raw = source.encode("utf-8")
    offsets = [0]
    for line in raw.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    edits = []
    counts = {"home": 0, "read": 0, "helper": 0, "digest": 0}
    for n in ast.walk(tree):
        replacement = None
        if isinstance(n, ast.Call):
            fn = ast.unparse(n.func)
            if fn in ("Path.home", "pathlib.Path.home") and not n.args and not n.keywords:
                replacement = f"{fn.rsplit('.', 1)[0]}({str(home)!r})"
                counts["home"] += 1
            elif name == APP and fn == "MANIFEST.read_text":
                # Preserve the read_text arguments, e.g. encoding='utf-8-sig'.
                n = n.func
                replacement = f"MANIFEST.with_name({CLOUD_MANIFEST!r}).read_text"
                counts["read"] += 1
            elif name == APP and fn == "MANIFEST.read_bytes":
                counts["digest"] += 1
        elif name == HELPER and isinstance(n, ast.Constant) and n.value == "data/silver/approved_silver_manifest.json":
            replacement = repr("data/silver/" + CLOUD_MANIFEST)
            counts["helper"] += 1
        if replacement is not None:
            start = offsets[n.lineno - 1] + n.col_offset
            end = offsets[n.end_lineno - 1] + n.end_col_offset
            edits.append((start, end, replacement.encode("utf-8")))
    if name == APP:
        require(counts["read"] == 1 and counts["digest"] == 2,
                f"Unexpected V13 manifest access pattern: {counts}")
    if name == HELPER:
        require(counts["helper"] == 1 and counts["home"] >= 1,
                f"Unexpected V13 helper paths: {counts}")
    for start, end, replacement in sorted(edits, reverse=True):
        raw = raw[:start] + replacement + raw[end:]
    out = raw.decode("utf-8")
    # Only runtime display calls in named methodology sections are adjusted.
    out = _final_methodology_source(out)
    if name == APP:
        out = _final_quality_source(out)
    if name == HELPER:
        # Restore the approved V11 presentation layer on the V13 helper.
        # No economic or environmental functions are replaced.
        functions = {n.name for n in ast.parse(out).body if isinstance(n, ast.FunctionDef)}
        require({"theme_control", "green_colour", "visual", "inherit_fonts", "plot"} <= functions,
                "V13 visual helper functions are missing.")
        out += "\n" + V11_PRESENTATION + "\n"
    elif name == RENDER:
        # Display-only refinements, applied to the original V13 renderer.
        out += "\n" + FINAL_TEXT_RENDERING + "\n"
    compile(out, name, "exec")
    return out


def preflight(assets, matrix_path):
    """Validate Gold arrays and reconcile monthly results before rendering."""
    import numpy as np
    import pandas as pd
    registry = pd.read_csv(assets[SILVER["household_registry"]],
                           usecols=["household_id", "matrix_row"]).sort_values("matrix_row")
    ids = registry["household_id"].astype(str).to_numpy()
    require(len(ids) == N and len(set(ids)) == N and
            np.array_equal(registry["matrix_row"].to_numpy(), np.arange(N)),
            "Invalid household registry mapping.")
    market = pd.read_csv(assets[SILVER["integrated_market"]], usecols=[
        "target_interval_index", "source_interval_index",
        "agile_unit_rate_p_kwh_inc_vat", "conventional_unit_rate_p_kwh_inc_vat"
    ]).sort_values("target_interval_index")
    idx = market["source_interval_index"].to_numpy(dtype=int)
    require(len(market) == T and np.array_equal(market["target_interval_index"], np.arange(T))
            and np.array_equal(np.sort(idx), np.arange(T)), "Invalid market interval mapping.")
    source_index = np.load(assets[SILVER["source_interval_index"]], allow_pickle=False)
    require(np.array_equal(source_index, idx), "Silver source index and market mapping differ.")
    standing = pd.read_csv(assets[SILVER["standing_charges"]])
    require(len(standing) == 365, "Unexpected number of standing charge days.")
    pa = market["agile_unit_rate_p_kwh_inc_vat"].to_numpy(float) / 100
    pc = market["conventional_unit_rate_p_kwh_inc_vat"].to_numpy(float) / 100
    sa = float(standing["agile_standing_p_day_inc_vat"].sum()) / 100
    sc = float(standing["conventional_standing_p_day_inc_vat"].sum()) / 100
    with np.load(assets[ANNUAL], allow_pickle=False) as a, np.load(assets[MONTHLY], allow_pickle=False) as m:
        require(np.array_equal(a["household_ids"], ids) and np.array_equal(m["household_ids"], ids),
                "Silver, annual Gold and monthly Gold household ordering differs.")
        require(int(a["market_intervals"].item()) == T, "Gold market interval count differs.")
        cols = a["baseline_columns"].tolist()
        base = a["baseline_values"]
        require(base.shape == (N, len(cols)) and len(set(cols)) == len(cols), "Invalid Gold baseline dimensions.")
        for col in ("annual_kwh", "agile_bill", "conventional_bill", "emissions_kg"):
            require(col in cols, f"Missing baseline column: {col}")
        agile = base[:, cols.index("agile_bill")]
        conv = base[:, cols.index("conventional_bill")]
        cost = a["cost_effects"]
        carbon = a["carbon_effects"]
        energy = a["shiftable_energy"]
        require(cost.shape == carbon.shape == (3, 3, N) and energy.shape == (N,),
                "Invalid Gold flexibility dimensions.")
        for arr in (agile, conv, cost, carbon, energy):
            require(np.isfinite(arr).all(), "Non-finite Gold outcomes.")
        ma, mc = m["agile"], m["conventional"]
        require(ma.shape == (3, N, 12) and mc.shape == (N, 12) and len(m["months"]) == 12,
                "Invalid monthly Gold dimensions.")
        require(np.allclose(mc.sum(axis=1), conv, rtol=1e-9, atol=1e-6),
                "Monthly conventional bills do not reconcile with annual Gold.")
        for i, fraction in enumerate((0.0, 0.2, 0.4)):
            require(np.allclose(ma[i].sum(axis=1), agile + fraction * cost[1, 0],
                                rtol=1e-9, atol=1e-6),
                    f"Monthly Agile scenario {int(fraction*100)}% does not reconcile with annual Gold.")
        # Same tariff calculation as the V13's bill verification; read only 3 rows.
        matrix = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
        for row in (0, N // 2, N - 1):
            x = matrix[row, idx]
            require(np.allclose([np.sum(x*pa)+sa, np.sum(x*pc)+sc],
                                [agile[row], conv[row]], rtol=1e-9, atol=1e-7),
                    f"Household bill verification failed for matrix row {row}.")
        del matrix
    log("Silver/Gold household IDs, interval mapping, bill samples and monthly 0/20/40 reconciliation: PASS")


def prepare(repo_str, snapshot):
    # snapshot participates in Streamlit's cache key.
    repo = Path(repo_str)
    paths, meta, assets, parts, _ = discover(repo)
    raw, manifest = original_manifest(assets)
    holder = tempfile.TemporaryDirectory(prefix="octopus_v13_cloud_")
    home = Path(holder.name)
    root = home / PROJECT
    try:
        targets = {n: root / p for n, p in paths.items()}
        for name, target in targets.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            if name == MATRIX:
                restore_matrix(meta, parts, target)
            elif name in (APP, HELPER, RENDER):
                source = assets[name].read_text(encoding="utf-8-sig")
                target.write_text(portable_source(source, home, name), encoding="utf-8")
            elif name == MANIFEST:
                # Immutable canonical bytes for every original hash check.
                target.write_bytes(raw)
                operational = relocate(manifest, root)
                for key, filename in SILVER.items():
                    require(key in manifest["data_files"], f"Missing Silver key: {key}")
                    require(Path(str(manifest["data_files"][key]).replace("\\", "/")).name == filename,
                            f"Silver original path disagrees with exported filename: {key}")
                    operational["data_files"][key] = str(targets[filename])
                target.with_name(CLOUD_MANIFEST).write_text(
                    json.dumps(operational, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                # No copies of the large repository assets on Linux.
                target.symlink_to(assets[name].resolve())
        preflight(assets, targets[MATRIX])
        log("Runtime verified. Launching the original V13.")
        return holder, targets[APP]
    except BaseException:
        holder.cleanup()
        raise


def main():
    import streamlit as st
    try:
        _, _, _, _, sources = discover(REPO)
        snapshot = tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns)
                         for p in sorted(set(sources) | {Path(__file__).resolve()}))
        cached = st.cache_resource(show_spinner=False, max_entries=1)(prepare)
        holder, entry = cached(str(REPO), snapshot)
    except Exception as exc:
        LOGGER.exception("V13 Cloud preflight failed")
        st.error("V13 Cloud data validation failed. See Manage app logs for the exact failed check.")
        st.stop()
        return
    folder = str(entry.parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    for name in (HELPER, RENDER):
        module = Path(name).stem
        old = sys.modules.get(module)
        if old is not None and Path(getattr(old, "__file__", "")).resolve() != (entry.parent/name).resolve():
            sys.modules.pop(module, None)
    # Streamlit still owns widget execution and reruns. No global chdir,
    # monkeypatch of Path.home, change to source files, or skipped checks.
    runpy.run_path(str(entry), run_name="__main__")


    # ============================================================
# V13 — ORIGINAL APPROVED LIGHT AND DARK THEME
# ============================================================

def apply_v13_theme():

    import streamlit as st
    from streamlit import config

    themes = {

        "theme": {
            "font": "sans serif",
        },

        # LIGHT MODE

        "theme.light": {
            "primaryColor": "#226B4A",
            "backgroundColor": "#E3EFE3",
            "secondaryBackgroundColor": "#F1F7EE",
            "textColor": "#17271E",
            "linkColor": "#185B3C",

            "chartCategoricalColors": [
                "#26704E",
                "#649C7C",
                "#437D69",
                "#8CBBA1",
                "#355E50",
                "#A4C5A9"
            ],

            "chartSequentialColors": [
                "#DDEFE0",
                "#A8D3B4",
                "#72AD89",
                "#40835F",
                "#245A40"
            ]
        },

        # DARK MODE

        "theme.dark": {
            "primaryColor": "#78C79B",
            "backgroundColor": "#14251E",
            "secondaryBackgroundColor": "#21382D",
            "textColor": "#F2F6F2",
            "linkColor": "#B1E2BF",

            "chartCategoricalColors": [
                "#A1DEB4",
                "#59A781",
                "#D0EAC9",
                "#77B8A0",
                "#81A992",
                "#C2D9AA"
            ],

            "chartSequentialColors": [
                "#30543F",
                "#4E805F",
                "#7DB18C",
                "#A7D4AB",
                "#D0EAC9"
            ]
        },

        # LIGHT MODE SIDEBAR

        "theme.light.sidebar": {
            "backgroundColor": "#153C2E",
            "secondaryBackgroundColor": "#294E3E",
            "textColor": "#F2F6F2",
            "primaryColor": "#90D5A5",
            "linkColor": "#C2EDB5"
        },

        # DARK MODE SIDEBAR

        "theme.dark.sidebar": {
            "backgroundColor": "#102C23",
            "secondaryBackgroundColor": "#284538",
            "textColor": "#F2F6F2",
            "primaryColor": "#90D5A5",
            "linkColor": "#C2EDB5"
        }

    }

    # Apply the approved native Streamlit themes directly
    # from app.py, without requiring a separate config file.

    available = config.get_config_options()

    changed = False

    for section, options in themes.items():

        for name, value in options.items():

            key = f"{section}.{name}"

            # Unsupported chart-specific theme options are
            # left to the original V13 chart renderer.

            if key not in available:

                if name.startswith("chart"):
                    continue

                raise RuntimeError(
                    f"Unsupported Streamlit theme option: {key}"
                )

            if config.get_option(key) != value:

                config.set_option(key, value)

                changed = True

    # Verify that both approved backgrounds are active.

    assert config.get_option(
        "theme.light.backgroundColor"
    ) == "#E3EFE3"

    assert config.get_option(
        "theme.dark.backgroundColor"
    ) == "#14251E"

    # Refresh the frontend once when the theme changes.
    # No repeated reruns when navigating dashboard windows.

    if changed:

        st.rerun()


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    apply_v13_theme()

    # Execute the existing V13 dashboard.
    # Preserve the original sidebar ON/OFF switch,
    # charts, filters, typography and analytical functions.

    main()
