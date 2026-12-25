"""
Main Entry Point - CrewAI Vacation Planner Streamlit App

This file coordinates the Streamlit UI, theme styles, page configuration,
sidebar configurations, and event handlers. It delegates core business logic
to the other modular files:
- utils.py: Date parsing, defaults, and timeline checklist utilities.
- crew_planner.py: Multi-agent orchestration using CrewAI and validation logic.

Run this app using:
    streamlit run app.py
"""

import os
import re
from html import escape
from datetime import datetime, timedelta
from dotenv import load_dotenv
import streamlit as st

# Import modular components
from utils import (
    setup_safe_console_output,
    generate_default_demo_dates,
    extract_markdown_section,
    describe_currency,
)

# Apply safe writer globally for Windows Unicode symbol handling
setup_safe_console_output()

# Load environment variables (such as OPENAI_API_KEY from local .env)
load_dotenv()
from crew_planner import (
    validate_destination_quick,
    validate_travel_party_composition,
    get_exchange_rate,
    run_vacation_planner
)

COMMON_CONVERSION_CURRENCIES = {
    "INR — Indian rupee": "INR",
    "USD — US dollar": "USD",
    "EUR — Euro": "EUR",
    "GBP — British pound": "GBP",
    "CAD — Canadian dollar": "CAD",
    "AUD — Australian dollar": "AUD",
    "SGD — Singapore dollar": "SGD",
    "AED — UAE dirham": "AED",
    "JPY — Japanese yen": "JPY",
    "CHF — Swiss franc": "CHF",
    "NZD — New Zealand dollar": "NZD",
    "CNY — Chinese yuan": "CNY",
}


@st.cache_data(ttl=300, show_spinner=False)
def cached_exchange_rate(from_code: str, to_code: str) -> float | None:
    return get_exchange_rate(from_code, to_code)


def render_card_heading(
    icon: str,
    title: str,
    accent_color: str,
    subtitle: str = "",
) -> None:
    subtitle_html = (
        f'<div style="font-size:0.78rem;color:#64748b;margin-top:3px;">{escape(subtitle)}</div>'
        if subtitle
        else ""
    )
    st.markdown(
        f"""
        <div style="border-left:4px solid {accent_color};padding:2px 0 2px 10px;margin-bottom:12px;">
            <div style="font-size:1rem;font-weight:700;color:#0f172a;">
                {icon}&nbsp; {escape(title)}
            </div>
            {subtitle_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# Streamlit Page UI
# ----------------------

if __name__ == "__main__":
    st.set_page_config(
        page_title="Vacation Planner",
        page_icon="🌴",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Custom Theme Styling — Noto Sans loaded for full Unicode currency symbol support (₹ € £ ¥ etc.)
    st.markdown("""
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Noto+Sans:wght@400;600;700;800&family=Noto+Sans+Symbols+2&display=swap" rel="stylesheet">
        <style>
        /* Apply Noto Sans globally — covers all text and currency symbols */
        * {
            font-family: 'Noto Sans', 'Noto Sans Symbols 2', 'Segoe UI', Arial, sans-serif !important;
        }
        .main {
            background-color: #f8fafc;
        }
        .stButton>button {
            background-color: #0284c7;
            color: white;
            border-radius: 8px;
            font-weight: 600;
            border: none;
            padding: 0.6rem 1.2rem;
            transition: all 0.2s ease-in-out;
            width: 100%;
            font-family: 'Noto Sans', sans-serif !important;
        }
        .stButton>button:hover {
            background-color: #0369a1;
            border: none;
            color: white;
            box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1);
        }
        /* Metric card styling */
        div[data-testid="stMetric"] {
            background-color: white;
            padding: 18px;
            border-radius: 10px;
            box-shadow: 0 1px 3px 0 rgb(0 0 0 / 0.1), 0 1px 2px -1px rgb(0 0 0 / 0.1);
            border: 1px solid #e2e8f0;
        }
        /* Metric value — larger, bold, Noto Sans for proper currency glyph rendering */
        div[data-testid="stMetricValue"] > div {
            font-family: 'Noto Sans', 'Noto Sans Symbols 2', 'Segoe UI Symbol', Arial, sans-serif !important;
            font-size: 1.25rem !important;
            font-weight: 700 !important;
            color: #0f172a !important;
            letter-spacing: -0.01em;
        }
        /* Metric label */
        div[data-testid="stMetricLabel"] > div {
            font-family: 'Noto Sans', sans-serif !important;
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            color: #64748b !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        h1 {
            color: #0f172a;
            font-weight: 800;
            font-family: 'Noto Sans', sans-serif !important;
            font-size: 1.75rem !important;
            line-height: 1.3 !important;
            margin-bottom: 0.5rem !important;
        }
        h2 {
            color: #0284c7;
            font-weight: 700;
            font-family: 'Noto Sans', sans-serif !important;
            font-size: 1.4rem !important;
            margin-top: 1.5rem !important;
            margin-bottom: 0.5rem !important;
        }
        h3 {
            font-weight: 700;
            font-family: 'Noto Sans', sans-serif !important;
            font-size: 1.15rem !important;
            color: #334155;
            margin-top: 1.25rem !important;
        }
        .sidebar .sidebar-content {
            background-color: #0f172a;
        }
        .stForm {
            border-radius: 12px;
            background-color: white;
            padding: 24px;
            box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1);
            border: 1px solid #f1f5f9;
        }
        /* Base font for input labels */
        .stTextInput label, .stTextArea label, .stDateInput label, .stCheckbox label {
            font-size: 0.9rem !important;
            font-weight: 600 !important;
        }
        /* Primary CTA button (Generate Vacation Plan) — subtly distinct from secondary/demo buttons */
        button[kind="primary"], button[kind="primaryFormSubmit"],
        [data-testid*="-primary"] button, button[data-testid*="-primary"] {
            background-color: #0f172a !important;
            color: white !important;
            border: none !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            font-size: 1rem !important;
            padding: 0.6rem 1.2rem !important;
            box-shadow: 0 1px 3px 0 rgb(0 0 0 / 0.15) !important;
            transition: all 0.2s ease-in-out !important;
        }
        button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover,
        [data-testid*="-primary"] button:hover, button[data-testid*="-primary"]:hover {
            background-color: #1e293b !important;
            box-shadow: 0 2px 5px 0 rgb(0 0 0 / 0.2) !important;
        }
        </style>
    """, unsafe_allow_html=True)

    # Helper: render a consistent, beautified section header with optional icon & subtitle
    def render_section_header(title: str, icon: str = None, subtitle: str = None) -> str:
        icon_html = f"<div style='background:linear-gradient(90deg,#0369a1,#0284c7);color:white;padding:8px;border-radius:10px;font-weight:800;display:inline-flex;align-items:center;justify-content:center;width:42px;height:42px;margin-right:12px;font-size:18px'>{icon}</div>" if icon else ""
        subtitle_html = f"<div style='font-size:0.9rem;color:#64748b;margin-top:4px'>{subtitle}</div>" if subtitle else ""
        return (
            f"<div style='display:flex;align-items:center;margin-top:10px;margin-bottom:10px'>"
            f"{icon_html}"
            f"<div style='line-height:1'>"
            f"<div style='font-size:1.25rem;font-weight:800;color:#0f172a;margin-bottom:0.15rem'>{title}</div>"
            f"{subtitle_html}"
            f"</div>"
            f"</div>"
        )

    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:16px;min-height:180px;padding:28px;margin-bottom:12px;
                    border-radius:16px;background-color:#0f172a;
                    background-image:linear-gradient(100deg,rgba(15,23,42,.96) 0%,rgba(7,89,133,.86) 48%,rgba(2,132,199,.38) 100%),
                    url('https://images.unsplash.com/photo-1488646953014-85cb44e25828?q=80&w=1200&auto=format&fit=crop');
                    background-position:center,right center;background-size:cover;background-repeat:no-repeat;
                    box-shadow:0 8px 20px rgba(15,23,42,.14);">
            <div style="display:flex;align-items:center;justify-content:center;flex:0 0 54px;height:54px;
                        border-radius:14px;background:rgba(255,255,255,.14);font-size:30px;">🌴</div>
            <div style="flex:1;min-width:0;">
                <div role="heading" aria-level="1"
                     style="color:#fff;font-size:1.8rem;line-height:1.2;font-weight:800;">Vacation Planner</div>
                <p style="margin:5px 0 0;color:#e0f2fe;font-size:.98rem;line-height:1.45;">
                    Plan a trip around your goals, travel style, and budget—with CrewAI.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Fetch API keys from environment (default values)
    default_openai_api_key = os.getenv("OPENAI_API_KEY", "")
    default_tavily_api_key = os.getenv("TAVILY_API_KEY", "")

    # Streamlit Community Cloud exposes secrets through st.secrets.
    if not default_openai_api_key:
        try:
            default_openai_api_key = st.secrets["OPENAI_API_KEY"]
        except (KeyError, FileNotFoundError):
            pass
    if not default_tavily_api_key:
        try:
            default_tavily_api_key = st.secrets["TAVILY_API_KEY"]
        except (KeyError, FileNotFoundError):
            pass

    # Sidebar Configuration (left panel)
    # Use environment variables directly (hidden from UI)
    openai_api_key = default_openai_api_key
    tavily_api_key = default_tavily_api_key

    st.sidebar.image(
        "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?"
        "q=80&w=800&auto=format&fit=crop",
        width=260,
    )
    st.sidebar.markdown("### 🤖 CrewAI Multi-Agent Team")
    st.sidebar.markdown("""
    This app orchestrates **4 specialized AI agents** operating in sequential and concurrent workflows:

    - 🔍 **Research Specialist**: Real-time web search for flight details, lodging rates, transport, & attractions.
    - 📅 **Itinerary Planner**: Crafts detailed day-by-day schedules.
    - 💰 **Financial Coordinator**: Calculates local currency budgets & 5 money saving tips.
    - 📋 **Trip Director**: Merges all agent outputs into a polished final master deliverable.
    """)

    st.sidebar.markdown("---")

    st.sidebar.markdown("### 🛠️ Agent Tools")
    st.sidebar.markdown("""
    - 🌐 `TrackedTavilySearchTool`: Optional live Tavily search when `TAVILY_API_KEY` is configured; records source URLs for citations.
    - 🧮 `TripCostCalculatorTool`: Dedicated budget calculator for itemized trip costs and totals.
    """)

    st.sidebar.markdown("---")

    st.sidebar.markdown("### 💡 Tips for Best Results")
    st.sidebar.info("""
    - **Be specific about your destination**: For flight searches, enter a city and country or airport code (e.g., *'Plan a 7-day trip to Kyoto, Japan, with time in Osaka'*).
    - **Describe your travel party**: Include the number of adults and children, plus children's ages, so recommendations can be tailored.
    - **Share preferences and constraints**: Mention your budget, pace, interests, or anything you want to avoid.
    """)

    # Setup default dates
    default_demo_dates = generate_default_demo_dates()

    # Keep the form full-width so its two sections have room side by side.
    col1 = st.container()
    col2 = st.container()

    with col1:
        st.markdown(
            render_section_header(
                "Plan Your Vacation",
                icon="✨",
                subtitle="Start with the experience you want, then add the trip details.",
            ),
            unsafe_allow_html=True,
        )
        # Show prominent warning if OpenAI key is not present so users notice immediately
        if not default_openai_api_key:
            st.warning("OpenAI API key not found. The 'Generate Vacation Plan' button requires an API key to run the planner.")
        
        with st.form("planning_form"):
            vision_col, logistics_col = st.columns(2)

            with vision_col:
                st.markdown("#### Your trip vision")
                st.caption("What do you want to experience? What should we prioritize or avoid?")
                vacation_goal_input = st.text_area(
                    "Vacation Goal & Experiences",
                    value="Plan a 7-day family vacation focusing on Rome, Florence, and Venice.",
                    placeholder="e.g. Explore historical landmarks, local cuisine, and anime shops",
                    help="Describe the trip you want: destinations, experiences, and any must-do activities.",
                    height=110,
                )
                preferences = st.text_area(
                    "Preferences & Constraints",
                    value="Moderate budget, kid-friendly activities, avoid long overnight travel, prefer central accommodations",
                    placeholder="e.g. Budget-friendly, relaxed pace, food focus, close to train stations",
                    help="Share budget, pace, accessibility or dietary needs, and anything you want to avoid.",
                    height=100,
                )

            with logistics_col:
                st.markdown("#### Trip logistics")
                st.caption("Set your route, dates, and travel party.")
                origin_city = st.text_input(
                    "🛫 Source / Departure Location",
                    value="New Delhi, India (DEL)",
                    placeholder="e.g. New Delhi, India OR New York (JFK)",
                    help="Departure airport/city for flight route and airfare calculation."
                )
                destination_city = st.text_input(
                    "🛬 Target Destination",
                    value="Rome, Italy",
                    placeholder="e.g. Helsinki, Finland or Helsinki (HEL)",
                    help="Enter the arrival city and country (or airport code) for accurate flight searches; a country alone is not specific enough."
                )

                use_custom_date = st.checkbox(
                    "Use custom date description (e.g. 'a week during summer break')",
                    value=False,
                )

                if use_custom_date:
                    dates = st.text_input("Travel Dates / Period", value=default_demo_dates)
                else:
                    dates_input = st.date_input(
                        "Select Travel Dates",
                        value=(datetime.now() + timedelta(days=90), datetime.now() + timedelta(days=105)),
                        min_value=datetime.now()
                    )

                    if isinstance(dates_input, tuple) and len(dates_input) == 2:
                        start_d, end_d = dates_input
                        dates = f"{start_d.strftime('%Y-%m-%d')} to {end_d.strftime('%Y-%m-%d')}"
                    elif isinstance(dates_input, tuple) and len(dates_input) == 1:
                        dates = dates_input[0].strftime('%Y-%m-%d')
                    else:
                        dates = dates_input.strftime('%Y-%m-%d') if dates_input else default_demo_dates

                family_size = st.text_input(
                    "Travel Party Size & Composition",
                    value="2 adults, 2 children (ages 8 and 5)",
                    placeholder="e.g. 1 adult OR 2 adults, 2 kids ages 10 and 6",
                    help="If you list children's ages, make sure the number of children matches the number of ages."
                )

            submit_btn = st.form_submit_button("🚀 Generate Vacation Plan", type="primary", use_container_width=True)

        # Add quick demo buttons outside the form
        st.markdown(render_section_header("Quick Actions", icon="⚡", subtitle="Run demos or presets"), unsafe_allow_html=True)
        demo_btn = st.button("🇮🇹 Run Default Demo (Italy Family Vacation)")

    # Trigger execution on form submit or demo click
    trigger_execution = False
    if submit_btn:
        travel_party_error = validate_travel_party_composition(family_size)
        if travel_party_error:
            st.error(f"⚠️ **Travel party details don't match.** {travel_party_error}")
        elif not openai_api_key:
            # Provide clearer guidance and an offline demo fallback
            st.error("⚠️ **OpenAI API Key missing!** Set `OPENAI_API_KEY` in a `.env` file to run the planner.")
        else:
            vacation_goal = f"Plan trip from {origin_city} to {destination_city}. {vacation_goal_input}" if origin_city else f"Plan trip to {destination_city}. {vacation_goal_input}"
            trigger_execution = True

    if demo_btn:
        if not openai_api_key:
            st.error("⚠️ **OpenAI API Key missing!** Please set the `OPENAI_API_KEY` variable in a `.env` file in the project folder to run this application.")
        else:
            # Pre-filled demo values
            vacation_goal = "Plan a 7-day family vacation to Italy focusing on Rome, Florence, and Venice."
            dates = default_demo_dates
            family_size = "2 adults, 2 children (ages 8 and 5)"
            preferences = "Moderate budget, kid-friendly activities, avoid long overnight travel, prefer central accommodations"
            trigger_execution = True

    if trigger_execution:
        # Clear any previous plan results so stale data is never shown after a new run
        if "plan_result" in st.session_state:
            del st.session_state["plan_result"]
        # Also clear any previous validation state
        if "validation_state" in st.session_state:
            del st.session_state["validation_state"]
        if "city_clarification_goal" in st.session_state:
            del st.session_state["city_clarification_goal"]

        # Step 1: Validate destination before launching the full planner
        with st.spinner("🔍 Validating destination..."):
            val_status, val_message = validate_destination_quick(vacation_goal, openai_api_key)

        if val_status == "INVALID_COUNTRY":
            # Show error and stop — do NOT run the planner
            st.session_state["validation_state"] = "INVALID_COUNTRY"
            st.session_state["validation_message"] = val_message

        elif val_status == "NEEDS_CITY":
            # Ask user to clarify the city before proceeding
            st.session_state["validation_state"] = "NEEDS_CITY"
            st.session_state["validation_message"] = val_message
            # Store the pending form values so we can reuse them after city is entered
            st.session_state["pending_goal"] = vacation_goal
            st.session_state["pending_dates"] = dates
            st.session_state["pending_family"] = family_size
            st.session_state["pending_preferences"] = preferences

        else:
            # VALID — run the planner with origin city context
            full_preferences = f"Departing from: {origin_city}. {preferences}" if origin_city else preferences
            try:
                plan_data = run_vacation_planner(
                    vacation_goal=vacation_goal,
                    dates=dates,
                    family_size=family_size,
                    preferences=full_preferences,
                    api_key=openai_api_key,
                    tavily_api_key=tavily_api_key,
                    origin_city=origin_city,
                    destination_city=destination_city
                )
                st.session_state.plan_result = plan_data
                st.rerun()
            except Exception as e:
                st.error(f"An error occurred while running the planner: {e}")

    # --- Validation feedback shown inside col1 (below the form) ---
    with col1:
        # Show invalid country error
        if st.session_state.get("validation_state") == "INVALID_COUNTRY":
            st.error("⚠️ **Destination mismatch.** Check the country and cities in your Vacation Goal, then try again.")

        # Show city clarification prompt
        elif st.session_state.get("validation_state") == "NEEDS_CITY":
            st.warning(f"📍 **More detail needed.**\n\n{st.session_state.get('validation_message', '')}")
            city_input = st.text_input(
                "Which specific city or area would you like to visit?",
                placeholder="e.g. Jaipur, Mumbai, Udaipur",
                key="city_clarification_input"
            )
            if st.button("✅ Continue with this city", key="city_confirm_btn") and city_input.strip():
                # Merge city into the original goal and re-run
                original_goal = st.session_state.get("pending_goal", "")
                updated_goal = original_goal.rstrip(". ") + f", specifically visiting {city_input.strip()}."
                # Clear validation state so we don't loop
                del st.session_state["validation_state"]
                del st.session_state["validation_message"]
                full_preferences = f"Departing from: {origin_city}. {preferences}" if origin_city else preferences
                try:
                    plan_data = run_vacation_planner(
                        vacation_goal=updated_goal,
                        dates=st.session_state.get("pending_dates", dates),
                        family_size=st.session_state.get("pending_family", family_size),
                        preferences=full_preferences,
                        api_key=openai_api_key,
                        tavily_api_key=tavily_api_key,
                        origin_city=origin_city,
                        destination_city=destination_city
                    )
                    st.session_state.plan_result = plan_data
                    st.rerun()
                except Exception as e:
                    st.error(f"An error occurred while running the planner: {e}")

    # Render results below the full-width planning form.
    with col2:
        st.markdown(
            render_section_header(
                "Your Travel Plan",
                icon="🗺️",
                subtitle="Your itinerary, recommendations, and budget.",
            ),
            unsafe_allow_html=True,
        )
        
        if "plan_result" in st.session_state:
            res = st.session_state.plan_result
            
            # Travel metadata metrics
            m_col1, m_col2, m_col3 = st.columns(3)
            with m_col1:
                st.metric("Destination Currency", describe_currency(res["currency"]))
            with m_col2:
                st.metric("Travel Dates", res["enhanced_dates"])
            with m_col3:
                st.metric("Travel Party", res["enhanced_family"])
                
            st.markdown("---")

            if res.get("extracted_budget"):
                eb = res["extracted_budget"]
                for warning in eb.get("budget_consistency_warnings", []):
                    if (
                        isinstance(warning, str)
                        and warning.startswith("Activities total was corrected from ")
                    ):
                        continue
                    st.warning(warning)

            # Render risk notes and saving tips as separate, styled sections.
            plan_text = res["result"]

            # Escape '$' so Streamlit markdown doesn't treat currency as LaTeX math
            def _escape_dollar_signs(text: str) -> str:
                """Replace bare $ with \\$ to prevent LaTeX interpretation."""
                import re as _re_esc
                # Escape $ that is NOT already escaped (i.e., not preceded by \)
                return _re_esc.sub(r'(?<!\\)\$', r'\\$', text)

            plan_text = _escape_dollar_signs(plan_text)

            budget_section, display_text = extract_markdown_section(
                plan_text,
                r"Programmatically Recalculated Budget(?:\s+\(.*\))?",
            )
            tips_section, display_text = extract_markdown_section(
                display_text,
                r"Money Saving Tips",
            )
            risk_section, display_text = extract_markdown_section(
                display_text,
                r"(?:Risk Notes?|Risks?)\s+(?:and|&)\s+Contingencies",
            )

            # 1. Main Markdown Travel Plan (sections below are rendered separately)
            display_text = re.sub(
                r'(?m)^#{1,6}\s*Top\s*Must-Visit\s*Attractions\s*$',
                '## Top Must-Visit Attractions',
                display_text,
                flags=re.IGNORECASE
            )
            attractions_heading = re.search(
                r"(?im)^#{1,6}\s*(?:[^\w\s]+\s*)?(?:Top\s*)?(?:10\s*)?"
                r"Must-Visit Attractions(?:\s*\([^)]*\))?\s*$",
                display_text,
            )
            itinerary_heading = re.search(
                r"(?im)^#{1,6}\s*(?:[^\w\s]+\s*)?Day[- ]by[- ]Day Itinerary\s*$",
                display_text,
            )
            section_headings = [
                match for match in (attractions_heading, itinerary_heading) if match
            ]
            if section_headings:
                first_section_start = min(match.start() for match in section_headings)
                preceding_text = display_text[:first_section_start].strip()
                sections_text = display_text[first_section_start:]
                attractions_section, sections_text = extract_markdown_section(
                    sections_text,
                    r"(?:Top\s*)?(?:10\s*)?Must-Visit Attractions(?:\s*\([^)]*\))?",
                )
                itinerary_section, sections_text = extract_markdown_section(
                    sections_text,
                    r"Day[- ]by[- ]Day Itinerary",
                )
                if preceding_text:
                    st.markdown(preceding_text, unsafe_allow_html=False)
                if attractions_section and itinerary_section:
                    attractions_column, itinerary_column = st.columns(2)
                    with attractions_column:
                        st.markdown(
                            f"{attractions_heading.group(0)}\n\n{attractions_section}",
                            unsafe_allow_html=False,
                        )
                    with itinerary_column:
                        st.markdown(
                            f"{itinerary_heading.group(0)}\n\n{itinerary_section}",
                            unsafe_allow_html=False,
                        )
                elif attractions_section:
                    st.markdown(
                        f"{attractions_heading.group(0)}\n\n{attractions_section}",
                        unsafe_allow_html=False,
                    )
                elif itinerary_section:
                    st.markdown(
                        f"{itinerary_heading.group(0)}\n\n{itinerary_section}",
                        unsafe_allow_html=False,
                    )
                if sections_text.strip():
                    st.markdown(sections_text, unsafe_allow_html=False)
            else:
                st.markdown(display_text, unsafe_allow_html=False)

            budget_currency = describe_currency(
                str(res.get("currency") or "destination currency")
            )
            card_sections = [
                (
                    "💰",
                    "Programmatically Recalculated Budget",
                    budget_currency,
                    budget_section,
                    "#2563eb",
                ),
                (
                    "⚠️",
                    "Risk Notes and Contingencies",
                    f"Currency used: {budget_currency}",
                    risk_section,
                    "#f97316",
                ),
                (
                    "💡",
                    "Money Saving Tips",
                    "",
                    tips_section,
                    "#16a34a",
                ),
            ]
            card_sections = [section for section in card_sections if section[3]]
            if card_sections:
                card_columns = st.columns(len(card_sections))
                for column, (icon, title, subtitle, content, accent_color) in zip(
                    card_columns,
                    card_sections,
                ):
                    with column:
                        with st.container(border=True):
                            render_card_heading(icon, title, accent_color, subtitle)
                            st.markdown(content, unsafe_allow_html=False)

            budget_data = res.get("extracted_budget")
            programmatic_budget = (
                budget_data.get("programmatic_budget", {})
                if isinstance(budget_data, dict)
                else {}
            )
            grand_total = programmatic_budget.get("grand_total")
            source_currency_match = re.match(
                r"\s*([A-Za-z]{3})\b",
                str(res.get("currency") or ""),
            )
            if isinstance(grand_total, (int, float)):
                st.markdown("#### Convert the estimated grand total")
                if source_currency_match:
                    source_code = source_currency_match.group(1).upper()
                    selected_label = st.selectbox(
                        "Display total in",
                        options=list(COMMON_CONVERSION_CURRENCIES),
                        index=0,
                        key="budget_conversion_currency",
                    )
                    target_code = COMMON_CONVERSION_CURRENCIES[selected_label]
                    source_symbol = str(res.get("currency_symbol") or source_code)
                    source_precision = 0 if source_code in {"VND", "JPY"} else 2
                    st.caption(
                        f"Converting {source_symbol}{grand_total:,.{source_precision}f} "
                        f"{source_code} to {target_code}"
                    )
                    if source_code == target_code:
                        rate = 1.0
                    else:
                        if st.button(
                            "Refresh exchange rate",
                            key="refresh_budget_conversion_rate",
                        ):
                            cached_exchange_rate.clear()
                        rate = cached_exchange_rate(source_code, target_code)

                    if rate is None:
                        st.info(
                            f"Live exchange rate from {source_code} to {target_code} is unavailable. "
                            "Please try again later."
                        )
                    else:
                        converted_total = grand_total * rate
                        target_precision = 0 if target_code in {"VND", "JPY"} else 2
                        st.metric(
                            f"Estimated total in {selected_label}",
                            f"{converted_total:,.{target_precision}f} {target_code}",
                        )
                        st.caption(
                            f"Latest available rate: 1 {source_code} = {rate:.6f} {target_code}. "
                            "Rate lookups refresh every 5 minutes; confirm with your payment provider."
                        )
                else:
                    st.info(
                        "The destination currency code is unavailable, so the total cannot be converted."
                    )

            # 3. Web Sources used by Tavily (only shown when Tavily was active)
            sources = res.get("sources", [])
            if sources:
                # Render a simple, always-visible styled block (no expander/dropdown)
                st.markdown(render_section_header(f"Web Sources Used by Agents ({len(sources)})", icon="🌐", subtitle="Pages fetched during plan generation"), unsafe_allow_html=True)

                # Flatten sources and render concise link list for clarity
                sources_html = """
                <div style="background:linear-gradient(135deg,#eef2ff 0%,#e0f2fe 100%);border:1px solid #bfdbfe;border-left:4px solid #3b82f6;border-radius:10px;padding:12px 16px;margin-bottom:12px;">
                  <div style="font-family:'Noto Sans',sans-serif;font-size:0.95rem;color:#0f172a;margin-bottom:8px;">The following pages were fetched live by Tavily during plan generation:</div>
                """

                # Show each source as a single-line link with its URL subtitle (no grouping)
                for s in sources:
                    label = s.get("title") or s.get("url")
                    label_safe = escape(str(label).strip())
                    url = escape(str(s.get("url", "")).strip(), quote=True)
                    sources_html += (
                        f"<div style='margin-bottom:8px;'>"
                        f"<a href=\"{url}\" target=\"_blank\" rel=\"noopener\" style='font-weight:600;color:#0369a1;text-decoration:none;'>{label_safe}</a>"
                        f"<div style='font-size:0.85rem;color:#64748b;margin-top:3px;'>{url}</div>"
                        f"</div>"
                    )

                sources_html += "</div>"
                st.markdown(sources_html, unsafe_allow_html=True)

            # 6. Download plan as markdown file
            st.download_button(
                label="📥 Download Travel Plan (Markdown)",
                data=res["result"],
                file_name="my_vacation_plan.md",
                mime="text/markdown"
            )
        else:
            st.info("Your personalized plan will appear here after you submit the trip details above.")
            st.caption("Or select “Run Default Demo” in Quick Actions to preview a sample plan.")

        travel_photo_url = (
            "https://images.unsplash.com/photo-1488646953014-85cb44e25828?"
            "q=80&w=1200&auto=format&fit=crop"
        )
        st.image(travel_photo_url, width=420)
