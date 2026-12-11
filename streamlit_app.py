import sys
from pathlib import Path

import streamlit as st

# ---------------------------------------------------------------------
# Make the src-layout package importable when Streamlit is run from the
# project root:
#   streamlit run streamlit_app.py
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from travelpathfinder.TravelAgent import (  # noqa: E402
    APP_NAME,
    resume_travel_agent,
    run_travel_agent,
)


# ================================ Page setup ================================

st.set_page_config(
    page_title="TravelPathfinder AI",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("✈️ TravelPathfinder AI")
st.caption("AI-powered multi-agent travel planning")

st.markdown(
    """
Plan your trip with specialized AI agents for flights, hotels, weather,
budget analysis, and day-by-day itineraries.
"""
)


# ============================== Session state ================================

DEFAULTS = {
    "trip_result": None,
    "pending_thread_id": None,
    "draft_itinerary": "",
    "final_response": "",
    "last_query": "",
    "error_message": None,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def clear_current_trip():
    """Clear the previous trip before starting a new one."""
    st.session_state.trip_result = None
    st.session_state.pending_thread_id = None
    st.session_state.draft_itinerary = ""
    st.session_state.final_response = ""
    st.session_state.error_message = None


def show_agent_results(result: dict):
    """Show the specialist-agent outputs returned by the backend."""
    sections = [
        ("Flight information", "flight_results", "✈️"),
        ("Hotel suggestions", "hotel_results", "🏨"),
        ("Weather information", "weather_results", "🌤️"),
        ("Budget analysis", "budget_results", "💰"),
        ("Draft itinerary", "itinerary", "🗺️"),
    ]

    available = [
        (title, key, icon)
        for title, key, icon in sections
        if result.get(key)
    ]

    if available:
        st.subheader("Agent research")
        for title, key, icon in available:
            with st.expander(f"{icon} {title}", expanded=(key == "itinerary")):
                st.markdown(str(result.get(key, "")))


def show_trip_metadata(result: dict):
    """Display the supervisor's routing and extracted trip constraints."""
    with st.expander("Trip analysis", expanded=False):
        selected_agents = result.get("selected_agents") or []
        constraints = result.get("trip_constraints") or {}

        st.markdown("**Selected agents**")
        if selected_agents:
            st.write(", ".join(selected_agents))
        else:
            st.write("No specialist agents selected.")

        st.markdown("**Extracted trip constraints**")
        if constraints:
            st.json(constraints)
        else:
            st.write("No trip constraints were extracted.")

        reasoning = result.get("supervisor_reasoning")
        if reasoning:
            st.markdown("**Supervisor reasoning**")
            st.write(reasoning)

        calls = result.get("llm_calls")
        if calls is not None:
            st.caption(f"Reported LLM calls: {calls}")


# ================================ Sidebar ====================================

with st.sidebar:
    st.header("About")
    st.write(
        "TravelPathfinder uses a LangGraph multi-agent workflow to research "
        "and prepare a travel plan."
    )
    st.divider()
    st.markdown("**Specialist agents**")
    st.markdown(
        """
        - ✈️ Flight agent
        - 🏨 Hotel agent
        - 🌤️ Weather agent
        - 💰 Budget agent
        - 🗺️ Itinerary agent
        """
    )
    st.divider()
    st.caption("Human review is required before the final plan is generated.")


# ============================== New trip form ================================

st.subheader("Plan a new trip")

with st.form("travel_request_form", clear_on_submit=False):
    user_query = st.text_area(
        "Describe your travel plans",
        placeholder=(
            "Example: Plan a 5-day family trip from Delhi to Goa "
            "with a budget of ₹50,000. Include flights, hotels, weather "
            "and a day-by-day itinerary."
        ),
        height=130,
        key="travel_query_input",
    )
    generate_trip = st.form_submit_button(
        "Generate travel plan",
        type="primary",
        use_container_width=True,
    )

if generate_trip:
    if not user_query.strip():
        st.warning("Please describe your travel plans first.")
    else:
        clear_current_trip()
        st.session_state.last_query = user_query.strip()

        try:
            with st.spinner("Travel agents are researching your trip..."):
                result = run_travel_agent(user_query.strip())

            st.session_state.trip_result = result

            if result.get("requires_approval"):
                st.session_state.pending_thread_id = result.get("thread_id")
                st.session_state.draft_itinerary = (
                    result.get("itinerary") or result.get("answer") or ""
                )
            else:
                st.session_state.final_response = result.get("answer", "")

        except Exception as exc:
            st.session_state.error_message = str(exc)


# ============================== Error display ================================

if st.session_state.error_message:
    st.error("Something went wrong while generating the travel plan.")
    st.exception(Exception(st.session_state.error_message))


# ================================ Trip output ================================

result = st.session_state.trip_result

if result:
    st.divider()

    if not result.get("guardrail_allowed", True):
        st.warning(
            result.get("guardrail_reason")
            or result.get("answer")
            or f"{APP_NAME} can only help with travel-related requests."
        )

    else:
        show_trip_metadata(result)
        show_agent_results(result)

        # -------------------------- Human approval --------------------------

        if result.get("requires_approval") and st.session_state.pending_thread_id:
            st.divider()
            st.subheader("👤 Review your itinerary")

            st.info(
                "Your specialist agents have prepared a draft. "
                "Review it below and approve it, or request changes."
            )

            draft = (
                st.session_state.draft_itinerary
                or result.get("answer", "")
            )
            if draft:
                st.markdown(draft)

            with st.form("human_review_form"):
                review_feedback = st.text_area(
                    "Feedback (optional when approving)",
                    placeholder=(
                        "Example: Reduce hotel costs, add more sightseeing, "
                        "or include vegetarian restaurant suggestions."
                    ),
                    height=110,
                )

                col1, col2 = st.columns(2)
                with col1:
                    approve = st.form_submit_button(
                        "Approve itinerary",
                        type="primary",
                        use_container_width=True,
                    )
                with col2:
                    request_revision = st.form_submit_button(
                        "Request revision",
                        use_container_width=True,
                    )

            if approve or request_revision:
                try:
                    with st.spinner("Preparing your final travel plan..."):
                        resumed_result = resume_travel_agent(
                            thread_id=st.session_state.pending_thread_id,
                            approved=bool(approve),
                            feedback=review_feedback.strip(),
                        )

                    st.session_state.trip_result = resumed_result
                    st.session_state.pending_thread_id = (
                        resumed_result.get("thread_id")
                        if resumed_result.get("requires_approval")
                        else None
                    )

                    if resumed_result.get("requires_approval"):
                        st.session_state.draft_itinerary = (
                            resumed_result.get("itinerary")
                            or resumed_result.get("answer")
                            or ""
                        )
                    else:
                        st.session_state.final_response = (
                            resumed_result.get("answer", "")
                        )

                    st.rerun()

                except Exception as exc:
                    st.error("Could not resume the travel-planning workflow.")
                    st.exception(exc)

        # ---------------------------- Final plan ----------------------------

        elif st.session_state.final_response or result.get("answer"):
            st.divider()
            st.subheader("✅ Final travel plan")
            final_text = (
                st.session_state.final_response
                or result.get("answer", "")
            )
            st.markdown(final_text)

            st.download_button(
                label="Download travel plan",
                data=final_text,
                file_name="travel_plan.md",
                mime="text/markdown",
                use_container_width=False,
            )

        # ---------------------------- New trip ------------------------------

        if not result.get("requires_approval"):
            if st.button("Plan another trip", use_container_width=True):
                clear_current_trip()
                st.session_state.last_query = ""
                st.rerun()


st.divider()
st.caption("TravelPathfinder AI • Powered by LangGraph, LangChain and MCP")
