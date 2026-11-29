"""BC Hydro demand forecasting dashboard (Gradio).

    python app.py                 # http://127.0.0.1:7860
    python app.py --share         # also a temporary public link (your computer must stay on)

Organised by the question each tab answers, for BC Hydro grid operations and
load-forecasting analysts:
    Overview                         the three operator questions answered, plus data, method, glossary and limits
    Operations                       Tomorrow (will tomorrow need action?) and This week (is a cold snap coming?)
    Model Performance                how accurate the live forecast has been, and when it misses
    EDA                              what drives demand (exploratory analysis)
    Model Selection & Calibration    self-correction, model selection and the retrain log (model evaluation)

On Hugging Face Spaces, set DB_URL to the published database (see README).
"""
import os
import sys

import gradio as gr

from bchydro import dashboard as D

D.refresh()

ALL_VERSIONS = [D.VERSION_LABEL[v] for v in ["retrained", "bias_corrected", "frozen", "baseline"]]
CITIES = list(D.CITY_COL)
CSS = """
.gradio-container {max-width: 1240px !important}
#status {font-size: 0.9em; color: var(--body-text-color-subdued)}
/* Gradio puts elem_classes on both the outer block and the inner text, which drew a box inside a box.
   Style the outer block only, flatten the inner one, and use theme colours so text is readable in dark mode. */
.card-col {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 6px 18px 14px;
            background: var(--block-background-fill); min-height: 250px; justify-content: space-between}
.card-col button {flex: 0 0 auto !important; min-height: 0 !important; height: 34px; max-height: 34px}
.block.action {background: var(--color-accent-soft) !important; border: none !important;
               border-left: 4px solid var(--color-accent) !important; border-radius: 6px !important;
               padding: 10px 16px !important; box-shadow: none !important}
.prose.action {background: transparent !important; border: none !important; box-shadow: none !important;
                            padding: 0 !important; margin: 0 !important; min-height: 0}
.prose.action, .prose.action * {color: var(--body-text-color) !important}
.question h2 {margin-top: 8px !important}
.lead {color: var(--body-text-color); opacity: 0.8}
/* Sliders: drag the bar; the number beside it only shows the value (no second input with up/down arrows) */
.gradio-container input[data-testid="number-input"] {pointer-events: none; appearance: textfield;
    -moz-appearance: textfield; border: none !important; background: transparent !important; font-weight: 600;
    text-align: right}
.gradio-container input[data-testid="number-input"]::-webkit-inner-spin-button,
.gradio-container input[data-testid="number-input"]::-webkit-outer-spin-button {-webkit-appearance: none; margin: 0}
.gradio-container .tab-like-container {border: none !important}
/* Charts in dark mode: transparent backgrounds come from the figures; recolour text, grid and the black
   'actual' line so they read on a dark panel. Light mode is untouched. */
.dark .js-plotly-plot .main-svg text:not(.heatmap-label > text) {fill: #e5e7eb !important}  /* cell labels keep their own contrast */
.dark .js-plotly-plot .gridlayer path, .dark .js-plotly-plot .zerolinelayer path {stroke: rgba(255,255,255,0.12) !important}
.dark .js-plotly-plot path[style*="stroke: rgb(17, 24, 39)"] {stroke: #e5e7eb !important}
.dark .js-plotly-plot path[style*="fill: rgb(17, 24, 39)"] {fill: #e5e7eb !important}
.dark .js-plotly-plot .annotation rect.bg {fill: #1f2937 !important}
.dark .js-plotly-plot .hoverlayer path {fill: #1f2937 !important}
.dark .js-plotly-plot .rangeslider-bg {fill: #111827 !important}
"""


def question(q: str, why: str) -> None:
    gr.Markdown(f"## {q}\n<span class='lead'>{why}</span>", elem_classes="question")


def how_to_read(text: str) -> None:
    with gr.Accordion("How to read this", open=False):
        gr.Markdown(text)


with gr.Blocks(title="BC Hydro demand forecast") as demo:
    gr.Markdown("# BC Hydro demand forecast\n"
                "Day-ahead electricity demand for the BC Hydro grid, built for **grid operations and load-forecasting "
                "analysts** who decide each day how dams, imports and exports will cover tomorrow's demand. "
                "Each tab answers one question; its first line is the answer.")
    status = gr.Markdown(elem_id="status")

    with gr.Tabs() as main_tabs:
        # ------------------------------------------------------------ Overview
        with gr.Tab("Overview", id="overview"):
            gr.Markdown("### Today's answers to the three operator questions")
            with gr.Row(equal_height=True):
                with gr.Column(elem_classes="card-col"):
                    card1 = gr.Markdown()
                    go_tomorrow = gr.Button("Open Operations → Tomorrow", size="sm")
                with gr.Column(elem_classes="card-col"):
                    card2 = gr.Markdown()
                    go_week = gr.Button("Open Operations → This week", size="sm")
                with gr.Column(elem_classes="card-col"):
                    card3 = gr.Markdown()
                    go_perf = gr.Button("Open Model Performance", size="sm")
            gr.Markdown("""
### How this dashboard is organised

| Tab | Question it answers | For |
|---|---|---|
| **Operations → Tomorrow** | Will tomorrow's demand need action? What if it is colder than forecast? | Operators, daily |
| **Operations → This week** | Is a cold snap coming in the next few days? | Operators and planners |
| **Model Performance** | How accurate has the forecast been, and when does it miss? | Operators deciding how much to rely on it |
| **EDA** | What drives demand: cold, time of day, weekends, season? | Analysts; background for the model |
| **Model Selection & Calibration** | Which model was chosen, does self-correction work, and when did it retrain? | Model review |
""")
            gr.Markdown(f"""
### About this dashboard

**Who it is for.** BC Hydro grid operations and load-forecasting analysts. More than 90% of BC Hydro's
generation is hydroelectric, and reservoir water is limited in dry years, so knowing tomorrow's demand
well means releasing only the water needed and arranging imports early rather than at short notice.

**Data.** BC Hydro hourly balancing-authority load (2015 on, published each weekday for the day before);
Open-Meteo weather for Vancouver, Victoria, Kelowna and Prince George (forecasts as issued from 2022,
reanalysis before); BC statutory holidays. All in one SQLite database, refreshed by a scheduled job at
09:17 and 12:47 Pacific.

**Method.** A LightGBM model forecasts each hour from the calendar, temperature, heating and cooling degree
days, and demand at least 7 days old (what is published by 09:30, even on weekends). Two extra models give
the likely range. The forecast corrects itself daily for recent bias and retrains weekly or when errors grow.

**Glossary**

| Term | Meaning |
|---|---|
| Average error (MAPE) | How far the forecast was from actual demand, as a % of actual, averaged over hours |
| Likely range | The band that about 80% of actual hours fell inside over the past year |
| High alert / Critical alert | Alert levels: percentiles of past winter daily peaks (default 75th and 95th) |
| Headroom | How many MW a forecast peak sits below the High alert level |
| Heating degree days (HDD) | How far a day's mean temperature is below 18 °C: a measure of heating need |
| Replay | The year since 15 Nov 2025 re-run one day at a time, using only data published by then |
| Bias fix | A correction for each hour of the day, from the forecast's recent errors |

**Limits.** These are experimental forecasts, not BC Hydro's. The archived weather forecasts are
short-range, so replay scores are slightly better than a true day-ahead run would be. Extreme peaks are
under-stated: in the replay year the forecast flagged neither of the 2 days that reached Critical alert.
A day also counts as Critical alert when its peak is within 3% of the highest hour on record in this data
({D.record_peak()[0]:,.0f} MW on {D.record_peak()[1]:%d %b %Y}).
""")

        # ------------------------------------------------------------ Operations
        with gr.Tab("Operations", id="ops"):
            with gr.Accordion("Alert settings (apply to Tomorrow and This week)", open=False):
                with gr.Row():
                    watch_pct = gr.Slider(50, 95, value=D.DEFAULT_PCT[0], step=1,
                                          label="High alert: percentile of past winter daily peaks")
                    high_pct = gr.Slider(80, 99.5, value=D.DEFAULT_PCT[1], step=0.5,
                                         label="Critical alert: percentile of past winter daily peaks")
                thr_note = gr.Markdown()
            dl_forecast = gr.DownloadButton("Download tomorrow's hourly forecast and the 7-day outlook (Excel)",
                                            size="sm")
            with gr.Tabs() as ops_tabs:
                with gr.Tab("Tomorrow", id="tomorrow"):
                    question("Will tomorrow's demand need action?",
                             "The hourly forecast for tomorrow, its peak, and what to do about it.")
                    t_answer = gr.Markdown()
                    t_action = gr.Markdown(elem_classes="action")
                    shift = gr.Slider(-10, 5, value=0, step=1,
                                      label="What if it is colder or warmer than forecast? (°C, applied to every hour)")
                    t_plot = gr.Plot(show_label=False)
                    how_to_read(D.TOMORROW_HELP)
                with gr.Tab("This week", id="week"):
                    question("Is a cold snap coming in the next few days?",
                             "Each day's forecast peak against the alert levels, with the temperature driving it.")
                    w_answer = gr.Markdown()
                    w_temp = gr.Dropdown(CITIES, value=CITIES[0], label="Temperature shown in the lower panel")
                    w_plot = gr.Plot(show_label=False)
                    w_table = gr.Dataframe(interactive=False, wrap=True)
                    how_to_read(D.WEEK_HELP)

        # ------------------------------------------------------------ Model Performance
        with gr.Tab("Model Performance", id="perf"):
            question("How accurate has the forecast been, and when does it miss?",
                     "The live forecast's past performance, so you know how much to rely on it.")
            with gr.Row():
                a_preset = gr.Radio(D.PRESETS, value="Full year since cutoff", label="Period")
                a_group = gr.Radio(D.GROUPS, value="Temperature", label="Break errors down by")
            with gr.Row(visible=False) as a_custom:
                a_start = gr.DateTime("2026-01-01", include_time=False, type="string", label="From")
                a_end = gr.DateTime("2026-01-31", include_time=False, type="string", label="To")
            a_answer = gr.Markdown()
            a_plot1 = gr.Plot(show_label=False)
            gr.Markdown("### Does it warn on the right days?")
            a_alert = gr.Markdown()
            a_plot3 = gr.Plot(show_label=False)
            gr.Markdown("### Live forecasts so far")
            gr.Markdown(D.LIVE_TABLE_NOTE)
            live_tbl = gr.Dataframe(interactive=False, wrap=True)
            gr.Markdown("### Look back at a past day")
            a_day = gr.Dropdown(label="Day", choices=[])
            a_plot2 = gr.Plot(show_label=False)
            how_to_read(D.ACCURACY_HELP)
            a_spare = gr.Markdown(visible=False)

        # ------------------------------------------------------------ EDA
        with gr.Tab("EDA", id="eda"):
            question("What drives BC electricity demand?",
                     "The patterns behind the forecast: temperature, time of day, weekends and season.")
            with gr.Row():
                u_preset = gr.Radio(D.DRIVER_PRESETS, value="Last 12 months", label="Period")
                u_types = gr.CheckboxGroup(["Weekday", "Weekend", "Holiday"], value=["Weekday", "Weekend", "Holiday"],
                                           label="Day types")
                u_city = gr.Dropdown(CITIES, value=CITIES[0], label="Temperature")
            u_answer = gr.Markdown()
            u_plot1 = gr.Plot(show_label=False)
            u_plot2 = gr.Plot(show_label=False)
            u_plot3 = gr.Plot(show_label=False)
            how_to_read(D.DRIVERS_HELP)

        # ------------------------------------------------------------ Model Selection & Calibration
        with gr.Tab("Model Selection & Calibration", id="models"):
            gr.Markdown("For model review: how the model was chosen, whether correcting it beats leaving it alone, "
                        "and every retrain. Operators can skip this tab.", elem_classes="lead")
            with gr.Tabs():
                with gr.Tab("Self-correction"):
                    question("Does correcting the model beat leaving it alone?",
                             "Four versions forecast every day since the 15 Nov 2025 cutoff; only some correct themselves.")
                    with gr.Row():
                        c_phase = gr.Radio(["Both", "Replay", "Live"], value="Both", label="Phase")
                        c_preset = gr.Radio(D.CORRECTION_PRESETS, value="Full year since cutoff", label="Period")
                    with gr.Row(visible=False) as c_custom:
                        c_start = gr.DateTime("2025-11-16", include_time=False, type="string", label="From")
                        c_end = gr.DateTime("2026-11-16", include_time=False, type="string", label="To")
                    with gr.Row():
                        c_versions = gr.CheckboxGroup(ALL_VERSIONS, value=ALL_VERSIONS, label="Versions to compare")
                        c_focus = gr.Dropdown(ALL_VERSIONS[:3], value=ALL_VERSIONS[0], label="Version in the error heatmap")
                    c_answer = gr.Markdown()
                    c_plot1 = gr.Plot(show_label=False)
                    c_plot2 = gr.Plot(show_label=False)
                    c_plot3 = gr.Plot(show_label=False)
                    c_plot4 = gr.Plot(show_label=False)
                    with gr.Accordion("Full metrics table", open=False):
                        c_table = gr.Dataframe(interactive=False)
                    dl_correction = gr.DownloadButton("Download these results (Excel)", size="sm")
                    how_to_read(D.CORRECTION_HELP)
                with gr.Tab("Model selection (2024)"):
                    question("Which model, and why?", "Candidate models scored on 2024, a year none of them was trained "
                             "on, and what the chosen model relies on.")
                    s_answer = gr.Markdown()
                    s_plot = gr.Plot(show_label=False)
                    s_table = gr.Dataframe(interactive=False)
                    how_to_read(D.SELECTION_HELP)
                    gr.Markdown("### What does the forecast rely on?")
                    r_answer = gr.Markdown()
                    r_plot = gr.Plot(show_label=False)
                    with gr.Accordion("Top inputs by share of the model's decisions (gain)", open=False):
                        r_table = gr.Dataframe(interactive=False)
                    how_to_read(D.RELIANCE_HELP)
                with gr.Tab("Retrain log"):
                    question("When did the model retrain, and why?", "Every retrain attempt, newest first.")
                    l_answer = gr.Markdown()
                    l_table = gr.Dataframe(interactive=False)
                    how_to_read(D.LOG_HELP)

    # ------------------------------------------------------------ wiring
    def on_load(watch, high):
        D.refresh()
        days = D.past_days("Full year since cutoff", "", "")
        sel_answer, sel_plot, sel_table = D.model_selection()
        rel_answer, rel_plot, rel_table = D.feature_reliance()
        log_answer, log_table = D.retrain_log()
        return (D.status_line(), *D.overview(watch, high), D.threshold_note(watch, high),
                gr.update(choices=days, value=days[0] if days else None),
                sel_answer, sel_plot, sel_table, rel_answer, rel_plot, rel_table, log_answer, log_table, D.live_days_table(),
                D.export_forecast(watch, high))

    t_in, w_in = [shift, watch_pct, high_pct], [watch_pct, high_pct, w_temp]
    a_in = [a_preset, a_start, a_end, a_group, a_day]
    u_in = [u_preset, u_types, u_city]
    c_in = [c_phase, c_preset, c_start, c_end, c_versions, c_focus]
    t_out, w_out = [t_answer, t_action, t_plot], [w_answer, w_plot, w_table]
    a_out = [a_answer, a_alert, a_plot1, a_plot2, a_plot3, a_spare]
    u_out = [u_answer, u_plot1, u_plot2, u_plot3]
    c_out = [c_answer, c_plot1, c_plot2, c_plot3, c_plot4, c_table, dl_correction]

    def correction_view(*args):
        return (*D.self_correction(*args), D.export_correction(*args))

    def everything(*v):
        return (*D.tomorrow(*v[0:3]), *D.this_week(*v[3:6]), *D.accuracy(*v[6:11]),
                *D.drivers(*v[11:14]), *correction_view(*v[14:20]))

    demo.load(on_load, [watch_pct, high_pct],
              [status, card1, card2, card3, thr_note, a_day, s_answer, s_plot, s_table, r_answer, r_plot, r_table,
               l_answer, l_table, live_tbl,
               dl_forecast]).then(
        everything, t_in + w_in + a_in + u_in + c_in, t_out + w_out + a_out + u_out + c_out)

    for comp in [watch_pct, high_pct]:
        comp.change(lambda w, h: (D.threshold_note(w, h), *D.overview(w, h), D.export_forecast(w, h)),
                    [watch_pct, high_pct], [thr_note, card1, card2, card3, dl_forecast])
        comp.change(D.this_week, w_in, w_out)
    for comp in t_in:
        comp.change(D.tomorrow, t_in, t_out)
    w_temp.change(D.this_week, w_in, w_out)

    def preset_changed(preset, start, end):
        days = D.past_days(preset, start, end)
        return gr.update(visible=preset == "Custom"), gr.update(choices=days, value=days[0] if days else None)

    a_preset.change(preset_changed, [a_preset, a_start, a_end], [a_custom, a_day]).then(D.accuracy, a_in, a_out)
    for comp in [a_start, a_end]:
        comp.change(preset_changed, [a_preset, a_start, a_end], [a_custom, a_day]).then(D.accuracy, a_in, a_out)
    for comp in [a_group, a_day]:
        comp.change(D.accuracy, a_in, a_out)
    for comp in u_in:
        comp.change(D.drivers, u_in, u_out)
    c_preset.change(lambda p: gr.update(visible=p == "Custom"), c_preset, c_custom)
    for comp in [c_phase, c_preset, c_versions, c_focus]:
        comp.change(correction_view, c_in, c_out)
    for comp in [c_start, c_end]:
        comp.change(correction_view, c_in, c_out)

    # Overview card buttons open the matching tab
    go_tomorrow.click(lambda: (gr.Tabs(selected="ops"), gr.Tabs(selected="tomorrow")), None, [main_tabs, ops_tabs])
    go_week.click(lambda: (gr.Tabs(selected="ops"), gr.Tabs(selected="week")), None, [main_tabs, ops_tabs])
    go_perf.click(lambda: gr.Tabs(selected="perf"), None, main_tabs)


if __name__ == "__main__":
    # No fixed address: Gradio listens on 127.0.0.1 locally and on the address Hugging Face
    # Spaces sets (GRADIO_SERVER_NAME / GRADIO_SERVER_PORT). HOST and PORT still override.
    # `python app.py --share` (or SHARE=1) also prints a temporary public gradio.live link.
    share = "--share" in sys.argv or os.getenv("SHARE", "").lower() in ("1", "true", "yes")
    demo.launch(server_name=os.getenv("HOST") or None,
                server_port=int(os.environ["PORT"]) if os.getenv("PORT") else None,
                share=share, theme=gr.themes.Soft(primary_hue="blue", font=["Arial", "Helvetica", "sans-serif"]), css=CSS)
