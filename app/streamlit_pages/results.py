from __future__ import annotations

import traceback

import altair as alt
import pandas as pd
import streamlit as st

from app.calculation_job import CalculationJob
from app.debug_bundle import create_debug_bundle, write_error_log
from app.streamlit_runtime import build_parameters, new_work_directory


def _numeric_total(frame: pd.DataFrame, column: str) -> float:
    """Агрегация показателей для KPI"""
    if column not in frame:
        return 0.0
    values = pd.to_numeric(frame.loc[frame["Зона"] != "Всего", column], errors="coerce")
    return float(values.fillna(0).sum())


def _start_requested_calculation() -> None:
    if not st.session_state.get("calculation_requested"):
        return
    if st.session_state.get("calculation_job") is not None:
        st.session_state.calculation_requested = False
        return
    st.session_state.calculation_requested = False
    st.session_state.calculation_error = None
    st.session_state.calculation_cancelled = False
    st.session_state.result_summary = None
    st.session_state.result_zip = None
    st.session_state.calculation_debug_zip = None
    st.session_state.calculation_debug_zip_name = None
    work_dir = new_work_directory()
    try:
        with st.spinner("Подготавливаем исходные данные…"):
            parameters = build_parameters(work_dir)
        job = CalculationJob(parameters)
        st.session_state.calculation_job = job
        st.session_state.calculation_running = True
        job.start()
    except Exception as error:
        traceback_text = traceback.format_exc()
        st.session_state.calculation_running = False
        st.session_state.calculation_error = str(error)
        st.session_state.calculation_logs = [traceback_text]
        try:
            write_error_log(work_dir, error, traceback_text)
            debug_zip, debug_zip_name = create_debug_bundle(work_dir=work_dir)
            st.session_state.calculation_debug_zip = debug_zip
            st.session_state.calculation_debug_zip_name = debug_zip_name
        except Exception as debug_error:
            st.session_state.calculation_logs.append(
                f"Не удалось сформировать диагностический архив: {debug_error}"
            )


@st.fragment(run_every=1)
def _calculation_panel() -> None:
    job = st.session_state.get("calculation_job")
    if job is None:
        return
    snapshot = job.snapshot()
    status = snapshot["status"]
    if status == "completed":
        summary, result_zip, result_zip_name = job.result()
        st.session_state.result_summary = summary
        st.session_state.result_zip = result_zip
        st.session_state.result_zip_name = result_zip_name
        st.session_state.calculation_running = False
        st.session_state.calculation_job = None
        st.session_state.calculation_logs = snapshot["logs"]
        st.rerun(scope="app")
    if status in {"failed", "cancelled"}:
        st.session_state.calculation_running = False
        st.session_state.calculation_error = snapshot["error"] if status == "failed" else None
        st.session_state.calculation_cancelled = status == "cancelled"
        st.session_state.calculation_logs = snapshot["logs"]
        if status == "failed":
            debug_zip, debug_zip_name = job.debug_bundle()
            st.session_state.calculation_debug_zip = debug_zip
            st.session_state.calculation_debug_zip_name = debug_zip_name
        st.session_state.calculation_job = None
        st.rerun(scope="app")

    with st.container(border=True):
        st.subheader("Расчёт выполняется")
        progress = snapshot["progress"]
        st.progress(progress, text=f"Выполнено {progress}%")
        if snapshot["cancel_requested"]:
            st.warning("Отмена запрошена. Текущий шаг будет завершён безопасно.")
        elif st.button("Отменить расчёт", icon=":material/stop_circle:"):
            job.cancel()
            st.rerun(scope="fragment")
        with st.expander("Журнал расчёта", expanded=True):
            logs = snapshot["logs"]
            st.code("\n".join(logs[-100:]) if logs else "Запуск…", language=None, height=260)


def _zone_chart(frame: pd.DataFrame, column: str, title: str, color: str) -> alt.LayerChart:
    """Построение графиков"""

    data = frame[["Зона", column]].rename(columns={"Зона": "zone", column: "value"}).copy()
    data["value"] = pd.to_numeric(data["value"], errors="coerce").fillna(0)
    data = data.sort_values("zone", key=lambda x: pd.to_numeric(x, errors="coerce")).reset_index(drop=True)
    data["zone"] = "Зона " + data["zone"].astype(str)
    order = data["zone"].tolist()
    number_format = ",.0f" if "скважин" in column.lower() else ",.1f"

    bars = alt.Chart(data).mark_bar(color=color, cornerRadiusEnd=3, size=12).encode(
        x=alt.X("value:Q", title=None, scale=alt.Scale(zero=True, nice=True),
                axis=alt.Axis(grid=True, tickCount=4)),
        y=alt.Y("zone:N", sort=order, title=None,
                axis=alt.Axis(labelLimit=80, labelPadding=5, labelOverlap=False)),
        tooltip=[alt.Tooltip("zone:N", title="Зона"),
                 alt.Tooltip("value:Q", title=title, format=number_format)],
    )
    labels = alt.Chart(data).mark_text(
        align="left", baseline="middle", dx=4, fontSize=10
    ).encode(
        x="value:Q",
        y=alt.Y("zone:N", sort=order),
        text=alt.Text("value:Q", format=number_format),
    )
    height = max(150, len(data) * 25)
    return (bars + labels).properties(title=alt.TitleParams(text=title,
                                                            anchor="middle",
                                                            fontSize=14,
                                                            fontWeight="normal",
                                                            offset=12
                                                            ),
                                      height=height,
                                      padding={"right": 48}
                                      ).configure_view(stroke=None).configure(
        locale=alt.Locale(number=alt.NumberLocale(
            decimal=".",
            thousands=" ",
            grouping=[3],
            currency=["", ""])
        )
    )


def _render_results(summary: pd.DataFrame, download_placeholder) -> None:
    """Отображение KPI, графиков и таблицы"""
    zones = int((summary["Зона"] != "Всего").sum()) if "Зона" in summary else 0
    wells = _numeric_total(summary, "Количество\nскважин")
    reserves = _numeric_total(summary, "Запасы, тыс т")
    oil = _numeric_total(summary, "Накопленная добыча\nнефти, тыс.т")

    st.markdown("""
        <style>
            [data-testid="stMetric"] {display: flex; flex-direction: column;}
            [data-testid="stMetricValue"] {order: 0;}
            
            /* Размер шрифта подписей KPI */
            [data-testid="stMetricLabel"] {order: 1; margin-top: 7px;}
            [data-testid="stMetricLabel"] p {
                font-size: 16px !important;
                font-weight: 400 !important;
            }
        </style>
        """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4, gap="small")

    col1.metric("Перспективных зон, шт.", f"{zones}", border=True, icon=":material/grid_view:", width="stretch")
    col2.metric("Проектных скважин, шт.", f"{wells:,.0f}".replace(",", " "), border=True,
                icon=":material/oil_barrel:", width="stretch")
    col3.metric("Запасы, тыс. т", f"{reserves:,.1f}".replace(",", " "), border=True, icon=":material/database:",
                width="stretch")
    col4.metric("Прогноз добычи нефти, тыс. т", f"{oil:,.1f}".replace(",", " "), border=True,
                icon=":material/trending_up:", width="stretch")

    zone_rows = summary[summary["Зона"] != "Всего"].copy() if "Зона" in summary else pd.DataFrame()
    if not zone_rows.empty:
        st.subheader("Сравнение зон")
        left, right = st.columns(2, gap="medium")
        if "Запасы, тыс т" in zone_rows:
            left.altair_chart(_zone_chart(zone_rows, "Запасы, тыс т", "Запасы, тыс. т", "#246BCE"),
                              width="stretch")
        if "Количество\nскважин" in zone_rows:
            right.altair_chart(_zone_chart(zone_rows, "Количество\nскважин", "Скважины, шт.", "#E06C3B"),
                               width="stretch")

    st.subheader("Детализация по зонам")
    display = summary.copy().reset_index(drop=True)

    for col in display.columns:
        if col == "Зона":
            continue

        if "количество\nскважин" in col.lower():
            number_format = ".0f"
        elif "индекс успешности" in col.lower():
            number_format = ".2f"
        else:
            number_format = ".1f"

        display[col] = pd.to_numeric(display[col], errors="coerce").map(
            lambda x: format(x, number_format) if pd.notna(x) else ""
        )

    styled = display.fillna("").style.apply(
        lambda row: ["font-weight: bold; background-color: #E8F0FA;" if row["Зона"] == "Всего" else ""] * len(row),
        axis=1)

    st.dataframe(styled, width="stretch", hide_index=True, height=360)

    if st.session_state.get("result_zip"):
        download_placeholder.download_button(
            "Скачать результаты", data=st.session_state.result_zip,
            file_name=st.session_state.result_zip_name or "Результаты_АВНС.zip", mime="application/zip",
            type="primary", icon=":material/download:", width="content",
        )


def show():
    with st.container(horizontal=True,
                      horizontal_alignment="distribute",
                      vertical_alignment="center"):

        st.header("Результаты", width="content")
        download_placeholder = st.empty()

    _start_requested_calculation()
    if st.session_state.get("calculation_job") is not None:
        _calculation_panel()
    if st.session_state.get("calculation_error"):
        st.error(f"Расчёт завершился с ошибкой: {st.session_state.calculation_error}")
        if st.session_state.get("calculation_debug_zip"):
            st.warning(
                "Диагностический архив может содержать исходные производственные данные. "
                "Он не отправляется автоматически — передавайте его разработчикам только "
                "по согласованному защищённому каналу.",
                icon=":material/security:",
            )
            st.download_button(
                "Скачать данные для диагностики",
                data=st.session_state.calculation_debug_zip,
                file_name=(
                        st.session_state.calculation_debug_zip_name
                        or "Диагностика_АВНС.zip"
                ),
                mime="application/zip",
                icon=":material/bug_report:",
                width="stretch",
                on_click="ignore",
            )
        with st.expander("Журнал расчёта", expanded=True):
            st.code("\n".join(st.session_state.get("calculation_logs", [])[-100:]), language=None)
    elif st.session_state.get("calculation_cancelled"):
        st.warning("Расчёт отменён.")
        with st.expander("Журнал расчёта"):
            st.code("\n".join(st.session_state.get("calculation_logs", [])[-100:]), language=None)
    summary = st.session_state.get("result_summary")
    if summary is None:
        if (
                not st.session_state.get("calculation_running")
                and not st.session_state.get("calculation_error")
                and not st.session_state.get("calculation_cancelled")
        ):
            st.info("Результаты появятся здесь после завершения расчёта.")
        return
    if not isinstance(summary, pd.DataFrame):
        summary = pd.DataFrame(summary)
    _render_results(summary, download_placeholder)
