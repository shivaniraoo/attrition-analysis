import pandas as pd
import pytest
from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "employee_id": [1, 2, 3, 4, 5, 6],
        "department": ["Sales", "Sales", "HR", "HR", "IT", "IT"],
        "monthly_income": [4000.0, 6000.0, 5000.0, 7000.0, 8000.0, 9000.0],
        "job_satisfaction": [1, 4, 2, 3, 1, 4],
        "overtime": ["Yes", "No", "Yes", "No", "No", "No"],
        "attrition": ["Yes", "No", "Yes", "No", "No", "No"],
    })


# --- attrition_rate ---

def test_attrition_rate_returns_expected_percent():
    df = pd.DataFrame({
        "employee_id": [1, 2, 3, 4],
        "department": ["Sales", "Sales", "HR", "HR"],
        "attrition": ["Yes", "No", "No", "Yes"],
    })
    assert attrition_rate(df) == 50.0


def test_attrition_rate_all_leavers():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["Yes", "Yes"]})
    assert attrition_rate(df) == 100.0


def test_attrition_rate_no_leavers():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


# --- attrition_by_department ---

def test_attrition_by_department_returns_expected_columns():
    df = pd.DataFrame({
        "employee_id": [1, 2, 3, 4],
        "department": ["Sales", "Sales", "HR", "HR"],
        "attrition": ["Yes", "No", "No", "Yes"],
    })
    result = attrition_by_department(df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_correct_rates(sample_df):
    result = attrition_by_department(sample_df)

    sales = result[result["department"] == "Sales"].iloc[0]
    assert sales["employees"] == 2
    assert sales["leavers"] == 1
    assert sales["attrition_rate"] == 50.0

    it = result[result["department"] == "IT"].iloc[0]
    assert it["employees"] == 2
    assert it["leavers"] == 0
    assert it["attrition_rate"] == 0.0


def test_attrition_by_department_sorted_descending(sample_df):
    result = attrition_by_department(sample_df)
    rates = result["attrition_rate"].tolist()
    assert rates == sorted(rates, reverse=True)


# --- attrition_by_overtime ---

def test_attrition_by_overtime_returns_expected_columns(sample_df):
    result = attrition_by_overtime(sample_df)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]


def test_attrition_by_overtime_correct_rates(sample_df):
    result = attrition_by_overtime(sample_df)

    yes = result[result["overtime"] == "Yes"].iloc[0]
    assert yes["employees"] == 2
    assert yes["leavers"] == 2
    assert yes["attrition_rate"] == 100.0

    no = result[result["overtime"] == "No"].iloc[0]
    assert no["employees"] == 4
    assert no["leavers"] == 0
    assert no["attrition_rate"] == 0.0


# --- average_income_by_attrition ---

def test_average_income_by_attrition_returns_expected_columns(sample_df):
    result = average_income_by_attrition(sample_df)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]


def test_average_income_by_attrition_correct_values(sample_df):
    result = average_income_by_attrition(sample_df)

    # Leavers: employees 1 (4000) and 3 (5000) -> avg 4500
    yes_income = result[result["attrition"] == "Yes"]["avg_monthly_income"].iloc[0]
    assert yes_income == 4500.0

    # Stayers: employees 2 (6000), 4 (7000), 5 (8000), 6 (9000) -> avg 7500
    no_income = result[result["attrition"] == "No"]["avg_monthly_income"].iloc[0]
    assert no_income == 7500.0


def test_average_income_leavers_earn_less_than_stayers(sample_df):
    result = average_income_by_attrition(sample_df)
    yes_income = result[result["attrition"] == "Yes"]["avg_monthly_income"].iloc[0]
    no_income = result[result["attrition"] == "No"]["avg_monthly_income"].iloc[0]
    assert yes_income < no_income


# --- satisfaction_summary ---

def test_satisfaction_summary_returns_expected_columns(sample_df):
    result = satisfaction_summary(sample_df)
    assert list(result.columns) == ["job_satisfaction", "total_employees", "leavers", "attrition_rate"]


def test_satisfaction_summary_uses_group_headcount_as_denominator(sample_df):
    # sat=2 has 1 employee who left -> rate should be 100%, not 50%
    # (50% would be the old bug: 1 leaver / 2 total leavers in dataset)
    result = satisfaction_summary(sample_df)
    row = result[result["job_satisfaction"] == 2].iloc[0]
    assert row["total_employees"] == 1
    assert row["leavers"] == 1
    assert row["attrition_rate"] == 100.0


def test_satisfaction_summary_partial_attrition_within_group(sample_df):
    # sat=1 has 2 employees, only 1 left -> rate should be 50%
    result = satisfaction_summary(sample_df)
    row = result[result["job_satisfaction"] == 1].iloc[0]
    assert row["total_employees"] == 2
    assert row["leavers"] == 1
    assert row["attrition_rate"] == 50.0


def test_satisfaction_summary_zero_attrition_for_high_satisfaction(sample_df):
    result = satisfaction_summary(sample_df)
    row = result[result["job_satisfaction"] == 4].iloc[0]
    assert row["total_employees"] == 2
    assert row["leavers"] == 0
    assert row["attrition_rate"] == 0.0


def test_satisfaction_summary_sorted_by_satisfaction(sample_df):
    result = satisfaction_summary(sample_df)
    sat_values = result["job_satisfaction"].tolist()
    assert sat_values == sorted(sat_values)
