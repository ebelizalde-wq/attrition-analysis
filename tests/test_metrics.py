"""Tests for the attrition metrics.

Most tests use a small, hand-checked dataset of 6 employees so every
expected number can be verified with pen and paper:

    id  department  overtime  satisfaction  income  left?
    1   Sales       Yes       1             3000    Yes
    2   Sales       Yes       2             4000    No
    3   Sales       No        2             5000    Yes
    4   HR          No        3             6000    No
    5   HR          Yes       1             2000    Yes
    6   IT          No        4             8000    No
"""

import pandas as pd
import pytest

from src.load_data import clean_employee_data, load_employee_data
from src.metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture
def employees():
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "IT"],
            "overtime": ["Yes", "Yes", "No", "No", "Yes", "No"],
            "job_satisfaction": [1, 2, 2, 3, 1, 4],
            "monthly_income": [3000, 4000, 5000, 6000, 2000, 8000],
            "attrition": ["Yes", "No", "Yes", "No", "Yes", "No"],
        }
    )


# --- attrition_rate -------------------------------------------------------


def test_attrition_rate_is_percent_of_employees_who_left(employees):
    # 3 of 6 left
    assert attrition_rate(employees) == 50.0


def test_attrition_rate_rounds_to_two_decimals():
    df = pd.DataFrame({"attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


def test_attrition_rate_is_zero_when_nobody_leaves():
    df = pd.DataFrame({"attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


def test_attrition_rate_is_100_when_everyone_leaves():
    df = pd.DataFrame({"attrition": ["Yes", "Yes"]})
    assert attrition_rate(df) == 100.0


# --- attrition_by_department ----------------------------------------------


def test_attrition_by_department_values(employees):
    result = attrition_by_department(employees)
    assert result.to_dict("records") == [
        {"department": "Sales", "employees": 3, "leavers": 2, "attrition_rate": 66.67},
        {"department": "HR", "employees": 2, "leavers": 1, "attrition_rate": 50.0},
        {"department": "IT", "employees": 1, "leavers": 0, "attrition_rate": 0.0},
    ]


def test_attrition_by_department_sorted_highest_rate_first(employees):
    rates = attrition_by_department(employees)["attrition_rate"].tolist()
    assert rates == sorted(rates, reverse=True)


def test_attrition_by_department_headcount_matches_total(employees):
    result = attrition_by_department(employees)
    assert result["employees"].sum() == len(employees)
    assert result["leavers"].sum() == (employees["attrition"] == "Yes").sum()


# --- attrition_by_overtime ------------------------------------------------


def test_attrition_by_overtime_values(employees):
    result = attrition_by_overtime(employees)
    assert result.to_dict("records") == [
        {"overtime": "No", "employees": 3, "leavers": 1, "attrition_rate": 33.33},
        {"overtime": "Yes", "employees": 3, "leavers": 2, "attrition_rate": 66.67},
    ]


# --- average_income_by_attrition ------------------------------------------


def test_average_income_by_attrition_values(employees):
    result = average_income_by_attrition(employees)
    assert result.to_dict("records") == [
        # stayers: (4000 + 6000 + 8000) / 3
        {"attrition": "No", "avg_monthly_income": 6000.0},
        # leavers: (3000 + 5000 + 2000) / 3 = 3333.333...
        {"attrition": "Yes", "avg_monthly_income": 3333.33},
    ]


# --- satisfaction_summary -------------------------------------------------


def test_satisfaction_summary_values(employees):
    result = satisfaction_summary(employees)
    assert result.to_dict("records") == [
        {"job_satisfaction": 1, "total_employees": 2, "leavers": 2, "attrition_rate": 100.0},
        {"job_satisfaction": 2, "total_employees": 2, "leavers": 1, "attrition_rate": 50.0},
        {"job_satisfaction": 3, "total_employees": 1, "leavers": 0, "attrition_rate": 0.0},
        {"job_satisfaction": 4, "total_employees": 1, "leavers": 0, "attrition_rate": 0.0},
    ]


def test_satisfaction_rate_is_share_of_group_not_share_of_all_leavers(employees):
    # Regression test: rates used to be divided by total leavers, so they
    # always summed to 100. Group rates are independent and need not.
    rates = satisfaction_summary(employees)["attrition_rate"]
    assert rates.sum() != 100.0


def test_satisfaction_rate_is_zero_not_blank_when_nobody_leaves():
    df = pd.DataFrame(
        {"employee_id": [1, 2], "job_satisfaction": [1, 4], "attrition": ["No", "No"]}
    )
    rates = satisfaction_summary(df)["attrition_rate"].tolist()
    assert rates == [0.0, 0.0]


# --- general behaviour ----------------------------------------------------


@pytest.mark.parametrize(
    "metric",
    [
        attrition_rate,
        attrition_by_department,
        attrition_by_overtime,
        average_income_by_attrition,
        satisfaction_summary,
    ],
)
def test_metrics_do_not_modify_input(employees, metric):
    before = employees.copy()
    metric(employees)
    pd.testing.assert_frame_equal(employees, before)


# --- end to end on the real dataset ---------------------------------------
# Expected numbers were checked by hand against data/employees.csv.


@pytest.fixture
def real_data():
    return clean_employee_data(load_employee_data("data/employees.csv"))


def test_real_data_overall_rate(real_data):
    # 13 of 30 employees left
    assert attrition_rate(real_data) == 43.33


def test_real_data_department_rates(real_data):
    result = attrition_by_department(real_data).set_index("department")
    assert result["attrition_rate"].to_dict() == {
        "Sales": 60.0,
        "Support": 60.0,
        "Operations": 40.0,
        "HR": 40.0,
        "IT": 40.0,
        "Finance": 20.0,
    }


def test_real_data_overtime_rates(real_data):
    result = attrition_by_overtime(real_data).set_index("overtime")
    assert result["attrition_rate"].to_dict() == {"No": 0.0, "Yes": 100.0}


def test_real_data_income(real_data):
    result = average_income_by_attrition(real_data).set_index("attrition")
    assert result["avg_monthly_income"].to_dict() == {"No": 6311.76, "Yes": 4415.38}


def test_real_data_satisfaction_rates(real_data):
    result = satisfaction_summary(real_data).set_index("job_satisfaction")
    assert result["attrition_rate"].to_dict() == {1: 100.0, 2: 100.0, 3: 0.0, 4: 0.0}
