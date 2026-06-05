"""
tests/test_telemetry.py
========================
Unit tests for telemetry utilities: parameter replacement, table extraction,
plan condensation, and token budget guardrail.
"""

import pytest
from src.telemetry import (
    replace_parameters,
    extract_tables_from_query,
    condense_explain_plan,
    apply_dynamic_token_budget_guardrail,
)


# ─────────────────────────────────────────────────────────────────────────────
# replace_parameters
# ─────────────────────────────────────────────────────────────────────────────

class TestReplaceParameters:
    def test_basic_untyped(self):
        result = replace_parameters("SELECT * FROM users WHERE id = $1")
        assert "$1" not in result
        assert "'1'" in result

    def test_uuid_cast(self):
        result = replace_parameters("SELECT * FROM sessions WHERE id = $1::uuid")
        assert "$1" not in result
        assert "00000000-0000-0000-0000-000000000000" in result

    def test_timestamp_cast(self):
        result = replace_parameters("SELECT * FROM logs WHERE ts > $1::timestamp")
        assert "$1" not in result
        assert "NOW()" in result

    def test_boolean_cast(self):
        result = replace_parameters("SELECT * FROM users WHERE active = $1::boolean")
        assert "true" in result

    def test_bigint_cast(self):
        result = replace_parameters("SELECT * FROM orders WHERE amount > $1::bigint")
        assert "1" in result

    def test_jsonb_cast(self):
        result = replace_parameters("SELECT * FROM events WHERE payload @> $1::jsonb")
        assert "$1" not in result
        assert "jsonb" in result

    def test_inet_cast(self):
        result = replace_parameters("SELECT * FROM logs WHERE ip = $1::inet")
        assert "$1" not in result
        assert "127.0.0.1" in result

    def test_interval_cast(self):
        result = replace_parameters("SELECT * FROM tasks WHERE duration > $1::interval")
        assert "$1" not in result
        assert "1 day" in result

    def test_text_array(self):
        result = replace_parameters("SELECT * FROM tags WHERE name = ANY($1::text[])")
        assert "$1" not in result

    def test_multiple_params(self):
        result = replace_parameters(
            "SELECT * FROM orders WHERE user_id = $1 AND status = $2::text AND amount > $3::numeric"
        )
        assert "$1" not in result
        assert "$2" not in result
        assert "$3" not in result

    def test_unknown_type_uses_null(self):
        result = replace_parameters("SELECT * FROM t WHERE x = $1::my_custom_enum")
        assert "$1" not in result

    def test_no_params_unchanged(self):
        q = "SELECT * FROM users WHERE id = 1"
        assert replace_parameters(q) == q


# ─────────────────────────────────────────────────────────────────────────────
# extract_tables_from_query
# ─────────────────────────────────────────────────────────────────────────────

class TestExtractTablesFromQuery:
    def test_simple_from(self):
        tables = extract_tables_from_query("SELECT * FROM orders")
        assert "orders" in tables

    def test_join_tables(self):
        tables = extract_tables_from_query(
            "SELECT * FROM orders o JOIN users u ON o.user_id = u.id"
        )
        assert "orders" in tables
        assert "users" in tables

    def test_schema_qualified(self):
        tables = extract_tables_from_query("SELECT * FROM app.orders")
        assert "orders" in tables  # Schema prefix stripped

    def test_multiple_joins(self):
        q = "SELECT * FROM orders o JOIN users u ON o.user_id = u.id LEFT JOIN products p ON o.product_id = p.id"
        tables = extract_tables_from_query(q)
        assert "orders" in tables
        assert "users" in tables
        assert "products" in tables

    def test_no_tables(self):
        tables = extract_tables_from_query("SELECT 1 + 1")
        assert tables == []

    def test_case_insensitive(self):
        tables = extract_tables_from_query("select * from Orders inner join Users on 1=1")
        assert "orders" in tables
        assert "users" in tables


# ─────────────────────────────────────────────────────────────────────────────
# condense_explain_plan
# ─────────────────────────────────────────────────────────────────────────────

class TestCondenseExplainPlan:
    def test_keeps_node_type(self):
        plan = {"Node Type": "Seq Scan", "Relation Name": "users", "Actual Loops": 1,
                "Width": 100, "Startup Cost": 0.0, "Total Cost": 5000.0,
                "Actual Rows": 1000, "Filter": "status = 'active'",
                "Rows Removed by Filter": 500}
        condensed = condense_explain_plan(plan)
        assert condensed["Node Type"] == "Seq Scan"
        assert condensed["Relation Name"] == "users"
        assert condensed["Filter"] == "status = 'active'"

    def test_drops_non_essential_keys(self):
        plan = {"Node Type": "Seq Scan", "Width": 42, "Startup Cost": 0.0,
                "Rows Removed by Filter": 100, "Actual Rows": 10,
                "Total Cost": 1000.0}
        condensed = condense_explain_plan(plan)
        assert "Width" not in condensed
        assert "Startup Cost" not in condensed
        assert "Rows Removed by Filter" not in condensed

    def test_recurses_into_plans(self):
        plan = {
            "Node Type": "Hash Join",
            "Total Cost": 999.0,
            "Plans": [
                {"Node Type": "Seq Scan", "Relation Name": "orders", "Total Cost": 500.0, "Actual Rows": 100},
                {"Node Type": "Hash", "Total Cost": 100.0, "Actual Rows": 50},
            ]
        }
        condensed = condense_explain_plan(plan)
        assert "Plans" in condensed
        assert len(condensed["Plans"]) == 2
        assert condensed["Plans"][0]["Node Type"] == "Seq Scan"

    def test_empty_plan(self):
        assert condense_explain_plan({}) == {}


# ─────────────────────────────────────────────────────────────────────────────
# apply_dynamic_token_budget_guardrail
# ─────────────────────────────────────────────────────────────────────────────

class TestTokenBudgetGuardrail:
    def test_small_payload_unchanged(self):
        schema = "Table: users\n  - id integer NOT NULL"
        plan = {"Node Type": "Seq Scan"}
        result = apply_dynamic_token_budget_guardrail(schema, plan, model_context_limit=8000)
        assert result["schema"] == schema
        assert "warning" not in result

    def test_large_payload_condensed(self):
        # Generate a schema that will exceed 50% of a tiny context limit
        schema = ("Table: users\n  - id integer NOT NULL DEFAULT\n" * 200)
        plan = {"Node Type": "Seq Scan"}
        result = apply_dynamic_token_budget_guardrail(schema, plan, model_context_limit=100)
        assert "warning" in result
        # After condensation, data types should be stripped
        assert "NOT NULL" not in result["schema"]
