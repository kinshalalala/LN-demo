from __future__ import annotations

import copy

import networkx as nx
from streamlit.testing.v1 import AppTest

from app import (
    build_network_figure,
    build_node_one_channel_dataframe,
    build_node_one_figure,
    stable_layout,
)
from lightning_simulator import (
    CHANNEL_COUNT,
    MSATS_PER_SAT,
    NODE_COUNT,
    NODE_NAMES,
    build_directional_graph,
    build_physical_graph,
    calculate_forwarding_fee,
    evaluate_path,
    execute_payment,
    find_best_route,
    generate_network,
    validate_network,
)


def _policy(
    source: str,
    destination: str,
    balance_sats: int,
    *,
    base_fee_msat: int = 0,
    fee_rate_ppm: int = 0,
    min_htlc_msat: int = 1,
    max_htlc_sats: int = 10_000_000,
) -> dict[str, int | str]:
    return {
        "source": source,
        "destination": destination,
        "balance_msat": balance_sats * MSATS_PER_SAT,
        "base_fee_msat": base_fee_msat,
        "fee_rate_ppm": fee_rate_ppm,
        "min_htlc_msat": min_htlc_msat,
        "max_htlc_msat": max_htlc_sats * MSATS_PER_SAT,
        "cltv_delta": 40,
    }


def _add_directed_edge(
    graph: nx.DiGraph,
    source: str,
    destination: str,
    channel_id: str,
    balance_sats: int,
    *,
    base_fee_msat: int = 0,
    fee_rate_ppm: int = 0,
    min_htlc_msat: int = 1,
    max_htlc_sats: int = 10_000_000,
) -> None:
    graph.add_edge(
        source,
        destination,
        channel_id=channel_id,
        capacity_msat=10_000_000 * MSATS_PER_SAT,
        **_policy(
            source,
            destination,
            balance_sats,
            base_fee_msat=base_fee_msat,
            fee_rate_ppm=fee_rate_ppm,
            min_htlc_msat=min_htlc_msat,
            max_htlc_sats=max_htlc_sats,
        ),
    )


def test_generated_network_has_required_invariants() -> None:
    channels = generate_network(42)
    physical_graph = build_physical_graph(channels)

    assert len(channels) == CHANNEL_COUNT
    assert physical_graph.number_of_nodes() == NODE_COUNT
    assert physical_graph.number_of_edges() == CHANNEL_COUNT
    assert set(physical_graph.nodes) == set(NODE_NAMES)
    assert nx.is_connected(physical_graph)
    assert validate_network(channels) == []

    unique_pairs = {
        frozenset((channel["node_a"], channel["node_b"]))
        for channel in channels.values()
    }
    assert len(unique_pairs) == CHANNEL_COUNT
    for channel in channels.values():
        balances = [
            policy["balance_msat"] for policy in channel["directions"].values()
        ]
        assert sum(balances) == channel["capacity_msat"]
        assert all(balance >= 0 for balance in balances)
        for policy in channel["directions"].values():
            assert policy["min_htlc_msat"] <= policy["max_htlc_msat"]


def test_same_seed_is_reproducible() -> None:
    assert generate_network(2025) == generate_network(2025)
    assert generate_network(2025) != generate_network(2026)


def test_fee_formula_rounds_proportional_fee_up() -> None:
    assert calculate_forwarding_fee(100_000_000, 1_000, 500) == 51_000
    assert calculate_forwarding_fee(1, 0, 1) == 1
    assert calculate_forwarding_fee(5_000, 7, 0) == 7


def test_backward_route_fee_calculation_excludes_sender_fee() -> None:
    graph = nx.DiGraph()
    _add_directed_edge(
        graph,
        "Node 1",
        "Node 2",
        "CH-A",
        1_000_000,
        base_fee_msat=999_999,
        fee_rate_ppm=999_999,
    )
    _add_directed_edge(
        graph,
        "Node 2",
        "Node 3",
        "CH-B",
        1_000_000,
        base_fee_msat=1_000,
        fee_rate_ppm=500,
    )

    route = evaluate_path(graph, ["Node 1", "Node 2", "Node 3"], 100_000)
    expected_forwarder_fee = 1_000 + 50_000

    assert route["valid"]
    assert route["total_fee_msat"] == expected_forwarder_fee
    assert route["total_sender_msat"] == 100_000_000 + expected_forwarder_fee
    assert route["hops"][0]["fee_msat"] == 0
    assert route["hops"][1]["fee_msat"] == expected_forwarder_fee


def test_invalid_route_has_useful_balance_reason() -> None:
    graph = nx.DiGraph()
    _add_directed_edge(graph, "Node 1", "Node 2", "CH-A", 50_000)

    result = evaluate_path(graph, ["Node 1", "Node 2"], 100_000)

    assert not result["valid"]
    assert result["failure"]["failed_channel"] == "Node 1 → Node 2"
    assert result["failure"]["reason"] == "Insufficient outbound balance"
    assert "only" in result["failure"]["details"]


def test_fee_change_changes_selected_route() -> None:
    graph = nx.DiGraph()
    # Path A: Node 1 → Node 2 → Node 4
    _add_directed_edge(graph, "Node 1", "Node 2", "CH-12", 1_000_000)
    _add_directed_edge(
        graph,
        "Node 2",
        "Node 4",
        "CH-24",
        1_000_000,
        base_fee_msat=100,
    )
    # Path B: Node 1 → Node 3 → Node 4
    _add_directed_edge(graph, "Node 1", "Node 3", "CH-13", 1_000_000)
    _add_directed_edge(
        graph,
        "Node 3",
        "Node 4",
        "CH-34",
        1_000_000,
        base_fee_msat=200,
    )

    first = find_best_route(graph, "Node 1", "Node 4", 50_000, max_hops=3)
    assert first["best_route"]["path"] == ["Node 1", "Node 2", "Node 4"]

    graph["Node 2"]["Node 4"]["base_fee_msat"] = 500
    second = find_best_route(graph, "Node 1", "Node 4", 50_000, max_hops=3)
    assert second["best_route"]["path"] == ["Node 1", "Node 3", "Node 4"]


def test_payment_execution_preserves_every_capacity() -> None:
    channels = generate_network(77)
    graph = build_directional_graph(channels)

    # Search for a modest payment that has a route in this deterministic network.
    route_search = find_best_route(graph, "Node 1", "Node 10", 1_000, max_hops=9)
    route = route_search["best_route"]
    assert route is not None

    before = copy.deepcopy(channels)
    updated, rows = execute_payment(channels, route)

    assert rows
    assert channels == before  # The pure function does not mutate its input.
    assert validate_network(updated) == []
    for channel_id, channel in updated.items():
        balances = [
            policy["balance_msat"] for policy in channel["directions"].values()
        ]
        assert sum(balances) == channel["capacity_msat"]
        assert all(balance >= 0 for balance in balances)
        assert channel["capacity_msat"] == before[channel_id]["capacity_msat"]


def test_network_figure_encodes_two_sided_liquidity_ratio_and_hover() -> None:
    channels = generate_network(42)
    channel = channels["CH-01"]
    node_a = channel["node_a"]
    node_b = channel["node_b"]
    capacity_msat = channel["capacity_msat"]
    channel["directions"][node_a]["balance_msat"] = capacity_msat // 4
    channel["directions"][node_b]["balance_msat"] = capacity_msat - capacity_msat // 4

    figure = build_network_figure(
        channels,
        stable_layout(channels, 42),
        "Node 1",
        "Node 10",
    )
    liquidity_traces = [
        trace
        for trace in figure.data
        if isinstance(trace.meta, dict)
        and trace.meta.get("kind") == "liquidity"
        and trace.meta.get("channel_id") == "CH-01"
    ]
    hover_trace = next(
        trace
        for trace in figure.data
        if isinstance(trace.meta, dict)
        and trace.meta.get("kind") == "hover"
        and trace.meta.get("channel_id") == "CH-01"
    )

    ratios = {trace.meta["side"]: trace.meta["ratio"] for trace in liquidity_traces}
    assert ratios[node_a] == 0.25
    assert ratios[node_b] == 0.75
    assert "Liquidity split: 25.0% / 75.0%" in hover_trace.text[0]
    assert f"Available outbound: {node_a} → {node_b}" in hover_trace.text[0]
    assert f"Available outbound: {node_b} → {node_a}" in hover_trace.text[0]


def test_node_one_view_shows_balances_only_on_user_channels() -> None:
    channels = generate_network(42)
    user_channel_ids = {
        channel_id
        for channel_id, channel in channels.items()
        if "Node 1" in (channel["node_a"], channel["node_b"])
    }
    remote_channel_ids = set(channels) - user_channel_ids
    route = find_best_route(
        build_directional_graph(channels),
        "Node 1",
        "Node 10",
        100_000,
        max_hops=9,
    )["best_route"]
    assert route is not None

    figure = build_node_one_figure(
        channels,
        "Node 10",
        selected_route=route["path"],
        positions=stable_layout(channels, 42),
    )
    disclosed_trace_ids = {
        trace.meta["channel_id"]
        for trace in figure.data
        if isinstance(trace.meta, dict) and trace.meta.get("channel_id")
    }
    dataframe = build_node_one_channel_dataframe(channels)
    capacity_traces = [
        trace
        for trace in figure.data
        if isinstance(trace.meta, dict)
        and trace.meta.get("kind") == "public-capacity"
    ]
    public_hover_traces = [
        trace
        for trace in figure.data
        if isinstance(trace.meta, dict)
        and trace.meta.get("kind") == "public-hover"
    ]
    user_hover_traces = [
        trace
        for trace in figure.data
        if isinstance(trace.meta, dict)
        and trace.meta.get("kind") == "user-channel-hover"
    ]
    user_liquidity_traces = [
        trace
        for trace in figure.data
        if isinstance(trace.meta, dict)
        and trace.meta.get("kind") == "user-channel-liquidity"
    ]
    route_traces = [
        trace
        for trace in figure.data
        if isinstance(trace.meta, dict)
        and trace.meta.get("kind") == "selected-route"
    ]

    assert disclosed_trace_ids == set(channels)
    assert set(dataframe.columns) == {
        "Channel ID",
        "Node A",
        "Node B",
        "Total capacity (sats)",
        "Node A balance (sats)",
        "Node B balance (sats)",
    }
    assert set(dataframe["Channel ID"]) == set(channels)
    assert len(dataframe) == CHANNEL_COUNT
    assert len(capacity_traces) == len(remote_channel_ids)
    assert len(public_hover_traces) == len(remote_channel_ids)
    assert len(user_hover_traces) == len(user_channel_ids)
    assert len(route_traces) == route["hop_count"]
    assert all("capacity_sats" in trace.meta for trace in capacity_traces)
    assert all(
        "Public funding capacity:" in trace.text[0]
        and "Liquidity:" not in trace.text[0]
        and "Available outbound:" not in trace.text[0]
        for trace in public_hover_traces
    )
    assert all(
        "Liquidity split:" in trace.text[0]
        and "Balance:" in trace.text[0]
        and "Available outbound:" in trace.text[0]
        for trace in user_hover_traces
    )
    assert {
        trace.meta["channel_id"] for trace in user_liquidity_traces
    } == user_channel_ids
    assert all(
        "balance_sats" not in trace.meta and "ratio" not in trace.meta
        for trace in figure.data
        if isinstance(trace.meta, dict)
        and trace.meta.get("channel_id") in remote_channel_ids
    )
    user_rows = dataframe[dataframe["Channel ID"].isin(user_channel_ids)]
    remote_rows = dataframe[dataframe["Channel ID"].isin(remote_channel_ids)]
    assert user_rows["Node A balance (sats)"].notna().all()
    assert user_rows["Node B balance (sats)"].notna().all()
    assert remote_rows["Node A balance (sats)"].isna().all()
    assert remote_rows["Node B balance (sats)"].isna().all()
    assert all(
        abs(
            row["Node A balance (sats)"]
            + row["Node B balance (sats)"]
            - row["Total capacity (sats)"]
        )
        < 1e-9
        for _, row in user_rows.iterrows()
    )


def test_node_one_wallet_shows_only_its_own_channel_balances() -> None:
    source = """
import streamlit as st
from app import initialize_session_state, private_user_page

st.set_page_config(page_title="Private view test")
initialize_session_state()
private_user_page()
"""
    app = AppTest.from_string(source, default_timeout=30).run()
    assert not app.exception

    buttons = {button.label: button for button in app.button}
    buttons["Find Route"].click().run()
    assert not app.exception

    route = app.session_state["private_route_search"]["best_route"]
    assert route is not None
    assert len(route["path"]) > 2

    rendered_text = "\n".join(
        str(element.value)
        for collection in (
            app.markdown,
            app.caption,
            app.info,
            app.success,
            app.error,
            app.warning,
            app.dataframe,
        )
        for element in collection
    )
    assert route["route"] in rendered_text
    assert all(
        channel_id in rendered_text
        for channel_id in app.session_state["channels"]
    )
    assert "Candidate Route" not in rendered_text
    assert "Failed Channel" not in rendered_text

    buttons = {button.label: button for button in app.button}
    buttons["Send Payment (Simulation)"].click().run()
    assert not app.exception
    assert app.session_state["private_route_search"]["best_route"]["executed"]
    displayed_columns = {
        column
        for dataframe in app.dataframe
        for column in dataframe.value.columns
    }
    assert "Total channel capacity (sats)" in displayed_columns
    assert "Total capacity (sats)" in displayed_columns
    assert "Node A balance (sats)" in displayed_columns
    assert "Node B balance (sats)" in displayed_columns
    public_table = next(
        dataframe.value
        for dataframe in app.dataframe
        if "Node A balance (sats)" in dataframe.value.columns
    )
    user_mask = (public_table["Node A"] == "Node 1") | (
        public_table["Node B"] == "Node 1"
    )
    assert public_table.loc[user_mask, "Node A balance (sats)"].notna().all()
    assert public_table.loc[user_mask, "Node B balance (sats)"].notna().all()
    assert public_table.loc[~user_mask, "Node A balance (sats)"].isna().all()
    assert public_table.loc[~user_mask, "Node B balance (sats)"].isna().all()


def test_clear_route_highlight_preserves_network_and_payment_inputs() -> None:
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception

    buttons = {button.label: button for button in app.button}
    assert buttons["Clear Route Highlight"].disabled
    buttons["Find Route"].click().run()
    assert not app.exception

    channels_before = copy.deepcopy(app.session_state["channels"])
    inputs_before = (
        app.session_state["sender"],
        app.session_state["receiver"],
        app.session_state["payment_amount_sats"],
        app.session_state["max_hops"],
    )
    buttons = {button.label: button for button in app.button}
    assert not buttons["Clear Route Highlight"].disabled
    buttons["Clear Route Highlight"].click().run()

    assert not app.exception
    assert app.session_state["route_search"] is None
    assert app.session_state["route_request"] is None
    assert app.session_state["channels"] == channels_before
    assert (
        app.session_state["sender"],
        app.session_state["receiver"],
        app.session_state["payment_amount_sats"],
        app.session_state["max_hops"],
    ) == inputs_before
