"""Interactive Lightning Network payment-routing classroom simulator."""

from __future__ import annotations

import copy
from typing import Any

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lightning_simulator import (
    CHANNEL_COUNT,
    MSATS_PER_SAT,
    NODE_COUNT,
    NODE_NAMES,
    Channels,
    build_channel_dataframe,
    build_directional_graph,
    build_physical_graph,
    execute_payment,
    find_best_route,
    generate_network,
    validate_channel_policy,
    validate_network,
)

LIQUIDITY_A_COLOR = "#0ea5e9"
LIQUIDITY_B_COLOR = "#8b5cf6"
ROUTE_COLOR = "#f59e0b"
USER_NODE = NODE_NAMES[0]
SATS_PER_BTC = 100_000_000


def stable_layout(channels: Channels, seed: int) -> dict[str, tuple[float, float]]:
    """Create a deterministic layout that remains unchanged across reruns."""

    graph = build_physical_graph(channels)
    raw_positions = nx.spring_layout(graph, seed=int(seed), k=0.85, iterations=150)
    return {
        node: (float(position[0]), float(position[1]))
        for node, position in raw_positions.items()
    }


def _clear_route() -> None:
    st.session_state.route_search = None
    st.session_state.route_request = None


def _clear_private_route() -> None:
    st.session_state.private_route_search = None
    st.session_state.private_route_request = None


def _clear_all_routes() -> None:
    _clear_route()
    _clear_private_route()


def _set_new_network(seed: int) -> None:
    channels = generate_network(seed)
    st.session_state.channels = channels
    st.session_state.initial_channels = copy.deepcopy(channels)
    st.session_state.positions = stable_layout(channels, seed)
    st.session_state.channel_revision = st.session_state.get("channel_revision", 0) + 1
    _clear_all_routes()


def initialize_session_state() -> None:
    """Initialize all persistent state exactly once per browser session."""

    defaults: dict[str, Any] = {
        "seed_input": 42,
        "sender": NODE_NAMES[0],
        "receiver": NODE_NAMES[-1],
        "payment_amount_sats": 100_000,
        "max_hops": 6,
        "route_search": None,
        "route_request": None,
        "private_receiver": NODE_NAMES[-1],
        "private_payment_amount_sats": 100_000,
        "private_route_search": None,
        "private_route_request": None,
        "channel_revision": 0,
        "flash_message": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "channels" not in st.session_state:
        _set_new_network(int(st.session_state.seed_input))


def generate_new_network_callback() -> None:
    """Generate a fresh deterministic network from the seed widget."""

    try:
        _set_new_network(int(st.session_state.seed_input))
        st.session_state.flash_message = (
            "success",
            f"Generated a new network with seed {st.session_state.seed_input}.",
        )
    except Exception as exc:  # pragma: no cover - defensive UI boundary
        st.session_state.flash_message = ("error", f"Could not generate network: {exc}")


def reset_payment_inputs_callback() -> None:
    """Reset payment widgets before Streamlit instantiates them."""

    st.session_state.sender = NODE_NAMES[0]
    st.session_state.receiver = NODE_NAMES[-1]
    st.session_state.payment_amount_sats = 100_000
    st.session_state.max_hops = 6
    for widget_key in (
        "sender_widget",
        "receiver_widget",
        "payment_amount_widget",
        "max_hops_widget",
    ):
        st.session_state.pop(widget_key, None)
    _clear_route()
    st.session_state.flash_message = ("info", "Payment inputs were reset.")


def clear_route_highlight_callback() -> None:
    """Remove the previous route and highlight without changing the network."""

    _clear_route()
    st.session_state.flash_message = (
        "info",
        "Previous route and graph highlight were cleared.",
    )


def reset_private_payment_inputs_callback() -> None:
    """Reset the wallet-style payment inputs without changing the network."""

    st.session_state.private_receiver = NODE_NAMES[-1]
    st.session_state.private_payment_amount_sats = 100_000
    for widget_key in (
        "private_receiver_widget",
        "private_payment_amount_widget",
    ):
        st.session_state.pop(widget_key, None)
    _clear_private_route()
    st.session_state.flash_message = ("info", "Wallet payment inputs were reset.")


def clear_private_payment_callback() -> None:
    """Clear only the private wallet's previous result and local highlight."""

    _clear_private_route()
    st.session_state.flash_message = (
        "info",
        "Previous wallet payment result and route highlight were cleared.",
    )


def reset_policies_callback() -> None:
    """Restore generated policies while preserving current balances."""

    current = st.session_state.channels
    initial = st.session_state.initial_channels
    policy_fields = (
        "base_fee_msat",
        "fee_rate_ppm",
        "min_htlc_msat",
        "max_htlc_msat",
        "cltv_delta",
    )
    for channel_id, channel in current.items():
        for source, policy in channel["directions"].items():
            original = initial[channel_id]["directions"][source]
            for field in policy_fields:
                policy[field] = original[field]
    st.session_state.channel_revision += 1
    _clear_all_routes()
    st.session_state.flash_message = ("success", "Channel policies were reset.")


def reset_balances_callback() -> None:
    """Restore generated balances while preserving edited policies."""

    current = st.session_state.channels
    initial = st.session_state.initial_channels
    for channel_id, channel in current.items():
        for source, policy in channel["directions"].items():
            policy["balance_msat"] = initial[channel_id]["directions"][source][
                "balance_msat"
            ]
    st.session_state.channel_revision += 1
    _clear_all_routes()
    st.session_state.flash_message = ("success", "Channel balances were reset.")


def _route_request(
    sender: str,
    receiver: str,
    payment_amount_sats: int,
    max_hops: int,
) -> tuple[Any, ...]:
    return (
        sender,
        receiver,
        int(payment_amount_sats),
        int(max_hops),
        int(st.session_state.channel_revision),
    )


def _channel_hover(channel: dict[str, Any]) -> str:
    node_a = channel["node_a"]
    node_b = channel["node_b"]
    a_to_b = channel["directions"][node_a]
    b_to_a = channel["directions"][node_b]
    capacity_msat = int(channel["capacity_msat"])
    a_ratio = int(a_to_b["balance_msat"]) / capacity_msat
    b_ratio = int(b_to_a["balance_msat"]) / capacity_msat
    return (
        f"<b>{channel['channel_id']}: {node_a} ↔ {node_b}</b><br>"
        f"Capacity: {capacity_msat / MSATS_PER_SAT:,.3f} sats<br>"
        f"Liquidity split: {a_ratio:.1%} / {b_ratio:.1%}<br><br>"
        f"<b><span style='color:{LIQUIDITY_A_COLOR}'>{node_a} side</span></b><br>"
        f"Liquidity: {a_to_b['balance_msat'] / MSATS_PER_SAT:,.3f} sats "
        f"({a_ratio:.1%})<br>"
        f"Available outbound: {node_a} → {node_b}<br>"
        f"Base fee: {a_to_b['base_fee_msat']:,} msat<br>"
        f"Fee rate: {a_to_b['fee_rate_ppm']:,} ppm<br>"
        f"HTLC: {a_to_b['min_htlc_msat']:,}–{a_to_b['max_htlc_msat']:,} msat<br>"
        f"CLTV delta: {a_to_b['cltv_delta']}<br><br>"
        f"<b><span style='color:{LIQUIDITY_B_COLOR}'>{node_b} side</span></b><br>"
        f"Liquidity: {b_to_a['balance_msat'] / MSATS_PER_SAT:,.3f} sats "
        f"({b_ratio:.1%})<br>"
        f"Available outbound: {node_b} → {node_a}<br>"
        f"Base fee: {b_to_a['base_fee_msat']:,} msat<br>"
        f"Fee rate: {b_to_a['fee_rate_ppm']:,} ppm<br>"
        f"HTLC: {b_to_a['min_htlc_msat']:,}–{b_to_a['max_htlc_msat']:,} msat<br>"
        f"CLTV delta: {b_to_a['cltv_delta']}"
    )


def build_network_figure(
    channels: Channels,
    positions: dict[str, tuple[float, float]],
    sender: str,
    receiver: str,
    selected_route: list[str] | None = None,
) -> go.Figure:
    """Build the graph with channel length split by directional liquidity."""

    route_pairs = {
        frozenset((selected_route[index], selected_route[index + 1]))
        for index in range(len(selected_route or []) - 1)
    }
    capacities = [channel["capacity_msat"] for channel in channels.values()]
    min_capacity = min(capacities)
    max_capacity = max(capacities)

    figure = go.Figure()
    for channel in channels.values():
        node_a = channel["node_a"]
        node_b = channel["node_b"]
        x0, y0 = positions[node_a]
        x1, y1 = positions[node_b]
        pair = frozenset((node_a, node_b))
        is_route = pair in route_pairs
        capacity = channel["capacity_msat"]
        scale = (
            (capacity - min_capacity) / (max_capacity - min_capacity)
            if max_capacity > min_capacity
            else 0.5
        )
        normal_width = 1.5 + 3.5 * scale
        hover_text = _channel_hover(channel)
        a_balance_msat = int(channel["directions"][node_a]["balance_msat"])
        b_balance_msat = int(channel["directions"][node_b]["balance_msat"])
        a_ratio = a_balance_msat / capacity
        b_ratio = b_balance_msat / capacity
        split_x = x0 + (x1 - x0) * a_ratio
        split_y = y0 + (y1 - y0) * a_ratio

        # The orange underlay remains visible as a halo around a selected route.
        if is_route:
            figure.add_trace(
                go.Scatter(
                    x=[x0, x1],
                    y=[y0, y1],
                    mode="lines",
                    line={"width": normal_width + 7, "color": ROUTE_COLOR},
                    hoverinfo="skip",
                    showlegend=False,
                    meta={"kind": "route", "channel_id": channel["channel_id"]},
                )
            )

        # A neutral track keeps a zero-liquidity side and the full channel visible.
        figure.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line={
                    "width": normal_width + 2,
                    "color": "#dbe3ee",
                },
                hoverinfo="skip",
                showlegend=False,
                meta={"kind": "track", "channel_id": channel["channel_id"]},
            )
        )

        # Segment length encodes each endpoint's share of total channel liquidity.
        if a_balance_msat > 0:
            figure.add_trace(
                go.Scatter(
                    x=[x0, split_x],
                    y=[y0, split_y],
                    mode="lines",
                    line={"width": normal_width, "color": LIQUIDITY_A_COLOR},
                    hoverinfo="skip",
                    showlegend=False,
                    meta={
                        "kind": "liquidity",
                        "channel_id": channel["channel_id"],
                        "side": node_a,
                        "direction": f"{node_a} → {node_b}",
                        "ratio": a_ratio,
                    },
                )
            )
        if b_balance_msat > 0:
            figure.add_trace(
                go.Scatter(
                    x=[split_x, x1],
                    y=[split_y, y1],
                    mode="lines",
                    line={"width": normal_width, "color": LIQUIDITY_B_COLOR},
                    hoverinfo="skip",
                    showlegend=False,
                    meta={
                        "kind": "liquidity",
                        "channel_id": channel["channel_id"],
                        "side": node_b,
                        "direction": f"{node_b} → {node_a}",
                        "ratio": b_ratio,
                    },
                )
            )

        # Invisible hit targets across the whole edge make detailed hover easy.
        hover_steps = range(1, 10)
        hover_x = [x0 + (x1 - x0) * step / 10 for step in hover_steps]
        hover_y = [y0 + (y1 - y0) * step / 10 for step in hover_steps]
        figure.add_trace(
            go.Scatter(
                x=hover_x,
                y=hover_y,
                mode="markers",
                marker={"size": 20, "color": "rgba(0,0,0,0.001)"},
                text=[hover_text] * len(hover_x),
                hovertemplate="%{text}<extra></extra>",
                showlegend=False,
                meta={
                    "kind": "hover",
                    "channel_id": channel["channel_id"],
                    "a_ratio": a_ratio,
                    "b_ratio": b_ratio,
                },
            )
        )

    route_nodes = set(selected_route or [])
    node_x: list[float] = []
    node_y: list[float] = []
    node_colors: list[str] = []
    node_sizes: list[int] = []
    node_hover: list[str] = []
    directional_graph = build_directional_graph(channels)

    for node in NODE_NAMES:
        x, y = positions[node]
        node_x.append(x)
        node_y.append(y)
        if node == sender:
            node_colors.append("#16a34a")
            node_sizes.append(34)
        elif node == receiver:
            node_colors.append("#dc2626")
            node_sizes.append(34)
        elif node in route_nodes:
            node_colors.append("#f59e0b")
            node_sizes.append(30)
        else:
            node_colors.append("#2563eb")
            node_sizes.append(27)

        outbound_msat = sum(
            int(data["balance_msat"])
            for _, _, data in directional_graph.out_edges(node, data=True)
        )
        node_hover.append(
            f"<b>{node}</b><br>"
            f"Channels: {directional_graph.out_degree(node)}<br>"
            f"Total outbound liquidity: {outbound_msat / MSATS_PER_SAT:,.3f} sats"
        )

    figure.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=NODE_NAMES,
            textposition="top center",
            textfont={"size": 13, "color": "#0f172a"},
            marker={
                "size": node_sizes,
                "color": node_colors,
                "line": {"width": 2, "color": "#ffffff"},
            },
            customdata=node_hover,
            hovertemplate="%{customdata}<extra></extra>",
            showlegend=False,
        )
    )

    figure.update_layout(
        height=650,
        margin={"l": 10, "r": 10, "t": 25, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,252,0.8)",
        hovermode="closest",
        xaxis={"visible": False, "fixedrange": True},
        yaxis={"visible": False, "fixedrange": True},
        dragmode="pan",
        annotations=[
            {
                "text": (
                    "Cyan/violet segment length = each endpoint's liquidity share · "
                    "Orange halo = selected route · Width = capacity"
                ),
                "showarrow": False,
                "xref": "paper",
                "yref": "paper",
                "x": 0,
                "y": 1.05,
                "xanchor": "left",
                "font": {"size": 12, "color": "#475569"},
            }
        ],
    )
    return figure


def build_node_one_channel_dataframe(channels: Channels) -> pd.DataFrame:
    """Show public capacity, plus balances only for Node 1's own channels."""

    rows: list[dict[str, Any]] = []
    for channel in channels.values():
        node_a = channel["node_a"]
        node_b = channel["node_b"]
        is_user_channel = USER_NODE in (node_a, node_b)
        capacity_msat = int(channel["capacity_msat"])
        rows.append(
            {
                "Channel ID": channel["channel_id"],
                "Node A": node_a,
                "Node B": node_b,
                "Total capacity (sats)": capacity_msat / MSATS_PER_SAT,
                "Node A balance (sats)": (
                    channel["directions"][node_a]["balance_msat"] / MSATS_PER_SAT
                    if is_user_channel
                    else None
                ),
                "Node B balance (sats)": (
                    channel["directions"][node_b]["balance_msat"] / MSATS_PER_SAT
                    if is_user_channel
                    else None
                ),
            }
        )
    return pd.DataFrame(rows)


def build_node_one_figure(
    channels: Channels,
    receiver: str,
    selected_route: list[str] | None = None,
    positions: dict[str, tuple[float, float]] | None = None,
) -> go.Figure:
    """Render public channel topology and capacity without private liquidity."""

    positions = positions or stable_layout(channels, 42)
    capacities = [int(channel["capacity_msat"]) for channel in channels.values()]
    min_capacity = min(capacities)
    max_capacity = max(capacities)
    route_pairs = {
        frozenset((selected_route[index], selected_route[index + 1]))
        for index in range(len(selected_route or []) - 1)
    }
    figure = go.Figure()

    for channel in channels.values():
        node_a = channel["node_a"]
        node_b = channel["node_b"]
        x0, y0 = positions[node_a]
        x1, y1 = positions[node_b]
        capacity_msat = int(channel["capacity_msat"])
        scale = (
            (capacity_msat - min_capacity) / (max_capacity - min_capacity)
            if max_capacity > min_capacity
            else 0.5
        )
        normal_width = 2 + 4 * scale
        is_user_channel = USER_NODE in (node_a, node_b)

        if frozenset((node_a, node_b)) in route_pairs:
            figure.add_trace(
                go.Scatter(
                    x=[x0, x1],
                    y=[y0, y1],
                    mode="lines",
                    line={"width": normal_width + 7, "color": ROUTE_COLOR},
                    hoverinfo="skip",
                    showlegend=False,
                    meta={
                        "kind": "selected-route",
                        "channel_id": channel["channel_id"],
                    },
                )
            )

        if is_user_channel:
            a_balance_msat = int(channel["directions"][node_a]["balance_msat"])
            b_balance_msat = int(channel["directions"][node_b]["balance_msat"])
            a_ratio = a_balance_msat / capacity_msat
            b_ratio = b_balance_msat / capacity_msat
            split_x = x0 + (x1 - x0) * a_ratio
            split_y = y0 + (y1 - y0) * a_ratio
            hover_text = (
                f"<b>{channel['channel_id']}: {node_a} ↔ {node_b}</b><br>"
                f"Total capacity: {capacity_msat / MSATS_PER_SAT:,.3f} sats<br>"
                f"Liquidity split: {a_ratio:.1%} / {b_ratio:.1%}<br><br>"
                f"<b><span style='color:{LIQUIDITY_A_COLOR}'>{node_a} side</span></b>"
                f"<br>Balance: {a_balance_msat / MSATS_PER_SAT:,.3f} sats<br>"
                f"Available outbound: {node_a} → {node_b}<br><br>"
                f"<b><span style='color:{LIQUIDITY_B_COLOR}'>{node_b} side</span></b>"
                f"<br>Balance: {b_balance_msat / MSATS_PER_SAT:,.3f} sats<br>"
                f"Available outbound: {node_b} → {node_a}"
            )
            figure.add_trace(
                go.Scatter(
                    x=[x0, x1],
                    y=[y0, y1],
                    mode="lines",
                    line={"width": normal_width + 2, "color": "#dbe3ee"},
                    hoverinfo="skip",
                    showlegend=False,
                    meta={
                        "kind": "user-channel-track",
                        "channel_id": channel["channel_id"],
                        "capacity_sats": capacity_msat / MSATS_PER_SAT,
                    },
                )
            )
            if a_balance_msat > 0:
                figure.add_trace(
                    go.Scatter(
                        x=[x0, split_x],
                        y=[y0, split_y],
                        mode="lines",
                        line={"width": normal_width, "color": LIQUIDITY_A_COLOR},
                        hoverinfo="skip",
                        showlegend=False,
                        meta={
                            "kind": "user-channel-liquidity",
                            "channel_id": channel["channel_id"],
                            "side": node_a,
                            "balance_sats": a_balance_msat / MSATS_PER_SAT,
                            "ratio": a_ratio,
                        },
                    )
                )
            if b_balance_msat > 0:
                figure.add_trace(
                    go.Scatter(
                        x=[split_x, x1],
                        y=[split_y, y1],
                        mode="lines",
                        line={"width": normal_width, "color": LIQUIDITY_B_COLOR},
                        hoverinfo="skip",
                        showlegend=False,
                        meta={
                            "kind": "user-channel-liquidity",
                            "channel_id": channel["channel_id"],
                            "side": node_b,
                            "balance_sats": b_balance_msat / MSATS_PER_SAT,
                            "ratio": b_ratio,
                        },
                    )
                )
            hover_meta = {
                "kind": "user-channel-hover",
                "channel_id": channel["channel_id"],
                "capacity_sats": capacity_msat / MSATS_PER_SAT,
                "node_a_balance_sats": a_balance_msat / MSATS_PER_SAT,
                "node_b_balance_sats": b_balance_msat / MSATS_PER_SAT,
            }
        else:
            hover_text = (
                f"<b>{channel['channel_id']}: {node_a} ↔ {node_b}</b><br>"
                "Public funding capacity: "
                f"{capacity_msat / MSATS_PER_SAT:,.3f} sats<br>"
                "Each side's current directional balance is unknown."
            )
            figure.add_trace(
                go.Scatter(
                    x=[x0, x1],
                    y=[y0, y1],
                    mode="lines",
                    line={"width": normal_width, "color": "#64748b"},
                    hoverinfo="skip",
                    showlegend=False,
                    meta={
                        "kind": "public-capacity",
                        "channel_id": channel["channel_id"],
                        "capacity_sats": capacity_msat / MSATS_PER_SAT,
                    },
                )
            )
            hover_meta = {
                "kind": "public-hover",
                "channel_id": channel["channel_id"],
                "capacity_sats": capacity_msat / MSATS_PER_SAT,
            }

        hover_steps = range(1, 10)
        figure.add_trace(
            go.Scatter(
                x=[x0 + (x1 - x0) * step / 10 for step in hover_steps],
                y=[y0 + (y1 - y0) * step / 10 for step in hover_steps],
                mode="markers",
                marker={"size": 22, "color": "rgba(0,0,0,0.001)"},
                text=[hover_text] * 9,
                hovertemplate="%{text}<extra></extra>",
                showlegend=False,
                meta=hover_meta,
            )
        )

    node_x: list[float] = []
    node_y: list[float] = []
    node_colors: list[str] = []
    node_sizes: list[int] = []
    node_hover: list[str] = []
    route_nodes = set(selected_route or [])
    physical_graph = build_physical_graph(channels)
    for node in NODE_NAMES:
        x, y = positions[node]
        node_x.append(x)
        node_y.append(y)
        if node == USER_NODE:
            node_colors.append("#16a34a")
            node_sizes.append(38)
        elif node == receiver:
            node_colors.append("#dc2626")
            node_sizes.append(34)
        elif node in route_nodes:
            node_colors.append(ROUTE_COLOR)
            node_sizes.append(30)
        else:
            node_colors.append("#2563eb")
            node_sizes.append(27)

        public_capacity_msat = sum(
            int(channels[data["channel_id"]]["capacity_msat"])
            for _, _, data in physical_graph.edges(node, data=True)
        )
        role = " (your node)" if node == USER_NODE else ""
        if node == USER_NODE:
            user_channels = [
                channels[data["channel_id"]]
                for _, _, data in physical_graph.edges(node, data=True)
            ]
            user_outbound_msat = sum(
                int(channel["directions"][USER_NODE]["balance_msat"])
                for channel in user_channels
            )
            peer_side_msat = public_capacity_msat - user_outbound_msat
            node_hover.append(
                f"<b>{node}{role}</b><br>"
                f"Your channels: {physical_graph.degree(node)}<br>"
                "Combined channel capacity: "
                f"{public_capacity_msat / MSATS_PER_SAT:,.3f} sats<br>"
                "Your total outbound balance: "
                f"{user_outbound_msat / MSATS_PER_SAT:,.3f} sats<br>"
                "Peers' total balance in your channels: "
                f"{peer_side_msat / MSATS_PER_SAT:,.3f} sats"
            )
        else:
            node_hover.append(
                f"<b>{node}{role}</b><br>"
                f"Public channels: {physical_graph.degree(node)}<br>"
                "Combined public capacity: "
                f"{public_capacity_msat / MSATS_PER_SAT:,.3f} sats<br>"
                "Balances are unknown except on channels shared with Node 1."
            )

    figure.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=NODE_NAMES,
            textposition="top center",
            textfont={"size": 13, "color": "#0f172a"},
            marker={
                "size": node_sizes,
                "color": node_colors,
                "line": {"width": 2, "color": "#ffffff"},
            },
            customdata=node_hover,
            hovertemplate="%{customdata}<extra></extra>",
            showlegend=False,
            meta={"kind": "nodes", "scope": "public-topology"},
        )
    )
    figure.update_layout(
        height=650,
        margin={"l": 10, "r": 10, "t": 35, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,252,0.8)",
        hovermode="closest",
        xaxis={"visible": False, "fixedrange": True, "range": [-1.2, 1.2]},
        yaxis={"visible": False, "fixedrange": True, "range": [-1.2, 1.2]},
        dragmode="pan",
        annotations=[
            {
                "text": (
                    "All public channels are visible · Width/hover = total funding "
                    "capacity · Cyan/violet = balances on Node 1 channels only · "
                    "Orange halo = selected route"
                ),
                "showarrow": False,
                "xref": "paper",
                "yref": "paper",
                "x": 0,
                "y": 1.06,
                "xanchor": "left",
                "font": {"size": 12, "color": "#475569"},
            }
        ],
    )
    return figure


def _route_dataframe(route: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for hop in route["hops"]:
        rows.append(
            {
                "Hop": hop["hop"],
                "From": hop["from"],
                "To": hop["to"],
                "Channel": hop["channel_id"],
                "Incoming Amount (sats)": hop["incoming_amount_msat"] / MSATS_PER_SAT,
                "Forward Amount (sats)": hop["forward_amount_msat"] / MSATS_PER_SAT,
                "Fee (msat)": hop["fee_msat"],
                "Fee (sats)": hop["fee_msat"] / MSATS_PER_SAT,
                "Balance Available (sats)": hop["balance_available_msat"]
                / MSATS_PER_SAT,
                "Remaining Outbound (sats)": hop["remaining_outbound_msat"]
                / MSATS_PER_SAT,
                "Status": "Paid" if route.get("executed") else hop["status"],
            }
        )
    return pd.DataFrame(rows)


def render_route_result(search: dict[str, Any] | None) -> None:
    """Render either a successful route or useful rejected-path diagnostics."""

    st.subheader("Payment route")
    if search is None:
        st.info(
            "Choose a sender, receiver, amount, and hop limit in the sidebar, "
            "then click **Find Route**."
        )
        return

    route = search["best_route"]
    if route is None:
        st.error("No valid route satisfies all directional channel constraints.")
        if search["longer_valid_route"] is not None:
            longer = search["longer_valid_route"]
            st.warning(
                f"A valid route exists with {longer['hop_count']} hops: "
                f"**{longer['route']}**. Increase the maximum-hop setting."
            )
        elif search["most_common_rejection"]:
            st.caption(
                f"Checked {search['candidate_count']:,} candidate paths. "
                f"Most common primary failure: {search['most_common_rejection']}."
            )

        rejected = pd.DataFrame(search["rejected_paths"])
        if not rejected.empty:
            st.dataframe(
                rejected.head(250),
                width="stretch",
                hide_index=True,
                column_config={
                    "Required (sats)": st.column_config.NumberColumn(format="%,.3f"),
                    "Available (sats)": st.column_config.NumberColumn(format="%,.3f"),
                },
            )
            if len(rejected) > 250:
                st.caption(f"Showing the first 250 of {len(rejected):,} rejected paths.")
        if search["truncated"]:
            st.warning(
                "Path enumeration reached its safety limit. Lower the hop limit or "
                "change the payment constraints."
            )
        return

    if route.get("executed"):
        st.success("Payment executed. Directional balances now reflect this transfer.")
    else:
        st.success("A valid lowest-fee route was found.")

    st.markdown(f"**Route:** {route['route']}")
    metric_columns = st.columns(5)
    metric_columns[0].metric("Hops", route["hop_count"])
    metric_columns[1].metric(
        "Receiver gets",
        f"{route['payment_msat'] / MSATS_PER_SAT:,.0f} sats",
    )
    metric_columns[2].metric(
        "Sender pays",
        f"{route['total_sender_msat'] / MSATS_PER_SAT:,.3f} sats",
    )
    metric_columns[3].metric(
        "Routing fee",
        f"{route['total_fee_msat'] / MSATS_PER_SAT:,.3f} sats",
    )
    metric_columns[4].metric("Fee (exact)", f"{route['total_fee_msat']:,} msat")
    st.caption(
        f"{search['valid_candidate_count']:,} valid route(s) among "
        f"{search['candidate_count']:,} candidate path(s). Ties prefer fewer hops. "
        "The sender's own outgoing policy does not charge a fee."
    )

    st.dataframe(
        _route_dataframe(route),
        width="stretch",
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(format="%,.3f")
            for column in (
                "Incoming Amount (sats)",
                "Forward Amount (sats)",
                "Fee (sats)",
                "Balance Available (sats)",
                "Remaining Outbound (sats)",
            )
        },
    )

    if route.get("execution_rows"):
        st.markdown("**Balances before and after execution**")
        st.dataframe(
            pd.DataFrame(route["execution_rows"]),
            width="stretch",
            hide_index=True,
            column_config={
                column: st.column_config.NumberColumn(format="%,.3f")
                for column in (
                    "Sent (sats)",
                    "Outbound Before (sats)",
                    "Outbound After (sats)",
                    "Reverse Before (sats)",
                    "Reverse After (sats)",
                )
            },
        )


def render_private_route_result(
    search: dict[str, Any] | None,
    receiver: str,
    channels: Channels,
) -> None:
    """Render a route without exposing balances on non-user channels."""

    st.subheader("Payment status")
    if search is None:
        st.info(
            "Choose a recipient and amount, then click **Find Route**. Public "
            "topology is visible, while private liquidity is checked internally."
        )
        return

    route = search["best_route"]
    if route is None:
        st.error("Payment failed because no currently usable route was found.")
        st.caption(
            "The failed channel and rejected candidates are hidden because those "
            "details could reveal private directional liquidity. Possible causes "
            "include liquidity, HTLC limits, fees, or connectivity."
        )
        return

    if route.get("executed"):
        st.success(f"Payment sent to {receiver}. Channel balances were updated.")
    else:
        st.success("A route is available. Review the amount, then send.")

    st.markdown(f"**Selected route:** {route['route']}")
    metric_columns = st.columns(5)
    metric_columns[0].metric("Recipient", receiver)
    metric_columns[1].metric(
        "Hops",
        route["hop_count"],
    )
    metric_columns[2].metric(
        "Recipient gets",
        f"{route['payment_msat'] / MSATS_PER_SAT:,.0f} sats",
    )
    metric_columns[3].metric(
        "Node 1 sends",
        f"{route['total_sender_msat'] / MSATS_PER_SAT:,.3f} sats",
    )
    metric_columns[4].metric(
        "Routing fee",
        f"{route['total_fee_msat'] / MSATS_PER_SAT:,.3f} sats",
    )

    route_rows = [
        {
            "Hop": hop["hop"],
            "From": hop["from"],
            "To": hop["to"],
            "Channel": hop["channel_id"],
            "Total channel capacity (sats)": (
                channels[hop["channel_id"]]["capacity_msat"] / MSATS_PER_SAT
            ),
            "Amount carried (sats)": (
                hop["forward_amount_msat"] / MSATS_PER_SAT
            ),
            "Status": "Paid" if route.get("executed") else "Ready",
        }
        for hop in route["hops"]
    ]
    st.markdown("**Selected public channels**")
    st.dataframe(
        pd.DataFrame(route_rows),
        width="stretch",
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(format="%,.3f")
            for column in (
                "Total channel capacity (sats)",
                "Amount carried (sats)",
            )
        },
    )

    st.caption(
        "Channel capacity and the sender-selected route are visible. Balances on "
        "Node 1's own channels appear in the graph and public-channel table; all "
        "other balances and failed-route liquidity details remain hidden."
    )


def render_node_one_channel_table(channels: Channels) -> None:
    """Render public capacity and balances only for Node 1's channels."""

    st.subheader("Public channel map")
    st.dataframe(
        build_node_one_channel_dataframe(channels),
        width="stretch",
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(format="%,.3f")
            for column in (
                "Total capacity (sats)",
                "Node A balance (sats)",
                "Node B balance (sats)",
            )
        },
    )
    st.caption(
        f"All {len(channels)} simulated channels are treated as publicly announced. "
        "Total capacity is public. Balance cells are filled only when Node 1 is "
        "one endpoint; balances for every other channel remain blank."
    )


def render_policy_editor(channels: Channels) -> None:
    """Render an explicit directional channel policy and liquidity editor."""

    st.subheader("Channel policy editor")
    st.caption(
        "Fees and HTLC rules are directional. Liquidity is complementary: changing "
        "one outbound balance automatically changes the reverse balance so capacity "
        "is preserved."
    )
    selector_columns = st.columns([1, 1])
    channel_id = selector_columns[0].selectbox(
        "Physical channel",
        list(channels),
        format_func=lambda item: (
            f"{item}: {channels[item]['node_a']} ↔ {channels[item]['node_b']}"
        ),
        key="policy_channel_selector",
    )
    channel = channels[channel_id]
    source = selector_columns[1].radio(
        "Direction to edit",
        [channel["node_a"], channel["node_b"]],
        format_func=lambda item: (
            f"{item} → "
            f"{channel['node_b'] if item == channel['node_a'] else channel['node_a']}"
        ),
        horizontal=True,
        key=f"policy_direction_{channel_id}",
    )
    policy = channel["directions"][source]
    revision = int(st.session_state.channel_revision)
    key_suffix = f"{channel_id}_{source}_{revision}"
    capacity_msat = int(channel["capacity_msat"])

    with st.form(f"policy_form_{key_suffix}", border=True):
        st.markdown(
            f"Editing **{policy['source']} → {policy['destination']}** · "
            f"capacity {capacity_msat / MSATS_PER_SAT:,.0f} sats"
        )
        left, middle, right = st.columns(3)
        base_fee_msat = left.number_input(
            "Base fee (msat)",
            min_value=0,
            max_value=10_000_000,
            value=int(policy["base_fee_msat"]),
            step=1,
            help="Fixed fee retained by this forwarding node.",
        )
        fee_rate_ppm = middle.number_input(
            "Fee rate (ppm)",
            min_value=0,
            max_value=1_000_000,
            value=int(policy["fee_rate_ppm"]),
            step=1,
            help="Variable fee: parts per million of the forwarded amount.",
        )
        cltv_delta = right.number_input(
            "CLTV delta",
            min_value=0,
            max_value=2_016,
            value=int(policy["cltv_delta"]),
            step=1,
            help="Educational display only; this simulator does not route on timelocks.",
        )

        left, middle, right = st.columns(3)
        min_htlc_msat = left.number_input(
            "Minimum HTLC (msat)",
            min_value=0,
            max_value=capacity_msat,
            value=int(policy["min_htlc_msat"]),
            step=1,
        )
        max_htlc_msat = middle.number_input(
            "Maximum HTLC (msat)",
            min_value=0,
            max_value=capacity_msat,
            value=int(policy["max_htlc_msat"]),
            step=1,
        )
        outbound_balance_sats = right.number_input(
            "Available outbound balance (sats)",
            min_value=0.0,
            max_value=capacity_msat / MSATS_PER_SAT,
            value=policy["balance_msat"] / MSATS_PER_SAT,
            step=1.0,
            format="%.3f",
        )
        submitted = st.form_submit_button(
            "Apply directional settings",
            type="primary",
            width="stretch",
        )

    if submitted:
        updated_policy = {
            **policy,
            "base_fee_msat": int(base_fee_msat),
            "fee_rate_ppm": int(fee_rate_ppm),
            "min_htlc_msat": int(min_htlc_msat),
            "max_htlc_msat": int(max_htlc_msat),
            "cltv_delta": int(cltv_delta),
            "balance_msat": int(round(float(outbound_balance_sats) * MSATS_PER_SAT)),
        }
        errors = validate_channel_policy(updated_policy, capacity_msat)
        if errors:
            st.error("Could not apply settings: " + "; ".join(errors))
        else:
            destination = policy["destination"]
            channels[channel_id]["directions"][source].update(updated_policy)
            channels[channel_id]["directions"][destination]["balance_msat"] = (
                capacity_msat - updated_policy["balance_msat"]
            )
            st.session_state.channel_revision += 1
            _clear_all_routes()
            st.session_state.flash_message = (
                "success",
                f"Updated {source} → {destination}. Find a route again to see the effect.",
            )
            st.rerun()


def render_channel_table(channels: Channels) -> None:
    """Render the full sortable channel table with a simple text filter."""

    st.subheader("All physical channels")
    filter_text = st.text_input(
        "Filter by channel ID or node name",
        placeholder="For example: CH-03 or Node 7",
    ).strip()
    dataframe = build_channel_dataframe(channels)
    if filter_text:
        mask = dataframe.astype(str).apply(
            lambda column: column.str.contains(filter_text, case=False, regex=False)
        )
        dataframe = dataframe[mask.any(axis=1)]

    sat_columns = [
        "Capacity (sats)",
        "A → B balance (sats)",
        "B → A balance (sats)",
    ]
    st.dataframe(
        dataframe,
        width="stretch",
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(format="%,.3f")
            for column in sat_columns
        },
    )
    st.caption(
        "A → B uses the Node A policy; B → A uses the Node B policy. "
        "Click a column header to sort."
    )


def render_educational_explanation() -> None:
    with st.expander("How Lightning routing works in this simulator"):
        st.markdown(
            """
**Channel capacity vs. liquidity.** A channel locks a fixed total capacity, but
that value is split into two directional balances. A 1,000,000-sat channel can
have 700,000 sats available A → B and only 300,000 sats B → A. Sending A → B
moves liquidity toward the reverse direction without changing total capacity.
On the graph, the cyan and violet segment lengths show that balance split. Hover
over any part of an edge to see both exact liquidity amounts and percentages.

**Routing policy.** The base fee is a fixed charge in millisatoshis. The fee
rate is the variable charge in parts per million (ppm). Minimum HTLC is the
smallest transfer accepted by a direction; maximum HTLC is the largest single
transfer accepted. Available outbound balance determines whether that HTLC can
actually pass.

**Backward fee calculation.** The receiver must get the requested amount. The
last forwarding node adds its fee, then the previous forwarding node calculates
its fee on that larger amount, and so on back to the sender:

`fee_msat = base_fee_msat + ceil(forward_amount_msat × fee_rate_ppm / 1,000,000)`

This classroom model follows the common simplified convention that intermediate
nodes charge forwarding fees, while the sender's own outgoing edge does not.
The sender's edge still enforces its balance and HTLC limits.

**Why connectivity is not enough.** A graph can be physically connected while
every candidate payment fails because liquidity is on the wrong side, an HTLC
limit rejects the amount, downstream fees make an upstream HTLC too large, or
the allowed hop count excludes the only workable route. The two directions of
one physical channel can therefore behave very differently.

This is an educational simulator, not a full Lightning implementation. It does
not model channel reserves, disabled channels, MPP/AMP splitting, probabilistic
routing, gossip age, timelock accumulation, on-chain settlement, or privacy.
The separate Node 1 wallet page demonstrates an interface-level information
boundary, not protocol-level privacy.
            """
        )


def render_flash_message() -> None:
    """Render and consume a one-rerun status message."""

    flash_message = st.session_state.pop("flash_message", None)
    if flash_message:
        level, message = flash_message
        getattr(st, level)(message)


def validate_current_network() -> None:
    """Stop the current page cleanly when an invariant is violated."""

    network_errors = validate_network(st.session_state.channels)
    if network_errors:
        st.error("Network validation failed: " + "; ".join(network_errors))
        st.stop()


def render_payment_sidebar() -> tuple[str, str, int, int]:
    """Render only payment controls on the manual-edit-free simulator page."""

    with st.sidebar:
        st.header("Payment")
        st.caption(
            "Network generation and channel policy changes are isolated on the "
            "**Channel Settings** page."
        )

        if "sender_widget" not in st.session_state:
            st.session_state.sender_widget = st.session_state.sender
        sender = st.selectbox("Sender", NODE_NAMES, key="sender_widget")
        st.session_state.sender = sender

        receiver_options = [node for node in NODE_NAMES if node != sender]
        if st.session_state.receiver not in receiver_options:
            st.session_state.receiver = receiver_options[0]
        if st.session_state.get("receiver_widget") not in receiver_options:
            st.session_state.receiver_widget = st.session_state.receiver
        receiver = st.selectbox(
            "Receiver",
            receiver_options,
            key="receiver_widget",
        )
        st.session_state.receiver = receiver

        if "payment_amount_widget" not in st.session_state:
            st.session_state.payment_amount_widget = (
                st.session_state.payment_amount_sats
            )
        payment_amount_sats = st.number_input(
            "Payment amount (sats)",
            min_value=1,
            max_value=50_000_000,
            step=1_000,
            key="payment_amount_widget",
        )
        st.session_state.payment_amount_sats = int(payment_amount_sats)

        if "max_hops_widget" not in st.session_state:
            st.session_state.max_hops_widget = st.session_state.max_hops
        max_hops = st.slider(
            "Maximum hops",
            min_value=1,
            max_value=NODE_COUNT - 1,
            key="max_hops_widget",
            help="Limits simple-path enumeration. The default is 6.",
        )
        st.session_state.max_hops = int(max_hops)

        current_request = _route_request(
            sender,
            receiver,
            int(payment_amount_sats),
            int(max_hops),
        )
        stored_route = st.session_state.route_search
        if (
            stored_route is not None
            and st.session_state.route_request != current_request
            and not (
                stored_route.get("best_route")
                and stored_route["best_route"].get("executed")
                and st.session_state.route_request[:4] == current_request[:4]
            )
        ):
            _clear_route()

        if st.button("Find Route", type="primary", width="stretch"):
            try:
                graph = build_directional_graph(st.session_state.channels)
                st.session_state.route_search = find_best_route(
                    graph,
                    sender,
                    receiver,
                    int(payment_amount_sats),
                    int(max_hops),
                )
                st.session_state.route_request = current_request
            except Exception as exc:  # pragma: no cover - defensive UI boundary
                st.session_state.route_search = None
                st.error(f"Route search failed: {exc}")

        search = st.session_state.route_search
        best_route = search["best_route"] if search else None
        can_execute = bool(
            best_route
            and best_route["valid"]
            and not best_route.get("executed")
            and st.session_state.route_request == current_request
        )
        if st.button(
            "Simulate Payment",
            disabled=not can_execute,
            width="stretch",
            help="Find a current valid route first.",
        ):
            try:
                updated, execution_rows = execute_payment(
                    st.session_state.channels,
                    best_route,
                )
                st.session_state.channels = updated
                best_route["executed"] = True
                best_route["execution_rows"] = execution_rows
                st.session_state.channel_revision += 1
                _clear_private_route()
                st.session_state.flash_message = (
                    "success",
                    "Payment executed once; channel capacity was preserved.",
                )
                st.rerun()
            except Exception as exc:  # pragma: no cover - defensive UI boundary
                _clear_route()
                st.session_state.flash_message = (
                    "error",
                    f"Payment could not be executed: {exc}",
                )
                st.rerun()

        st.button(
            "Clear Route Highlight",
            disabled=search is None,
            on_click=clear_route_highlight_callback,
            width="stretch",
            help=(
                "Remove the previous route and orange graph highlight without "
                "changing channel balances or payment inputs."
            ),
        )

        st.divider()
        st.button(
            "Reset payment inputs",
            on_click=reset_payment_inputs_callback,
            width="stretch",
        )
        st.divider()
        st.caption(
            f"{NODE_COUNT} nodes · {CHANNEL_COUNT} physical channels · "
            "balances stored exactly in msat"
        )
    return sender, receiver, int(payment_amount_sats), int(max_hops)


def render_private_payment_sidebar() -> tuple[str, int]:
    """Render Node 1 controls over public topology and locally known balances."""

    with st.sidebar:
        st.header("Node 1 wallet")
        st.markdown(f"**Your node:** {USER_NODE}")
        st.caption(
            "Choose any other node as the recipient. Public channels and funding "
            "capacity are visible. Only Node 1's own channel balances are known."
        )

        receiver_options = [node for node in NODE_NAMES if node != USER_NODE]
        if st.session_state.private_receiver not in receiver_options:
            st.session_state.private_receiver = receiver_options[0]
        if st.session_state.get("private_receiver_widget") not in receiver_options:
            st.session_state.private_receiver_widget = (
                st.session_state.private_receiver
            )
        receiver = st.selectbox(
            "Recipient",
            receiver_options,
            key="private_receiver_widget",
        )
        st.session_state.private_receiver = receiver

        if "private_payment_amount_widget" not in st.session_state:
            st.session_state.private_payment_amount_widget = (
                st.session_state.private_payment_amount_sats
            )
        payment_amount_sats = st.number_input(
            "Amount to send (sats)",
            min_value=1,
            max_value=50_000_000,
            step=1_000,
            key="private_payment_amount_widget",
        )
        payment_amount_sats = int(payment_amount_sats)
        st.session_state.private_payment_amount_sats = payment_amount_sats
        st.caption(f"{payment_amount_sats / SATS_PER_BTC:.8f} BTC")

        max_hops = NODE_COUNT - 1
        current_request = _route_request(
            USER_NODE,
            receiver,
            payment_amount_sats,
            max_hops,
        )
        stored_route = st.session_state.private_route_search
        stored_request = st.session_state.private_route_request
        if (
            stored_route is not None
            and stored_request != current_request
            and not (
                stored_route.get("best_route")
                and stored_route["best_route"].get("executed")
                and stored_request is not None
                and stored_request[:4] == current_request[:4]
            )
        ):
            _clear_private_route()

        if st.button(
            "Find Route",
            type="primary",
            width="stretch",
        ):
            try:
                graph = build_directional_graph(st.session_state.channels)
                st.session_state.private_route_search = find_best_route(
                    graph,
                    USER_NODE,
                    receiver,
                    payment_amount_sats,
                    max_hops,
                )
                st.session_state.private_route_request = current_request
            except Exception as exc:  # pragma: no cover - defensive UI boundary
                _clear_private_route()
                st.error(f"Route search failed: {exc}")

        search = st.session_state.private_route_search
        best_route = search["best_route"] if search else None
        can_execute = bool(
            best_route
            and best_route["valid"]
            and not best_route.get("executed")
            and st.session_state.private_route_request == current_request
        )
        if st.button(
            "Send Payment (Simulation)",
            disabled=not can_execute,
            width="stretch",
            help="Find a current usable route first.",
        ):
            try:
                updated, execution_rows = execute_payment(
                    st.session_state.channels,
                    best_route,
                )
                st.session_state.channels = updated
                best_route["executed"] = True
                best_route["execution_rows"] = execution_rows
                st.session_state.channel_revision += 1
                _clear_route()
                st.session_state.flash_message = (
                    "success",
                    f"Simulated payment sent from {USER_NODE} to {receiver}.",
                )
                st.rerun()
            except Exception as exc:  # pragma: no cover - defensive UI boundary
                _clear_private_route()
                st.session_state.flash_message = (
                    "error",
                    f"Payment could not be sent: {exc}",
                )
                st.rerun()

        st.button(
            "Clear Payment Result",
            disabled=search is None,
            on_click=clear_private_payment_callback,
            width="stretch",
            help=(
                "Return to a clean public network view without changing balances "
                "or payment inputs."
            ),
        )
        st.divider()
        st.button(
            "Reset payment inputs",
            on_click=reset_private_payment_inputs_callback,
            width="stretch",
        )
        st.divider()
        st.caption(
            "Educational simulation only · no real bitcoin is sent · public "
            "capacity visible · balances visible only on your channels"
        )
    return receiver, payment_amount_sats


def render_settings_sidebar() -> None:
    """Render network mutation controls only on the settings page."""

    with st.sidebar:
        st.header("Network setup")
        if "seed_widget" not in st.session_state:
            st.session_state.seed_widget = st.session_state.seed_input
        seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=2_147_483_647,
            step=1,
            key="seed_widget",
            help="The same seed recreates the same graph, balances, and policies.",
        )
        st.session_state.seed_input = int(seed)
        st.button(
            "Generate New Network",
            on_click=generate_new_network_callback,
            width="stretch",
        )

        st.divider()
        st.header("Restore generated values")
        st.button(
            "Reset channel policies",
            on_click=reset_policies_callback,
            width="stretch",
        )
        st.button(
            "Reset balances",
            on_click=reset_balances_callback,
            width="stretch",
        )
        st.divider()
        st.warning(
            "Changes on this page clear any previously calculated payment route."
        )


def render_network_graph(
    sender: str,
    receiver: str,
    selected_path: list[str] | None,
) -> None:
    """Render the shared liquidity-ratio graph."""

    figure = build_network_figure(
        st.session_state.channels,
        st.session_state.positions,
        sender,
        receiver,
        selected_path,
    )
    st.plotly_chart(
        figure,
        width="stretch",
        height=650,
        config={"displaylogo": False, "scrollZoom": True},
    )
    st.caption(
        "Each channel is split by balance ratio: the cyan segment is liquidity "
        "held on the Node A side and available A → B; violet is the Node B side "
        "and available B → A. Hover anywhere along an edge for both exact amounts."
    )


def simulator_page() -> None:
    """Routing and payment page without manual channel-editing controls."""

    sender, receiver, _, _ = render_payment_sidebar()
    st.title("⚡ Lightning Route Lab")
    st.write(
        "Explore how directional liquidity, HTLC constraints, and forwarding fees "
        "determine whether a Bitcoin Lightning payment can reach its receiver."
    )
    st.info(
        "Channel editing is intentionally kept on the separate "
        "**Channel Settings** page."
    )

    render_flash_message()
    validate_current_network()

    search = st.session_state.route_search
    best_route = search["best_route"] if search else None
    selected_path = best_route["path"] if best_route else None
    render_network_graph(sender, receiver, selected_path)

    render_route_result(search)
    st.divider()
    render_channel_table(st.session_state.channels)
    st.divider()
    render_educational_explanation()


def private_user_page() -> None:
    """Wallet simulation with public topology and Node 1-local balances."""

    receiver, _ = render_private_payment_sidebar()
    st.title("👤 Node 1 Wallet View")
    st.write(
        "Send a simulated Lightning payment from Node 1 to any other node while "
        "viewing the announced channel graph and each channel's funding capacity."
    )
    st.info(
        "All simulated channels are treated as public. Their total capacity is "
        "visible. Because you operate Node 1, both sides of Node 1's own channels "
        "are also visible; balances inside every other channel remain private."
    )

    render_flash_message()
    validate_current_network()

    search = st.session_state.private_route_search
    best_route = search["best_route"] if search else None
    selected_path = best_route["path"] if best_route else None
    figure = build_node_one_figure(
        st.session_state.channels,
        receiver,
        selected_path,
        st.session_state.positions,
    )
    st.plotly_chart(
        figure,
        width="stretch",
        height=650,
        config={"displaylogo": False, "scrollZoom": True},
    )
    st.caption(
        "Every line is a public channel. Width represents total funding capacity; "
        "Node 1's channels use cyan/violet balance segments and reveal both sides "
        "on hover. Other channels reveal capacity only. Orange marks the route."
    )

    render_private_route_result(search, receiver, st.session_state.channels)
    st.divider()
    render_node_one_channel_table(st.session_state.channels)
    with st.expander("About public capacity and private liquidity"):
        st.markdown(
            """
This page treats all 20 simulated channels as announced public channels. Their
endpoints and total funding capacities can therefore be displayed, similar to
looking up the channel funding output on-chain. Node 1 also knows the route it
selected for its own payment.

The current split of funds inside a channel is not publicly announced. Node 1
does know the local and remote balance of channels it participates in, so those
two-sided balances are shown here. Balances in channels between other nodes
remain hidden. The simulator uses them to decide whether a route works without
identifying a failed remote channel from a rejected route.

Real networks can also contain private or unannounced channels, which would not
appear in a public graph. This classroom network treats every generated channel
as public for clarity.
            """
        )


def channel_settings_page() -> None:
    """Isolated page for deliberate network and channel changes."""

    render_settings_sidebar()
    st.title("🛠️ Channel Settings")
    st.write(
        "Generate networks and adjust directional routing policies or liquidity "
        "here. The main simulator page contains no channel-editing controls."
    )
    st.warning(
        "These controls change routing behavior. Apply settings deliberately, then "
        "return to **Simulator** and find a new route."
    )

    render_flash_message()
    validate_current_network()

    search = st.session_state.route_search
    best_route = search["best_route"] if search else None
    selected_path = best_route["path"] if best_route else None
    render_network_graph(
        st.session_state.sender,
        st.session_state.receiver,
        selected_path,
    )
    st.divider()
    render_policy_editor(st.session_state.channels)
    st.divider()
    render_channel_table(st.session_state.channels)


def main() -> None:
    st.set_page_config(
        page_title="Lightning Route Lab",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    initialize_session_state()
    page = st.navigation(
        [
            st.Page(
                simulator_page,
                title="Simulator",
                icon="⚡",
                default=True,
            ),
            st.Page(
                private_user_page,
                title="Node 1 Wallet",
                icon="👤",
                url_path="node-one-wallet",
            ),
            st.Page(
                channel_settings_page,
                title="Channel Settings",
                icon="🛠️",
                url_path="channel-settings",
            ),
        ],
        position="top",
    )
    page.run()


if __name__ == "__main__":
    main()
