"""Core Lightning Network simulation logic.

The Streamlit UI lives in ``app.py``.  Keeping the routing and balance
mutations here makes the important rules easy to test without a browser.
"""

from __future__ import annotations

import copy
import random
from collections import Counter
from typing import Any

import networkx as nx
import pandas as pd


NODE_NAMES = [f"Node {index}" for index in range(1, 11)]
NODE_COUNT = 10
CHANNEL_COUNT = 20
MSATS_PER_SAT = 1_000
MAX_SIMPLE_PATHS = 50_000

Channel = dict[str, Any]
Channels = dict[str, Channel]
PathEvaluation = dict[str, Any]


def _node_number(node: str) -> int:
    """Return the numeric suffix used for stable human-friendly sorting."""

    return int(node.rsplit(" ", maxsplit=1)[1])


def _ordered_pair(node_a: str, node_b: str) -> tuple[str, str]:
    """Return a node pair in numeric node order."""

    return tuple(sorted((node_a, node_b), key=_node_number))  # type: ignore[return-value]


def _random_policy(
    rng: random.Random,
    source: str,
    destination: str,
    balance_msat: int,
    capacity_msat: int,
) -> dict[str, Any]:
    min_htlc_msat = rng.randint(1, min(10_000, capacity_msat))
    max_htlc_msat = rng.randint(min_htlc_msat, capacity_msat)
    return {
        "source": source,
        "destination": destination,
        "balance_msat": balance_msat,
        "base_fee_msat": rng.randint(0, 1_000),
        "fee_rate_ppm": rng.randint(0, 2_000),
        "min_htlc_msat": min_htlc_msat,
        "max_htlc_msat": max_htlc_msat,
        "cltv_delta": rng.randint(9, 144),
    }


def generate_network(seed: int) -> Channels:
    """Generate exactly 10 connected nodes and 20 unique physical channels."""

    # Reproducibility is intentional; this RNG never protects money or secrets.
    rng = random.Random(int(seed))  # nosec B311
    shuffled_nodes = NODE_NAMES.copy()
    rng.shuffle(shuffled_nodes)

    # Build a random spanning tree first, which guarantees connectivity.
    pairs: set[tuple[str, str]] = set()
    for index in range(1, len(shuffled_nodes)):
        child = shuffled_nodes[index]
        parent = rng.choice(shuffled_nodes[:index])
        pairs.add(_ordered_pair(child, parent))

    # Fill the remaining channel slots from unused physical node pairs.
    all_pairs = [
        _ordered_pair(NODE_NAMES[left], NODE_NAMES[right])
        for left in range(NODE_COUNT)
        for right in range(left + 1, NODE_COUNT)
    ]
    remaining_pairs = [pair for pair in all_pairs if pair not in pairs]
    rng.shuffle(remaining_pairs)
    pairs.update(remaining_pairs[: CHANNEL_COUNT - len(pairs)])

    channels: Channels = {}
    sorted_pairs = sorted(pairs, key=lambda pair: (_node_number(pair[0]), _node_number(pair[1])))
    for index, (node_a, node_b) in enumerate(sorted_pairs, start=1):
        capacity_sats = rng.randint(100_000, 5_000_000)
        capacity_msat = capacity_sats * MSATS_PER_SAT
        a_to_b_sats = rng.randint(0, capacity_sats)
        a_to_b_msat = a_to_b_sats * MSATS_PER_SAT
        b_to_a_msat = capacity_msat - a_to_b_msat
        channel_id = f"CH-{index:02d}"

        channels[channel_id] = {
            "channel_id": channel_id,
            "node_a": node_a,
            "node_b": node_b,
            "capacity_msat": capacity_msat,
            "directions": {
                node_a: _random_policy(
                    rng,
                    node_a,
                    node_b,
                    a_to_b_msat,
                    capacity_msat,
                ),
                node_b: _random_policy(
                    rng,
                    node_b,
                    node_a,
                    b_to_a_msat,
                    capacity_msat,
                ),
            },
        }

    errors = validate_network(channels)
    if errors:
        raise ValueError("Generated network failed validation: " + "; ".join(errors))
    return channels


def build_physical_graph(channels: Channels) -> nx.Graph:
    """Build the undirected graph used for layout and connectivity checks."""

    graph = nx.Graph()
    graph.add_nodes_from(NODE_NAMES)
    for channel in channels.values():
        graph.add_edge(
            channel["node_a"],
            channel["node_b"],
            channel_id=channel["channel_id"],
            capacity_msat=channel["capacity_msat"],
        )
    return graph


def build_directional_graph(channels: Channels) -> nx.DiGraph:
    """Build a directed graph containing each channel's two policies."""

    graph = nx.DiGraph()
    graph.add_nodes_from(NODE_NAMES)
    for channel in channels.values():
        for policy in channel["directions"].values():
            graph.add_edge(
                policy["source"],
                policy["destination"],
                channel_id=channel["channel_id"],
                capacity_msat=channel["capacity_msat"],
                **policy,
            )
    return graph


def validate_channel_policy(policy: dict[str, Any], capacity_msat: int) -> list[str]:
    """Return validation messages for one directional policy."""

    errors: list[str] = []
    nonnegative_fields = (
        "balance_msat",
        "base_fee_msat",
        "fee_rate_ppm",
        "min_htlc_msat",
        "max_htlc_msat",
        "cltv_delta",
    )
    for field in nonnegative_fields:
        if int(policy[field]) < 0:
            errors.append(f"{field} cannot be negative")

    if int(policy["balance_msat"]) > capacity_msat:
        errors.append("available outbound balance cannot exceed channel capacity")
    if int(policy["min_htlc_msat"]) > int(policy["max_htlc_msat"]):
        errors.append("minimum HTLC cannot exceed maximum HTLC")
    if int(policy["max_htlc_msat"]) > capacity_msat:
        errors.append("maximum HTLC cannot exceed channel capacity")
    return errors


def validate_network(channels: Channels) -> list[str]:
    """Validate network invariants and return every discovered error."""

    errors: list[str] = []
    if len(channels) != CHANNEL_COUNT:
        errors.append(f"expected {CHANNEL_COUNT} channels, found {len(channels)}")

    seen_pairs: set[frozenset[str]] = set()
    for channel_id, channel in channels.items():
        node_a = channel["node_a"]
        node_b = channel["node_b"]
        if node_a == node_b:
            errors.append(f"{channel_id} is a self-loop")

        pair = frozenset((node_a, node_b))
        if pair in seen_pairs:
            errors.append(f"{channel_id} duplicates another physical channel")
        seen_pairs.add(pair)

        capacity_msat = int(channel["capacity_msat"])
        directions = channel["directions"]
        if set(directions) != {node_a, node_b}:
            errors.append(f"{channel_id} does not have exactly two directions")
            continue

        balance_sum = 0
        for source, policy in directions.items():
            expected_destination = node_b if source == node_a else node_a
            if policy["source"] != source or policy["destination"] != expected_destination:
                errors.append(f"{channel_id} has inconsistent direction metadata")
            balance_sum += int(policy["balance_msat"])
            errors.extend(
                f"{channel_id} {source}: {message}"
                for message in validate_channel_policy(policy, capacity_msat)
            )
        if balance_sum != capacity_msat:
            errors.append(f"{channel_id} directional balances do not sum to capacity")

    graph = build_physical_graph(channels)
    if set(graph.nodes) != set(NODE_NAMES):
        errors.append(f"expected exactly {NODE_COUNT} named nodes")
    if graph.number_of_edges() != CHANNEL_COUNT:
        errors.append(f"expected {CHANNEL_COUNT} unique physical edges")
    if graph.number_of_nodes() != NODE_COUNT or not nx.is_connected(graph):
        errors.append("physical network is not connected")
    return errors


def calculate_forwarding_fee(
    forward_amount_msat: int,
    base_fee_msat: int,
    fee_rate_ppm: int,
) -> int:
    """Calculate a Lightning-style forwarding fee, rounded up to one msat."""

    if min(forward_amount_msat, base_fee_msat, fee_rate_ppm) < 0:
        raise ValueError("Fee inputs cannot be negative")
    proportional_fee = (
        forward_amount_msat * fee_rate_ppm + 1_000_000 - 1
    ) // 1_000_000
    return int(base_fee_msat + proportional_fee)


def _failure(
    path: list[str],
    failed_channel: str,
    reason: str,
    details: str,
    required_msat: int | None = None,
    available_msat: int | None = None,
) -> PathEvaluation:
    return {
        "valid": False,
        "path": path,
        "route": " → ".join(path),
        "hops": [],
        "failure": {
            "failed_channel": failed_channel,
            "reason": reason,
            "details": details,
            "required_msat": required_msat,
            "available_msat": available_msat,
        },
    }


def evaluate_path(
    graph: nx.DiGraph,
    path: list[str],
    payment_amount_sats: int,
) -> PathEvaluation:
    """Evaluate one path backward and return exact hop amounts and fees.

    The sender's own policy does not charge a forwarding fee.  Policies and
    liquidity constraints still apply to the sender's outgoing channel.
    """

    if payment_amount_sats <= 0:
        return _failure(path, "—", "Invalid payment amount", "Payment must be positive.")
    if len(path) < 2:
        return _failure(path, "—", "Invalid route", "A route needs at least one channel.")
    if len(set(path)) != len(path):
        return _failure(path, "—", "Invalid route", "Routes must be simple and cycle-free.")

    payment_msat = int(payment_amount_sats) * MSATS_PER_SAT
    required_downstream_msat = payment_msat
    hop_results: dict[int, dict[str, Any]] = {}

    for edge_index in range(len(path) - 2, -1, -1):
        source = path[edge_index]
        destination = path[edge_index + 1]
        edge = graph.get_edge_data(source, destination)
        channel_label = f"{source} → {destination}"
        if edge is None:
            return _failure(
                path,
                channel_label,
                "No connected directional path",
                "This directed channel does not exist.",
            )

        forward_msat = required_downstream_msat
        min_htlc_msat = int(edge["min_htlc_msat"])
        max_htlc_msat = int(edge["max_htlc_msat"])
        balance_msat = int(edge["balance_msat"])

        if forward_msat < min_htlc_msat:
            return _failure(
                path,
                channel_label,
                "Payment is below the minimum HTLC",
                (
                    f"Required HTLC is {format_msat(forward_msat)}, but this direction "
                    f"requires at least {format_msat(min_htlc_msat)}."
                ),
                forward_msat,
                balance_msat,
            )
        if forward_msat > max_htlc_msat:
            fee_note = " after downstream fees" if forward_msat > payment_msat else ""
            return _failure(
                path,
                channel_label,
                "Payment exceeds the maximum HTLC",
                (
                    f"Required HTLC{fee_note} is {format_msat(forward_msat)}, above the "
                    f"{format_msat(max_htlc_msat)} maximum."
                ),
                forward_msat,
                balance_msat,
            )
        if forward_msat > balance_msat:
            fees_are_decisive = payment_msat <= balance_msat < forward_msat
            reason = (
                "Routing fees cause the required amount to exceed the balance"
                if fees_are_decisive
                else "Insufficient outbound balance"
            )
            return _failure(
                path,
                channel_label,
                reason,
                (
                    f"This direction needs {format_msat(forward_msat)} but only "
                    f"{format_msat(balance_msat)} is available."
                ),
                forward_msat,
                balance_msat,
            )

        # edge_index == 0 is the sender's edge, so no forwarding fee is charged.
        fee_msat = 0
        if edge_index > 0:
            fee_msat = calculate_forwarding_fee(
                forward_msat,
                int(edge["base_fee_msat"]),
                int(edge["fee_rate_ppm"]),
            )

        incoming_msat = forward_msat + fee_msat if edge_index > 0 else forward_msat
        hop_results[edge_index] = {
            "hop": edge_index + 1,
            "from": source,
            "to": destination,
            "channel_id": edge["channel_id"],
            "incoming_amount_msat": incoming_msat,
            "forward_amount_msat": forward_msat,
            "fee_msat": fee_msat,
            "balance_available_msat": balance_msat,
            "remaining_outbound_msat": balance_msat - forward_msat,
            "status": "Ready",
        }
        required_downstream_msat = incoming_msat

    hops = [hop_results[index] for index in range(len(path) - 1)]
    total_sender_msat = int(hops[0]["forward_amount_msat"])
    total_fee_msat = total_sender_msat - payment_msat
    if total_fee_msat != sum(int(hop["fee_msat"]) for hop in hops):
        raise AssertionError("Backward fee calculation is inconsistent")

    return {
        "valid": True,
        "path": path,
        "route": " → ".join(path),
        "hops": hops,
        "payment_amount_sats": int(payment_amount_sats),
        "payment_msat": payment_msat,
        "total_sender_msat": total_sender_msat,
        "total_fee_msat": total_fee_msat,
        "hop_count": len(path) - 1,
        "failure": None,
        "executed": False,
        "execution_rows": [],
    }


def _rejection_row(evaluation: PathEvaluation) -> dict[str, Any]:
    failure = evaluation["failure"]
    return {
        "Candidate Route": evaluation["route"],
        "Failed Channel": failure["failed_channel"],
        "Reason": failure["reason"],
        "Details": failure["details"],
        "Required (sats)": (
            failure["required_msat"] / MSATS_PER_SAT
            if failure["required_msat"] is not None
            else None
        ),
        "Available (sats)": (
            failure["available_msat"] / MSATS_PER_SAT
            if failure["available_msat"] is not None
            else None
        ),
    }


def _first_valid_longer_path(
    graph: nx.DiGraph,
    sender: str,
    receiver: str,
    payment_amount_sats: int,
    max_hops: int,
) -> PathEvaluation | None:
    """Find one valid path excluded only by the current hop limit."""

    if max_hops >= NODE_COUNT - 1:
        return None
    checked = 0
    for path in nx.all_simple_paths(graph, sender, receiver, cutoff=NODE_COUNT - 1):
        if len(path) - 1 <= max_hops:
            continue
        checked += 1
        evaluation = evaluate_path(graph, list(path), payment_amount_sats)
        if evaluation["valid"]:
            return evaluation
        if checked >= MAX_SIMPLE_PATHS:
            break
    return None


def find_best_route(
    graph: nx.DiGraph,
    sender: str,
    receiver: str,
    payment_amount_sats: int,
    max_hops: int = 6,
) -> dict[str, Any]:
    """Enumerate simple paths and choose the valid route with the lowest fee."""

    if sender == receiver:
        raise ValueError("Sender and receiver must be different nodes")
    if sender not in graph or receiver not in graph:
        raise ValueError("Sender and receiver must exist in the network")
    if payment_amount_sats <= 0:
        raise ValueError("Payment amount must be positive")
    if not 1 <= max_hops <= NODE_COUNT - 1:
        raise ValueError(f"Maximum hops must be between 1 and {NODE_COUNT - 1}")

    valid_paths: list[PathEvaluation] = []
    rejected_paths: list[dict[str, Any]] = []
    candidate_count = 0
    truncated = False

    try:
        path_generator = nx.all_simple_paths(graph, sender, receiver, cutoff=max_hops)
        for path in path_generator:
            candidate_count += 1
            evaluation = evaluate_path(graph, list(path), payment_amount_sats)
            if evaluation["valid"]:
                valid_paths.append(evaluation)
            else:
                rejected_paths.append(_rejection_row(evaluation))
            if candidate_count >= MAX_SIMPLE_PATHS:
                truncated = True
                break
    except nx.NetworkXNoPath:
        pass

    best_route: PathEvaluation | None = None
    if valid_paths:
        best_route = min(
            valid_paths,
            key=lambda result: (
                int(result["total_fee_msat"]),
                int(result["hop_count"]),
                result["route"],
            ),
        )

    longer_valid_route = None
    if best_route is None:
        longer_valid_route = _first_valid_longer_path(
            graph,
            sender,
            receiver,
            payment_amount_sats,
            max_hops,
        )

    if candidate_count == 0:
        try:
            shortest_hops = nx.shortest_path_length(graph, sender, receiver)
        except nx.NetworkXNoPath:
            shortest_hops = None

        if shortest_hops is None:
            reason = "No connected directional path"
            details = "The sender and receiver are not connected by directed channels."
        else:
            reason = "Maximum hop limit is too low"
            details = (
                f"The shortest structural path needs {shortest_hops} hops, "
                f"but the current limit is {max_hops}."
            )
        rejected_paths.append(
            {
                "Candidate Route": "No candidate path",
                "Failed Channel": "—",
                "Reason": reason,
                "Details": details,
                "Required (sats)": None,
                "Available (sats)": None,
            }
        )

    reason_counts = Counter(row["Reason"] for row in rejected_paths)
    most_common_reason = reason_counts.most_common(1)[0][0] if reason_counts else None
    return {
        "best_route": best_route,
        "valid_candidate_count": len(valid_paths),
        "candidate_count": candidate_count,
        "rejected_paths": rejected_paths,
        "most_common_rejection": most_common_reason,
        "longer_valid_route": longer_valid_route,
        "truncated": truncated,
    }


def execute_payment(
    channels: Channels,
    route_evaluation: PathEvaluation,
) -> tuple[Channels, list[dict[str, Any]]]:
    """Atomically apply a valid route and return updated channel balances."""

    if not route_evaluation.get("valid"):
        raise ValueError("Only a valid route can be executed")
    if route_evaluation.get("executed"):
        raise ValueError("This route has already been executed")

    updated_channels = copy.deepcopy(channels)
    execution_rows: list[dict[str, Any]] = []

    # Recheck every edge before mutating the copied network.
    for hop in route_evaluation["hops"]:
        channel = updated_channels[hop["channel_id"]]
        source = hop["from"]
        destination = hop["to"]
        policy = channel["directions"][source]
        reverse_policy = channel["directions"][destination]
        amount_msat = int(hop["forward_amount_msat"])

        if policy["destination"] != destination:
            raise ValueError("Stored route direction no longer matches the channel")
        if amount_msat < int(policy["min_htlc_msat"]):
            raise ValueError(f"{source} → {destination} is now below its minimum HTLC")
        if amount_msat > int(policy["max_htlc_msat"]):
            raise ValueError(f"{source} → {destination} now exceeds its maximum HTLC")
        if amount_msat > int(policy["balance_msat"]):
            raise ValueError(f"{source} → {destination} no longer has enough balance")

        outbound_before = int(policy["balance_msat"])
        reverse_before = int(reverse_policy["balance_msat"])
        policy["balance_msat"] = outbound_before - amount_msat
        reverse_policy["balance_msat"] = reverse_before + amount_msat

        execution_rows.append(
            {
                "Channel": hop["channel_id"],
                "Direction": f"{source} → {destination}",
                "Sent (sats)": amount_msat / MSATS_PER_SAT,
                "Outbound Before (sats)": outbound_before / MSATS_PER_SAT,
                "Outbound After (sats)": policy["balance_msat"] / MSATS_PER_SAT,
                "Reverse Before (sats)": reverse_before / MSATS_PER_SAT,
                "Reverse After (sats)": reverse_policy["balance_msat"] / MSATS_PER_SAT,
            }
        )

    errors = validate_network(updated_channels)
    if errors:
        raise AssertionError("Payment violated network invariants: " + "; ".join(errors))
    return updated_channels, execution_rows


def build_channel_dataframe(channels: Channels) -> pd.DataFrame:
    """Build a sortable table with both directional policies per channel."""

    rows: list[dict[str, Any]] = []
    for channel in channels.values():
        node_a = channel["node_a"]
        node_b = channel["node_b"]
        a_to_b = channel["directions"][node_a]
        b_to_a = channel["directions"][node_b]
        rows.append(
            {
                "Channel ID": channel["channel_id"],
                "Node A": node_a,
                "Node B": node_b,
                "Capacity (sats)": channel["capacity_msat"] / MSATS_PER_SAT,
                "A → B balance (sats)": a_to_b["balance_msat"] / MSATS_PER_SAT,
                "B → A balance (sats)": b_to_a["balance_msat"] / MSATS_PER_SAT,
                "A → B base fee (msat)": a_to_b["base_fee_msat"],
                "B → A base fee (msat)": b_to_a["base_fee_msat"],
                "A → B fee rate (ppm)": a_to_b["fee_rate_ppm"],
                "B → A fee rate (ppm)": b_to_a["fee_rate_ppm"],
                "A → B min HTLC (msat)": a_to_b["min_htlc_msat"],
                "B → A min HTLC (msat)": b_to_a["min_htlc_msat"],
                "A → B max HTLC (msat)": a_to_b["max_htlc_msat"],
                "B → A max HTLC (msat)": b_to_a["max_htlc_msat"],
                "A → B CLTV delta": a_to_b["cltv_delta"],
                "B → A CLTV delta": b_to_a["cltv_delta"],
            }
        )
    return pd.DataFrame(rows).sort_values("Channel ID", ignore_index=True)


def format_msat(amount_msat: int) -> str:
    """Format an integer msat amount in both sats and msats."""

    return f"{amount_msat / MSATS_PER_SAT:,.3f} sats ({amount_msat:,} msat)"
