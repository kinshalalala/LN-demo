# Lightning Route Lab

Lightning Route Lab is an interactive classroom simulator for Bitcoin Lightning
Network payment routing. It generates a reproducible network of 10 nodes and 20
connected physical channels, then lets students explore how directional
liquidity, forwarding fees, HTLC limits, and hop limits affect a payment.

This is an educational model, not production Lightning software.

## Features

- Exactly 10 labeled nodes and 20 unique connected channels
- Reproducible network generation from a random seed
- Independent routing policies for both directions of every channel
- A Simulator page without manual channel-editing controls
- A Node 1 wallet page for sending to any other node
- Public visualization of all channels and their total funding capacities
- Two-sided balances visible only for channels owned by Node 1
- Hidden remote-channel balances and privacy-safe failed-route diagnostics
- Editable balances, base fees, fee rates, HTLC limits, and CLTV deltas
- Fee-aware simple-path search with backward Lightning-style fee calculation
- Interactive Plotly graph with each edge split by its two-sided liquidity ratio
- Full two-sided liquidity, percentage, and policy details on channel hover
- Highlighted sender, receiver, and selected route
- One-click clearing of the previous route highlight without changing balances
- Hop-by-hop amount, fee, liquidity, and projected-balance table
- Rejected candidate paths with specific failure reasons
- One-click payment execution that moves directional liquidity while preserving
  channel capacity
- Separate resets for payment inputs, generated policies, and generated balances
- Automated tests for generation, routing, failure diagnostics, and balance
  invariants

## Installation

Python 3.10 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the application

```bash
streamlit run app.py
```

Streamlit prints the local URL in the terminal, usually
`http://localhost:8501`.

The app has three pages:

- **Simulator** contains payment controls, routing results, payment execution,
  and read-only channel information.
- **Node 1 Wallet** fixes the sender as Node 1 and allows any other node to be
  selected as the recipient. It displays all simulated public channels, their
  total funding capacities, and the sender-selected route. Both balances are
  visible for channels connected to Node 1; balances between other node pairs
  remain hidden.
- **Channel Settings** contains network generation, reset controls, and all
  directional channel editing. Keeping mutations on a separate page reduces
  accidental classroom changes.

## Routing parameters

- **Channel capacity** is the fixed total value assigned to a physical channel.
- **Available outbound balance** is the liquidity that can currently move in one
  direction. The two directional balances always add up to capacity.
- **Graph liquidity split** uses the length of two colored edge segments. The
  cyan segment starts at Node A and represents liquidity available A → B; the
  violet segment ends at Node B and represents liquidity available B → A.
- **Base fee (msat)** is the fixed fee retained by an intermediate forwarding
  node.
- **Fee rate (ppm)** is the variable fee in parts per million of the amount
  forwarded.
- **Minimum HTLC (msat)** is the smallest payment that a channel direction will
  accept.
- **Maximum HTLC (msat)** is the largest individual payment that direction will
  accept.
- **CLTV delta** is displayed and editable for discussion, but this simplified
  simulator does not use it in route selection.
- **Maximum hops** limits the number of channels in an enumerated route.

Balances are stored internally in millisatoshis so fees and payment execution
remain exact. The interface presents balances primarily in satoshis and shows
three decimal places when a transfer creates a sub-satoshi balance.

## Fee calculation

For each intermediate forwarding node:

```text
fee_msat = base_fee_msat
           + ceil(forward_amount_msat × fee_rate_ppm / 1,000,000)
```

Fees are calculated backward:

1. The receiver must get the requested amount.
2. The last forwarding node adds its fee.
3. Each earlier forwarding node calculates its fee on the larger downstream
   requirement.
4. The sender pays the receiver amount plus all intermediate-node fees.

The simulator uses the common classroom convention that the sender's own
outgoing edge does not charge a forwarding fee. Its balance and HTLC limits
still apply.

## Example classroom activity

1. Start with seed `42`, choose `Node 1` as sender and `Node 10` as receiver,
   and search for a 100,000-sat payment.
2. Inspect the selected route and identify which nodes collect fees.
3. Open **Channel Settings**, raise one intermediate channel's base fee, return
   to **Simulator**, and search again. Did the route change?
4. In **Channel Settings**, lower the outbound balance on a route channel below
   its required forwarded amount. Search again and inspect the rejected-path
   explanation.
5. Restore the balance, execute the payment once, and observe how liquidity
   moves to the opposite direction while capacity remains unchanged.
6. Reverse sender and receiver. Discuss why the same physical channels may now
   produce a different outcome.
7. Open **Node 1 Wallet**, send to Node 10, and compare the wallet-style
   public-capacity view with the directional liquidity shown on **Simulator**.

## Tests

```bash
pytest -q
```

The tests verify:

- 10 nodes, 20 unique channels, and physical connectivity
- Directional balances summing to capacity
- Valid HTLC ranges and nonnegative balances
- Correct rounded fee calculation
- Backward routing fees and the sender-fee convention
- Useful rejection reasons
- Policy changes affecting route choice
- Payment execution preserving every channel capacity

## Simplifications and limitations

The simulator does not model channel reserves, disabled channels, gossip age,
route probability, mission control, multi-part payments (MPP/AMP), channel
commitment details, on-chain settlement, protocol-level privacy, or CLTV
accumulation. The Node 1 Wallet treats every generated channel as publicly
announced and displays its funding capacity. It reveals the two-sided balance
only when Node 1 participates in that channel, while balances between other
nodes remain hidden. Real networks can also contain private or unannounced
channels that would not appear in a public graph. The simulator enumerates
simple paths because a 10-node classroom graph is small; production Lightning
implementations use more sophisticated routing and probability models.
