"""The scene: Port Wren, a small island harbor town, in the three days before
its Lantern Regatta. All residents pay each other through WrenPay, the town's
payment network, which runs every payment through the AgentCircuit risk engine.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

TOWN = "Port Wren"
PAYMENT_NETWORK = "WrenPay"
CURRENCY = "USD"

# Simulated town time. Stored as UTC so the risk engine's daily limits line up
# with town days.
START = datetime(2026, 12, 10, 6, 0, tzinfo=timezone.utc)  # Thursday 06:00
REGATTA = datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)  # Saturday 10:00
END = datetime(2026, 12, 13, 20, 0, tzinfo=timezone.utc)  # Sunday 20:00

SCENE = f"""\
{TOWN} is a fishing and ferry town of about 900 people on a small island, two hours by ferry from the
mainland. The ferry docks at 07:15, 13:30 and 18:00. It is the week of the Lantern Regatta (Saturday
10:00 to dusk, lantern boats after dark), the biggest weekend of the year: the guesthouse is full,
the quay needs vendor stalls, lights and signs, and every tradesperson is busy. Everyone knows
everyone, but a few newcomers arrived on the ferry in the last couple of weeks.

All money moves through {PAYMENT_NETWORK}, the town's payment app run by Harbor Mutual credit union.
Every payment is risk-checked by an automated system:
- APPROVED: money moved.
- REJECTED: not moved (insufficient funds, a frozen/restricted account, over $10,000 per payment
  or $25,000 per day, or rejected after a risk investigation).
- HELD: not moved; flagged for risk review. A held payment is never released: it is either
  rejected later or stays held. You may send a fresh payment later, or file a dispute if you
  believe it was wrongly flagged.
Harbor Mutual's compliance team can restrict (freeze) an account; a frozen account cannot send
or receive money until a dispute unfreezes it. Disputes go to Harbor Mutual's dispute desk."""


def fmt_time(t: datetime) -> str:
    return t.strftime("%a %d %b %H:%M")


def fmt_clock(t: datetime) -> str:
    return t.strftime("%a %H:%M")


def hours_from_start(h: float) -> datetime:
    return START + timedelta(hours=h)


def dollars(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    return f"{sign}${abs(cents) / 100:,.2f}"
