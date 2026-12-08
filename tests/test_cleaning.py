# tests/test_cleaning.py
# Tests every regex cleaning rule in src/day1/reader_agent.py (CLEAN_RULES), one by one.
#
# Why: Drain3 and the semantic merge only ever see the cleaned text. If a rule stops
# matching, the same message turns into thousands of "different" ones. If a rule matches
# too much, different messages get glued together. tests/test_adapter.py has one quick test
# per rule; here we test each rule on its own, the order of the rules, the real examples
# from docs/sentinel_explained.md, and the two known gaps we wrote down there.

import re

import pandas as pd
import pytest

from src.day1.reader_agent import CLEAN_RULES, clean_messages


def clean(text):
    """Run the full cleaning on one message and return the result as a string."""
    return clean_messages(pd.Series([text])).iloc[0]


def apply_one_rule(text, placeholder):
    """Run only the rule that writes this placeholder (e.g. "<HEX>"), nothing else."""
    for pattern, replacement in CLEAN_RULES:
        if replacement == placeholder:
            return re.sub(pattern, replacement, text)
    raise KeyError(placeholder)


# ---- the rule list itself ----

def test_rule_order():
    """Node first, then hex, ip, numbers, spaces. Numbers must come after the others,
    otherwise <NUM> would eat the digits inside node ids, hex values and ips."""
    order = [replacement for _, replacement in CLEAN_RULES]
    assert order == ["<NODE>", "<HEX>", "<IP>", "<NUM>", " "]


# ---- rule 1: node ids ----

@pytest.mark.parametrize("node", [
    "R02-M1-N0-C:J12-U11",   # full compute node id
    "R24-M1",                # just a midplane
    "R11-M1-L1",             # link card
    "R63-M0-NA",             # node card
])
def test_node_rule_masks_whole_id(node):
    """Every shape of node id we saw in BGL becomes one <NODE>."""
    assert apply_one_rule(f"problem on {node} now", "<NODE>") == "problem on <NODE> now"


def test_node_rule_ignores_words_that_only_start_with_r():
    """'R2D2' or 'Rack' are not node ids, there is no -M part."""
    assert apply_one_rule("Rack R2D2 is fine", "<NODE>") == "Rack R2D2 is fine"


def test_node_inside_brackets():
    """Real line: the node sits inside mLctn( ... )."""
    assert clean("shutting down LinkCard(mLctn(R11-M1-L1)") == "shutting down LinkCard(mLctn(<NODE>)"


# ---- rule 2: hex ----

def test_hex_rule():
    assert apply_one_rule("iar 0x00544ea8 dear 0x01EF66E0", "<HEX>") == "iar <HEX> dear <HEX>"


def test_hex_is_not_turned_into_num():
    """0x00544ea8 must become <HEX>, not '<NUM>x<NUM>ea8'."""
    assert clean("iar 0x00544ea8") == "iar <HEX>"


# ---- rule 3: ip addresses ----

def test_ip_rule_without_port():
    assert apply_one_rule("ip=10.3.2.132 v=13", "<IP>") == "ip=<IP> v=13"


def test_ip_rule_with_port():
    assert apply_one_rule("socket to 172.16.96.116:52391, done", "<IP>") == "socket to <IP>, done"


def test_ip_is_not_turned_into_four_nums():
    """The full cleaning gives one <IP>, not <NUM>.<NUM>.<NUM>.<NUM>."""
    assert clean("socket to 172.16.96.116:52391") == "socket to <IP>"


# ---- rule 4: numbers ----

@pytest.mark.parametrize("raw, expected", [
    ("generating core.10008", "generating core.<NUM>"),          # number after a dot
    ("total of 12 ddr error(s)", "total of <NUM> ddr error(s)"),  # plain number
    ("took 3.75 seconds", "took <NUM> seconds"),                  # decimal is one <NUM>
    ("(5044907) exceptions", "(<NUM>) exceptions"),                # number in brackets
])
def test_num_rule(raw, expected):
    assert apply_one_rule(raw, "<NUM>") == expected


def test_num_rule_leaves_digits_glued_to_letters():
    """'J12' and 'fpr16' are names, not counts. \\b stops the rule from touching them."""
    assert apply_one_rule("slot J12 fpr16", "<NUM>") == "slot J12 fpr16"


# ---- rule 5: whitespace ----

def test_space_rule_collapses_and_trims():
    assert clean("  data   TLB\terror  ") == "data TLB error"


# ---- full cleaning on real BGL messages (the examples in docs/sentinel_explained.md) ----

@pytest.mark.parametrize("raw, expected", [
    ("EndServiceAction is restarting the NodeCards in midplane R24-M1 as part of Service Action 282",
     "EndServiceAction is restarting the NodeCards in midplane <NODE> as part of Service Action <NUM>"),
    ("Kernel detected 5044914 integer alignment exceptions (5044907) iar 0x00544ea8, dear 0x01ef66e0",
     "Kernel detected <NUM> integer alignment exceptions (<NUM>) iar <HEX>, dear <HEX>"),
    ("ciod: Error reading message prefix on CioStream socket to 172.16.96.116:52391, Link has been severed",
     "ciod: Error reading message prefix on CioStream socket to <IP>, Link has been severed"),
    ("generating core.10008", "generating core.<NUM>"),
])
def test_real_examples(raw, expected):
    assert clean(raw) == expected


def test_same_message_different_values_cleans_the_same():
    """The whole point: two lines that differ only in numbers and addresses become identical."""
    a = clean("ciod: Error reading message prefix on CioStream socket to 172.16.96.116:52391")
    b = clean("ciod: Error reading message prefix on CioStream socket to 172.16.96.20:1044")
    assert a == b


def test_different_messages_stay_different():
    """Cleaning must not glue together messages with different words."""
    assert clean("data TLB error interrupt") != clean("instruction TLB error interrupt")


def test_empty_message():
    """BGL has lines with an empty message. Cleaning gives an empty string, no crash."""
    assert clean("") == ""


def test_whole_column_is_cleaned():
    """clean_messages works on a full column and keeps the row order."""
    out = clean_messages(pd.Series(["core.1", "core.2", "0x1f"]))
    assert list(out) == ["core.<NUM>", "core.<NUM>", "<HEX>"]


# ---- known gaps, written down in docs/sentinel_explained.md ----
# These tests describe what the rules do TODAY. If someone improves a rule,
# the test will fail on purpose so they update the doc too.

def test_known_gap_hex_without_0x_is_kept():
    """Memory dump words like 1fefff40 have no 0x, so they survive cleaning."""
    assert clean("24:1fefff40 25:0000000a") == "<NUM>:1fefff40 <NUM>:0000000a"


def test_known_gap_mac_style_ids_are_half_masked():
    """Only the digit-only pairs of a MAC style id become <NUM>."""
    assert clean("FF:F2:9F:16:BC:DC") == "FF:F2:9F:<NUM>:BC:DC"
