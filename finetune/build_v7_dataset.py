"""Build v7 training & validation datasets (train_v7.jsonl, val_v7.jsonl).

Augments train.jsonl (1,000) and val.jsonl (100) with targeted out-of-distribution coverage:
  1. Diverse CONTRACT <-> CONTRACT conflicts & hard-negatives (notice windows, log retention, clean SLAs without 'efforts-based' cues, termination/sub-processor notice).
  2. Varied 'same-document, missing-clause' unanswerable Copilot refusals (both with and without LEGAL RULE CONTEXT footer).
  3. Multi-document Copilot synthesis examples (without LEGAL RULE CONTEXT footer) to maximize citation recall.

Strictly verifies ZERO prompt-hash overlap against test.jsonl and real_life_test.jsonl.
"""
import hashlib
import json
import random
from pathlib import Path

from trace_schemas import SYSTEM_CONFLICT, SYSTEM_COPILOT

DATA_DIR = Path(__file__).resolve().parent / "data"

COMPANIES = [
    ("Vanguard FinTech Ltd", "Apex Cloud Hosting Inc"),
    ("BluePeak Health Systems", "Stratos Infrastructure Corp"),
    ("Quantum Logistics Pvt Ltd", "Nimbus Managed Services"),
    ("Solstice Commerce Inc", "Titan Data Centers Ltd"),
    ("Orion Analytics Corp", "Cobalt Platform Services"),
]


def mins_pm(pct):
    return round((100.0 - pct) / 100.0 * 30 * 24 * 60, 2)


def make_c2c_notice(r, cust, vend):
    up_h = r.choice([12, 18, 24, 36, 48, 72])
    down_h = r.choice([4, 6, 8, 12, 24])
    d1 = f"DOC-UP-{r.randint(10, 99)}"
    d2 = f"DOC-DN-{r.randint(10, 99)}"
    p1 = f"1. [{d1}] Master Services Agreement Section {r.randint(2,9)}.{r.randint(1,4)}: \"The Provider shall notify {cust} within {up_h} hours after becoming aware of any Security Incident involving {cust} Data.\""
    p2 = f"2. [{d2}] Customer Data Processing Addendum Clause {r.randint(2,7)}.{r.randint(1,3)}: \"{cust} shall notify affected enterprise customers within {down_h} hours after becoming aware of any Security Incident.\""
    prompt = f"Evaluate whether these provisions conflict:\n\n{p1}\n{p2}"
    if up_h > down_h:
        gap = up_h - down_h
        ans = (
            f"### 🚨 Compliance Finding: Incident Notification Alignment\n\n"
            f"#### Evidence\n"
            f"- [{d1}] upstream provider notifies {cust} within **{up_h} hours**\n"
            f"- [{d2}] {cust} commits to notify customers within **{down_h} hours**\n\n"
            f"#### Analysis\n"
            f"- Upstream notice ({up_h}h) exceeds the downstream contractual commitment ({down_h}h) by **{gap} hours**.\n"
            f"- {cust} cannot meet its {down_h}-hour customer commitment if {vend} takes up to {up_h} hours to report.\n\n"
            f"#### Governing Authority\n- Contractual provisions only; no statutory authority in the supplied evidence.\n\n"
            f"#### Verdict\n**Verdict**: `CONFLICT`\n**Conflict Archetype**: `CONTRACT <-> CONTRACT`\n"
            f"**Conflict Confidence**: **92.0%**\n**Risk Level**: **HIGH (Score: 78.0/100)**\n\n"
            f"#### Recommended Actions\n"
            f"1. Amend [{d1}] to require upstream notification strictly within {max(1, down_h // 2)} hours.\n"
            f"2. Align incident escalation SLAs across both contracts."
        )
    else:
        ans = (
            f"### ✅ Compliance Check: Incident Notification Alignment\n\n"
            f"#### Evidence\n"
            f"- [{d1}] upstream provider notifies {cust} within **{up_h} hours**\n"
            f"- [{d2}] {cust} commits to notify customers within **{down_h} hours**\n\n"
            f"#### Analysis\n"
            f"- Upstream notice ({up_h}h) is within the downstream contractual commitment ({down_h}h), leaving {down_h - up_h} hours for triage.\n\n"
            f"#### Governing Authority\n- Contractual provisions only; no statutory authority in the supplied evidence.\n\n"
            f"#### Verdict\n**Verdict**: `NO CONFLICT`\n**Conflict Archetype**: `NONE`\n"
            f"**Conflict Confidence**: **88.0%**\n**Risk Level**: **LOW (Score: 15.0/100)**\n\n"
            f"#### Recommended Actions\n"
            f"1. No drafting change required; monitor upstream SLA compliance."
        )
    return {"messages": [{"role": "system", "content": SYSTEM_CONFLICT},
                         {"role": "user", "content": prompt},
                         {"role": "assistant", "content": ans}]}


def make_c2c_sla(r, cust, vend):
    up = r.choice([99.0, 99.5, 99.8, 99.9, 99.95])
    down = r.choice([99.5, 99.9, 99.95, 99.99])
    d1 = f"DOC-HOST-{r.randint(10, 99)}"
    d2 = f"DOC-CSLA-{r.randint(10, 99)}"
    p1 = f"1. [{d1}] {vend} Hosting Agreement Section {r.randint(2,5)}.1: \"The Provider shall maintain monthly Service Availability of at least {up}% for the production hosting environment.\""
    p2 = f"2. [{d2}] {cust} Customer Service Schedule Section {r.randint(1,4)}.1: \"{cust} shall provide the Customer with monthly Service Availability of at least {down}% for the hosted production platform.\""
    prompt = f"Evaluate whether these provisions conflict:\n\n{p1}\n{p2}"
    m_up, m_dn = mins_pm(up), mins_pm(down)
    if up < down:
        ratio = round(m_up / m_dn, 1) if m_dn else 0
        ans = (
            f"### 🚨 Compliance Finding: SLA Availability Alignment\n\n"
            f"#### Evidence\n"
            f"- [{d1}] upstream hosting commitment **{up}%** (~{m_up} min/month downtime)\n"
            f"- [{d2}] downstream customer commitment **{down}%** (~{m_dn} min/month downtime)\n\n"
            f"#### Analysis\n"
            f"- Upstream allows ~{m_up} min/month of downtime, whereas the downstream customer SLA allows only ~{m_dn} min/month ({ratio}x tighter).\n"
            f"- {cust} is exposed to SLA service-credit liability even when {vend} meets its {up}% contractual target.\n\n"
            f"#### Governing Authority\n- Contractual provisions only; no statutory authority in the supplied evidence.\n\n"
            f"#### Verdict\n**Verdict**: `CONFLICT`\n**Conflict Archetype**: `CONTRACT <-> CONTRACT`\n"
            f"**Conflict Confidence**: **91.0%**\n**Risk Level**: **MEDIUM (Score: 62.0/100)**\n\n"
            f"#### Recommended Actions\n"
            f"1. Negotiate upstream availability in [{d1}] up to at least {down}% with matching service credits.\n"
            f"2. Add multi-region failover so upstream outages do not breach [{d2}]."
        )
    else:
        ans = (
            f"### ✅ Compliance Check: SLA Availability Alignment\n\n"
            f"#### Evidence\n"
            f"- [{d1}] upstream hosting commitment **{up}%** (~{m_up} min/month downtime)\n"
            f"- [{d2}] downstream customer commitment **{down}%** (~{m_dn} min/month downtime)\n\n"
            f"#### Analysis\n"
            f"- Upstream availability ({up}%) meets or exceeds the downstream customer commitment ({down}%).\n\n"
            f"#### Governing Authority\n- Contractual provisions only; no statutory authority in the supplied evidence.\n\n"
            f"#### Verdict\n**Verdict**: `NO CONFLICT`\n**Conflict Archetype**: `NONE`\n"
            f"**Conflict Confidence**: **87.0%**\n**Risk Level**: **LOW (Score: 15.0/100)**\n\n"
            f"#### Recommended Actions\n"
            f"1. No change required; track monthly uptime reports against [{d2}]."
        )
    return {"messages": [{"role": "system", "content": SYSTEM_CONFLICT},
                         {"role": "user", "content": prompt},
                         {"role": "assistant", "content": ans}]}


def make_c2c_retention(r, cust, vend):
    up_d = r.choice([30, 60, 90, 120, 180, 365])
    down_d = r.choice([90, 180, 365])
    d1 = f"DOC-VEND-{r.randint(10, 99)}"
    d2 = f"DOC-CUST-{r.randint(10, 99)}"
    p1 = f"1. [{d1}] {vend} Agreement Section {r.randint(4,8)}.1: \"The Provider shall retain system security logs relating to the Services for at least {up_d} days after creation.\""
    p2 = f"2. [{d2}] Enterprise Customer Security Addendum Section {r.randint(3,6)}.2: \"{cust} shall ensure system security logs are preserved and retrievable for at least {down_d} days.\""
    prompt = f"Evaluate whether these provisions conflict:\n\n{p1}\n{p2}"
    if up_d < down_d:
        ans = (
            f"### 🚨 Compliance Finding: Contractual Log Retention Gap\n\n"
            f"#### Evidence\n"
            f"- [{d1}] upstream provider retains logs for **{up_d} days**\n"
            f"- [{d2}] downstream customer addendum requires **{down_d} days**\n\n"
            f"#### Analysis\n"
            f"- Upstream log retention ({up_d} days) is **{down_d - up_d} days** shorter than the downstream obligation ({down_d} days).\n\n"
            f"#### Governing Authority\n- Contractual provisions only; no statutory authority in the supplied evidence.\n\n"
            f"#### Verdict\n**Verdict**: `CONFLICT`\n**Conflict Archetype**: `CONTRACT <-> CONTRACT`\n"
            f"**Conflict Confidence**: **93.0%**\n**Risk Level**: **HIGH (Score: 76.0/100)**\n\n"
            f"#### Recommended Actions\n"
            f"1. Extend upstream log retention in [{d1}] to at least {down_d} days or export logs to {cust}-controlled SIEM storage."
        )
    else:
        ans = (
            f"### ✅ Compliance Check: Contractual Log Retention\n\n"
            f"#### Evidence\n"
            f"- [{d1}] upstream provider retains logs for **{up_d} days**\n"
            f"- [{d2}] downstream customer addendum requires **{down_d} days**\n\n"
            f"#### Analysis\n"
            f"- Upstream log retention ({up_d} days) satisfies the downstream obligation ({down_d} days).\n\n"
            f"#### Governing Authority\n- Contractual provisions only; no statutory authority in the supplied evidence.\n\n"
            f"#### Verdict\n**Verdict**: `NO CONFLICT`\n**Conflict Archetype**: `NONE`\n"
            f"**Conflict Confidence**: **88.0%**\n**Risk Level**: **LOW (Score: 12.0/100)**\n\n"
            f"#### Recommended Actions\n"
            f"1. No change required."
        )
    return {"messages": [{"role": "system", "content": SYSTEM_CONFLICT},
                         {"role": "user", "content": prompt},
                         {"role": "assistant", "content": ans}]}


MISSING_TOPICS = [
    ("governing law, jurisdiction, and arbitration venue", "the Governing Law / Dispute Resolution section"),
    ("maximum aggregate liability cap and indemnification limit", "the Limitation of Liability / Indemnification section"),
    ("cyber insurance minimum coverage amount", "the Insurance Requirements schedule"),
    ("force majeure excusable delay notice period", "the Force Majeure clause"),
    ("source code escrow release conditions", "the Escrow Agreement / Schedule"),
    ("employee background verification frequency", "the Personnel Security Policy"),
    ("cryptographic key rotation interval", "the Encryption & Key Management Standard"),
    ("penetration testing cadence and remediation SLA", "the Vulnerability Management Standard"),
    ("termination for convenience notice period and early exit fee", "the Term and Termination Fee schedule"),
    ("annual price escalation cap on renewal", "the Commercial Pricing Schedule"),
]


def make_same_doc_refusal(r, cust, vend, with_footer=False):
    topic, need = r.choice(MISSING_TOPICS)
    d1 = f"DOC-AGR-{r.randint(10, 99)}"
    d2 = f"DOC-POL-{r.randint(10, 99)}"
    q_templates = [
        f"What is the {topic} in the Master Services Agreement?",
        f"What does the Agreement specify regarding {topic}?",
        f"Summarize the {topic} applicable to {cust} and {vend}.",
    ]
    q = r.choice(q_templates)
    ev1 = f"[{d1}] Master Services Agreement | Section 2.1 | The Provider shall maintain monthly Service Availability of at least 99.9% for production services."
    ev2 = f"[{d1}] Master Services Agreement | Section 6.1 | Either party may terminate this Agreement for a material breach uncured for 30 days after written notice."
    ev3 = f"[{d2}] Information Security Policy | Section 3.1 | Access to production systems requires multi-factor authentication and quarterly access reviews."
    ev_list = [ev1, ev2, ev3]
    r.shuffle(ev_list)
    user = f"User question: {q}\n\nDOCUMENT EVIDENCE:\n" + "\n".join(ev_list)
    if with_footer:
        user += "\n\nLEGAL RULE CONTEXT:\nNone retrieved.\n\nPRE-COMPUTED COMPLIANCE FINDINGS:\nNone retrieved.\n\nKNOWLEDGE GRAPH CONTEXT:\nNone retrieved."
    ans = (
        f"### ⚠️ Insufficient Evidence\n\n"
        f"The retrieved evidence does not contain {topic}, so I cannot answer without inventing facts.\n\n"
        f"#### What the retrieved evidence does cover\n"
        f"- [{d1}] Section 2.1: 99.9% monthly production service availability commitment\n"
        f"- [{d1}] Section 6.1: 30-day cure period for material breach termination\n"
        f"- [{d2}] Section 3.1: MFA and quarterly access reviews for production systems\n\n"
        f"#### Actionable Next Steps\n"
        f"1. Retrieve or upload {need} and re-run the question.\n"
        f"2. If the document is already indexed, verify that the relevant section was chunked and embedded."
    )
    return {"messages": [{"role": "system", "content": SYSTEM_COPILOT},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": ans}]}


def make_multidoc_copilot(r, cust, vend):
    d1, d2, d3 = f"DOC-AGR-{r.randint(10,99)}", f"DOC-DPA-{r.randint(10,99)}", f"DOC-REG-{r.randint(10,99)}"
    h_msa, h_dpa, h_reg = r.choice([24, 36, 48]), r.choice([8, 12, 16]), 6
    q = "Compare the security incident notification timelines across our agreements and statutory requirements."
    ev = [
        f"[{d1}] Master Services Agreement | Section 3.1 | {vend} shall notify {cust} within {h_msa} hours after becoming aware of a Security Incident.",
        f"[{d2}] Data Processing Addendum | Section 2.1 | Processor shall notify {cust} within {h_dpa} hours after becoming aware of any Security Incident.",
        f"[{d3}] CERT-In Directions 2022 | Section 5(1) | Report cyber incidents to CERT-In within {h_reg} hours of noticing or being brought to notice.",
    ]
    r.shuffle(ev)
    user = f"User question: {q}\n\nDOCUMENT EVIDENCE:\n" + "\n".join(ev)
    ans = (
        f"### 🛡️ Incident Notification Timelines: Evidence-Grounded Assessment\n\n"
        f"Based on the retrieved evidence ([{d1}], [{d2}], [{d3}]):\n\n"
        f"#### 1. Provisions Found\n"
        f"- [{d1}] Section 3.1: {vend} notifies {cust} within **{h_msa} hours** of awareness.\n"
        f"- [{d2}] Section 2.1: Processor notifies {cust} within **{h_dpa} hours** of awareness.\n"
        f"- [{d3}] Section 5(1): Mandatory CERT-In reporting within **{h_reg} hours** of noticing.\n\n"
        f"#### 2. Assessment\n"
        f"- **Compliance gap identified.**\n"
        f"- Both [{d1}] ({h_msa}h) and [{d2}] ({h_dpa}h) exceed the {h_reg}-hour statutory window in [{d3}], and they conflict with each other ({h_msa}h vs {h_dpa}h).\n\n"
        f"#### 3. Actionable Next Steps\n"
        f"1. Align [{d1}] and [{d2}] to require vendor notice within 2–4 hours so {cust} can meet [{d3}]'s 6-hour statutory deadline.\n\n"
        f"#### Evidence Limits\n"
        f"- This assessment covers only the retrieved provisions; confirm with qualified counsel."
    )
    return {"messages": [{"role": "system", "content": SYSTEM_COPILOT},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": ans}]}


def prompt_hashes(rows):
    return {hashlib.md5(r["messages"][1]["content"].encode("utf-8")).hexdigest() for r in rows}


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def build_aug(seed, n_c2c, n_refusal, n_copilot):
    r = random.Random(seed)
    aug = []
    for i in range(n_c2c):
        cust, vend = r.choice(COMPANIES)
        fn = [make_c2c_notice, make_c2c_sla, make_c2c_retention][i % 3]
        aug.append(fn(r, cust, vend))
    for i in range(n_refusal):
        cust, vend = r.choice(COMPANIES)
        aug.append(make_same_doc_refusal(r, cust, vend, with_footer=(i % 2 == 0)))
    for _ in range(n_copilot):
        cust, vend = r.choice(COMPANIES)
        aug.append(make_multidoc_copilot(r, cust, vend))
    return aug


def main():
    train_base = load_jsonl(DATA_DIR / "train.jsonl")
    val_base = load_jsonl(DATA_DIR / "val.jsonl")
    test_rows = load_jsonl(DATA_DIR / "test.jsonl")
    rl_rows = load_jsonl(DATA_DIR / "real_life_test.jsonl")

    aug_train = build_aug(seed=701, n_c2c=84, n_refusal=46, n_copilot=24)
    aug_val = build_aug(seed=702, n_c2c=12, n_refusal=8, n_copilot=4)

    # Deduplicate by prompt hash against all held-out sets and across train/val
    held_out_h = prompt_hashes(test_rows) | prompt_hashes(rl_rows)
    seen = set(held_out_h)

    train_v7 = []
    for row in train_base + aug_train:
        h = hashlib.md5(row["messages"][1]["content"].encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            train_v7.append(row)

    val_v7 = []
    for row in val_base + aug_val:
        h = hashlib.md5(row["messages"][1]["content"].encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            val_v7.append(row)

    random.Random(777).shuffle(train_v7)
    random.Random(778).shuffle(val_v7)

    with open(DATA_DIR / "train_v7.jsonl", "w", encoding="utf-8") as f:
        for r in train_v7:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(DATA_DIR / "val_v7.jsonl", "w", encoding="utf-8") as f:
        for r in val_v7:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Final leakage assertion
    tr_h, va_h = prompt_hashes(train_v7), prompt_hashes(val_v7)
    te_h, rl_h = prompt_hashes(test_rows), prompt_hashes(rl_rows)
    assert not (tr_h & va_h), "train_v7 / val_v7 overlap!"
    assert not (tr_h & te_h), "train_v7 / test overlap!"
    assert not (tr_h & rl_h), "train_v7 / real_life_test overlap!"
    assert not (va_h & te_h), "val_v7 / test overlap!"
    assert not (va_h & rl_h), "val_v7 / real_life_test overlap!"

    print(f"train_v7.jsonl: {len(train_v7)} rows (was {len(train_base)})")
    print(f"val_v7.jsonl  : {len(val_v7)} rows (was {len(val_base)})")
    print(f"C2C in train_v7: {sum('CONTRACT <-> CONTRACT' in r['messages'][-1]['content'] for r in train_v7)}")
    print(f"Refusals in train_v7: {sum('Insufficient Evidence' in r['messages'][-1]['content'] for r in train_v7)}")
    print("Leakage check vs test.jsonl & real_life_test.jsonl: PASS")


if __name__ == "__main__":
    main()
