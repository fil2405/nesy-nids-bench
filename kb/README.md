# kb

Knowledge bases: one YAML file per dataset and version. A file is never edited once used; a change is
a new version, and the edits of the stress runs (removal, threshold shift, copies) are derived at run
time and recorded in the result file.

```yaml
version: cicddos2019_v1
axioms:
  - id: A1
    group: dos            # dos | dataset | domain: kind of knowledge, used by E3 to remove a group
    origin: mechanism     # mechanism | data | internship: where the rule comes from
    target: DDoS          # class named by the consequent
    train: {support: 0.902, confidence: 0.999, benign_hit: 305}   # documentation, read by no model
    all:                  # conditions that must all hold, on raw columns
      - {col: Protocol, op: eq, value: udp}                       # equality: crisp
      - {col: Total Backward Packets, op: le, tau: 0.5, s: 0.1}   # comparison: sigmoid of width s around tau
```

An axiom reads as `forall x (C1(x) and ... and Ck(x) -> target(x))`. In training, LTN-full uses the
graded degrees; the rule-only arm, the post-check and the C5 measures read the conditions crisp, at
the threshold.

| File | Axioms | Role |
|---|---|---|
| `nslkdd_v1.yaml` | 3 | main base of NSL-KDD: DoS and Probe |
| `nslkdd_v1_weak.yaml` | 9 | adds broad R2L and U2R rules, weak knowledge for E3 and E11 |
| `cicids2017_v1.yaml` | 2 | main base of CIC-IDS2017: DDoS and DoS, extracted from the data |
| `cicids2017_v1_slow.yaml` | 3 | adds a slow DoS axiom from the mechanism, for E9 |
| `cicids2017_v1_r2l.yaml` | 3 | adds an R2L axiom |
| `cicids2017_v1_e9ssh.yaml` | 3 | R2L axiom extracted without SSH-Patator, for E9 |
| `cicddos2019_v1.yaml` | 2 | main base of CIC-DDoS2019 |
| `cic_transfer_xfer.yaml` | 2 | axioms of CIC-IDS2017 in the common schema, target Attack |
| `cic_transfer_xfer_mech.yaml` | 3 | adds the UDP axiom of CIC-DDoS2019 (M1) |

Thresholds were chosen on labelled data outside the test part; the scripts `analysis/axiom_*.py`
document the searches. `effort_estimate.tsv` holds the effort estimates of E16.
