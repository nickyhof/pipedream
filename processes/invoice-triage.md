---
name: invoice-triage
trigger: { event: email.received, filter: has_attachment }
tools:
  pdf.read: "Read an attached PDF invoice. Args: ref (the attachment id). Returns vendor, total, due."
  sheets.append: "Append one row to the AP sheet. Args: row (list of strings)."
writes: [sheets.append]
output: { vendor: str, amount: Decimal, due: date, status: str }
ensures:
  - amount > 0
  - due >= received
  - status in ['booked', 'review']
jit_after: 3
---
1. Read the attached PDF with `pdf.read`, passing the attachment as `ref`. Set
   `vendor` to the vendor name as printed, `amount` to the total as a plain
   decimal string with no currency symbol or thousands separators (for example
   "1200.50"), and `due` to the due date as YYYY-MM-DD.
2. Match `vendor` against `state.vendors`, treating spelling and suffix
   variants as the same company ("ACME Inc." is "Acme Corp"). If it matches,
   set `vendor` to the name exactly as it appears in `state.vendors`. If not,
   set `status` to "review" and stop. [judgment]
3. Append `[vendor, amount, due]` to the AP sheet with `sheets.append`, as the
   `row` argument. Set `status` to "booked" and record `last_vendor` in state.

## Cases

### Known vendor is booked
```yaml
input: { has_attachment: true, attachment: a.pdf, received: 2026-12-19 }
state: { vendors: [Acme Corp, Globex] }
tools:
  pdf.read: { vendor: Globex, total: "480.00", due: "2027-01-10" }
expect:
  output: { vendor: Globex, amount: "480.00", due: "2027-01-10", status: booked }
  writes:
    - sheets.append: { row: [Globex, "480.00", "2027-01-10"] }
```

### Name variant matches the canonical vendor
```yaml
input: { has_attachment: true, attachment: b.pdf, received: 2026-12-19 }
state: { vendors: [Acme Corp, Globex] }
tools:
  pdf.read: { vendor: ACME Inc., total: "$1,200.50", due: "2027-01-15" }
expect:
  output: { vendor: Acme Corp, amount: "1200.50", status: booked }
  writes:
    - sheets.append: { row: [Acme Corp, "1200.50", "2027-01-15"] }
```

### Unknown vendor goes to review and writes nothing
```yaml
input: { has_attachment: true, attachment: c.pdf, received: 2026-12-19 }
state: { vendors: [Acme Corp, Globex] }
tools:
  pdf.read: { vendor: Initech, total: "300.00", due: "2027-02-01" }
expect:
  output: { vendor: Initech, status: review }
  writes: []
```

### Negative total is rejected with no side effects
```yaml
input: { has_attachment: true, attachment: d.pdf, received: 2026-12-19 }
state: { vendors: [Acme Corp, Globex] }
tools:
  pdf.read: { vendor: Globex, total: "-5.00", due: "2027-01-31" }
expect:
  violations: ["amount > 0"]
  writes: []
```
