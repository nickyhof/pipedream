# Cases

### Plain fields are joined with commas
```yaml
input: { ledger: ap, fields: [Globex, "480.00", "2027-01-10"] }
expect:
  output: { written: "Globex,480.00,2027-01-10\n" }
  writes:
    - files.write: { path: /ledger/ap.csv, text: "Globex,480.00,2027-01-10\n", append: true }
```

### A field with a comma is quoted
```yaml
input: { ledger: ar, fields: ["Acme, Inc.", "75.00"] }
expect:
  output: { written: "\"Acme, Inc.\",75.00\n" }
  writes:
    - files.write: { path: /ledger/ar.csv, text: "\"Acme, Inc.\",75.00\n", append: true }
```

### Unknown ledger is rejected and nothing is written
```yaml
input: { ledger: payroll, fields: [x] }
expect:
  violations: ["ledger in ['ap', 'ar']"]
  writes: []
```
