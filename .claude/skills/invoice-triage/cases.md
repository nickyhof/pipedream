# Cases

Each case runs twice: once with the model interpreting every step, once with
the stable steps compiled. Both must meet `expect`. Inbox files come from the
fixtures below; `references/vendors.md` is read from the skill itself.

### Known vendor is booked
```yaml
input: { attachment: /inbox/a.txt, received: 2026-12-19 }
files:
  /inbox/a.txt: "Vendor: Globex\nTotal: 480.00\nDue: 2027-01-10\n"
expect:
  output: { vendor: Globex, amount: "480.00", due: "2027-01-10", status: booked }
  pending: false
  writes:
    - files.write: { path: /ledger/ap.csv, text: "Globex,480.00,2027-01-10\n", append: true }
```

### Name variant matches the listed vendor
```yaml
input: { attachment: /inbox/b.txt, received: 2026-12-19 }
files:
  /inbox/b.txt: "Vendor: ACME Inc.\nTotal: $1,200.50\nDue: 2027-01-15\n"
expect:
  output: { vendor: Acme Corp, amount: "1200.50", status: booked }
  writes:
    - files.write: { path: /ledger/ap.csv, text: "Acme Corp,1200.50,2027-01-15\n", append: true }
```

### Unknown vendor goes to review and writes nothing
```yaml
input: { attachment: /inbox/c.txt, received: 2026-12-19 }
files:
  /inbox/c.txt: "Vendor: Initech\nTotal: 300.00\nDue: 2027-02-01\n"
expect:
  output: { vendor: Initech, status: review }
  writes: []
```

### Negative total is rejected with no side effects
```yaml
input: { attachment: /inbox/d.txt, received: 2026-12-19 }
files:
  /inbox/d.txt: "Vendor: Globex\nTotal: -5.00\nDue: 2027-01-31\n"
expect:
  violations: ["amount > 0"]
  writes: []
```

### Large invoice waits for approval
```yaml
input: { attachment: /inbox/e.txt, received: 2026-12-19 }
files:
  /inbox/e.txt: "Vendor: Globex\nTotal: 12,500.00\nDue: 2027-01-31\n"
expect:
  output: { vendor: Globex, amount: "12500.00", status: booked }
  pending: true
  writes:
    - files.write: { path: /ledger/ap.csv, text: "Globex,12500.00,2027-01-31\n", append: true }
```
