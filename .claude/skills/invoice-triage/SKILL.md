---
name: invoice-triage
description: Book an incoming invoice to the accounts-payable ledger if it's from a known vendor, otherwise send it to review. Use when an invoice file arrives in the inbox.
allowed-tools: files.read approval.request skills.ledger-append
---
# Invoice triage

Books invoices from known vendors to the accounts-payable ledger and sends
everything else to review. Invoices over 10,000 wait for a person to approve
them before anything is written. Known vendors are listed in
[references/vendors.md](references/vendors.md). Writing the ledger is done by
the `ledger-append` skill, so this skill can't write any files itself.

## Steps

1. Read the invoice at the repository path in `attachment` with `files.read`.
   It has `Vendor:`, `Total:` and `Due:` lines. Set `vendor` to the vendor as
   printed, `amount` to the total as a plain decimal string with no currency
   symbol or thousands separators (for example "1200.50"), and `due` to the
   due date as YYYY-MM-DD.
2. Read the vendor list in `references/vendors.md` with `files.read`. Match
   `vendor` against it, treating spelling and suffix variants as the same
   company ("ACME Inc." is "Acme Corp"). If it matches, set `vendor` to the
   name exactly as listed. If not, set `status` to "review" and stop. [judgment]
3. If `amount` is more than 10000, ask for approval with `approval.request`,
   with the summary "Book <vendor> <amount> due <due>", and set `needs_approval`
   to true. Otherwise set `needs_approval` to false.
4. Record the invoice with `skills.ledger-append`, passing `ledger` "ap" and
   `fields` [vendor, amount, due]. Set `status` to "booked".
