---
name: invoice-triage
description: Book an incoming invoice to the AP sheet if it's from a known vendor, otherwise send it to review. Use when an invoice file arrives in the inbox.
allowed-tools: files.read http.request
---
# Invoice triage

Books invoices from known vendors to the accounts-payable sheet and sends
everything else to review. Known vendors are listed in
[references/vendors.md](references/vendors.md).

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
3. Append the row with `http.request`: POST to
   `https://sheets.googleapis.com/v4/spreadsheets/${SHEET_ID}/values/AP!A:C:append?valueInputOption=RAW`
   with the header `Authorization: Bearer ${SHEETS_TOKEN}` and the JSON body
   `{"values": [[vendor, amount, due]]}`. Set `status` to "booked".
