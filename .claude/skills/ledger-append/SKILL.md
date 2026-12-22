---
name: ledger-append
description: Append one row to a CSV ledger in /ledger/. Use when a process needs to record a line in a ledger such as accounts payable.
allowed-tools: files.write
---
# Ledger append

Records one row in a CSV ledger under `/ledger/`. Other skills call it as
`skills.ledger-append`, so only this skill needs permission to write ledgers.

## Steps

1. Build one CSV line from `fields`, in order, joined with commas. Wrap a field
   in double quotes if it contains a comma or a double quote, and double any
   double quotes inside it. End the line with a newline. Append the line to
   `/ledger/` + `ledger` + `.csv` with `files.write`, with `append` set to
   true. Set `written` to the line.
