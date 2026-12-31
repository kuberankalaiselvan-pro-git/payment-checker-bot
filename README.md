## Prompt I gave Devin
Read every email in Client Payment Emails, Shared Operations Inbox Export (Sep, Nov 2026).csv, all 300 rows, forwarded threads included, and print how many emails you processed at the end.

For each payment, pull these fields into a Pydantic model: email_id, client_id, payee, value_date, amount, currency, account_number, sort_code, reference, old_account, new_account and extraction_status. Make one row per payment, so a forwarded thread with two payments gives two rows. Keep account numbers and sort codes as text, and leave any field blank if the email doesn't give it. Never guess.

Save the payment table as payment_table.csv in the repo folder.