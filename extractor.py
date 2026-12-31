#!/usr/bin/env python3
"""
Payment Email Extractor
Extracts payment details from emails using OpenRouter API.
"""

import os
import re
import time
import threading
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

# Load environment variables from .env
env_path = Path(__file__).resolve().parent / ".env"

def _load_env_fallback(path: Path):
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    k, v = k.strip(), v.strip().strip("\"'")
                    if k not in os.environ:
                        os.environ[k] = v

try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=env_path)
except ImportError:
    _load_env_fallback(env_path)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")

if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY is not set in .env")


class PaymentRecord(BaseModel):
    """Pydantic model for a payment record extracted from email."""
    payee: str = Field(description="Name of the payee/beneficiary")
    value_date: Optional[str] = Field(
        description="Value date in YYYY-MM-DD format, or None if not specified in the email"
    )
    amount: float = Field(description="Payment amount as a number")
    currency: str = Field(description="3-letter currency code (e.g., USD, GBP, EUR)")
    account_number: str = Field(description="Bank account number or IBAN")
    sort_code: Optional[str] = Field(description="Bank sort code if provided, or None if not specified")
    reference: Optional[str] = Field(description="Payment reference or invoice number, or None if not specified")
    old_account: Optional[str] = Field(description="Old bank account number if this email announces a bank change, or None if not a bank change")
    new_account: Optional[str] = Field(description="New bank account number if this email announces a bank change, or None if not a bank change")


EXTRACTION_PROMPT = """You are a payment extraction specialist. Extract ALL payment details from the following email.

An email may contain one or more payments. For each payment, extract:
- payee: Name of the payee/beneficiary receiving the payment
- value_date: The value date mentioned in the email, in YYYY-MM-DD format. If the email says there is no fixed value date (e.g., "No fixed value date; send when cleared", "send when cleared", or similar), return None. Do NOT use the email's sent date if no value date is stated.
- amount: The payment amount as a number (e.g., 184250.00)
- currency: 3-letter currency code (e.g., USD, GBP, EUR)
- account_number: Bank account number or IBAN
- sort_code: Bank sort code (typically 6 digits, sometimes with hyphens like XX-XX-XX). Return None if not provided.
- reference: Payment reference, invoice number, or memo. Return None if no reference is provided.
- old_account: Old bank account number ONLY if this email announces a bank account change (e.g., "do not use the account in the earlier note", "account change", "new account", "correction"). Return None if this is not a bank change notification.
- new_account: New bank account number ONLY if this email announces a bank account change. Return None if this is not a bank change notification.

Return the result as a JSON object with a "payments" key containing an array of payment objects. Each payment object should have these keys: payee, value_date, amount, currency, account_number, sort_code, reference, old_account, new_account.

Example response format:
{{"payments": [{{"payee": "...", "value_date": "...", "amount": ..., "currency": "...", "account_number": "...", "sort_code": "...", "reference": "...", "old_account": "...", "new_account": "..."}}]}}

For value_date, reference, sort_code, old_account, and new_account, use null (not a string) when not specified.

Email:
{email_body}"""


def extract_payments_from_email(email_body: str) -> tuple[list[PaymentRecord], str, int]:
    """Extract payment details from an email using OpenRouter API.

    Returns:
        tuple: (list of PaymentRecord, error_message, http_status_code)
    """
    import json
    import httpx

    llm = ChatOpenAI(
        model=OPENROUTER_MODEL,
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
        temperature=0.0,
        timeout=30.0,
    )

    prompt = EXTRACTION_PROMPT.format(email_body=email_body)

    try:
        response = llm.invoke(prompt)
        raw_content = response.content

        # Parse the JSON response
        content_str = raw_content if isinstance(raw_content, str) else str(raw_content)

        # Try to extract JSON from the response
        json_match = re.search(r'\{.*\}', content_str, re.DOTALL)
        if json_match:
            content_str = json_match.group(0)

        data = json.loads(content_str)

        # Get payments array
        payments_data = data.get("payments", [])
        if not isinstance(payments_data, list):
            # If model returned single object instead of list
            payments_data = [data] if any(k in data for k in ["payee", "amount", "currency"]) else []

        payment_records = []
        for payment_data in payments_data:
            # Handle value_date - ensure it's None if null or not a valid date
            value_date = payment_data.get("value_date")
            if value_date is None or value_date == "null" or value_date == "":
                value_date = None
            elif isinstance(value_date, str) and value_date.lower() in ("null", "none", "n/a"):
                value_date = None

            # Handle reference - ensure it's None if null or not provided
            reference = payment_data.get("reference")
            if reference is None or reference == "null" or reference == "":
                reference = None
            elif isinstance(reference, str) and reference.lower() in ("null", "none", "n/a"):
                reference = None

            # Handle sort_code - ensure it's None if null or not provided
            sort_code = payment_data.get("sort_code")
            if sort_code is None or sort_code == "null" or sort_code == "":
                sort_code = None
            elif isinstance(sort_code, str) and sort_code.lower() in ("null", "none", "n/a"):
                sort_code = None
            else:
                # Ensure it's stored as text
                sort_code = str(sort_code)

            # Handle old_account - ensure it's None if null or not provided
            old_account = payment_data.get("old_account")
            if old_account is None or old_account == "null" or old_account == "":
                old_account = None
            elif isinstance(old_account, str) and old_account.lower() in ("null", "none", "n/a"):
                old_account = None
            else:
                # Ensure it's stored as text
                old_account = str(old_account)

            # Handle new_account - ensure it's None if null or not provided
            new_account = payment_data.get("new_account")
            if new_account is None or new_account == "null" or new_account == "":
                new_account = None
            elif isinstance(new_account, str) and new_account.lower() in ("null", "none", "n/a"):
                new_account = None
            else:
                # Ensure it's stored as text
                new_account = str(new_account)

            payment_record = PaymentRecord(
                payee=payment_data.get("payee", ""),
                value_date=value_date,
                amount=float(payment_data.get("amount", 0)),
                currency=payment_data.get("currency", ""),
                account_number=str(payment_data.get("account_number", "")),
                sort_code=sort_code,
                reference=reference,
                old_account=old_account,
                new_account=new_account
            )
            payment_records.append(payment_record)

        return payment_records, "", 200

    except httpx.TimeoutException as e:
        return [], f"Timeout after 30 seconds: {e}", 408
    except httpx.HTTPStatusError as e:
        return [], f"HTTP error: {e.response.status_code} - {e}", e.response.status_code
    except Exception as e:
        return [], str(e), 0


def process_email(email_id: str, client_id: str, email_body: str) -> dict:
    """Process a single email and return the result row.

    Args:
        email_id: Email identifier
        client_id: Client identifier
        email_body: Email content

    Returns:
        dict: Result row with all fields
    """
    start_time = time.time()
    payment_record, error_msg, http_status = extract_payment_from_email(email_body)
    elapsed = time.time() - start_time

    if payment_record:
        result_row = {
            "email_id": email_id,
            "client_id": client_id,
            "payee": payment_record.payee,
            "value_date": payment_record.value_date,
            "amount": payment_record.amount,
            "currency": payment_record.currency,
            "account_number": payment_record.account_number,
            "reference": payment_record.reference,
            "extraction_status": "success",
            "error_message": "",
            "http_status": http_status,
            "call_duration_seconds": round(elapsed, 2),
        }
        print(f"  [{email_id}] {elapsed:.2f}s - OK - {payment_record.payee} - {payment_record.amount} {payment_record.currency}")
    else:
        result_row = {
            "email_id": email_id,
            "client_id": client_id,
            "payee": "",
            "value_date": None,
            "amount": 0,
            "currency": "",
            "account_number": "",
            "reference": None,
            "extraction_status": "failed",
            "error_message": error_msg,
            "http_status": http_status,
            "call_duration_seconds": round(elapsed, 2),
        }
        status_info = f"HTTP {http_status}" if http_status > 0 else "Error"
        print(f"  [{email_id}] {elapsed:.2f}s - FAILED - {status_info}: {error_msg}")

    return result_row


def process_email(email_id: str, client_id: str, email_body: str) -> list[dict]:
    """Process a single email and return list of result rows (one per payment).

    Args:
        email_id: Email identifier
        client_id: Client identifier
        email_body: Email content

    Returns:
        list: List of result rows, one per payment
    """
    start_time = time.time()
    payment_records, error_msg, http_status = extract_payments_from_email(email_body)
    elapsed = time.time() - start_time

    result_rows = []

    if payment_records:
        # Create one row per payment
        for payment_record in payment_records:
            result_row = {
                "email_id": email_id,
                "client_id": client_id,
                "payee": payment_record.payee,
                "value_date": payment_record.value_date,
                "amount": payment_record.amount,
                "currency": payment_record.currency,
                "account_number": payment_record.account_number,
                "sort_code": payment_record.sort_code,
                "reference": payment_record.reference,
                "old_account": payment_record.old_account,
                "new_account": payment_record.new_account,
                "extraction_status": "success",
                "error_message": "",
                "http_status": http_status,
                "call_duration_seconds": round(elapsed, 2),
            }
            result_rows.append(result_row)
        print(f"  [{email_id}] {elapsed:.2f}s - OK - {len(payment_records)} payment(s) extracted")
    else:
        # Failed extraction - still add row with status
        result_row = {
            "email_id": email_id,
            "client_id": client_id,
            "payee": "",
            "value_date": None,
            "amount": 0,
            "currency": "",
            "account_number": "",
            "sort_code": None,
            "reference": None,
            "old_account": None,
            "new_account": None,
            "extraction_status": "failed",
            "error_message": error_msg,
            "http_status": http_status,
            "call_duration_seconds": round(elapsed, 2),
        }
        result_rows.append(result_row)
        status_info = f"HTTP {http_status}" if http_status > 0 else "Error"
        print(f"  [{email_id}] {elapsed:.2f}s - FAILED - {status_info}: {error_msg}")

    return result_rows


def process_email_old(email_id: str, client_id: str, email_body: str) -> dict:
    """OLD: Process a single email and return the result row.

    Args:
        email_id: Email identifier
        client_id: Client identifier
        email_body: Email content

    Returns:
        dict: Result row with all fields
    """
    start_time = time.time()
    payment_record, error_msg, http_status = extract_payment_from_email(email_body)
    elapsed = time.time() - start_time

    if payment_record:
        result_row = {
            "email_id": email_id,
            "client_id": client_id,
            "payee": payment_record.payee,
            "value_date": payment_record.value_date,
            "amount": payment_record.amount,
            "currency": payment_record.currency,
            "account_number": payment_record.account_number,
            "reference": payment_record.reference,
            "extraction_status": "success",
            "error_message": "",
            "http_status": http_status,
            "call_duration_seconds": round(elapsed, 2),
        }
        print(f"  [{email_id}] {elapsed:.2f}s - OK - {payment_record.payee} - {payment_record.amount} {payment_record.currency}")
    else:
        result_row = {
            "email_id": email_id,
            "client_id": client_id,
            "payee": "",
            "value_date": None,
            "amount": 0,
            "currency": "",
            "account_number": "",
            "reference": None,
            "extraction_status": "failed",
            "error_message": error_msg,
            "http_status": http_status,
            "call_duration_seconds": round(elapsed, 2),
        }
        status_info = f"HTTP {http_status}" if http_status > 0 else "Error"
        print(f"  [{email_id}] {elapsed:.2f}s - FAILED - {status_info}: {error_msg}")

    return result_row


def main():
    """Main extraction function."""
    # Read the input CSV
    input_csv = Path(__file__).parent / "Client Payment Emails, Shared Operations Inbox Export (Sep–Nov 2026).csv"
    output_csv = Path(__file__).parent / "payment_table.csv"

    print(f"Reading input CSV: {input_csv}")
    df = pd.read_csv(input_csv)

    # Filter out already processed emails
    # Note: For multiple payments per email, we need to track by email_id
    # but also reprocess emails that had failed or had parsing errors
    existing_df = pd.read_csv(output_csv) if output_csv.exists() else pd.DataFrame()
    processed_ids = set()
    failed_ids = set()
    
    if not existing_df.empty:
        processed_ids = set(existing_df["email_id"].tolist())
        # Identify failed extractions
        failed_df = existing_df[existing_df["extraction_status"] == "failed"]
        failed_ids = set(failed_df["email_id"].tolist())
        print(f"Found {len(processed_ids)} already processed emails ({len(failed_ids)} failed). Reprocessing failed ones...")
    
    # Reprocess failed emails, skip successful ones
    failed_df = df[df["email_id"].isin(failed_ids)]
    remaining_df = df[~df["email_id"].isin(processed_ids - failed_ids)]
    
    # Combine failed and unprocessed
    emails_to_process = pd.concat([failed_df, remaining_df])
    emails_to_process = emails_to_process.drop_duplicates(subset=["email_id"])
    
    print(f"Processing {len(emails_to_process)} emails ({len(failed_ids)} failed + {len(remaining_df)} new)...")

    # Load existing results if any (only keep successful extractions)
    results = []
    if not existing_df.empty:
        # Keep only successful extractions
        successful_df = existing_df[existing_df["extraction_status"] == "success"]
        results = successful_df.to_dict("records")
        print(f"Keeping {len(results)} successful extractions, reprocessing failed ones...")

    # Thread-safe lock for results list
    results_lock = threading.Lock()
    # Thread-safe counter for progress saving
    completed_count = len(results)
    save_lock = threading.Lock()

    def save_progress_if_needed():
        """Save progress every 10 emails in a thread-safe way."""
        nonlocal completed_count
        with save_lock:
            if completed_count % 10 == 0 and completed_count > 0:
                print(f"  Saving progress ({completed_count} emails processed)...")
                with results_lock:
                    result_df = pd.DataFrame(results)
                    result_df.to_csv(output_csv, index=False)

    # Prepare tasks for thread pool
    tasks = []
    for idx, row in emails_to_process.iterrows():
        email_id = row["email_id"]
        client_id = row["client_id"]
        email_body = row["email_body"]
        tasks.append((email_id, client_id, email_body))

    # Process emails with thread pool (1 worker to avoid rate limits)
    with ThreadPoolExecutor(max_workers=1) as executor:
        # Submit all tasks
        future_to_email = {
            executor.submit(process_email, email_id, client_id, email_body): email_id
            for email_id, client_id, email_body in tasks
        }

        # Process results as they complete
        for future in as_completed(future_to_email):
            email_id = future_to_email[future]
            try:
                result_rows = future.result()
                # result_rows is now a list of dicts (one per payment)
                with results_lock:
                    results.extend(result_rows)
                    completed_count = len(results)
                save_progress_if_needed()
            except Exception as e:
                print(f"  [{email_id}] Unexpected error: {e}")
                # Add failed row
                failed_row = {
                    "email_id": email_id,
                    "client_id": "",
                    "payee": "",
                    "value_date": None,
                    "amount": 0,
                    "currency": "",
                    "account_number": "",
                    "sort_code": None,
                    "reference": None,
                    "old_account": None,
                    "new_account": None,
                    "extraction_status": "failed",
                    "error_message": str(e),
                    "http_status": 0,
                    "call_duration_seconds": 0,
                }
                with results_lock:
                    results.append(failed_row)
                    completed_count = len(results)
                save_progress_if_needed()

    # Final save
    print(f"\nSaving final results to {output_csv}")
    result_df = pd.DataFrame(results)
    result_df.to_csv(output_csv, index=False)

    print(f"Done! Extracted {len(results)} payment records.")
    success_count = len([r for r in results if r["extraction_status"] == "success"])
    failed_count = len([r for r in results if r["extraction_status"] == "failed"])
    print(f"Success: {success_count}, Failed: {failed_count}")


if __name__ == "__main__":
    main()
