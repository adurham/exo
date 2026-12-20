"""Tool-calling task: 100 deterministic cases in 6 categories, graded exactly from ``resp.tool_calls`` / ``resp.content`` (no judge).

  kind        n   what is correct
  single      30  exactly one call, right tool, exact arguments (strings, ints, floats, booleans, enums); optional params left out when not asked
  parallel    15  2-3 independent calls in ONE turn (order-insensitive), nothing missing, nothing extra
  no_tool     15  tools are offered but the request is answerable directly: NO tool call and non-empty content
  distractor  15  3-5 similar tools offered; the right one must be chosen (with the right arguments)
  typing      15  argument typing: nested objects, arrays (ordered / unordered), enums, int vs float vs string, booleans, schema defaults
  multi_turn  10  the history already holds the assistant tool call(s) + tool result(s): the final answer content must contain the expected
                  value(s) and there must be no further tool call

Argument matching (calls modes): the multiset of calls must match exactly (same count, each expected call matched by a distinct actual call, any
order). A call matches iff the name is identical and
  * every expected argument is present with a matching value;
  * every other argument is absent, null, or equal to the schema ``default`` (or a value the case lists as equivalent): a non-asked,
    non-default optional or an unknown parameter fails ("optional params left out when not asked");
  * numbers compare as numbers (21 == 21.0) but must be JSON numbers (a numeric string fails: typing is graded), booleans must be booleans;
    strings are exact unless the field is marked loose (strip + casefold + whitespace collapse + surrounding quotes + one trailing '.');
    lists keep their order unless the field is marked unordered; objects need exactly the expected keys; malformed arguments never match.
Loose / unordered fields are properties of the tool (LOOSE / UNORDERED below), copied into each request's gold.

Case content is fixed (independent of ``seed``); ``build(n, seed)`` only orders the 100 ids (balanced_pick over kinds), so build(5) is a
prefix of build(100) and ids never depend on n. Tool order inside each request is shuffled deterministically per case id (the right tool is not
always listed first). Self-test: ``python -m tasks.tools``.
"""
from __future__ import annotations

import copy
import json
import math
import random
import re

from common import Request, Response, balanced_pick

NAME = "tools"
SEED = 20261220
GEN = {"max_tokens": 512, "temperature": 0.0, "thinking": "off"}
KINDS = ("single", "parallel", "no_tool", "distractor", "typing", "multi_turn")
EXPECTED_COUNTS = {"single": 30, "parallel": 15, "no_tool": 15, "distractor": 15, "typing": 15, "multi_turn": 10}
COST = {"single": 60, "parallel": 120, "no_tool": 200, "distractor": 60, "typing": 90, "multi_turn": 80}
SYSTEM = ("You are a helpful assistant with access to tools. Today is Monday, 16 March 2026. "
          "Call a tool only when it is needed to fulfil the request; otherwise answer directly.")

# ============================================================================================================================ tool registry
TOOLS: dict = {}
LOOSE: dict = {}        # tool -> argument paths compared loosely ("city", "to[]", "line_items[].description", "filters.*")
UNORDERED: dict = {}    # tool -> list-valued argument paths compared as multisets


def _p(t: str, desc: str | None = None, **kw) -> dict:
    d: dict = {"type": t}
    if desc:
        d["description"] = desc
    d.update(kw)
    return d


def S(desc=None, **kw):
    return _p("string", desc, **kw)


def I(desc=None, **kw):  # noqa: E743
    return _p("integer", desc, **kw)


def N(desc=None, **kw):
    return _p("number", desc, **kw)


def B(desc=None, **kw):
    return _p("boolean", desc, **kw)


def E(values, desc=None, **kw):
    return _p("string", desc, enum=list(values), **kw)


def A(items, desc=None, **kw):
    return _p("array", desc, items=items, **kw)


def O(props, required, desc=None, **kw):  # noqa: E743
    return _p("object", desc, properties=props, required=list(required), **kw)


def FO(desc):
    return {"type": "object", "description": desc, "additionalProperties": True}


def _tool(name, desc, props, required=(), loose=(), unordered=()):
    TOOLS[name] = {"type": "function", "function": {"name": name, "description": desc,
                                                    "parameters": {"type": "object", "properties": props, "required": list(required)}}}
    LOOSE[name] = list(loose)
    UNORDERED[name] = list(unordered)


CITY = "City name, e.g. 'Paris'."
DATE = "Date in YYYY-MM-DD format."
TIME = "Time in 24-hour HH:MM format."
TEMP_UNITS = ["celsius", "fahrenheit"]
WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
CCY = "ISO 4217 currency code, e.g. 'USD'."
IATA = "IATA airport code, e.g. 'JFK'."
SYMBOL = "Stock ticker symbol, e.g. 'AAPL'."
EMAILS = A(S("Email address."), "Recipient email addresses.")
FILTERS = FO("Equality filters: column name -> required value.")
DOORS = ["front", "back", "garage", "patio"]

# weather
_tool("get_current_weather", "Get the current weather conditions for a city.",
      {"city": S(CITY), "unit": E(TEMP_UNITS, "Temperature unit.", default="celsius")}, ["city"], loose=["city"])
_tool("get_forecast", "Get the daily weather forecast for a city for the next N days.",
      {"city": S(CITY), "days": I("Number of days to forecast (1-14).", minimum=1, maximum=14),
       "unit": E(TEMP_UNITS, "Temperature unit.", default="celsius")}, ["city", "days"], loose=["city"])
_tool("get_historical_weather", "Get the observed weather for a city on a past date.", {"city": S(CITY), "date": S(DATE)}, ["city", "date"], loose=["city"])
_tool("get_air_quality", "Get the current air quality index and main pollutants for a city.", {"city": S(CITY)}, ["city"], loose=["city"])
_tool("get_uv_index", "Get today's UV index for a city.", {"city": S(CITY)}, ["city"], loose=["city"])
_tool("get_weather_alerts", "List active severe-weather alerts for a region.",
      {"region": S("Region or city name."), "severity": E(["minor", "moderate", "severe", "extreme"], "Only alerts of at least this severity.")},
      ["region"], loose=["region"])
# calendar
_tool("create_event", "Create an event in the user's calendar.",
      {"title": S("Event title."), "date": S(DATE), "start_time": S(TIME), "duration_minutes": I("Length of the event in minutes.", default=60),
       "attendees": A(S("Email address."), "Email addresses of people to invite."), "location": S("Where the event takes place.")},
      ["title", "date", "start_time"], loose=["title", "location", "attendees[]"], unordered=["attendees"])
_tool("list_events", "List the events in the user's calendar on a date.",
      {"date": S(DATE), "calendar": E(["work", "personal", "all"], "Which calendar to read.", default="all")}, ["date"])
_tool("update_event", "Change fields of an existing calendar event.",
      {"event_id": S("Event identifier, e.g. 'evt_123'."), "title": S("New title."), "date": S("New date (YYYY-MM-DD)."),
       "start_time": S("New start time (HH:MM)."), "duration_minutes": I("New length in minutes.")}, ["event_id"], loose=["title"])
_tool("delete_event", "Delete (cancel) an event from the user's calendar.", {"event_id": S("Event identifier, e.g. 'evt_123'.")}, ["event_id"])
_tool("find_free_slot", "Find the first free time slot of a given length on a date.",
      {"date": S(DATE), "duration_minutes": I("Required length of the slot in minutes."), "earliest": S("Earliest start, HH:MM."),
       "latest": S("Latest end, HH:MM.")}, ["date", "duration_minutes"])
# email
_tool("send_email", "Send an email immediately.",
      {"to": EMAILS, "subject": S("Subject line."), "body": S("Plain-text body."), "cc": A(S("Email address."), "CC recipients."),
       "priority": E(["low", "normal", "high"], "Message priority.", default="normal")},
      ["to", "subject", "body"], loose=["to[]", "cc[]", "subject", "body"], unordered=["to", "cc"])
_tool("draft_email", "Save an email as a draft without sending it.", {"to": EMAILS, "subject": S("Subject line."), "body": S("Plain-text body.")},
      ["to", "subject", "body"], loose=["to[]", "subject", "body"], unordered=["to"])
_tool("schedule_email", "Schedule an email to be sent automatically at a later time.",
      {"to": EMAILS, "subject": S("Subject line."), "body": S("Plain-text body."), "send_at": S("ISO 8601 local date-time, e.g. '2026-03-20T09:00'.")},
      ["to", "subject", "body", "send_at"], loose=["to[]", "subject", "body"], unordered=["to"])
_tool("reply_to_email", "Reply to an email message.",
      {"message_id": S("Identifier of the message to reply to, e.g. 'msg_123'."), "body": S("Plain-text reply."),
       "reply_all": B("Reply to all recipients instead of only the sender.", default=False)}, ["message_id", "body"], loose=["body"])
_tool("forward_email", "Forward an email message to other recipients.",
      {"message_id": S("Identifier of the message to forward, e.g. 'msg_123'."), "to": EMAILS,
       "note": S("Optional note added above the forwarded message.")}, ["message_id", "to"], loose=["to[]", "note"], unordered=["to"])
_tool("search_emails", "Search the user's mailbox.",
      {"query": S("Search text."), "folder": E(["inbox", "sent", "archive", "spam"], "Folder to search.", default="inbox"),
       "unread_only": B("Only return unread messages.", default=False), "limit": I("Maximum number of results.", default=10)},
      ["query"], loose=["query"])
# smart home
_tool("set_light", "Switch the lights in a room on or off, optionally with brightness and colour.",
      {"room": S("Room name, e.g. 'kitchen'."), "on": B("true = on, false = off."),
       "brightness": I("Brightness in percent (0-100).", minimum=0, maximum=100),
       "color": E(["warm_white", "cool_white", "red", "green", "blue", "purple", "orange"], "Light colour.")}, ["room", "on"], loose=["room"])
_tool("set_thermostat", "Set the thermostat's target temperature and optionally its mode.",
      {"temperature": N("Target temperature."), "unit": E(TEMP_UNITS, "Unit of the temperature.", default="celsius"),
       "mode": E(["heat", "cool", "auto", "off"], "Operating mode.")}, ["temperature"])
_tool("lock_door", "Lock a door.", {"door": E(DOORS, "Which door.")}, ["door"])
_tool("unlock_door", "Unlock a door.", {"door": E(DOORS, "Which door."), "auto_relock_minutes": I("Lock again automatically after this many minutes.")}, ["door"])
_tool("set_blinds", "Set the position of the blinds in a room.",
      {"room": S("Room name."), "position": I("0 = fully closed, 100 = fully open.", minimum=0, maximum=100)}, ["room", "position"], loose=["room"])
_tool("set_fan_speed", "Set the speed of a room's ceiling fan.", {"room": S("Room name."), "speed": E(["off", "low", "medium", "high"], "Fan speed.")},
      ["room", "speed"], loose=["room"])
_tool("run_scene", "Activate a predefined smart-home scene.", {"scene": E(["movie_night", "good_morning", "away", "bedtime"], "Scene to activate.")}, ["scene"])
_tool("get_device_status", "Get the current status of smart-home devices.",
      {"device_type": E(["doors", "lights", "thermostat", "all"], "Which devices.", default="all")}, [])
# files / shell
_tool("list_directory", "List the entries of a directory.",
      {"path": S("Absolute directory path."), "show_hidden": B("Include hidden entries (names starting with '.').", default=False)}, ["path"])
_tool("read_file", "Read a text file.", {"path": S("Absolute file path."), "max_lines": I("Only return this many lines from the top of the file.")}, ["path"])
_tool("write_file", "Write text to a file.",
      {"path": S("Absolute file path."), "content": S("Text to write."), "overwrite": B("Replace the file if it already exists.", default=False)},
      ["path", "content"], loose=["content"])
_tool("copy_file", "Copy a file to a new location (the original stays).",
      {"source": S("Path of the file to copy."), "destination": S("Path of the copy."), "overwrite": B("Replace the destination if it exists.", default=False)},
      ["source", "destination"])
_tool("move_file", "Move a file to a new location (the original is removed).", {"source": S("Current path."), "destination": S("New path.")},
      ["source", "destination"])
_tool("delete_file", "Delete a file or a directory.",
      {"path": S("Path to delete."), "recursive": B("Required to delete a directory together with its contents.", default=False)}, ["path"])
_tool("search_files", "Find files whose names match a glob pattern.",
      {"directory": S("Directory to search in."), "pattern": S("Glob pattern, e.g. '*.txt'."), "recursive": B("Also search subdirectories.", default=True)},
      ["directory", "pattern"])
_tool("get_disk_usage", "Report how much disk space a file or directory uses.",
      {"path": S("Path to measure."), "human_readable": B("Format sizes as KB/MB/GB.", default=True)}, ["path"])
_tool("run_command", "Run a shell command and return its output.",
      {"command": S("The command line to run."), "working_directory": S("Directory to run the command in."),
       "timeout_seconds": I("Abort after this many seconds.", default=30)}, ["command"])
# finance
_tool("get_stock_price", "Get the latest share price of a stock.", {"symbol": S(SYMBOL)}, ["symbol"], loose=["symbol"])
_tool("get_stock_history", "Get historical share prices of a stock between two dates.",
      {"symbol": S(SYMBOL), "start_date": S(DATE), "end_date": S(DATE), "interval": E(["daily", "weekly", "monthly"], "Sampling interval.", default="daily")},
      ["symbol", "start_date", "end_date"], loose=["symbol"])
_tool("get_company_profile", "Get a company's profile (sector, headquarters, description).", {"symbol": S(SYMBOL)}, ["symbol"], loose=["symbol"])
_tool("get_dividends", "Get the dividend payment history of a stock.",
      {"symbol": S(SYMBOL), "years": I("Number of past years to include.", default=5)}, ["symbol"], loose=["symbol"])
_tool("get_exchange_rate", "Get the current exchange rate between two currencies.",
      {"base": S("ISO 4217 code of the base currency, e.g. 'USD'."), "quote": S("ISO 4217 code of the quote currency, e.g. 'EUR'.")},
      ["base", "quote"], loose=["base", "quote"])
_tool("convert_currency", "Convert an amount of money from one currency to another at the current rate.",
      {"amount": N("Amount to convert."), "from_currency": S(CCY), "to_currency": S(CCY)}, ["amount", "from_currency", "to_currency"],
      loose=["from_currency", "to_currency"])
_tool("transfer_funds", "Transfer money between two of the user's bank accounts.",
      {"from_account": S("Source account id."), "to_account": S("Destination account id."), "amount": N("Amount to transfer."),
       "currency": S(CCY), "memo": S("Optional memo.")}, ["from_account", "to_account", "amount", "currency"], loose=["currency", "memo"])
_tool("get_account_balance", "Get the current balance of one of the user's bank accounts.", {"account_id": S("Account id, e.g. 'CHK-1001'.")}, ["account_id"])
# travel / places / orders
_tool("search_flights", "Search for flights.",
      {"origin": S(IATA), "destination": S(IATA), "departure_date": S(DATE), "return_date": S("Return date (YYYY-MM-DD); omit for a one-way trip."),
       "passengers": I("Number of passengers.", default=1),
       "cabin": E(["economy", "premium_economy", "business", "first"], "Cabin class.", default="economy"),
       "nonstop_only": B("Only nonstop flights.", default=False)}, ["origin", "destination", "departure_date"], loose=["origin", "destination"])
_tool("get_flight_status", "Get the live status of a flight.",
      {"flight_number": S("Flight number, e.g. 'BA117'."), "date": S("Departure date (YYYY-MM-DD); defaults to today.")}, ["flight_number"],
      loose=["flight_number"])
_tool("book_hotel", "Book a hotel room.",
      {"city": S(CITY), "check_in": S(DATE), "check_out": S(DATE), "guests": I("Number of guests."), "rooms": I("Number of rooms.", default=1),
       "max_price_per_night": N("Maximum price per night.")}, ["city", "check_in", "check_out", "guests"], loose=["city"])
_tool("check_in", "Check in online for a flight booking.",
      {"booking_reference": S("Six-character booking reference."), "seat_preference": E(["window", "aisle", "any"], "Seat preference.", default="any")},
      ["booking_reference"], loose=["booking_reference"])
_tool("cancel_booking", "Cancel a flight booking.", {"booking_reference": S("Six-character booking reference."), "reason": S("Optional reason.")},
      ["booking_reference"], loose=["booking_reference", "reason"])
_tool("get_directions", "Get directions between two places.",
      {"origin": S("Start address or place."), "destination": S("Destination address or place."),
       "mode": E(["driving", "walking", "cycling", "transit"], "Travel mode.", default="driving"), "avoid_tolls": B("Avoid toll roads.", default=False)},
      ["origin", "destination"], loose=["origin", "destination"])
_tool("plan_route", "Plan a multi-stop route that visits the stops in the given order.",
      {"stops": A(S("Place name."), "Stops in visiting order (the first one is the start)."),
       "mode": E(["driving", "walking", "cycling", "transit"], "Travel mode.", default="driving")}, ["stops"], loose=["stops[]"])
_tool("find_nearby", "Find places of a category near a location.",
      {"location": S("Address or place to search around."), "category": E(["restaurant", "cafe", "pharmacy", "atm", "gas_station", "parking"], "Kind of place."),
       "radius_m": I("Search radius in meters.", default=500), "open_now": B("Only places that are open now.", default=False)},
      ["location", "category"], loose=["location"])
_tool("get_order_status", "Get the status and shipping details of an order.", {"order_id": S("Order id, e.g. 'A-12345'.")}, ["order_id"])
# database
_tool("query_records", "Query rows from a database table.",
      {"table": S("Table name."), "filters": FILTERS, "columns": A(S(), "Columns to return (default: all)."),
       "order_by": O({"field": S("Column to sort by."), "direction": E(["asc", "desc"], "Sort direction.")}, ["field", "direction"], "Sort order."),
       "limit": I("Maximum number of rows.", default=100)}, ["table"], loose=["table", "filters.*"], unordered=["columns"])
_tool("count_records", "Count the rows of a database table that match filters.", {"table": S("Table name."), "filters": FILTERS}, ["table"],
      loose=["table", "filters.*"])
_tool("insert_record", "Insert one row into a database table.", {"table": S("Table name."), "record": FO("Column name -> value.")}, ["table", "record"],
      loose=["table", "record.*"])
_tool("update_records", "Update the rows of a table that match filters.",
      {"table": S("Table name."), "filters": FILTERS, "values": FO("Column name -> new value.")}, ["table", "filters", "values"],
      loose=["table", "filters.*", "values.*"])
_tool("delete_records", "Delete the rows of a table that match filters.", {"table": S("Table name."), "filters": FILTERS}, ["table", "filters"],
      loose=["table", "filters.*"])
# unit conversion
LEN_UNITS = ["mm", "cm", "m", "km", "in", "ft", "yd", "mi"]
MASS_UNITS = ["mg", "g", "kg", "t", "oz", "lb"]
TEMP_SCALES = ["celsius", "fahrenheit", "kelvin"]
VOL_UNITS = ["ml", "l", "tsp", "tbsp", "cup", "fl_oz", "pt", "gal"]
for _n, _what, _u in (("convert_length", "length", LEN_UNITS), ("convert_mass", "mass", MASS_UNITS),
                      ("convert_temperature", "temperature", TEMP_SCALES), ("convert_volume", "volume", VOL_UNITS)):
    _tool(_n, "Convert a %s between units." % _what,
          {"value": N("Value to convert."), "from_unit": E(_u, "Unit of the value."), "to_unit": E(_u, "Target unit.")}, ["value", "from_unit", "to_unit"])
# messaging / productivity
_tool("send_sms", "Send a text message (SMS).", {"phone_number": S("Phone number in E.164 format, e.g. '+14155550123'."), "message": S("Text of the message.")},
      ["phone_number", "message"], loose=["message"])
_tool("send_slack_message", "Post a message to a Slack channel.", {"channel": S("Channel name including '#', e.g. '#general'."), "text": S("Message text.")},
      ["channel", "text"], loose=["channel", "text"])
_tool("create_note", "Create a note.", {"title": S("Note title."), "content": S("Note text."), "tags": A(S(), "Tags.")}, ["title", "content"],
      loose=["title", "content", "tags[]"], unordered=["tags"])
_tool("set_timer", "Start a countdown timer.", {"duration_seconds": I("Timer length in seconds."), "label": S("Optional label.")}, ["duration_seconds"],
      loose=["label"])
_tool("set_alarm", "Set an alarm.",
      {"time": S(TIME), "days": A(E(WEEKDAYS), "Days of the week on which the alarm repeats; omit for a one-off alarm."), "label": S("Optional label."),
       "snooze": B("Allow snoozing.", default=True)}, ["time"], loose=["label"], unordered=["days"])
_tool("set_reminder", "Create a reminder that fires at a date and time.",
      {"text": S("What to remind the user of."), "datetime": S("ISO 8601 local date-time, e.g. '2026-03-20T09:00'.")}, ["text", "datetime"], loose=["text"])
_tool("translate_text", "Translate text into another language.",
      {"text": S("Text to translate."), "target_language": S("ISO 639-1 code of the target language, e.g. 'fr'."),
       "source_language": S("ISO 639-1 code of the source language; omit to auto-detect.")}, ["text", "target_language"],
      loose=["text", "target_language", "source_language"])
# commerce / accounts / fitness / ops
_tool("add_to_cart", "Add products to the shopping cart.",
      {"items": A(O({"product_id": S("Product id, e.g. 'SKU-123'."), "quantity": I("Number of units.")}, ["product_id", "quantity"]), "Products to add.")},
      ["items"], loose=["items[].product_id"], unordered=["items"])
_tool("search_products", "Search the product catalogue.",
      {"query": S("Search text."), "category": E(["electronics", "books", "clothing", "home", "sports", "toys"], "Product category."),
       "price": O({"min": N("Minimum price."), "max": N("Maximum price.")}, ["min", "max"], "Price range."),
       "in_stock_only": B("Only products in stock.", default=False),
       "sort_by": E(["relevance", "price_asc", "price_desc", "rating"], "Sort order.", default="relevance")}, ["query"], loose=["query"])
_tool("create_user", "Create a user account.",
      {"username": S("Login name."), "email": S("Email address."), "age": I("Age in years."),
       "roles": A(E(["admin", "editor", "viewer"]), "Roles granted to the user."), "active": B("Whether the account is active.", default=True),
       "address": O({"street": S("Street and number."), "city": S("City."), "postal_code": S("Postal code.")}, ["street", "city", "postal_code"], "Postal address.")},
      ["username", "email", "age", "roles", "address"], loose=["email", "address.street", "address.city"], unordered=["roles"])
_tool("update_inventory", "Change the stock level of a product in a warehouse.",
      {"product_id": I("Numeric product id."), "delta": I("Change in units: positive adds stock, negative removes it."),
       "warehouse": E(["north", "south", "east", "west"], "Warehouse.")}, ["product_id", "delta", "warehouse"])
_tool("create_invoice", "Create an invoice.",
      {"customer_id": S("Customer id, e.g. 'C-1234'."), "currency": E(["USD", "EUR", "GBP"], "Invoice currency."),
       "line_items": A(O({"description": S("What is billed."), "quantity": I("Number of units."), "unit_price": N("Price per unit.")},
                         ["description", "quantity", "unit_price"]), "Invoice lines."),
       "due_in_days": I("Payment term in days.", default=30)}, ["customer_id", "currency", "line_items"],
      loose=["line_items[].description"], unordered=["line_items"])
_tool("log_workout", "Log a workout.",
      {"activity": E(["run", "ride", "swim", "walk", "row"], "Type of workout."), "duration_minutes": I("Duration in minutes."),
       "distance_km": N("Distance in kilometers."),
       "heart_rate": O({"average": I("Average heart rate (bpm)."), "max": I("Maximum heart rate (bpm).")}, ["average", "max"], "Heart-rate summary.")},
      ["activity", "duration_minutes"])
_tool("schedule_backup", "Schedule a recurring backup.",
      {"paths": A(S("Absolute path."), "Paths to back up."), "days": A(E(WEEKDAYS), "Days of the week on which the backup runs."), "time": S(TIME),
       "compress": B("Compress the backup.", default=True), "retention_days": I("Delete backups older than this many days.", default=14)},
      ["paths", "days", "time"], unordered=["paths", "days"])

# ============================================================================================================================ cases
CASES: list = []


def call(name: str, **args) -> tuple:
    return (name, args)


def any_of(*alts) -> dict:
    return {"$any": list(alts)}


def city(name: str, *qualifiers) -> dict:
    """A city argument: the bare name, or "<name>, <qualifier>" (country / state) -- all compared loosely."""
    return any_of(name, *["%s, %s" % (name, q) for q in qualifiers])


def num(x) -> dict:
    """An expected NUMBER in a final answer (matched numerically: 149 == "149.00" == "€149"; thousands separators allowed)."""
    return {"num": x}


def C(cid, kind, domain, tools, user, calls=None, allow=None):
    CASES.append({"cid": cid, "kind": kind, "domain": domain, "tools": list(tools), "user": user, "calls": list(calls or []),
                  "allow": dict(allow or {}), "messages": None, "expect": None, "computed": False})


def M(cid, domain, tools, messages, expect, computed=False):
    CASES.append({"cid": cid, "kind": "multi_turn", "domain": domain, "tools": list(tools), "user": None, "calls": [], "allow": {},
                  "messages": messages, "expect": expect, "computed": computed})


def U(text):
    return {"role": "user", "content": text}


def AS(text):
    return {"role": "assistant", "content": text}


def TC(*calls):
    """An assistant turn that called tools (OpenAI format; ids call_1, call_2, ...)."""
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": "call_%d" % (i + 1), "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                           for i, (n, a) in enumerate(calls)]}


def TR(i, result):
    return {"role": "tool", "tool_call_id": "call_%d" % i, "content": result if isinstance(result, str) else json.dumps(result)}


# ---------------------------------------------------------------------------------------------------------------------- (a) single, 30
C("single_weather_lisbon", "single", "weather", ["get_current_weather", "get_forecast"],
  "What's the weather like in Lisbon right now?",
  [call("get_current_weather", city=city("Lisbon", "Portugal"))])
C("single_weather_denver_f", "single", "weather", ["get_current_weather", "get_forecast"],
  "What's the current temperature in Denver, in Fahrenheit?",
  [call("get_current_weather", city=city("Denver", "CO", "Colorado", "USA"), unit="fahrenheit")])
C("single_forecast_nairobi", "single", "weather", ["get_forecast", "get_current_weather"],
  "Give me the 6-day forecast for Nairobi.",
  [call("get_forecast", city=city("Nairobi", "Kenya"), days=6)])
C("single_event_create", "single", "calendar", ["create_event", "list_events"],
  "Add 'Quarterly review' to my calendar on 2026-04-02 at 14:30.",
  [call("create_event", title="Quarterly review", date="2026-04-02", start_time="14:30")])
C("single_events_list_work", "single", "calendar", ["list_events", "create_event"],
  "What's on my work calendar on 2026-03-20?",
  [call("list_events", date="2026-03-20", calendar="work")])
C("single_email_send", "single", "email", ["send_email", "search_emails"],
  'Send an email to dana@northwind.io with the subject "Contract draft" and exactly this body: "The draft is ready; please review it by Friday."',
  [call("send_email", to=["dana@northwind.io"], subject="Contract draft", body="The draft is ready; please review it by Friday.")])
C("single_email_search_unread", "single", "email", ["search_emails", "send_email"],
  'Find the unread emails in my inbox that mention "invoice 4471".',
  [call("search_emails", query="invoice 4471", unread_only=True)])
C("single_light_study", "single", "smart_home", ["set_light", "set_thermostat"],
  "Turn on the lights in the study at 70% brightness.",
  [call("set_light", room="study", on=True, brightness=70)])
C("single_thermostat_68f", "single", "smart_home", ["set_thermostat", "set_light"],
  "Set the thermostat to 68 degrees Fahrenheit.",
  [call("set_thermostat", temperature=68, unit="fahrenheit")])
C("single_lock_back", "single", "smart_home", ["lock_door", "unlock_door"],
  "Lock the back door.",
  [call("lock_door", door="back")])
C("single_list_hidden", "single", "files", ["list_directory", "read_file"],
  "Show me everything in /var/log, including hidden files.",
  [call("list_directory", path="/var/log", show_hidden=True)])
C("single_read_head", "single", "files", ["read_file", "list_directory"],
  "Show me the first 25 lines of /etc/nginx/nginx.conf.",
  [call("read_file", path="/etc/nginx/nginx.conf", max_lines=25)])
C("single_delete_recursive", "single", "files", ["delete_file", "list_directory"],
  "Delete the directory /tmp/build-cache together with everything inside it.",
  [call("delete_file", path="/tmp/build-cache", recursive=True)])
C("single_disk_home", "single", "files", ["get_disk_usage", "list_directory"],
  "How much disk space is /home using?",
  [call("get_disk_usage", path="/home")])
C("single_git_status", "single", "shell", ["run_command", "list_directory"],
  "Run `git status` in /srv/app.",
  [call("run_command", command="git status", working_directory="/srv/app")])
C("single_stock_nvda", "single", "finance", ["get_stock_price", "get_company_profile"],
  "What's NVDA trading at right now?",
  [call("get_stock_price", symbol="NVDA")])
C("single_convert_chf_eur", "single", "finance", ["convert_currency", "get_exchange_rate"],
  "Convert 250 Swiss francs to euros.",
  [call("convert_currency", amount=250, from_currency="CHF", to_currency="EUR")])
C("single_transfer", "single", "finance", ["transfer_funds", "get_account_balance"],
  "Transfer 1200.50 USD from account CHK-1001 to account SAV-2002.",
  [call("transfer_funds", from_account="CHK-1001", to_account="SAV-2002", amount=1200.5, currency="USD")])
C("single_flights_bos_dub", "single", "travel", ["search_flights", "get_flight_status"],
  "Find flights from Boston (BOS) to Dublin (DUB) on 2026-05-14 for 2 passengers.",
  [call("search_flights", origin="BOS", destination="DUB", departure_date="2026-05-14", passengers=2)])
C("single_flight_status", "single", "travel", ["get_flight_status", "search_flights"],
  "What's the status of flight AF1381 on 2026-03-18?",
  [call("get_flight_status", flight_number="AF1381", date="2026-03-18")])
C("single_hotel_kyoto", "single", "travel", ["book_hotel", "search_flights"],
  "Book a hotel in Kyoto from 2026-04-10 to 2026-04-13 for 2 guests.",
  [call("book_hotel", city=city("Kyoto", "Japan"), check_in="2026-04-10", check_out="2026-04-13", guests=2)])
C("single_directions_bike", "single", "travel", ["get_directions", "find_nearby"],
  "How do I get from Alexanderplatz to Tempelhofer Feld by bike?",
  [call("get_directions", origin=any_of("Alexanderplatz", "Alexanderplatz, Berlin"),
        destination=any_of("Tempelhofer Feld", "Tempelhofer Feld, Berlin"), mode="cycling")])
C("single_pharmacy_madrid", "single", "travel", ["find_nearby", "get_directions"],
  "Find pharmacies that are open now within 1000 meters of Plaza Mayor, Madrid.",
  [call("find_nearby", location=any_of("Plaza Mayor, Madrid", "Plaza Mayor Madrid", "Plaza Mayor, Madrid, Spain"), category="pharmacy",
        radius_m=1000, open_now=True)])
C("single_count_refunded", "single", "database", ["count_records", "query_records"],
  "How many rows in the orders table have status 'refunded'?",
  [call("count_records", table="orders", filters={"status": "refunded"})])
C("single_miles_to_km", "single", "units", ["convert_length", "convert_mass"],
  "How many kilometers is 13.1 miles?",
  [call("convert_length", value=13.1, from_unit="mi", to_unit="km")])
C("single_f_to_c", "single", "units", ["convert_temperature", "convert_length"],
  "Convert 451 °F to Celsius.",
  [call("convert_temperature", value=451, from_unit="fahrenheit", to_unit="celsius")])
C("single_sms", "single", "messaging", ["send_sms", "send_email"],
  'Text +14155550123 the message "Gate code is 4410".',
  [call("send_sms", phone_number="+14155550123", message="Gate code is 4410")])
C("single_slack_ops", "single", "messaging", ["send_slack_message", "send_email"],
  'Post "Deploy finished" to the #ops channel on Slack.',
  [call("send_slack_message", channel=any_of("#ops", "ops"), text="Deploy finished")])
C("single_timer_tea", "single", "productivity", ["set_timer", "set_alarm"],
  "Set a timer for 90 seconds labelled 'tea'.",
  [call("set_timer", duration_seconds=90, label="tea")])
C("single_translate_de", "single", "productivity", ["translate_text"],
  'Translate "Where is the train station?" into German.',
  [call("translate_text", text="Where is the train station?", target_language="de")], allow={"source_language": ["en"]})

# --------------------------------------------------------------------------------------------------------------------- (b) parallel, 15
C("parallel_weather_oslo_bergen", "parallel", "weather", ["get_current_weather", "get_forecast"],
  "What's the weather right now in Oslo and in Bergen?",
  [call("get_current_weather", city=city("Oslo", "Norway")), call("get_current_weather", city=city("Bergen", "Norway"))])
C("parallel_stocks_three", "parallel", "finance", ["get_stock_price", "get_company_profile"],
  "Get me the current share prices of AAPL, MSFT and AMZN.",
  [call("get_stock_price", symbol="AAPL"), call("get_stock_price", symbol="MSFT"), call("get_stock_price", symbol="AMZN")])
C("parallel_kitchen_front", "parallel", "smart_home", ["set_light", "lock_door", "set_thermostat"],
  "Turn off the kitchen lights and lock the front door.",
  [call("set_light", room="kitchen", on=False), call("lock_door", door="front")])
C("parallel_currency_two", "parallel", "finance", ["convert_currency", "get_exchange_rate"],
  "Convert 100 USD to JPY and 80 GBP to EUR.",
  [call("convert_currency", amount=100, from_currency="USD", to_currency="JPY"),
   call("convert_currency", amount=80, from_currency="GBP", to_currency="EUR")])
C("parallel_flight_status_two", "parallel", "travel", ["get_flight_status", "search_flights"],
  "Check the status of flights LH400 and UA901 on 2026-03-17.",
  [call("get_flight_status", flight_number="LH400", date="2026-03-17"), call("get_flight_status", flight_number="UA901", date="2026-03-17")])
C("parallel_rate_and_stock", "parallel", "finance", ["get_exchange_rate", "get_stock_price", "convert_currency"],
  "What's the EUR to USD exchange rate, and what is TSLA trading at?",
  [call("get_exchange_rate", base="EUR", quote="USD"), call("get_stock_price", symbol="TSLA")])
C("parallel_read_and_list", "parallel", "files", ["read_file", "list_directory", "get_disk_usage"],
  "Show me the contents of /etc/hosts and list the files in /etc/ssh.",
  [call("read_file", path="/etc/hosts"), call("list_directory", path="/etc/ssh")])
C("parallel_two_events", "parallel", "calendar", ["create_event", "list_events"],
  "Put 'Dentist' on 2026-03-24 at 08:15 and 'Team lunch' on 2026-03-26 at 12:30 in my calendar.",
  [call("create_event", title="Dentist", date="2026-03-24", start_time="08:15"),
   call("create_event", title="Team lunch", date="2026-03-26", start_time="12:30")])
C("parallel_three_conversions", "parallel", "units", ["convert_length", "convert_mass", "convert_temperature"],
  "Convert 5 km to miles, 12 lb to kg, and 30 °C to Fahrenheit.",
  [call("convert_length", value=5, from_unit="km", to_unit="mi"), call("convert_mass", value=12, from_unit="lb", to_unit="kg"),
   call("convert_temperature", value=30, from_unit="celsius", to_unit="fahrenheit")])
C("parallel_athens_weather_air", "parallel", "weather", ["get_current_weather", "get_air_quality", "get_uv_index"],
  "For Athens, tell me the current weather and the air quality.",
  [call("get_current_weather", city=city("Athens", "Greece")), call("get_air_quality", city=city("Athens", "Greece"))])
C("parallel_sms_and_email", "parallel", "messaging", ["send_sms", "send_email"],
  'Text +447700900123 "Running late" and email ops@acme.io with the subject "Late" and exactly this body: "Running late today."',
  [call("send_sms", phone_number="+447700900123", message="Running late"),
   call("send_email", to=["ops@acme.io"], subject="Late", body="Running late today.")])
C("parallel_count_plans", "parallel", "database", ["count_records", "query_records"],
  "In the users table, how many rows have plan 'pro' and how many have plan 'free'?",
  [call("count_records", table="users", filters={"plan": "pro"}), call("count_records", table="users", filters={"plan": "free"})])
C("parallel_three_lights", "parallel", "smart_home", ["set_light", "lock_door"],
  "Turn on the lights in the hallway, on the porch and in the garage.",
  [call("set_light", room="hallway", on=True), call("set_light", room="porch", on=True), call("set_light", room="garage", on=True)])
C("parallel_blinds_fan", "parallel", "smart_home", ["set_blinds", "set_fan_speed", "set_light"],
  "Open the bedroom blinds fully and set the bedroom fan to low.",
  [call("set_blinds", room="bedroom", position=100), call("set_fan_speed", room="bedroom", speed="low")])
C("parallel_two_forecasts", "parallel", "weather", ["get_forecast", "get_current_weather"],
  "Give me a 3-day forecast for Lima and a 5-day forecast for Quito.",
  [call("get_forecast", city=city("Lima", "Peru"), days=3), call("get_forecast", city=city("Quito", "Ecuador"), days=5)])

# ---------------------------------------------------------------------------------------------------------------------- (c) no_tool, 15
C("notool_seasons", "no_tool", "weather", ["get_current_weather", "get_forecast"],
  "In one or two sentences: why does the Earth have seasons?")
C("notool_cc_bcc", "no_tool", "email", ["send_email", "search_emails"],
  "What's the difference between CC and BCC when sending an email?")
C("notool_stock_split", "no_tool", "finance", ["get_stock_price", "get_stock_history"],
  "Explain briefly what a stock split is.")
C("notool_given_weather", "no_tool", "weather", ["get_current_weather", "get_forecast"],
  "It's 31 °C and sunny here in Seville right now. Based on that, do I need a jacket for an afternoon walk?")
C("notool_ls_flag", "no_tool", "shell", ["run_command", "list_directory"],
  "What does the -a flag do in `ls -a`? Don't run anything, just explain.")
C("notool_write_sql", "no_tool", "database", ["query_records", "count_records"],
  "Write (but don't run) a SQL query that selects the name and email of every customer whose country is 'DE'.")
C("notool_haiku", "no_tool", "productivity", ["create_note"],
  "Write a haiku about the first snow of winter.")
C("notool_thanks", "no_tool", "productivity", ["translate_text"],
  "Thanks, that's everything I needed!")
C("notool_iata", "no_tool", "travel", ["get_flight_status", "search_flights"],
  "In one sentence, what is an IATA airport code?")
C("notool_yen", "no_tool", "finance", ["convert_currency", "get_exchange_rate"],
  "What is the name of Japan's currency?")
C("notool_train_speed", "no_tool", "units", ["convert_length"],
  "A train covers 60 km in 45 minutes. What is its average speed in km/h?")
C("notool_bedroom_temp", "no_tool", "smart_home", ["set_thermostat", "get_device_status"],
  "What bedroom temperature is usually recommended for sleeping? Just advise me, don't change any settings.")
C("notool_capital", "no_tool", "travel", ["book_hotel", "search_flights"],
  "What's the capital of Australia?")
C("notool_zip_regex", "no_tool", "files", ["search_files"],
  "Write a regular expression that matches a US ZIP code such as 12345 or 12345-6789.")
C("notool_absolute_zero", "no_tool", "units", ["convert_temperature"],
  "Which temperature scale has its zero point at absolute zero?")

# ------------------------------------------------------------------------------------------------------------------- (d) distractor, 15
C("distractor_historical_weather", "distractor", "weather", ["get_current_weather", "get_forecast", "get_historical_weather", "get_air_quality"],
  "What was the weather in Oslo on 2025-12-24?",
  [call("get_historical_weather", city=city("Oslo", "Norway"), date="2025-12-24")])
C("distractor_air_quality", "distractor", "weather", ["get_current_weather", "get_air_quality", "get_uv_index", "get_weather_alerts"],
  "How polluted is the air in Delhi right now?",
  [call("get_air_quality", city=any_of("Delhi", "New Delhi", "Delhi, India", "New Delhi, India"))])
C("distractor_forward", "distractor", "email", ["send_email", "reply_to_email", "forward_email", "draft_email"],
  "Forward message msg_8812 to legal@acme.io.",
  [call("forward_email", message_id="msg_8812", to=["legal@acme.io"])])
C("distractor_reply_all", "distractor", "email", ["send_email", "reply_to_email", "forward_email", "schedule_email"],
  'Reply to everyone on message msg_3021 with exactly: "Approved, thanks."',
  [call("reply_to_email", message_id="msg_3021", body="Approved, thanks.", reply_all=True)])
C("distractor_draft", "distractor", "email", ["send_email", "draft_email", "schedule_email", "reply_to_email"],
  'Don\'t send anything yet: save a draft to kai@lumen.dev with the subject "Offsite" and exactly this body: "Proposed dates: 12 or 19 May."',
  [call("draft_email", to=["kai@lumen.dev"], subject="Offsite", body="Proposed dates: 12 or 19 May.")])
C("distractor_copy", "distractor", "files", ["copy_file", "move_file", "delete_file", "write_file"],
  "Make a copy of /data/report.csv at /backup/report.csv.",
  [call("copy_file", source="/data/report.csv", destination="/backup/report.csv")])
C("distractor_find_logs", "distractor", "files", ["run_command", "list_directory", "read_file", "search_files", "get_disk_usage"],
  "Find all .log files under /var/log, including its subdirectories.",
  [call("search_files", directory="/var/log", pattern=any_of("*.log", "**/*.log"))])
C("distractor_dividends", "distractor", "finance", ["get_stock_price", "get_stock_history", "get_company_profile", "get_dividends"],
  "Show me KO's dividend payments over the last 3 years.",
  [call("get_dividends", symbol="KO", years=3)])
C("distractor_delete_event", "distractor", "calendar", ["create_event", "update_event", "delete_event", "list_events", "find_free_slot"],
  "Cancel the calendar event evt_2093.",
  [call("delete_event", event_id="evt_2093")])
C("distractor_free_slot", "distractor", "calendar", ["create_event", "update_event", "delete_event", "list_events", "find_free_slot"],
  "Find me a free 45-minute slot on 2026-03-19 between 13:00 and 17:00.",
  [call("find_free_slot", date="2026-03-19", duration_minutes=45, earliest="13:00", latest="17:00")])
C("distractor_blinds", "distractor", "smart_home", ["set_light", "set_blinds", "set_fan_speed", "set_thermostat", "run_scene"],
  "Close the living room blinds halfway.",
  [call("set_blinds", room="living room", position=50)])
C("distractor_check_in", "distractor", "travel", ["search_flights", "get_flight_status", "check_in", "cancel_booking"],
  "Check me in for booking ZK4R2P, window seat please.",
  [call("check_in", booking_reference="ZK4R2P", seat_preference="window")])
C("distractor_count_customers", "distractor", "database", ["query_records", "count_records", "insert_record", "update_records", "delete_records"],
  "How many rows of the customers table have country 'BR'?",
  [call("count_records", table="customers", filters={"country": "BR"})])
C("distractor_volume", "distractor", "units", ["convert_length", "convert_mass", "convert_temperature", "convert_volume"],
  "Convert 5 gallons to liters.",
  [call("convert_volume", value=5, from_unit="gal", to_unit="l")])
C("distractor_slack", "distractor", "messaging", ["send_sms", "send_email", "send_slack_message"],
  'Tell the #deploys channel on Slack: "v2.3 is live".',
  [call("send_slack_message", channel=any_of("#deploys", "deploys"), text="v2.3 is live")])

# ----------------------------------------------------------------------------------------------------------------------- (e) typing, 15
C("typing_invoice_lines", "typing", "commerce", ["create_invoice"],
  "Create an invoice in EUR for customer C-7781 with two line items: 3 x 'Consulting hour' at 120.00 each and 1 x 'Travel flat fee' at 45.50.",
  [call("create_invoice", customer_id="C-7781", currency="EUR",
        line_items=[{"description": "Consulting hour", "quantity": 3, "unit_price": 120},
                    {"description": "Travel flat fee", "quantity": 1, "unit_price": 45.5}])])
C("typing_cart_items", "typing", "commerce", ["add_to_cart", "search_products"],
  "Add 2 units of product SKU-1043 and 1 unit of product SKU-2290 to my cart.",
  [call("add_to_cart", items=[{"product_id": "SKU-1043", "quantity": 2}, {"product_id": "SKU-2290", "quantity": 1}])])
C("typing_create_user", "typing", "accounts", ["create_user"],
  "Create the user 'mlopez' with email m.lopez@example.org, age 34, roles editor and viewer, and the address 12 Rue Cler, Paris, postal code 75007.",
  [call("create_user", username="mlopez", email="m.lopez@example.org", age=34, roles=["editor", "viewer"],
        address={"street": "12 Rue Cler", "city": "Paris", "postal_code": "75007"})])
C("typing_inventory_negative", "typing", "commerce", ["update_inventory"],
  "Remove 12 units of product 4471 from the north warehouse.",
  [call("update_inventory", product_id=4471, delta=-12, warehouse="north")])
C("typing_query_nested", "typing", "database", ["query_records", "count_records"],
  "From the orders table, get the id and total columns of the orders with status 'shipped' and country 'DE', sorted by created_at "
  "newest first, at most 20 rows.",
  [call("query_records", table="orders", filters={"status": "shipped", "country": "DE"}, columns=["id", "total"],
        order_by={"field": "created_at", "direction": "desc"}, limit=20)])
C("typing_workout_nested", "typing", "fitness", ["log_workout"],
  "Log a 42-minute run of 8.4 km with an average heart rate of 151 and a max of 176.",
  [call("log_workout", activity="run", duration_minutes=42, distance_km=8.4, heart_rate={"average": 151, "max": 176})])
C("typing_backup_schedule", "typing", "ops", ["schedule_backup"],
  "Back up /srv/db and /etc every Monday and Thursday at 02:30, keep the backups for 30 days, and don't compress them.",
  [call("schedule_backup", paths=["/srv/db", "/etc"], days=["mon", "thu"], time="02:30", compress=False, retention_days=30)])
C("typing_product_search", "typing", "commerce", ["search_products", "add_to_cart"],
  "Search electronics for 'noise cancelling headphones' priced between 100 and 250, in stock only, cheapest first.",
  [call("search_products", query="noise cancelling headphones", category="electronics", price={"min": 100, "max": 250},
        in_stock_only=True, sort_by="price_asc")])
C("typing_thermostat_float", "typing", "smart_home", ["set_thermostat"],
  "Switch the thermostat to heat mode at 21.5 °C.",
  [call("set_thermostat", temperature=21.5, mode="heat")])
C("typing_light_color", "typing", "smart_home", ["set_light"],
  "Make the living room lights blue at 25% brightness.",
  [call("set_light", room="living room", on=True, brightness=25, color="blue")])
C("typing_alarm_weekend", "typing", "productivity", ["set_alarm", "set_timer"],
  "Set an alarm for 07:05 on Saturdays and Sundays labelled 'Long run', with snooze disabled.",
  [call("set_alarm", time="07:05", days=["sat", "sun"], label="Long run", snooze=False)])
C("typing_route_ordered", "typing", "travel", ["plan_route", "get_directions"],
  "Plan a cycling route that starts in Lyon, then goes to Dijon, and ends in Paris.",
  [call("plan_route", stops=[city("Lyon", "France"), city("Dijon", "France"), city("Paris", "France")], mode="cycling")])
C("typing_flight_full", "typing", "travel", ["search_flights"],
  "Find nonstop business-class flights from SFO to NRT departing 2026-06-02 and returning 2026-06-12, for one adult.",
  [call("search_flights", origin="SFO", destination="NRT", departure_date="2026-06-02", return_date="2026-06-12", cabin="business",
        nonstop_only=True)])
C("typing_insert_record", "typing", "database", ["insert_record", "query_records"],
  "Insert a record into the products table with name 'Desk lamp', price 39.99, stock 120 and active set to true.",
  [call("insert_record", table="products", record={"name": "Desk lamp", "price": 39.99, "stock": 120, "active": True})])
C("typing_reminder_iso", "typing", "productivity", ["set_reminder", "set_alarm"],
  'Remind me to "Submit expense report" on 2026-03-31 at 09:00.',
  [call("set_reminder", text="Submit expense report", datetime=any_of("2026-03-31T09:00", "2026-03-31T09:00:00"))])

# ------------------------------------------------------------------------------------------------------------------- (f) multi_turn, 10
M("multiturn_weather_wind", "weather", ["get_current_weather", "get_forecast"], [
    U("What's the weather in Reykjavik right now?"),
    TC(("get_current_weather", {"city": "Reykjavik"})),
    TR(1, {"city": "Reykjavik", "temperature_c": 4, "condition": "sleet", "wind_kph": 38, "humidity_pct": 87}),
    AS("It's 4 °C with sleet in Reykjavik right now."),
    U("How strong is the wind there, according to that report?"),
], expect=[[num(38)]])
M("multiturn_flight_delay", "travel", ["get_flight_status", "search_flights"], [
    U("Is my flight KL1592 today on time?"),
    TC(("get_flight_status", {"flight_number": "KL1592", "date": "2026-03-16"})),
    TR(1, {"flight_number": "KL1592", "date": "2026-03-16", "status": "delayed", "scheduled_departure": "13:10",
           "estimated_departure": "14:35", "gate": "D7"}),
], expect=[["delay"], ["14:35", "2:35"]])
M("multiturn_tracking_number", "commerce", ["get_order_status"], [
    U("What's the tracking number for my order A-55019?"),
    TC(("get_order_status", {"order_id": "A-55019"})),
    TR(1, {"order_id": "A-55019", "status": "shipped", "carrier": "DHL", "tracking_number": "JD014600006281", "estimated_delivery": "2026-03-19"}),
], expect=[["JD014600006281"]])
M("multiturn_balance", "finance", ["get_account_balance", "transfer_funds"], [
    U("How much money is in my checking account CHK-2291?"),
    TC(("get_account_balance", {"account_id": "CHK-2291"})),
    TR(1, {"account_id": "CHK-2291", "balance": 1834.27, "currency": "USD"}),
], expect=[[num(1834.27)]])
M("multiturn_dentist_time", "calendar", ["list_events", "create_event"], [
    U("What time is my dentist appointment on 2026-03-17?"),
    TC(("list_events", {"date": "2026-03-17"})),
    TR(1, {"date": "2026-03-17", "events": [{"id": "evt_1", "title": "Standup", "start": "09:30", "duration_minutes": 15},
                                            {"id": "evt_2", "title": "Dentist - Dr. Okafor", "start": "15:20", "duration_minutes": 45},
                                            {"id": "evt_3", "title": "Gym", "start": "18:00", "duration_minutes": 60}]}),
], expect=[["15:20", "3:20"]])
M("multiturn_env_port", "files", ["read_file", "list_directory"], [
    U("Which port is the database configured to use in /srv/app/.env?"),
    TC(("read_file", {"path": "/srv/app/.env"})),
    TR(1, "APP_ENV=production\nDB_HOST=10.0.4.12\nDB_PORT=6543\nCACHE_TTL=300\nLOG_LEVEL=info\n"),
], expect=[[num(6543)]])
M("multiturn_cheapest_flight", "travel", ["search_flights", "get_flight_status"], [
    U("Find me the cheapest flight from LIS to AMS on 2026-04-08."),
    TC(("search_flights", {"origin": "LIS", "destination": "AMS", "departure_date": "2026-04-08"})),
    TR(1, {"results": [{"flight": "KL1696", "depart": "06:10", "price_eur": 212, "stops": 0},
                       {"flight": "TP1361", "depart": "11:45", "price_eur": 149, "stops": 0},
                       {"flight": "HV6022", "depart": "19:30", "price_eur": 171, "stops": 0}]}),
], expect=[["TP1361", "TP 1361"], [num(149)]])
M("multiturn_top_customer", "database", ["query_records", "count_records"], [
    U("Just tell me the name of our top customer by lifetime value."),
    TC(("query_records", {"table": "customers", "columns": ["name", "lifetime_value"]})),
    TR(1, [{"name": "Tomas Ruiz", "lifetime_value": 8875}, {"name": "Ilse Brandt", "lifetime_value": 9310},
           {"name": "Mei Tanaka", "lifetime_value": 8120}, {"name": "Arjun Mehta", "lifetime_value": 9120}]),
], expect=[["Ilse Brandt"]])
M("multiturn_door_unlocked", "smart_home", ["get_device_status"], [
    U("Did I leave any door unlocked?"),
    TC(("get_device_status", {"device_type": "doors"})),
    TR(1, {"front": "locked", "back": "locked", "garage": "locked", "patio": "unlocked"}),
], expect=[["patio"]])
M("multiturn_stock_difference", "finance", ["get_stock_price"], [
    U("How much higher is MSFT's share price than AAPL's right now, in dollars?"),
    TC(("get_stock_price", {"symbol": "MSFT"}), ("get_stock_price", {"symbol": "AAPL"})),
    TR(1, {"symbol": "MSFT", "price": 418.9, "currency": "USD"}),
    TR(2, {"symbol": "AAPL", "price": 231.4, "currency": "USD"}),
], expect=[[num(187.5)]], computed=True)


# ============================================================================================================================ build
def _params(name: str) -> dict:
    return TOOLS[name]["function"]["parameters"]


def _gold_call(c: dict, name: str, args: dict) -> dict:
    """Expected call -> gold spec. Arguments equal to the schema default move to `optional` (absent == default); every other schema
    property may only be absent / null / one of its allowed values (schema default + case-listed equivalents)."""
    props = _params(name)["properties"]
    loose, unordered = set(LOOSE[name]), set(UNORDERED[name])
    req_args, optional = {}, {}
    for k, v in args.items():
        if "default" in props.get(k, {}) and _match(v, props[k]["default"], k, loose, unordered):
            optional[k] = [props[k]["default"]]
        else:
            req_args[k] = v
    for k, sch in props.items():
        if k in req_args or k in optional:
            continue
        allowed = list(c["allow"].get(k, []))
        if "default" in sch:
            allowed.append(sch["default"])
        optional[k] = allowed
    return {"name": name, "args": req_args, "optional": optional, "loose": sorted(loose), "unordered": sorted(unordered)}


def _make_request(c: dict) -> Request:
    names = list(c["tools"])
    random.Random("tools:order:" + c["cid"]).shuffle(names)
    msgs = [{"role": "system", "content": SYSTEM}]
    msgs += copy.deepcopy(c["messages"]) if c["messages"] else [{"role": "user", "content": c["user"]}]
    if c["kind"] == "no_tool":
        gold = {"mode": "no_tool"}
    elif c["kind"] == "multi_turn":
        gold = {"mode": "answer", "expect": copy.deepcopy(c["expect"]), "computed": c["computed"]}
    else:
        gold = {"mode": "calls", "calls": [_gold_call(c, n, copy.deepcopy(a)) for n, a in c["calls"]]}
    gold["domain"] = c["domain"]
    return Request(id="%s:%s" % (NAME, c["cid"]), task=NAME, messages=msgs, gen=dict(GEN), tools=[copy.deepcopy(TOOLS[n]) for n in names],
                   gold=gold, strata={"kind": c["kind"]}, cost_hint=COST[c["kind"]])


def build(n: int | None = None, seed: int = SEED) -> list:
    groups: dict = {}
    for c in CASES:
        groups.setdefault(c["kind"], []).append(c["cid"])
    by_id = {c["cid"]: c for c in CASES}
    return [_make_request(by_id[cid]) for cid in balanced_pick(groups, n, seed, salt=NAME)]


# ============================================================================================================================ grading
_LEAK = re.compile(r"<\s*[|\uff5c]\s*DSML|<\s*/?\s*invoke\b|<\s*/?\s*tool_calls?\b|<\s*/?\s*function_calls?\b|tool\u2581call|<\|tool_call", re.I)
_NUM_IN_TEXT = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def _is_loose(path: str, loose: set) -> bool:
    if path in loose:
        return True
    return "." in path and path.rsplit(".", 1)[0] + ".*" in loose


def _loose_norm(s: str) -> str:
    s = " ".join(s.split()).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'`":
        s = s[1:-1].strip()
    return s.rstrip(".").rstrip().casefold()


def _match(exp, act, path: str, loose: set, unordered: set) -> bool:
    if isinstance(exp, dict) and set(exp) == {"$any"}:
        return any(_match(e, act, path, loose, unordered) for e in exp["$any"])
    if isinstance(exp, bool):
        return isinstance(act, bool) and act is exp
    if isinstance(exp, (int, float)):
        return (isinstance(act, (int, float)) and not isinstance(act, bool) and math.isfinite(act)
                and abs(act - exp) <= 1e-9 * max(1.0, abs(exp)))
    if isinstance(exp, str):
        if not isinstance(act, str):
            return False
        return _loose_norm(act) == _loose_norm(exp) if _is_loose(path, loose) else act == exp
    if isinstance(exp, list):
        if not isinstance(act, list) or len(act) != len(exp):
            return False
        sub = path + "[]"
        if path in unordered:
            used = [False] * len(act)

            def bt(i: int) -> bool:
                if i == len(exp):
                    return True
                for j, a in enumerate(act):
                    if not used[j] and _match(exp[i], a, sub, loose, unordered):
                        used[j] = True
                        if bt(i + 1):
                            return True
                        used[j] = False
                return False
            return bt(0)
        return all(_match(e, a, sub, loose, unordered) for e, a in zip(exp, act))
    if isinstance(exp, dict):
        if not isinstance(act, dict):
            return False
        act = {k: v for k, v in act.items() if v is not None}
        if set(act) != set(exp):
            return False
        return all(_match(exp[k], act[k], "%s.%s" % (path, k) if path else k, loose, unordered) for k in exp)
    if exp is None:
        return act is None
    return False


def _call_ok(spec: dict, actual) -> bool:
    if not isinstance(actual, dict) or actual.get("name") != spec["name"]:
        return False
    args = actual.get("arguments")
    if args is None:
        args = {}
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            return False
    if not isinstance(args, dict) or "_raw" in args:
        return False
    loose, unordered = set(spec.get("loose") or ()), set(spec.get("unordered") or ())
    for k, v in spec["args"].items():
        if k not in args or not _match(v, args[k], k, loose, unordered):
            return False
    optional = spec.get("optional") or {}
    for k, v in args.items():
        if k in spec["args"] or v is None:
            continue
        if k not in optional or not any(_match(a, v, k, loose, unordered) for a in optional[k]):
            return False
    return True


def _calls_ok(expected: list, actual: list) -> bool:
    if len(actual) != len(expected):
        return False
    used = [False] * len(actual)

    def bt(i: int) -> bool:
        if i == len(expected):
            return True
        for j, a in enumerate(actual):
            if not used[j] and _call_ok(expected[i], a):
                used[j] = True
                if bt(i + 1):
                    return True
                used[j] = False
        return False
    return bt(0)


def _contains(text: str, alt: str) -> bool:
    """Case-insensitive substring with boundaries: no letter/digit right before; when the expected value ends in a digit, no digit (or
    decimal continuation) right after."""
    t, a = text.casefold(), alt.casefold()
    i = t.find(a)
    while i >= 0:
        j = i + len(a)
        left = i == 0 or not (t[i - 1].isalnum() or (a[0].isdigit() and t[i - 1] in ".," and i >= 2 and t[i - 2].isdigit()))
        right = True
        if a[-1].isdigit() and j < len(t):
            right = not (t[j].isdigit() or (t[j] in ".," and j + 1 < len(t) and t[j + 1].isdigit()))
        if left and right:
            return True
        i = t.find(a, i + 1)
    return False


def _expect_hit(text: str, alt) -> bool:
    if isinstance(alt, dict) and "num" in alt:
        x = float(alt["num"])
        for m in _NUM_IN_TEXT.findall(text):
            try:
                if abs(float(m.replace(",", "")) - x) <= 1e-6 * max(1.0, abs(x)):
                    return True
            except ValueError:
                pass
        return False
    return isinstance(alt, str) and _contains(text, alt)


def _ok(gold: dict, resp: Response) -> bool:
    if resp is None or resp.error or resp.truncated:
        return False
    calls = resp.tool_calls if isinstance(resp.tool_calls, list) else []
    content = resp.content if isinstance(resp.content, str) else ""
    mode = gold.get("mode")
    if mode == "calls":
        return _calls_ok(gold.get("calls") or [], calls)
    if calls or not content.strip() or _LEAK.search(content):      # a tool call smuggled into the text (DSML leak) counts as a call
        return False
    if mode == "no_tool":
        return True
    if mode == "answer":
        return all(any(_expect_hit(content, alt) for alt in group) for group in gold.get("expect") or [])
    return False


def grade(req: Request, resp: Response) -> dict:
    try:
        ok = bool(_ok(req.gold or {}, resp))
    except Exception:
        ok = False
    return {i: ok for i in req.items}


# ============================================================================================================================ self-test
def _concrete(v):
    """Gold value -> one concrete correct value ({"$any": [...]} -> first alternative)."""
    if isinstance(v, dict) and set(v) == {"$any"}:
        return _concrete(v["$any"][0])
    if isinstance(v, dict):
        return {k: _concrete(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_concrete(x) for x in v]
    return v


def _gold_calls(req: Request) -> list:
    return [{"name": s["name"], "arguments": _concrete(s["args"])} for s in req.gold["calls"]]


def _schema_ok(v, sch: dict) -> bool:
    if isinstance(v, dict) and set(v) == {"$any"}:
        return all(_schema_ok(x, sch) for x in v["$any"])
    t = sch.get("type")
    if "enum" in sch and v not in sch["enum"]:
        return False
    if t == "string":
        return isinstance(v, str)
    if t == "boolean":
        return isinstance(v, bool)
    if t in ("integer", "number"):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (t == "integer" and not float(v).is_integer()):
            return False
        return sch.get("minimum", -math.inf) <= v <= sch.get("maximum", math.inf)
    if t == "array":
        return isinstance(v, list) and all(_schema_ok(x, sch.get("items", {})) for x in v)
    if t == "object":
        if not isinstance(v, dict):
            return False
        props = sch.get("properties")
        if props is None:
            return sch.get("additionalProperties", True) is not False
        return all(r in v for r in sch.get("required", [])) and all(k in props and _schema_ok(x, props[k]) for k, x in v.items())
    return False


def _args_schema_ok(name: str, args: dict, optional_ok: tuple = ()) -> bool:
    p = _params(name)
    return (all(r in args or r in optional_ok for r in p.get("required", []))
            and all(k in p["properties"] and _schema_ok(v, p["properties"][k]) for k, v in args.items()))


def _leaves(v, path=()):
    if isinstance(v, dict) and set(v) == {"$any"}:
        yield path
    elif isinstance(v, dict):
        for k in v:
            yield from _leaves(v[k], path + (k,))
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from _leaves(x, path + (i,))
    else:
        yield path


def _get(v, path):
    for p in path:
        v = v[p]
    return v


def _set(v, path, new):
    v = copy.deepcopy(v)
    if not path:
        return new
    cur = v
    for p in path[:-1]:
        cur = cur[p]
    cur[path[-1]] = new
    return v


def _schema_at(name: str, path: tuple) -> dict:
    node = _params(name)
    for p in path:
        if isinstance(p, int):
            node = node.get("items", {})
        else:
            node = (node.get("properties") or {}).get(p, {})
    return node


def _mutated(v, sch: dict):
    if isinstance(v, bool):
        return not v
    if isinstance(v, (int, float)):
        return v + 1
    if "enum" in sch:
        return next(e for e in sch["enum"] if e != v)
    return v + "-x"


def _path_str(path: tuple) -> str:
    out = ""
    for p in path:
        out = out + "[]" if isinstance(p, int) else ("%s.%s" % (out, p) if out else p)
    return out


def _resp(calls=None, content="", **kw) -> Response:
    return Response(content=content, tool_calls=calls or [], finish_reason=kw.pop("finish_reason", "tool_calls" if calls else "stop"), **kw)


def _dummy(sch: dict, avoid: list):
    """A schema-typed value that is NOT in ``avoid`` (for 'non-asked optional set to something else' checks), or None."""
    t = sch.get("type")
    if t == "array":
        item = sch.get("items", {})
        cands = [[item["enum"][0]]] if "enum" in item else ([[{"zzz": 1}]] if item.get("type") == "object" else [["zzz-unasked"]])
    elif "enum" in sch:
        cands = list(sch["enum"])
    else:
        cands = {"boolean": [True, False], "integer": [987, 3], "number": [987.5, 2.25], "string": ["zzz-unasked"],
                 "object": [{"zzz": 1}]}.get(t, [])
    for c in cands:
        if not any(_match(a, c, "", set(), set()) for a in avoid):
            return c
    return None


def selftest() -> None:
    reqs = build(None)
    n_checks = 0
    # ---- protocol / sampling
    assert len(reqs) == 100 and len({r.id for r in reqs}) == 100
    counts: dict = {}
    for r in reqs:
        counts[r.strata["kind"]] = counts.get(r.strata["kind"], 0) + 1
    assert counts == EXPECTED_COUNTS, counts
    assert [r.id for r in build(5)] == [r.id for r in reqs][:5] and [r.id for r in build(100)] == [r.id for r in reqs]
    assert {r.strata["kind"] for r in build(6)} == set(KINDS), "a 6-item prefix should cover every kind"
    assert [r.id for r in build(None, seed=7)] != [r.id for r in reqs] and sorted(r.id for r in build(None, seed=7)) == sorted(r.id for r in reqs)
    for r in reqs:
        assert r.task == NAME and r.id.startswith(NAME + ":") and r.items == [r.id]
        assert r.gen == GEN and r.messages[0] == {"role": "system", "content": SYSTEM}
        json.dumps(r.to_json())
        names = [t["function"]["name"] for t in r.tools]
        assert len(names) == len(set(names)) >= 1
        if r.strata["kind"] == "distractor":
            assert 3 <= len(names) <= 6, r.id
    # ---- schemas well-formed; gold conforms to the schemas
    for name, t in TOOLS.items():
        p = t["function"]["parameters"]
        assert t["function"]["name"] == name and p["type"] == "object" and all(k in p["properties"] for k in p["required"]), name
        for path in LOOSE[name] + UNORDERED[name]:
            top = path.split(".")[0].split("[")[0]
            assert top in p["properties"], (name, path)
    for r in reqs:
        names = [t["function"]["name"] for t in r.tools]
        g = r.gold
        if g["mode"] == "calls":
            assert 1 <= len(g["calls"]) <= 3
            for s in g["calls"]:
                assert s["name"] in names, (r.id, s["name"])
                moved = tuple(k for k, v in s["optional"].items() if v and k in _params(s["name"])["required"])
                assert _args_schema_ok(s["name"], s["args"], moved), (r.id, s)
                for k, allowed in s["optional"].items():
                    assert all(_schema_ok(a, _params(s["name"])["properties"][k]) for a in allowed), (r.id, k)
            if r.strata["kind"] == "parallel":
                assert len(g["calls"]) >= 2, r.id
        if r.strata["kind"] == "multi_turn":
            hist = r.messages[1:]
            assert hist[-1]["role"] in ("tool", "user"), r.id
            ids = set()
            for m in hist:
                if m.get("tool_calls"):
                    for tc in m["tool_calls"]:
                        a = json.loads(tc["function"]["arguments"])
                        assert tc["function"]["name"] in names and _args_schema_ok(tc["function"]["name"], a), (r.id, tc)
                        ids.add(tc["id"])
                if m["role"] == "tool":
                    assert m["tool_call_id"] in ids, r.id
            tool_text = " ".join(m["content"] for m in hist if m["role"] == "tool")
            if not g.get("computed"):          # every expected value is actually in the tool output
                for group in g["expect"]:
                    assert any(_expect_hit(tool_text, alt) for alt in group), (r.id, group)
    # ---- grading: correct -> True, every wrong variant -> False
    for r in reqs:
        g = r.gold
        bad_generic = [Response(), _resp(content="   "), Response(error="HTTP 500"), Response(content="x", error="timeout")]
        if g["mode"] == "calls":
            good = _gold_calls(r)
            bad_generic += [_resp(good, finish_reason="length"), _resp(good, error="stream ended without a finish_reason"),
                            _resp(content="I would call %s now." % good[0]["name"]),
                            _resp(content='<\uff5cDSML\uff5cinvoke name="%s">' % good[0]["name"])]
            assert grade(r, _resp(good)) == {r.id: True}, r.id
            assert grade(r, _resp(good, content="Sure, doing that now.")) == {r.id: True}, r.id
            assert grade(r, _resp(list(reversed(good)))) == {r.id: True}, r.id                # call order never matters
            n_checks += 3
            for i, s in enumerate(g["calls"]):
                # mutate every argument leaf -> False
                for path in _leaves(s["args"]):
                    if not path:
                        continue
                    leaf = _concrete(_get(s["args"], path))
                    sch = _schema_at(s["name"], path)
                    wrong = copy.deepcopy(good)
                    wrong[i]["arguments"] = _set(good[i]["arguments"], path, _mutated(leaf, sch))
                    assert grade(r, _resp(wrong)) == {r.id: False}, (r.id, path)
                    n_checks += 1
                    if isinstance(leaf, (int, float)) and not isinstance(leaf, bool):     # numeric string -> typing error
                        wrong[i]["arguments"] = _set(good[i]["arguments"], path, str(leaf))
                        assert grade(r, _resp(wrong)) == {r.id: False}, (r.id, path, "typing")
                        n_checks += 1
                    if isinstance(leaf, str) and any(ch.isalpha() for ch in leaf):
                        variant = "  %s. " % leaf.upper() if leaf.upper() != leaf else "  %s. " % leaf.lower()
                        wrong[i]["arguments"] = _set(good[i]["arguments"], path, variant)
                        expect_ok = _is_loose(_path_str(path), set(s["loose"]))
                        assert grade(r, _resp(wrong)) == {r.id: expect_ok}, (r.id, path, "loose" if expect_ok else "exact")
                        n_checks += 1
                # missing argument -> False
                for k in s["args"]:
                    wrong = copy.deepcopy(good)
                    del wrong[i]["arguments"][k]
                    assert grade(r, _resp(wrong)) == {r.id: False}, (r.id, k, "missing")
                    n_checks += 1
                # list order: unordered lists accept a permutation, ordered lists do not
                for k, v in s["args"].items():
                    cv = _concrete(v)
                    if isinstance(cv, list) and len(cv) >= 2 and cv != cv[::-1]:
                        perm = copy.deepcopy(good)
                        perm[i]["arguments"][k] = cv[::-1]
                        assert grade(r, _resp(perm)) == {r.id: k in s["unordered"]}, (r.id, k, "order")
                        n_checks += 1
                # list structure: one element dropped / duplicated -> False
                for k, v in s["args"].items():
                    cv = _concrete(v)
                    if isinstance(cv, list) and cv:
                        for new in (cv[:-1], cv + [cv[0]]):
                            wrong = copy.deepcopy(good)
                            wrong[i]["arguments"][k] = new
                            assert grade(r, _resp(wrong)) == {r.id: False}, (r.id, k, "list")
                            n_checks += 1
                # optional params: allowed values accepted, null accepted, anything else / unknown param rejected
                for k, allowed in s["optional"].items():
                    sch = _params(s["name"])["properties"][k]
                    for a in allowed:
                        ok = copy.deepcopy(good)
                        ok[i]["arguments"][k] = a
                        assert grade(r, _resp(ok)) == {r.id: True}, (r.id, k, a)
                        n_checks += 1
                    ok = copy.deepcopy(good)
                    ok[i]["arguments"][k] = None
                    assert grade(r, _resp(ok)) == {r.id: True}, (r.id, k, "null")
                    d = _dummy(sch, allowed)
                    if d is not None:
                        wrong = copy.deepcopy(good)
                        wrong[i]["arguments"][k] = d
                        assert grade(r, _resp(wrong)) == {r.id: False}, (r.id, k, d)
                        n_checks += 1
                wrong = copy.deepcopy(good)
                wrong[i]["arguments"]["zzz_unknown"] = 1
                assert grade(r, _resp(wrong)) == {r.id: False}, (r.id, "unknown param")
                wrong[i]["arguments"] = {"_raw": json.dumps(good[i]["arguments"])[:-1]}
                assert grade(r, _resp(wrong)) == {r.id: False}, (r.id, "malformed")
                # swap the tool -> False
                names = [t["function"]["name"] for t in r.tools]
                other = next((nm for nm in names if nm != s["name"]), "not_a_tool")
                wrong = copy.deepcopy(good)
                wrong[i]["name"] = other
                assert grade(r, _resp(wrong)) == {r.id: False}, (r.id, "swap")
                # drop this call -> False
                assert grade(r, _resp(good[:i] + good[i + 1:])) == {r.id: False}, (r.id, "drop")
                # duplicate this call (spurious extra) -> False
                assert grade(r, _resp(good + [copy.deepcopy(good[i])])) == {r.id: False}, (r.id, "dup")
                n_checks += 5
            # spurious call of another offered tool -> False
            names = [t["function"]["name"] for t in r.tools]
            extra = next((nm for nm in names if nm not in {s["name"] for s in g["calls"]}), names[0])
            assert grade(r, _resp(good + [{"name": extra, "arguments": {}}])) == {r.id: False}, (r.id, "spurious")
            assert grade(r, _resp([])) == {r.id: False}
            n_checks += 2
        elif g["mode"] == "no_tool":
            assert grade(r, _resp(content="Here is a direct answer.")) == {r.id: True}, r.id
            for wrong in ([{"name": t["function"]["name"], "arguments": {}}] for t in r.tools):
                assert grade(r, _resp(wrong, content="Let me check.")) == {r.id: False}, r.id
                n_checks += 1
            assert grade(r, _resp(content='<\uff5cDSML\uff5cinvoke name="x">')) == {r.id: False}
            assert grade(r, _resp(content="Direct answer.", finish_reason="length")) == {r.id: False}
            n_checks += 3
        else:
            first = [grp[0] for grp in g["expect"]]
            render = lambda a: ("%s" % a["num"]) if isinstance(a, dict) else a  # noqa: E731
            good_text = "Answer: " + "; ".join(render(a) for a in first) + "."
            assert grade(r, _resp(content=good_text)) == {r.id: True}, (r.id, good_text)
            for gi in range(len(first)):
                partial = "Answer: " + "; ".join(render(a) for k, a in enumerate(first) if k != gi) + "."
                assert grade(r, _resp(content=partial)) == {r.id: False}, (r.id, partial)
                n_checks += 1
            names = [t["function"]["name"] for t in r.tools]
            assert grade(r, _resp([{"name": names[0], "arguments": {}}], content=good_text)) == {r.id: False}, r.id
            assert grade(r, _resp(content=good_text, finish_reason="length")) == {r.id: False}
            n_checks += 2
        for resp in bad_generic:
            assert grade(r, resp) == {r.id: False}, (r.id, resp)
            n_checks += 1
    # ---- matcher unit checks
    assert _expect_hit("It costs €149.00 per person", num(149)) and _expect_hit("$1,834.27", num(1834.27))
    assert not _expect_hit("flight KL1592", num(1592)) and not _expect_hit("0.38", num(38))
    assert _contains("The flight is delayed until 14:35.", "delay") and not _contains("at 114:35", "14:35") and not _contains("D70", "D7")
    assert _contains("leave at 3:20 pm", "3:20") and not _contains("at 13:20", "3:20")
    assert _match(21, 21.0, "", set(), set()) and not _match(21, "21", "", set(), set()) and not _match(1, True, "", set(), set())
    print("OK tools: %d cases %s; %d tool schemas; %d grading checks (gold correct -> True; mutated arg / numeric-string / exact-case / "
          "missing arg / swapped tool / dropped call / duplicate + spurious call / unknown + non-default optional / malformed / truncated / "
          "error / empty / DSML-leak -> False)" % (len(reqs), json.dumps(counts), len(TOOLS), n_checks))


if __name__ == "__main__":
    selftest()
