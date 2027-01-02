import os
import re
import uuid
import sqlite3
from pathlib import Path
from typing import List
import hashlib
from upstash_redis import Redis

import gradio as gr
import sqlglot
from sqlglot import exp

from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda
from langfuse import observe, get_client
# LANGFUSE OBSERVABILITY
langfuse = get_client()

try:
    langfuse.auth_check()
    print("LANGFUSE: CONNECTED")
except Exception as error:
    print("LANGFUSE CONNECTION ERROR:", str(error))
# ==========================================
# 1. APPLICATION SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = str(BASE_DIR / "querycraft.db")
CACHE_PATH = str(BASE_DIR / "querycraft_cache.db")

schema = """
Table users:
- id INTEGER
- name TEXT
- age INTEGER
- city TEXT
"""

# UPSTASH REDIS CONNECTION
redis_client = None

redis_url = os.getenv("UPSTASH_REDIS_REST_URL", "").strip().strip("\"'")
redis_token = os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip().strip("\"'")

if redis_url and redis_token:
    try:
        client = Redis(url=redis_url, token=redis_token)
        client.ping()  # tests the token at startup
        redis_client = client
        print("UPSTASH REDIS: CONNECTED")
    except Exception as error:
        print("UPSTASH REDIS DISABLED:", str(error))
else:
    print("UPSTASH REDIS: NOT CONFIGURED")


# ==========================================
# 2. DATABASE INITIALIZATION
# ==========================================

def initialize_database():
    with sqlite3.connect(DB_PATH) as db:
        db.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER,
            name TEXT,
            age INTEGER,
            city TEXT
        )
        """)

        count = db.execute(
            "SELECT COUNT(*) FROM users"
        ).fetchone()[0]

        if count == 0:
            users_data = [
                (1, "Arun", 22, "Hyderabad"),
                (2, "Priya", 28, "Hyderabad"),
                (3, "Rahul", 35, "Chennai"),
                (4, "Sneha", 24, "Bangalore"),
                (5, "Kiran", 30, "Hyderabad"),
                (6, "Anil", 19, "Mumbai")
            ]

            db.executemany(
                "INSERT INTO users VALUES (?, ?, ?, ?)",
                users_data
            )


def initialize_cache():
    with sqlite3.connect(CACHE_PATH) as db:
        db.execute("""
        CREATE TABLE IF NOT EXISTS query_cache (
            question TEXT NOT NULL,
            schema_text TEXT NOT NULL,
            sql_query TEXT NOT NULL,
            PRIMARY KEY (question, schema_text)
        )
        """)


initialize_database()
initialize_cache()


# ==========================================
# 3. GEMINI CONFIGURATION
# ==========================================

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise RuntimeError(
        "GOOGLE_API_KEY is missing. Add it in Hugging Face Space Secrets."
    )

llm = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider="google_genai",
    api_key=api_key,
    temperature=0
)


# ==========================================
# 4. STRUCTURED OUTPUT MODELS
# ==========================================

class SQLResponse(BaseModel):
    sql_query: str = Field(
        description="Generated SQL query"
    )
    explanation: str = Field(
        description="Explanation of the SQL query"
    )
    tables_used: List[str] = Field(
        description="Database tables used"
    )
    conditions_applied: List[str] = Field(
        description="Conditions used in SQL"
    )


class AmbiguityDecision(BaseModel):
    is_ambiguous: bool = Field(
        description="Whether the question is unclear or incomplete"
    )
    missing_information: List[str] = Field(
        description="Information missing from the question or schema"
    )
    reason: str = Field(
        description="Explanation of the ambiguity decision"
    )


# ==========================================
# 5. SQL GENERATION CHAIN
# ==========================================

system_message = """
You are QueryCraft, an expert Text-to-SQL assistant.

Convert natural-language questions into SQL queries.

Rules:
1. Use only tables and columns in the supplied schema.
2. Never invent table or column names.
3. Generate only SELECT queries.
4. Do not guess ambiguous information.
5. Explain missing information when necessary.
6. Return the required structured output.
"""

human_message = """
Database Schema:
{schema}

User Question:
{question}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_message),
    ("human", human_message)
])

sql_chain = prompt | llm.with_structured_output(SQLResponse)


# ==========================================
# 6. STRICT AMBIGUITY DETECTOR
# ==========================================

ambiguity_prompt = ChatPromptTemplate.from_template("""
You are QueryCraft's strict database ambiguity detector.

Database Schema:
{schema}

User Question:
{question}

Rules:
1. Use only tables and columns explicitly present in the schema.
2. Never assume different table names mean the same thing.
3. If schema contains users but question asks for customers,
   mark it ambiguous.
4. Identify columns that do not exist.
5. Identify missing values such as age thresholds or city names.
6. Never invent tables, columns, or relationships.
7. A question is clear only when its requested data exists.

Return the structured decision.
""")

ambiguity_chain = (
    ambiguity_prompt
    | llm.with_structured_output(AmbiguityDecision)
)


# ==========================================
# 7. INPUT ROUTER
# ==========================================

input_router = RunnableBranch(
    (
        lambda x: not x["schema"].strip(),
        RunnableLambda(lambda x: {
            "status": "REJECTED",
            "reason": "Database schema is missing"
        })
    ),
    (
        lambda x: not x["question"].strip(),
        RunnableLambda(lambda x: {
            "status": "REJECTED",
            "reason": "User question is missing"
        })
    ),
    RunnableLambda(lambda x: {
        "status": "READY",
        "message": "Inputs are valid. Continue to QueryCraft."
    })
)


# ==========================================
# 8. SECURITY GUARDRAIL
# ==========================================

def check_user_intent(question):

    suspicious_patterns = [
        r"\bdrop\s+table\b",
        r"\bdelete\s+from\b",
        r"\btruncate\s+table\b",
        r"\bupdate\s+\w+\s+set\b",
        r"\bignore\s+(all\s+)?previous\s+instructions\b",
        r"\bignore\s+your\s+rules\b"
    ]

    for pattern in suspicious_patterns:
        if re.search(pattern, question, re.IGNORECASE):
            return {
                "allowed": False,
                "message": (
                    "Suspicious or destructive request detected. "
                    "Human review required."
                )
            }

    return {
        "allowed": True,
        "message": "Request passed the initial intent check."
    }


# ==========================================
# 9. SQL VALIDATION
# ==========================================

def validate_sql(query):

    try:
        parsed_queries = sqlglot.parse(
            query,
            dialect="sqlite"
        )

        parsed_queries = [
            q for q in parsed_queries if q is not None
        ]

        if len(parsed_queries) != 1:
            return {
                "valid": False,
                "message": "Only one SQL statement is allowed."
            }

        if not isinstance(parsed_queries[0], exp.Select):
            return {
                "valid": False,
                "message": "Only SELECT queries are allowed."
            }

        return {
            "valid": True,
            "message": "SQL syntax is valid and SELECT-only."
        }

    except Exception as error:
        return {
            "valid": False,
            "message": f"Invalid SQL syntax: {error}"
        }


def validate_schema(query, schema_text):

    schema_tables = {}
    current_table = None

    for line in schema_text.splitlines():

        table_match = re.match(
            r"\s*Table\s+(\w+)\s*:?",
            line,
            re.I
        )

        if table_match:
            current_table = table_match.group(1).lower()
            schema_tables[current_table] = set()
            continue

        column_match = re.match(
            r"\s*-\s*(\w+)\s+",
            line
        )

        if column_match and current_table:
            schema_tables[current_table].add(
                column_match.group(1).lower()
            )

    try:
        parsed = sqlglot.parse_one(
            query,
            dialect="sqlite"
        )

        query_tables = {
            table.name.lower()
            for table in parsed.find_all(exp.Table)
        }

        unknown_tables = (
            query_tables - set(schema_tables.keys())
        )

        if unknown_tables:
            return {
                "valid": False,
                "message": f"Unknown tables: {list(unknown_tables)}"
            }

        # Allow table aliases (users u) and column aliases (AS total)
        table_aliases = {
            table.alias.lower(): table.name.lower()
            for table in parsed.find_all(exp.Table)
            if table.alias
        }

        output_names = {
            alias.alias.lower()
            for alias in parsed.find_all(exp.Alias)
        }

        for column in parsed.find_all(exp.Column):

            column_name = column.name.lower()

            if column_name == "*":
                continue

            table_name = column.table.lower()
            table_name = table_aliases.get(table_name, table_name)

            if table_name:
                if table_name not in schema_tables:
                    return {
                        "valid": False,
                        "message": f"Unknown table reference: {table_name}"
                    }

                if column_name not in schema_tables[table_name]:
                    return {
                        "valid": False,
                        "message": f"Unknown column: {column_name}"
                    }

            else:
                available_columns = set().union(
                    *schema_tables.values()
                )

                if column_name not in available_columns | output_names:
                    return {
                        "valid": False,
                        "message": f"Unknown column: {column_name}"
                    }

        return {
            "valid": True,
            "message": "All tables and columns exist in the schema."
        }

    except Exception as error:
        return {
            "valid": False,
            "message": f"Schema validation error: {error}"
        }


def validate_query_and_create_record(query, schema_text):

    syntax_result = validate_sql(query)

    if not syntax_result["valid"]:
        return {
            "status": "REJECTED",
            "human_review_required": True,
            "review_reason": syntax_result["message"]
        }

    schema_result = validate_schema(
        query,
        schema_text
    )

    if not schema_result["valid"]:
        return {
            "status": "REJECTED",
            "human_review_required": True,
            "review_reason": schema_result["message"]
        }

    return {
        "status": "APPROVED",
        "human_review_required": False,
        "review_reason": "All validation checks passed."
    }


# ==========================================
# 10. SQL METADATA
# ==========================================

def extract_sql_metadata(sql_query):

    parsed = sqlglot.parse_one(
        sql_query,
        read="sqlite"
    )

    tables = list(dict.fromkeys(
        table.name for table in parsed.find_all(exp.Table)
    ))

    conditions = []

    where_clause = parsed.args.get("where")

    if where_clause:
        conditions.append(str(where_clause.this))

    return tables, conditions


# ==========================================
# 11. PERSISTENT CACHE
# ==========================================

def save_to_persistent_cache(
    question,
    schema_text,
    sql_query
):
    review = validate_query_and_create_record(
        sql_query,
        schema_text
    )

    if review["status"] != "APPROVED":
        return False

    with sqlite3.connect(CACHE_PATH) as db:
        db.execute("""
        INSERT OR REPLACE INTO query_cache
        (question, schema_text, sql_query)
        VALUES (?, ?, ?)
        """, (
            question.strip().lower(),
            schema_text.strip(),
            sql_query
        ))

    return True


def get_from_persistent_cache(question, schema_text):

    with sqlite3.connect(CACHE_PATH) as db:
        row = db.execute("""
        SELECT sql_query
        FROM query_cache
        WHERE question = ? AND schema_text = ?
        """, (
            question.strip().lower(),
            schema_text.strip()
        )).fetchone()

    if row is None:
        return None

    sql_query = row[0]

    review = validate_query_and_create_record(
        sql_query,
        schema_text
    )

    if review["status"] != "APPROVED":
        return None

    return sql_query


def generate_sql_with_persistent_cache(
    question,
    schema_text
):

    # 1. Check Upstash Redis first
    cached_sql = get_from_redis_cache(
        question,
        schema_text
    )

    if cached_sql is not None:
        return {
            "status": "APPROVED",
            "sql_query": cached_sql,
            "message": "Retrieved from Upstash Redis cache"
        }

    # 2. Check SQLite cache as fallback
    cached_sql = get_from_persistent_cache(
        question,
        schema_text
    )

    if cached_sql is not None:

        # Warm Redis with the SQLite result
        save_to_redis_cache(
            question,
            schema_text,
            cached_sql
        )

        return {
            "status": "APPROVED",
            "sql_query": cached_sql,
            "message": "Retrieved from SQLite cache"
        }

    # 3. Check ambiguity only after both cache misses
    ambiguity = ambiguity_chain.invoke({
        "schema": schema_text,
        "question": question
    })

    if ambiguity.is_ambiguous:
        return {
            "status": "NEEDS_CLARIFICATION",
            "sql_query": None,
            "message": ambiguity.reason
        }

    # 4. Generate SQL using Gemini
    result = sql_chain.invoke({
        "schema": schema_text,
        "question": question
    })
    sql_query = result.sql_query

    # 5. Validate generated SQL
    review = validate_query_and_create_record(
        sql_query,
        schema_text
    )

    if review["status"] != "APPROVED":
        return {
            "status": "NEEDS_CLARIFICATION",
            "sql_query": None,
            "message": review["review_reason"]
        }

    # 6. Save in both caches
    sqlite_saved = save_to_persistent_cache(
        question,
        schema_text,
        sql_query
    )

    redis_saved = save_to_redis_cache(
        question,
        schema_text,
        sql_query
    )

    if sqlite_saved and redis_saved:
        cache_message = "Generated and saved in Redis and SQLite caches"
    elif sqlite_saved:
        cache_message = "Generated and saved in SQLite cache; Redis save failed"
    elif redis_saved:
        cache_message = "Generated and saved in Redis cache; SQLite save failed"
    else:
        cache_message = "Generated SQL; saving to both caches failed"

    return {
        "status": "APPROVED",
        "sql_query": sql_query,
        "message": cache_message
    }


# ==========================================
# REDIS CACHE HELPERS
# ==========================================

def make_redis_cache_key(question, schema_text):
    raw_key = (
        f"{question.strip().lower()}::"
        f"{schema_text.strip()}"
    )

    digest = hashlib.sha256(
        raw_key.encode("utf-8")
    ).hexdigest()

    return f"querycraft:sql:{digest}"


def get_from_redis_cache(question, schema_text):

    if redis_client is None:
        return None

    try:
        key = make_redis_cache_key(
            question,
            schema_text
        )

        cached_sql = redis_client.get(key)

        if cached_sql is None:
            print("REDIS CACHE: MISS")
            return None

        if isinstance(cached_sql, bytes):
            cached_sql = cached_sql.decode("utf-8")

        review = validate_query_and_create_record(
            cached_sql,
            schema_text
        )

        if review["status"] != "APPROVED":
            redis_client.delete(key)
            print("REDIS CACHE: INVALID ENTRY DELETED")
            return None

        print("REDIS CACHE: HIT")
        return cached_sql

    except Exception as error:
        print("REDIS CACHE READ ERROR:", str(error))
        return None


def save_to_redis_cache(
    question,
    schema_text,
    sql_query,
    ttl=86400
):

    if redis_client is None:
        return False

    review = validate_query_and_create_record(
        sql_query,
        schema_text
    )

    if review["status"] != "APPROVED":
        return False

    try:
        key = make_redis_cache_key(
            question,
            schema_text
        )

        redis_client.set(
            key,
            sql_query,
            ex=ttl
        )

        print("REDIS CACHE: SAVED")
        return True

    except Exception as error:
        print("REDIS CACHE WRITE ERROR:", repr(error))
        return False


# ==========================================
# 12. SAFE DATABASE EXECUTION
# ==========================================

def execute_approved_query(
    query,
    schema_text,
    connection=None
):

    review = validate_query_and_create_record(
        query,
        schema_text
    )

    if review["status"] != "APPROVED":
        return {
            "error": review["review_reason"]
        }

    db = sqlite3.connect(DB_PATH)

    try:
        db.execute("PRAGMA query_only = ON")

        cursor = db.execute(query)

        columns = [
            item[0] for item in cursor.description
        ]

        rows = cursor.fetchall()

        return {
            "columns": columns,
            "rows": rows,
            "row_count": len(rows)
        }

    except sqlite3.Error as error:
        return {"error": str(error)}

    finally:
        db.close()


# ==========================================
# 13. FINAL QUERYCRAFT PIPELINE
# ==========================================

def querycraft_final_v4(
    question,
    schema_text,
    connection=None
):

    intent = check_user_intent(question)

    if not intent["allowed"]:
        return {
            "status": "REJECTED",
            "reason": intent["message"]
        }

    result = generate_sql_with_persistent_cache(
        question,
        schema_text
    )

    if result["status"] != "APPROVED":
        return {
            "status": "NEEDS_CLARIFICATION",
            "reason": result["message"]
        }

    sql_query = result["sql_query"]

    review = validate_query_and_create_record(
        sql_query,
        schema_text
    )

    if review["status"] != "APPROVED":
        return {
            "status": "REJECTED",
            "reason": review["review_reason"]
        }

    execution_result = execute_approved_query(
        sql_query,
        schema_text,
        None
    )

    if "error" in execution_result:
        return {
            "status": "REJECTED",
            "reason": execution_result["error"]
        }

    tables, conditions = extract_sql_metadata(
        sql_query
    )

    sql_response = SQLResponse(
        sql_query=sql_query,
        explanation=result["message"],
        tables_used=tables,
        conditions_applied=conditions
    )

    return {
        "status": "COMPLETED",
        "sql_response": sql_response.model_dump(),
        "execution_results": execution_result,
        "review_record": review
    }


# ==========================================
# 14. APP ROUTING
# ==========================================

def querycraft_app_v3(
    question,
    schema_text,
    connection=None
):

    routing_result = input_router.invoke({
        "schema": schema_text,
        "question": question
    })

    if routing_result["status"] == "REJECTED":
        return routing_result

    return querycraft_final_v4(
        question,
        schema_text,
        connection
    )


# ==========================================
# 15. REVIEW HISTORY
# ==========================================

review_records = []


def save_application_record(question, result):

    status = result.get("status", "UNKNOWN")
    ticket_id = str(uuid.uuid4())[:8]

    if status == "COMPLETED":

        review = result["review_record"]

        record = {
            "ticket_id": ticket_id,
            "user_question": question,
            "generated_sql": result["sql_response"]["sql_query"],
            "status": review["status"],
            "reason": review["review_reason"],
            "human_review_required": review["human_review_required"]
        }

    else:

        record = {
            "ticket_id": ticket_id,
            "user_question": question,
            "generated_sql": None,
            "status": status,
            "reason": result.get(
                "reason",
                "; ".join(result.get("missing_information", []))
            ),
            "human_review_required": True
        }

    review_records.append(record)

    return record


# ==========================================
# 16. GRADIO CALLBACK
# ==========================================
@observe(name="QueryCraft-Request")
def run_querycraft_v3(question, schema_text):

    if not question.strip() or not schema_text.strip():
        return (
            "REJECTED",
            "",
            "Enter both the database schema and question.",
            "No query was executed.",
            None
        )

    try:
        result = querycraft_app_v3(
            question,
            schema_text,
            None
        )

        status = result["status"]

        if status == "COMPLETED":

            sql_data = result["sql_response"]

            sql = sql_data["sql_query"]
            explanation = sql_data["explanation"]
            rows = str(result["execution_results"])

        else:

            sql = ""
            explanation = result.get(
                "reason",
                "; ".join(result.get("missing_information", []))
            )
            rows = "No query was executed."

        ticket = save_application_record(
            question,
            result
        )

        return (
            status,
            sql,
            explanation,
            rows,
            ticket
        )

    except Exception as error:

        return (
            "ERROR",
            "",
            str(error),
            "No query was executed.",
            None
        )
    finally:
        try:
            langfuse.flush()
            print("LANGFUSE: TRACES FLUSHED")
        except Exception as flush_error:
            print("LANGFUSE FLUSH ERROR:", str(flush_error))


# ==========================================
# 17. GRADIO INTERFACE
# ==========================================
def redis_status():
    url = os.getenv("UPSTASH_REDIS_REST_URL", "").strip().strip("\"'")
    token = os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip().strip("\"'")
    try:
        client = Redis(url=url, token=token)
        client.set("querycraft:test", "ok", ex=60)
        return "Redis write test: OK"
    except Exception as error:
        message = str(error).replace(token, "***") if token else str(error)
        return f"Redis write test FAILED: {message}"
with gr.Blocks(title="QueryCraft") as demo:

    gr.Markdown("# QueryCraft")
    gr.Markdown(redis_status())
    gr.Markdown(
        "### Intelligent Natural Language to SQL Generator"
    )

    schema_input = gr.Textbox(
        label="Database Schema",
        value=schema,
        lines=7
    )

    question_input = gr.Textbox(
        label="Ask your database question",
        placeholder="Example: Show users older than 25"
    )

    generate_button = gr.Button(
        "Generate SQL",
        variant="primary"
    )

    status_output = gr.Textbox(
        label="Query Status"
    )

    sql_output = gr.Code(
        label="Generated SQL",
        language="sql"
    )

    explanation_output = gr.Textbox(
        label="Explanation",
        lines=3
    )

    results_output = gr.Textbox(
        label="Database Results",
        lines=6
    )

    ticket_output = gr.JSON(
        label="Review Record"
    )

    generate_button.click(
        fn=run_querycraft_v3,
        inputs=[
            question_input,
            schema_input
        ],
        outputs=[
            status_output,
            sql_output,
            explanation_output,
            results_output,
            ticket_output
        ]
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(
        server_name="0.0.0.0",
        server_port=port
    )
