# QueryCraft-Text-to-SQL
Intelligent Natural Language to SQL Generator using Gemini, LangChain and SQLite.
QueryCraft – Intelligent Natural Language to SQL Generator

Project Overview

QueryCraft is an AI-powered application that converts natural-language questions into SQL queries using Google Gemini and LangChain.

It helps users interact with structured databases without needing to write SQL manually.

Features

- Natural Language to SQL generation
- Gemini-powered language model
- Schema-aware query generation
- Ambiguity and missing-information detection
- SQL syntax and schema validation
- SELECT-only query execution
- SQLite database integration
- Suspicious instruction detection
- Human review records
- Interactive Gradio interface

Technologies Used

- Python
- Google Gemini
- LangChain
- Pydantic
- SQLGlot
- SQLite
- Gradio
- Google Colab

Example

Input:
Show users older than 25

Generated SQL:

SELECT * FROM users WHERE age > 25;

Safety

QueryCraft is designed to use only the supplied database schema, reject unsupported or suspicious requests, and execute approved read-only queries.

Testing

The application was tested with:

- Valid SQL requests
- Ambiguous questions
- Missing information
- Unknown table names
- Suspicious instructions
- Database result retrieval

Developer

Kiranmayi Siddi

Project Status

Working prototype developed using Google Colab.
